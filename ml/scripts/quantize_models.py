#!/usr/bin/env python3
"""Quantize FP32 ONNX weights and verify folding and output consistency on CUDA and CPU.

Use a fresh run directory. Task quality and release approval require separate evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
SKIP_FP16_OPS = {
    "Resize",
    "Clip",
    "ConstantOfShape",
    "BatchNormalization",
    "LayerNormalization",
    "InstanceNormalization",
    "GroupNormalization",
    "Range",
    "Expand",
    "Slice",
    "Pad",
    "Tile",
    "TopK",
    "OneHot",
    "ScatterND",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def is_matrix_weight(arr: np.ndarray, min_elements: int) -> bool:
    """True only for true >=2D weight tensors (never 1D biases, norm scales, or [C,1,1] vectors)."""
    return arr.size >= min_elements and sum(1 for d in arr.shape if d > 1) >= 2


def load_original(src: Path) -> onnx.ModelProto:
    model = onnx.load(str(src))
    if any(node.name.startswith("pm_q_") for node in model.graph.node):
        raise ValueError(f"Already quantized, need the original FP32 model: {src}")
    return model


def quantize_fp16_fold(src: Path, dst: Path, min_elements: int = 1024) -> dict[str, int]:
    """Store safe >=2D FP32 weight initializers as FP16 + Cast(->FP32)."""
    model = load_original(src)
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}

    consumers: dict[str, set[str]] = {}
    for node in graph.node:
        for inp in node.input:
            if inp in init_map:
                consumers.setdefault(inp, set()).add(node.op_type)

    new_inits = []
    cast_nodes = []
    renamed: set[str] = set()
    n_fp16 = 0

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and not (consumers.get(init.name, set()) & SKIP_FP16_OPS):
            arr = numpy_helper.to_array(init)
            if is_matrix_weight(arr, min_elements) and np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) <= 65504.0:
                fp16_name = f"{init.name}__pm_f16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"pm_q_cast_f16_{n_fp16}",
                    )
                )
                renamed.add(init.name)
                n_fp16 += 1
                continue
        new_inits.append(init)

    kept_inputs = [inp for inp in graph.input if inp.name not in renamed]
    del graph.input[:]
    graph.input.extend(kept_inputs)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing)

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return {"int8_tensors": 0, "fp16_tensors": n_fp16}


def quantize_int8_fold(src: Path, dst: Path, min_int8_elements: int = 512, min_fp16_elements: int = 128) -> dict[str, int]:
    """Per-channel symmetric INT8 weights via Cast(int8->fp32) * scale_fp32 + FP16 fallback for non-weight tensors."""
    model = load_original(src)
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}

    consumers: dict[str, list[tuple[str, int, Any]]] = {}
    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp in init_map:
                consumers.setdefault(inp, []).append((node.op_type, idx, node))

    # Map producer output -> consumer ops so we can detect Transpose -> MatMul weights (ViT / SAM2)
    out_consumers: dict[str, list[tuple[str, int]]] = {}
    for node in graph.node:
        for idx, inp in enumerate(node.input):
            out_consumers.setdefault(inp, []).append((node.op_type, idx))

    target_axis: dict[str, int] = {}
    for name, c_list in consumers.items():
        init = init_map[name]
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_int8_elements or arr.ndim < 2 or not np.all(np.isfinite(arr)):
            continue
        ops_idx = {(op, idx) for op, idx, _ in c_list}
        if ops_idx == {("Conv", 1)}:
            target_axis[name] = 0
        elif ops_idx == {("ConvTranspose", 1)}:
            target_axis[name] = 1
        elif ops_idx <= {("MatMul", 1), ("Gemm", 1)}:
            target_axis[name] = 0 if arr.shape[0] >= arr.shape[1] else 1
        elif ops_idx == {("Transpose", 0)} and arr.ndim == 2:
            t_node = c_list[0][2]
            downstream = set(out_consumers.get(t_node.output[0], []))
            if downstream and downstream <= {("MatMul", 1), ("Gemm", 1)}:
                target_axis[name] = 0 if arr.shape[0] >= arr.shape[1] else 1

    new_inits = []
    injected_nodes = []
    renamed: set[str] = set()
    n_i8 = 0
    n_f16 = 0

    for init in graph.initializer:
        if init.name in target_axis:
            axis = target_axis[init.name]
            arr = numpy_helper.to_array(init).astype(np.float32)
            reduce_axes = tuple(i for i in range(arr.ndim) if i != axis)
            max_abs = np.max(np.abs(arr), axis=reduce_axes)
            scale = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
            bcast = [1] * arr.ndim
            bcast[axis] = arr.shape[axis]
            scale_b = scale.reshape(bcast)
            q = np.clip(np.round(arr / scale_b), -127, 127).astype(np.int8)

            q_name = f"{init.name}__pm_i8"
            c_name = f"{init.name}__pm_i8f32"
            s_name = f"{init.name}__pm_scale"
            new_inits.append(numpy_helper.from_array(q, name=q_name))
            new_inits.append(numpy_helper.from_array(scale_b, name=s_name))
            injected_nodes.append(
                helper.make_node("Cast", [q_name], [c_name], to=TensorProto.FLOAT, name=f"pm_q_cast_i8_{n_i8}")
            )
            injected_nodes.append(
                helper.make_node("Mul", [c_name, s_name], [init.name], name=f"pm_q_mul_i8_{n_i8}")
            )
            renamed.add(init.name)
            n_i8 += 1
        elif init.data_type == TensorProto.FLOAT:
            c_ops = {op for op, _, _ in consumers.get(init.name, [])}
            arr = numpy_helper.to_array(init)
            if (
                not (c_ops & SKIP_FP16_OPS)
                and is_matrix_weight(arr, max(min_fp16_elements, 1024))
                and np.all(np.isfinite(arr))
                and float(np.max(np.abs(arr))) <= 65504.0
            ):
                fp16_name = f"{init.name}__pm_f16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                injected_nodes.append(
                    helper.make_node(
                        "Cast",
                        [fp16_name],
                        [init.name],
                        to=TensorProto.FLOAT,
                        name=f"pm_q_cast_f16_{n_f16}",
                    )
                )
                renamed.add(init.name)
                n_f16 += 1
            else:
                new_inits.append(init)
        else:
            new_inits.append(init)

    kept_inputs = [inp for inp in graph.input if inp.name not in renamed]
    del graph.input[:]
    graph.input.extend(kept_inputs)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(injected_nodes)
    graph.node.extend(existing)

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return {"int8_tensors": n_i8, "fp16_tensors": n_f16}


def make_session(
    path: Path,
    device: str = "cuda",
    device_id: int = 0,
    cpu_threads: int = 6,
    opt_out: Path | None = None,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    if opt_out is not None:
        opts.optimized_model_filepath = str(opt_out)
    if device == "cuda":
        providers: list[Any] = [("CUDAExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
    else:
        opts.intra_op_num_threads = cpu_threads
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA unavailable for {path}, cannot verify CUDA/CPU parity")
    return session


def check_constant_folded(path: Path, tmp_opt: Path, device_id: int = 0) -> tuple[int, int]:
    """Return (remaining_cuda_nodes, remaining_cpu_nodes) injected by our quantizer after ORT_ENABLE_ALL."""
    counts = []
    for dev in ("cuda", "cpu"):
        opt_p = tmp_opt.with_suffix(f".{dev}.opt.onnx")
        sess = make_session(path, device=dev, device_id=device_id, opt_out=opt_p)
        del sess
        m = onnx.load(str(opt_p), load_external_data=False)
        rem = sum(1 for n in m.graph.node if n.name.startswith("pm_q_"))
        counts.append(rem)
        opt_p.unlink(missing_ok=True)
    return counts[0], counts[1]


def bench_latency(sess: ort.InferenceSession, feeds: dict[str, np.ndarray], warmup: int = 2, iters: int = 5) -> tuple[list[np.ndarray], float]:
    out = None
    for _ in range(warmup):
        out = sess.run(None, feeds)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(None, feeds)
        ts.append((time.perf_counter() - t0) * 1000.0)
    assert out is not None
    return out, float(np.median(ts))


def load_rgb01(path: Path, w: int, h: int) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]


def imagenet_norm(rgb01: np.ndarray) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
    return (rgb01 - mean) / std


def find_test_images() -> tuple[list[Path], list[Path]]:
    faces = sorted((ROOT / "ml/data/shared/ffhq").rglob("*.png"))[:16]
    if len(faces) < 3:
        faces = sorted((ROOT / "ml/data/shared/celebamask-hq").rglob("*.jpg"))[:16]
    # Prefer full-body portraits (LIP / CIHP) for body-shaping & general segmentation tests
    bodies = sorted((ROOT / "ml/data/shared/lip").rglob("*.jpg"))[:6]
    if len(bodies) < 3:
        bodies = sorted((ROOT / "ml/data/shared/cihp").rglob("*.jpg"))[:6]
    if len(bodies) < 3:
        bodies = sorted((ROOT / "ml/data/shared/ppr10k").rglob("*.jpg"))[:6]
    if len(faces) < 3 or len(bodies) < 3:
        raise ValueError(f"Need at least 3 real images per group, found faces={len(faces)}, bodies={len(bodies)}")
    return faces, bodies


def consistency_gate(
    metrics: dict[str, Any], *, minimum: dict[str, float] | None = None,
    maximum: dict[str, float] | None = None, baseline: dict[str, str] | None = None,
) -> bool:
    """Compare raw values. A noisy reference blocks acceptance independently of the candidate."""
    limits = {"minimum": minimum or {}, "maximum": maximum or {}}
    metrics["requested_thresholds"] = limits
    metrics["effective_thresholds"] = limits

    def within(key: str, value: float) -> bool:
        return limits["minimum"].get(key, -math.inf) <= value <= limits["maximum"].get(key, math.inf)

    failed = [k for group in limits.values() for k in group if not within(k, metrics[k])]
    metrics["failed_metrics"] = failed
    review = [ref for k, ref in (baseline or {}).items() if not within(k, metrics[ref])]
    metrics["baseline_review"] = review
    # Infinite PSNR is an exact match, distinct from missing data in JSON.
    for prefix in ("", "fp32_repeat_"):
        if metrics.get(prefix + "min_psnr_db") == math.inf:
            metrics[prefix + "min_psnr_db"] = None
            metrics[prefix + "exact_match"] = True
    return not failed and not review


def pixel_error(diff_u8: np.ndarray) -> tuple[float, float, float]:
    mse = float(np.mean((diff_u8 / 255.0) ** 2))
    psnr = math.inf if mse == 0 else -10.0 * math.log10(mse)
    return psnr, float(diff_u8.mean()), float(diff_u8.max())


def pixel_metrics(errors: list[tuple[float, float, float]]) -> dict[str, float]:
    psnrs, maes, maxes = zip(*errors)
    return {"min_psnr_db": min(psnrs), "mean_mae_u8": float(np.mean(maes)), "max_u8": max(maxes)}


def psnr_label(metrics: dict[str, Any]) -> str:
    return "exact match" if metrics.get("exact_match") else f"PSNR={metrics['min_psnr_db']:.2f}dB"


@dataclass
class ModelResult:
    rel_path: str
    family: str
    method: str
    orig_bytes: int
    quant_bytes: int
    ratio: float
    orig_sha256: str
    quant_sha256: str
    int8_tensors: int
    fp16_tensors: int
    folded_ok: bool
    passed: bool
    metrics: dict[str, Any]
    cuda_ms_fp32: float | None = None
    cuda_ms_quant: float | None = None
    cpu_ms_fp32: float | None = None
    cpu_ms_quant: float | None = None


# Prepared validation inputs, independent of old export paths and effect targets.
RGB_HEAD = {"textured", "neutral_gray", "face_skin_unify"}
RGB_EYE = {"eye_hxs", "eye_whiten"}
RETOUCH_PAIRS = {
    **{name: f"{name}/pairs/v1-filtered" for name in (
        "bbw", "body_blemish", "body_blemish_deep", "cw", "czw", "furu", "hair_col_neg",
        "hair_col_pos", "hair_gray", "hair_part", "hair_smooth", "hand_veins", "hyq", "ljw",
        "lk", "mow", "qhq", "qhz", "quzhi", "qwc", "qyd", "sxb", "ttw", "wg", "ycby", "ycxc", "yzw", "zzw",
    )},
    **{name: f"{name}_v2/pairs/v3-full" for name in (*RGB_EYE, "hair_strand", "qsf", "sypt", "yjfg")},
    **{name: f"{name}_v1/pairs/v1-full/val" for name in (
        "eyelid_gen", "foot_veins", "jawline_enhance", "makeup_removal", "plump", "tattoo_remove", "tooth_repair",
    )},
    "blemish": "blemish/pairs/v2-qxc-hd1024",
    "blemish_multihead": "blemish/pairs/v7-multihead",
    "body_neutral_gray": "body_neutral_gray/pairs/v2-full1600",
    "body_skin_unify": "body_skin_unify_v2/pairs/v1-full/val",
    "clavicle_enhance": "clavicle_enhance_v1/pairs/v3-hd/val",
    "clothes_coarse": "clothes_v4/pairs/v4-full",
    "clothes_detail": "clothes_v4/pairs/v4-full",
    "flw": "flw/pairs/v4-2pass-deep",
    "hair_gloss": "hair_gloss_v2/pairs/v2-pixcake",
    "hand_neutral": "hand_neutral/pairs/v2-strong-ng",
    "jw": "jw_v2/pairs",
    "qyg": "qyg/pairs/v6-clean-hd20k",
    "stretch_marks": "stretch_mark_v1/pairs/v1-full/val",
}


def retouch_samples(feature: str, face_imgs: list[Path]) -> list[tuple[np.ndarray, dict[str, Any]]]:
    """Use three distinct real crops. Keep an editable labeled negative when available."""
    if feature in RGB_HEAD:
        face_imgs = list(dict.fromkeys(face_imgs))
        if len(face_imgs) < 3:
            raise ValueError(f"{feature}: need three distinct face images")
        return [(load_rgb01(p, 512, 512), {"input": str(p.relative_to(ROOT))})
                for p in (face_imgs[0], face_imgs[len(face_imgs) // 2], face_imgs[-1])]
    if feature not in RETOUCH_PAIRS:
        raise ValueError(f"No verified sample source for {feature}")
    root = ROOT / "ml/data/models" / RETOUCH_PAIRS[feature]
    size = 1024 if feature == "blemish" else 512
    if feature in RGB_EYE | {"furu", "eyelid_gen"}:
        size = 256
    if root.name == "val":
        manifest = {}
        rows = [{"name": p.name, "is_neg": p.stem.startswith("id_") or p.stem.endswith("__idneg")}
                for p in sorted((root / "input").iterdir()) if p.suffix in (".jpg", ".png")]
    else:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("feature", feature) != feature or manifest.get("size", size) != size:
            raise ValueError(f"{feature}: unexpected feature or size in {root}/manifest.json")
        rows = manifest.get("val", manifest.get("val_ids"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{feature}: missing validation split in {root}")

    items = manifest.get("items", {})
    if not isinstance(items, dict):
        raise ValueError(f"{feature}: invalid sample metadata in {root}")
    negatives = set(manifest.get("val_negatives", manifest.get("val_neg_ids", [])))
    regular, negative = [], []
    for row in rows:
        if isinstance(row, str):
            name = row + ".png"
            is_neg = row in negatives or items.get(row, {}).get("is_positive") is False
        elif isinstance(row, dict):
            if row.get("src") == "synth":
                continue
            name = row.get("name") or row["stem"] + ".png"
            is_neg = row.get("is_neg") is True
            if "mask_name" in row and row["mask_name"] != Path(name).stem + ".png":
                raise ValueError(f"{feature}: mask ID differs from input {name}")
        else:
            raise ValueError(f"{feature}: invalid validation entry in {root}")
        if Path(name).name != name or Path(name).suffix not in (".png", ".jpg"):
            raise ValueError(f"{feature}: invalid validation filename {name!r}")
        if name.startswith(("zm_", "comfy_", "syn_")) or Path(name).stem.endswith("__zmask"):
            continue
        # Unprefixed tattoo v1 inputs contain drawn tattoos, even without a synthetic filename tag.
        if feature == "tattoo_remove" and not is_neg and not name.startswith("real_"):
            continue
        (negative if is_neg else regular).append(name)
    if not regular:
        raise ValueError(f"{feature}: no real validation crops beyond labeled negatives in {root}")

    samples = []
    seen = set()
    # Spread the first two crops across the split, then prefer a negative with a usable mask.
    for name in (regular[0], regular[len(regular) // 2], *negative, *reversed(regular)):
        path = root / "input" / name
        if path.stem in seen or (not samples and name in negative):
            continue
        seen.add(path.stem)
        info = {"input": str(path.relative_to(ROOT)), "labeled_negative": name in negative}
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (size, size):
                raise ValueError(f"Expected {size}x{size} RGB input: {path}")
            x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        if feature not in RGB_EYE:
            mask_path = root / "masks" / (path.stem + ".png")
            with Image.open(mask_path) as image:
                if image.mode != "L" or image.size != (size, size):
                    raise ValueError(f"Expected aligned {size}x{size} grayscale mask: {mask_path}")
                mask = np.asarray(image, dtype=np.float32) / 255.0
            if not np.any(mask) or not np.any(mask == 0):
                continue
            info.update(mask=str(mask_path.relative_to(ROOT)), editable_fraction=float(np.mean(mask > 0)))
            x = np.concatenate([x, mask[None, None]], axis=1)
        samples.append((x, info))
        if len(samples) == 3:
            return samples
    raise ValueError(f"{feature}: only {len(samples)}/3 usable validation samples in {root}")


def eval_retouch(
    src: Path,
    cand: Path,
    face_imgs: list[Path],
    device_id: int,
    bench_cpu: bool = False,
):
    feature = src.stem
    try:
        samples = retouch_samples(feature, face_imgs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, {"error": "retouch_samples_unavailable", "detail": str(exc)}, None, None, None, None, None

    shape = samples[0][0].shape
    ch = shape[1]
    out_ch = 6 if feature == "blemish_multihead" else 3
    inp_name = "rgb_mask" if ch == 4 else "input"
    out_name = "repair_and_masks" if out_ch == 6 else "rgb" if ch == 4 else "output"
    metrics = {"input_shape": list(shape), "output_channels": out_ch, "samples": [info for _, info in samples]}
    s_ref = make_session(src, "cuda", device_id)
    s_q = make_session(cand, "cuda", device_id)
    output_shape = (1, out_ch, *shape[2:])
    for session in (s_ref, s_q):
        for nodes, name, expected in ((session.get_inputs(), inp_name, shape), (session.get_outputs(), out_name, output_shape)):
            if (len(nodes) != 1 or nodes[0].name != name or nodes[0].type != "tensor(float)"
                    or len(nodes[0].shape) != 4 or nodes[0].shape[1] != expected[1]
                    or any(isinstance(d, int) and d != n for d, n in zip(nodes[0].shape, expected))):
                return False, {**metrics, "error": f"expected float32 {name} {expected}"}, None, None, None, None, None

    errors, repeat_errors, bg_leaks = [], [], []
    maximum = {"mean_mae_u8": 0.10, "max_u8": 2.5, "gpu_cpu_max": 1e-3}
    baseline = {"gpu_cpu_max": "ref_gpu_cpu_max"}
    for idx, (x, info) in enumerate(samples):
        rgb = x[:, :3]
        feeds = {inp_name: x}
        if idx == 0:
            ref_o, t_r = bench_latency(s_ref, feeds, warmup=1, iters=3)
            q_o, t_q = bench_latency(s_q, feeds, warmup=1, iters=3)
        else:
            ref_o = s_ref.run(None, feeds)
            q_o = s_q.run(None, feeds)

        r, c = ref_o[0], q_o[0]
        repeat = s_ref.run(None, feeds)[0]
        if any(y.shape != output_shape or not np.isfinite(y).all() for y in (r, c, repeat)):
            return False, {**metrics, "error": "invalid_output"}, t_r, t_q, None, None, None
        diff = np.abs(r.astype(np.float64) - c) * 255.0
        errors.append(pixel_error(diff))
        repeat_errors.append(pixel_error(np.abs(r.astype(np.float64) - repeat) * 255.0))

        if ch == 4:
            bg = x[0, 3] == 0
            bg_leaks.append(float(diff[0, :3, bg].max()))
            info["editable_rgb_mae_u8"] = float(diff[0, :3, ~bg].mean())
            if idx == 0:
                zero = x.copy()
                zero[:, 3] = 0
                z_ref = s_ref.run(None, {inp_name: zero})[0]
                z_out = s_q.run(None, {inp_name: zero})[0]
                if any(y.shape != output_shape or not np.isfinite(y).all() for y in (z_ref, z_out)):
                    return False, {**metrics, "error": "invalid_zero_mask_output"}, t_r, t_q, None, None, None
                metrics["ref_zero_mask_max"] = float(np.max(np.abs(z_ref[:, :3] - rgb)))
                metrics["zero_mask_max"] = float(np.max(np.abs(z_out[:, :3] - rgb)))
                if out_ch == 6:
                    # Repair RGB must pass through. Also compare the three mask heads against FP32.
                    metrics["zero_mask_max"] = max(metrics["zero_mask_max"], float(np.max(np.abs(z_out - z_ref))))
                maximum["zero_mask_max"] = 1e-4
                baseline["zero_mask_max"] = "ref_zero_mask_max"
        if idx == 0:
            ref_cuda, quant_cuda = r, c
            vis_sample = {"src": rgb[0], "ref": r[0, :3], "quant": c[0, :3]}

    feeds0 = {inp_name: samples[0][0]}
    s_rc = make_session(src, "cpu", device_id, cpu_threads=6)
    s_qc = make_session(cand, "cpu", device_id, cpu_threads=6)
    if bench_cpu:
        out_rc, cpu_r = bench_latency(s_rc, feeds0, warmup=1, iters=3)
        out_qc, cpu_q = bench_latency(s_qc, feeds0, warmup=1, iters=3)
    else:
        cpu_r, cpu_q = None, None
        out_rc = s_rc.run(None, feeds0)
        out_qc = s_qc.run(None, feeds0)
    if any(y.shape != output_shape or not np.isfinite(y).all() for y in (out_rc[0], out_qc[0])):
        return False, {**metrics, "error": "invalid_parity_output"}, t_r, t_q, cpu_r, cpu_q, None
    metrics.update(pixel_metrics(errors))
    for key, value in pixel_metrics(repeat_errors).items():
        baseline[key] = "fp32_repeat_" + key
        metrics[baseline[key]] = value
    metrics["gpu_cpu_max"] = float(np.max(np.abs(quant_cuda - out_qc[0])))
    metrics["ref_gpu_cpu_max"] = float(np.max(np.abs(ref_cuda - out_rc[0])))
    if bg_leaks:
        metrics["max_bg_leak_u8"] = max(bg_leaks)
    passed = consistency_gate(metrics, minimum={"min_psnr_db": 58.0}, maximum=maximum, baseline=baseline)
    return passed, metrics, t_r, t_q, cpu_r, cpu_q, vis_sample


def eval_lama(src: Path, cand: Path, imgs: list[Path], device_id: int):
    s_ref = make_session(src, "cuda", device_id)
    s_q = make_session(cand, "cuda", device_id)
    mask = np.zeros((1, 1, 512, 512), dtype=np.float32)
    mask[:, :, 170:340, 170:340] = 1.0
    errors = []
    vis = None
    t_r, t_q = 0.0, 0.0
    for idx, p in enumerate(imgs[:3]):
        rgb = load_rgb01(p, 512, 512)
        feeds = {"image": rgb, "mask": mask}
        if idx == 0:
            ro, t_r = bench_latency(s_ref, feeds, warmup=1, iters=4)
            qo, t_q = bench_latency(s_q, feeds, warmup=1, iters=4)
        else:
            ro = s_ref.run(None, feeds)
            qo = s_q.run(None, feeds)
        r, c = ro[0], qo[0]
        if not np.isfinite(r).all() or not np.isfinite(c).all():
            return False, {"error": "non_finite"}, t_r, t_q, None, None, None
        scale = 1.0 if float(r.max()) > 2.0 else 255.0
        errors.append(pixel_error(np.abs(r.astype(np.float64) - c) * scale))
        if idx == 0:
            # Draw masked source (white box) + outputs in [0,1]
            src_vis = rgb[0].copy()
            src_vis[:, 170:340, 170:340] = 0.85
            vis = {
                "src": src_vis,
                "ref": np.clip(r[0] / (255.0 if scale == 1.0 else 1.0), 0.0, 1.0),
                "quant": np.clip(c[0] / (255.0 if scale == 1.0 else 1.0), 0.0, 1.0),
            }
    feeds0 = {"image": load_rgb01(imgs[0], 512, 512), "mask": mask}
    s_rc = make_session(src, "cpu", device_id, 6)
    _, cpu_r = bench_latency(s_rc, feeds0, warmup=1, iters=2)
    del s_rc
    s_qc = make_session(cand, "cpu", device_id, 6)
    _, cpu_q = bench_latency(s_qc, feeds0, warmup=1, iters=2)
    del s_qc, s_ref, s_q
    metrics = pixel_metrics(errors)
    passed = consistency_gate(metrics, minimum={"min_psnr_db": 55.0}, maximum={"mean_mae_u8": 0.15})
    return passed, metrics, t_r, t_q, cpu_r, cpu_q, vis


def eval_sam2_pair(
    enc_src: Path,
    enc_cand: Path,
    dec_src: Path,
    dec_cand: Path,
    imgs: list[Path],
    device_id: int,
):
    se_r = make_session(enc_src, "cuda", device_id)
    se_q = make_session(enc_cand, "cuda", device_id)
    sd_r = make_session(dec_src, "cuda", device_id)
    sd_q = make_session(dec_cand, "cuda", device_id)

    ious = []
    emb_cos = []
    vis = None
    t_er, t_eq, t_dr, t_dq = 0.0, 0.0, 0.0, 0.0

    # 3 diverse prompts (center portrait, upper head, lower torso)
    prompts = [
        (np.array([[[512.0, 512.0]]], dtype=np.float32), np.array([[1.0]], dtype=np.float32)),
        (np.array([[[512.0, 260.0]]], dtype=np.float32), np.array([[1.0]], dtype=np.float32)),
        (np.array([[[256.0, 256.0], [768.0, 768.0]]], dtype=np.float32), np.array([[2.0, 3.0]], dtype=np.float32)),
    ]

    dec_in_names = [i.name for i in sd_r.get_inputs()]
    enc_out_names = [o.name for o in se_r.get_outputs()]

    for idx, p in enumerate(imgs[:3]):
        rgb = load_rgb01(p, 1024, 1024)
        feeds_e = {"pixel_values": imagenet_norm(rgb)}
        if idx == 0:
            er, t_er = bench_latency(se_r, feeds_e, warmup=1, iters=4)
            eq, t_eq = bench_latency(se_q, feeds_e, warmup=1, iters=4)
        else:
            er = se_r.run(None, feeds_e)
            eq = se_q.run(None, feeds_e)

        if not all(np.isfinite(y).all() for y in (*er, *eq)):
            raise ValueError(f"Non-finite SAM2 encoder output for {p}")
        emap_r = dict(zip(enc_out_names, er))
        emap_q = dict(zip(enc_out_names, eq))
        rf = emap_r["image_embeddings"].reshape(-1).astype(np.float64)
        qf = emap_q["image_embeddings"].reshape(-1).astype(np.float64)
        emb_cos.append(float(np.dot(rf, qf) / (np.linalg.norm(rf) * np.linalg.norm(qf) + 1e-12)))

        for pidx, (coords, labels) in enumerate(prompts):
            def make_dec_feeds(emap):
                f = {}
                for n in dec_in_names:
                    if n in emap:
                        f[n] = emap[n]
                    elif n in ("point_coords", "input_points"):
                        f[n] = coords
                    elif n in ("point_labels", "input_labels"):
                        f[n] = labels
                    elif n in ("mask_input", "input_masks"):
                        f[n] = np.zeros((1, 1, 256, 256), dtype=np.float32)
                    elif n in ("has_mask_input", "has_input_masks"):
                        f[n] = np.zeros((1,), dtype=np.float32)
                    elif n == "orig_im_size":
                        f[n] = np.array([1024, 1024], dtype=np.int64)
                return f

            fd_r = make_dec_feeds(emap_r)
            fd_q = make_dec_feeds(emap_q)
            if idx == 0 and pidx == 0:
                dr, t_dr = bench_latency(sd_r, fd_r, warmup=1, iters=5)
                dq, t_dq = bench_latency(sd_q, fd_q, warmup=1, iters=5)
            else:
                dr = sd_r.run(None, fd_r)
                dq = sd_q.run(None, fd_q)

            if not all(np.isfinite(y).all() for y in (*dr, *dq)):
                raise ValueError(f"Non-finite SAM2 decoder output for {p}")
            # Pick best IoU mask (matching rust sam2.rs)
            out_names = [o.name for o in sd_r.get_outputs()]
            dm_r = dict(zip(out_names, dr))
            dm_q = dict(zip(out_names, dq))
            best_r = int(np.argmax(dm_r["iou_scores"].reshape(-1)))
            best_q = int(np.argmax(dm_q["iou_scores"].reshape(-1)))
            mr = dm_r["pred_masks"].reshape(-1, 256, 256)[best_r] > 0.0
            mq = dm_q["pred_masks"].reshape(-1, 256, 256)[best_q] > 0.0
            inter = float(np.logical_and(mr, mq).sum())
            union = float(np.logical_or(mr, mq).sum())
            iou = 1.0 if union == 0 else inter / union
            ious.append(iou)
            if idx == 0 and pidx == 0:
                src_s = load_rgb01(p, 256, 256)[0]
                def overlay(base, m):
                    ov = base.copy()
                    ov[0, m] = np.clip(ov[0, m] * 0.5 + 0.5, 0, 1)
                    ov[1, m] = ov[1, m] * 0.65
                    ov[2, m] = ov[2, m] * 0.65
                    return ov
                vis = {"src": src_s, "ref": overlay(src_s, mr), "quant": overlay(src_s, mq)}

    feeds0 = {"pixel_values": imagenet_norm(load_rgb01(imgs[0], 1024, 1024))}
    sec_r = make_session(enc_src, "cpu", device_id, 6)
    _, cpu_er = bench_latency(sec_r, feeds0, warmup=1, iters=2)
    del sec_r
    sec_q = make_session(enc_cand, "cpu", device_id, 6)
    _, cpu_eq = bench_latency(sec_q, feeds0, warmup=1, iters=2)
    del sec_q, se_r, se_q, sd_r, sd_q

    metrics = {
        "mean_mask_iou": float(np.mean(ious)),
        "min_mask_iou": min(ious),
        "min_emb_cos": min(emb_cos),
    }
    passed = consistency_gate(metrics, minimum={"mean_mask_iou": 0.992, "min_mask_iou": 0.985})
    return passed, metrics, (t_er, t_eq, cpu_er, cpu_eq), (t_dr, t_dq), vis


def eval_depth(src: Path, cand: Path, imgs: list[Path], device_id: int):
    s_ref = make_session(src, "cuda", device_id)
    s_q = make_session(cand, "cuda", device_id)
    coss, rels = [], []
    vis = None
    t_r, t_q = 0.0, 0.0
    for idx, p in enumerate(imgs[:3]):
        rgb = load_rgb01(p, 518, 518)
        feeds = {"pixel_values": imagenet_norm(rgb)}
        if idx == 0:
            ro, t_r = bench_latency(s_ref, feeds, warmup=1, iters=4)
            qo, t_q = bench_latency(s_q, feeds, warmup=1, iters=4)
        else:
            ro = s_ref.run(None, feeds)
            qo = s_q.run(None, feeds)
        r, c = ro[0], qo[0]
        if not np.isfinite(r).all() or not np.isfinite(c).all():
            return False, {"error": "non_finite"}, t_r, t_q, None, None, None
        rf = r.reshape(-1).astype(np.float64)
        qf = c.reshape(-1).astype(np.float64)
        coss.append(float(np.dot(rf, qf) / (np.linalg.norm(rf) * np.linalg.norm(qf) + 1e-12)))
        rels.append(float(np.abs(rf - qf).mean()) / (float(np.abs(rf).mean()) + 1e-6))
        if idx == 0:
            dmin, dmax = float(r.min()), float(r.max())
            rn = np.clip((r[0] - dmin) / (dmax - dmin + 1e-6), 0, 1)
            qn = np.clip((c[0] - dmin) / (dmax - dmin + 1e-6), 0, 1)
            vis = {
                "src": rgb[0],
                "ref": np.stack([rn, rn, rn], axis=0),
                "quant": np.stack([qn, qn, qn], axis=0),
            }
    feeds0 = {"pixel_values": imagenet_norm(load_rgb01(imgs[0], 518, 518))}
    s_rc = make_session(src, "cpu", device_id, 6)
    _, cpu_r = bench_latency(s_rc, feeds0, warmup=1, iters=3)
    del s_rc
    s_qc = make_session(cand, "cpu", device_id, 6)
    _, cpu_q = bench_latency(s_qc, feeds0, warmup=1, iters=3)
    del s_qc, s_ref, s_q
    metrics = {"min_cos": min(coss), "max_rel_mae_pct": max(rels) * 100.0}
    passed = consistency_gate(metrics, minimum={"min_cos": 0.9995}, maximum={"max_rel_mae_pct": 1.5})
    return passed, metrics, t_r, t_q, cpu_r, cpu_q, vis


def eval_seg(src: Path, cand: Path, imgs: list[Path], w: int, h: int, norm: bool, device_id: int, min_agree: float):
    s_ref = make_session(src, "cuda", device_id)
    s_q = make_session(cand, "cuda", device_id)
    inp_name = s_ref.get_inputs()[0].name
    agrees, maes, self_agrees = [], [], []
    vis = None
    t_r, t_q = 0.0, 0.0
    for idx, p in enumerate(imgs[:3]):
        rgb = load_rgb01(p, w, h)
        feeds = {inp_name: imagenet_norm(rgb) if norm else rgb}
        if idx == 0:
            ro, t_r = bench_latency(s_ref, feeds, warmup=1, iters=4)
            qo, t_q = bench_latency(s_q, feeds, warmup=1, iters=4)
        else:
            ro = s_ref.run(None, feeds)
            qo = s_q.run(None, feeds)
        r, c = ro[0], qo[0]
        repeat = s_ref.run(None, feeds)[0]
        if any(y.shape != r.shape or not np.isfinite(y).all() for y in (r, repeat, c)):
            return False, {"error": "invalid_segmentation_output"}, t_r, t_q, None, None, None
        pr = np.argmax(r, axis=1)
        pc = np.argmax(c, axis=1)
        self_agrees.append(float(np.mean(pr == np.argmax(repeat, axis=1))) * 100.0)
        agrees.append(float(np.mean(pr == pc)) * 100.0)
        maes.append(float(np.abs(r - c).mean(dtype=np.float64)))
        if idx == 0:
            n_cls = r.shape[1]
            pal = np.array([[((i * 53) % 255) / 255.0, ((i * 97) % 255) / 255.0, ((i * 151) % 255) / 255.0] for i in range(n_cls)], dtype=np.float32)
            pal[0] = [0.0, 0.0, 0.0]
            vis = {
                "src": rgb[0],
                "ref": np.transpose(pal[pr[0]], (2, 0, 1)),
                "quant": np.transpose(pal[pc[0]], (2, 0, 1)),
            }
    feeds0 = {inp_name: imagenet_norm(load_rgb01(imgs[0], w, h)) if norm else load_rgb01(imgs[0], w, h)}
    s_rc = make_session(src, "cpu", device_id, 6)
    _, cpu_r = bench_latency(s_rc, feeds0, warmup=1, iters=3)
    del s_rc
    s_qc = make_session(cand, "cpu", device_id, 6)
    _, cpu_q = bench_latency(s_qc, feeds0, warmup=1, iters=3)
    del s_qc, s_ref, s_q
    metrics = {
        "min_argmax_agree_pct": min(agrees),
        "fp32_self_agree_pct": min(self_agrees),
        "mean_logit_mae": float(np.mean(maes)),
        "samples": [{"input": str(p.relative_to(ROOT)), "argmax_agree_pct": a, "fp32_self_agree_pct": b}
                    for p, a, b in zip(imgs, agrees, self_agrees)],
    }
    passed = consistency_gate(metrics, minimum={"min_argmax_agree_pct": min_agree},
                              baseline={"min_argmax_agree_pct": "fp32_self_agree_pct"})
    return passed, metrics, t_r, t_q, cpu_r, cpu_q, vis


def eval_body_shaping_v1(src: Path, cand: Path, imgs: list[Path], device_id: int):
    s_ref = make_session(src, "cuda", device_id)
    s_q = make_session(cand, "cuda", device_id)
    rng = np.random.default_rng(123)
    skel = rng.uniform(0.0, 0.25, (1, 14, 256, 256)).astype(np.float32)
    maes, maxes = [], []
    t_r, t_q = 0.0, 0.0
    for idx, p in enumerate(imgs[:3]):
        rgb = load_rgb01(p, 256, 256)
        for cond in (0, 1, 2):
            feeds = {"image": rgb, "skeleton": skel, "condition": np.array([cond], dtype=np.int64)}
            if idx == 0 and cond == 0:
                ro, t_r = bench_latency(s_ref, feeds, warmup=1, iters=5)
                qo, t_q = bench_latency(s_q, feeds, warmup=1, iters=5)
            else:
                ro = s_ref.run(None, feeds)
                qo = s_q.run(None, feeds)
            r, c = ro[0], qo[0]
            if not np.isfinite(r).all() or not np.isfinite(c).all():
                return False, {"error": "non_finite"}, t_r, t_q, None, None
            diff = np.abs(r.astype(np.float64) - c)
            maes.append(float(diff.mean()))
            maxes.append(float(diff.max()))
    feeds0 = {"image": load_rgb01(imgs[0], 256, 256), "skeleton": skel, "condition": np.array([0], dtype=np.int64)}
    s_rc = make_session(src, "cpu", device_id, 6)
    _, cpu_r = bench_latency(s_rc, feeds0, warmup=1, iters=3)
    del s_rc
    s_qc = make_session(cand, "cpu", device_id, 6)
    _, cpu_q = bench_latency(s_qc, feeds0, warmup=1, iters=3)
    del s_qc, s_ref, s_q
    metrics = {"max_flow_mae_px": max(maes), "max_flow_err_px": max(maxes)}
    passed = consistency_gate(metrics, maximum={"max_flow_mae_px": 0.01, "max_flow_err_px": 0.15})
    return passed, metrics, t_r, t_q, cpu_r, cpu_q


def eval_body_condition_v1(src: Path, cand: Path, face_imgs: list[Path], device_id: int):
    s_ref = make_session(src, "cuda", device_id)
    s_q = make_session(cand, "cuda", device_id)
    agrees = 0
    maes = []
    t_r, t_q = 0.0, 0.0
    for idx, p in enumerate(face_imgs[:16]):
        feeds = {"image": load_rgb01(p, 96, 96)}
        if idx == 0:
            ro, t_r = bench_latency(s_ref, feeds, warmup=1, iters=5)
            qo, t_q = bench_latency(s_q, feeds, warmup=1, iters=5)
        else:
            ro = s_ref.run(None, feeds)
            qo = s_q.run(None, feeds)
        r, c = ro[0], qo[0]
        if not np.isfinite(r).all() or not np.isfinite(c).all():
            return False, {"error": "non_finite"}, t_r, t_q, None, None
        agrees += int((r[0, 1] > r[0, 0]) == (c[0, 1] > c[0, 0]))
        maes.append(float(np.abs(r.astype(np.float64) - c).mean()))
    feeds0 = {"image": load_rgb01(face_imgs[0], 96, 96)}
    s_rc = make_session(src, "cpu", device_id, 6)
    _, cpu_r = bench_latency(s_rc, feeds0, warmup=1, iters=5)
    del s_rc
    s_qc = make_session(cand, "cpu", device_id, 6)
    _, cpu_q = bench_latency(s_qc, feeds0, warmup=1, iters=5)
    del s_qc, s_ref, s_q
    n = len(face_imgs[:16])
    metrics = {"class_agree": f"{agrees}/{n}", "class_matches": agrees, "mean_logit_mae": float(np.mean(maes))}
    passed = consistency_gate(metrics, minimum={"class_matches": n}, maximum={"mean_logit_mae": 0.05})
    return passed, metrics, t_r, t_q, cpu_r, cpu_q


def to_pil(chw01: np.ndarray, tile: int = 256) -> Image.Image:
    hwc = np.clip(np.transpose(chw01, (1, 2, 0)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(hwc).resize((tile, tile), Image.Resampling.BILINEAR)


def save_comparison_sheets(vis_rows: list[tuple[str, str, dict[str, np.ndarray]]], qa_dir: Path) -> None:
    """Save the two AGENTS.md-required long sheets:
      1) compare_outputs.png: Original | Quantized Output | FP32 Reference Output
      2) compare_diffs.png:   |Quantized - Original| (6x) | |FP32 - Original| (6x) | |Quantized - FP32| (20x)
    """
    qa_dir.mkdir(parents=True, exist_ok=True)
    tile = 256
    hdr = 34
    pad = 8
    cols = 3
    w = cols * tile + (cols + 1) * pad
    h = len(vis_rows) * (tile + hdr + pad) + pad

    sheet1 = Image.new("RGB", (w, h), (22, 24, 28))
    sheet2 = Image.new("RGB", (w, h), (22, 24, 28))
    d1 = ImageDraw.Draw(sheet1)
    d2 = ImageDraw.Draw(sheet2)

    for r_idx, (title, subtitle, sample) in enumerate(vis_rows):
        y0 = pad + r_idx * (tile + hdr + pad)
        src, ref, quant = sample["src"], sample["ref"], sample["quant"]
        d1.text((pad, y0 + 4), f"{title} | {subtitle}  [Cols: Original / Quantized / FP32 Ref]", fill=(235, 238, 242))
        d2.text((pad, y0 + 4), f"{title} | Diffs  [Cols: |Quant-Orig| 6x / |FP32-Orig| 6x / |Quant-FP32| 20x]", fill=(235, 238, 242))

        ims1 = [to_pil(src, tile), to_pil(quant, tile), to_pil(ref, tile)]
        diff_qo = np.clip(np.abs(quant - src) * 6.0, 0.0, 1.0)
        diff_ro = np.clip(np.abs(ref - src) * 6.0, 0.0, 1.0)
        diff_qr = np.clip(np.abs(quant - ref) * 20.0, 0.0, 1.0)
        ims2 = [to_pil(diff_qo, tile), to_pil(diff_ro, tile), to_pil(diff_qr, tile)]

        for c_idx in range(3):
            x0 = pad + c_idx * (tile + pad)
            sheet1.paste(ims1[c_idx], (x0, y0 + hdr))
            sheet2.paste(ims2[c_idx], (x0, y0 + hdr))

    sheet1.save(qa_dir / "compare_outputs.png")
    sheet2.save(qa_dir / "compare_diffs.png")
    print(f"Saved comparison sheets to {qa_dir / 'compare_outputs.png'} and {qa_dir / 'compare_diffs.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize & verify PixelMaster ONNX models.")
    parser.add_argument("--stage-dir", default="ml/runs/quantize_v1")
    parser.add_argument("--qa-dir", default="ml/qa/quantize_v1")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--apply", action="store_true", help="Backup FP32 originals and atomically replace active models + export.json + manifest")
    args = parser.parse_args()

    stage = (ROOT / args.stage_dir).resolve()
    qa_dir = (ROOT / args.qa_dir).resolve()
    out_models = stage / "models"
    backup_dir = stage / "fp32_backup"
    tmp_opt = stage / "tmp_opt.onnx"
    report_path = stage / "report.json"
    for existing in (report_path, out_models, qa_dir / "compare_outputs.png", qa_dir / "compare_diffs.png"):
        if existing.exists():
            raise SystemExit(f"Use fresh --stage-dir and --qa-dir paths, already exists: {existing}")
    out_models.mkdir(parents=True, exist_ok=False)
    qa_dir.mkdir(parents=True, exist_ok=True)

    face_imgs, body_imgs = find_test_images()
    print(f"Using {len(face_imgs)} face images ({face_imgs[0].name}..) and {len(body_imgs)} body images ({body_imgs[0].name}..)")

    # Resolve the full configured set before quantizing. Never drop missing active models.
    paths_cfg = json.loads((ROOT / "config/model-paths.json").read_text(encoding="utf-8"))
    retired_retouch = {"body_hlsmooth.onnx", "wrinkles_v2.onnx"}
    retouch_rels = sorted({
        f"ml/exports/{entry['model']}"
        for entry in paths_cfg["retouchModels"].values()
        if Path(entry["model"]).name not in retired_retouch
    })
    missing = [rel for rel in retouch_rels if not (ROOT / rel).is_file()]
    if missing:
        raise SystemExit(f"Missing configured retouch models: {missing}")

    results: list[ModelResult] = []
    vis_rows: list[tuple[str, str, dict[str, np.ndarray]]] = []
    vis_retouch_keys = {"blemish.onnx", "flw.onnx", "textured.onnx", "clothes_detail.onnx", "hand_veins.onnx", "eye_hxs.onnx"}

    def convert_and_verify_single(rel: str, family: str, preferred: str, eval_fn):
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(src)
        orig_bytes = src.stat().st_size
        orig_sha = sha256_file(src)

        methods = [preferred] + (["fp16_fold"] if preferred == "int8_fold" else [])
        last_res = None
        for method in methods:
            dst = out_models / rel
            counts = quantize_int8_fold(src, dst) if method == "int8_fold" else quantize_fp16_fold(src, dst)
            rem_gpu, rem_cpu = check_constant_folded(dst, tmp_opt, args.device_id)
            folded_ok = (rem_gpu == 0 and rem_cpu == 0)
            eval_out = eval_fn(src, dst)
            passed, metrics, t_rg, t_qg, t_rc, t_qc = eval_out[:6]
            vis_sample = eval_out[6] if len(eval_out) > 6 else None
            q_bytes = dst.stat().st_size
            q_sha = sha256_file(dst)
            res = ModelResult(
                rel_path=rel,
                family=family,
                method=method,
                orig_bytes=orig_bytes,
                quant_bytes=q_bytes,
                ratio=round(q_bytes / orig_bytes, 4),
                orig_sha256=orig_sha,
                quant_sha256=q_sha,
                int8_tensors=counts["int8_tensors"],
                fp16_tensors=counts["fp16_tensors"],
                folded_ok=folded_ok,
                passed=bool(passed and folded_ok),
                metrics=metrics,
                cuda_ms_fp32=round(t_rg, 2) if t_rg is not None else None,
                cuda_ms_quant=round(t_qg, 2) if t_qg is not None else None,
                cpu_ms_fp32=round(t_rc, 2) if t_rc is not None else None,
                cpu_ms_quant=round(t_qc, 2) if t_qc is not None else None,
            )
            last_res = (res, vis_sample)
            if res.passed or metrics.get("baseline_review") or metrics.get("error") == "retouch_samples_unavailable":
                break
            if method != methods[-1]:
                print(f"  [fallback] {rel} {method} failed gate ({metrics}, folded={folded_ok}); trying fp16_fold")

        assert last_res is not None
        res, vis_sample = last_res
        results.append(res)
        tag = "REVIEW" if res.metrics.get("baseline_review") else "PASS" if res.passed else "FAIL"
        print(
            f"[{tag}] {rel:52s} {res.method:9s} "
            f"{res.orig_bytes/1048576:6.1f}M -> {res.quant_bytes/1048576:5.1f}M ({res.ratio:.2f}x) "
            f"CUDA:{res.cuda_ms_fp32}->{res.cuda_ms_quant}ms | {res.metrics}"
        )
        return res, vis_sample

    # 1. LaMa 512 (FFT-sensitive -> fp16_fold directly)
    res, vis = convert_and_verify_single(
        "models/pretrained/inpaint/lama_fp32_512.onnx",
        "inpaint",
        "fp16_fold",
        lambda s, d: eval_lama(s, d, body_imgs, args.device_id),
    )
    if vis:
        vis_rows.append(("LaMa 512", f"{res.method} {res.orig_bytes/1048576:.0f}M->{res.quant_bytes/1048576:.0f}M {psnr_label(res.metrics)}", vis))

    # 2. SAM2 Hiera-Tiny Encoder + Decoder (paired end-to-end mask IoU gate)
    sam_enc_rel = "models/pretrained/inpaint/sam2_hiera_tiny_encoder.onnx"
    sam_dec_rel = "models/pretrained/inpaint/sam2_hiera_tiny_decoder.onnx"
    sam_vis = None
    for method in ("int8_fold", "fp16_fold"):
        enc_src, dec_src = ROOT / sam_enc_rel, ROOT / sam_dec_rel
        enc_dst, dec_dst = out_models / sam_enc_rel, out_models / sam_dec_rel
        c_e = quantize_int8_fold(enc_src, enc_dst) if method == "int8_fold" else quantize_fp16_fold(enc_src, enc_dst)
        c_d = quantize_int8_fold(dec_src, dec_dst) if method == "int8_fold" else quantize_fp16_fold(dec_src, dec_dst)
        eg, ec = check_constant_folded(enc_dst, tmp_opt, args.device_id)
        dg, dc = check_constant_folded(dec_dst, tmp_opt, args.device_id)
        folded_ok = (eg == 0 and ec == 0 and dg == 0 and dc == 0)
        passed, sm, (t_er, t_eq, cpu_er, cpu_eq), (t_dr, t_dq), vis = eval_sam2_pair(
            enc_src, enc_dst, dec_src, dec_dst, body_imgs, args.device_id
        )
        if (passed and folded_ok) or method == "fp16_fold":
            for rel, s_p, d_p, cnt, t_rg, t_qg, t_rc, t_qc in [
                (sam_enc_rel, enc_src, enc_dst, c_e, t_er, t_eq, cpu_er, cpu_eq),
                (sam_dec_rel, dec_src, dec_dst, c_d, t_dr, t_dq, None, None),
            ]:
                r = ModelResult(
                    rel_path=rel, family="sam2", method=method,
                    orig_bytes=s_p.stat().st_size, quant_bytes=d_p.stat().st_size,
                    ratio=round(d_p.stat().st_size / s_p.stat().st_size, 4),
                    orig_sha256=sha256_file(s_p), quant_sha256=sha256_file(d_p),
                    int8_tensors=cnt["int8_tensors"], fp16_tensors=cnt["fp16_tensors"],
                    folded_ok=folded_ok, passed=passed and folded_ok, metrics=sm,
                    cuda_ms_fp32=round(t_rg, 2), cuda_ms_quant=round(t_qg, 2),
                    cpu_ms_fp32=round(t_rc, 2) if t_rc else None, cpu_ms_quant=round(t_qc, 2) if t_qc else None,
                )
                results.append(r)
                print(
                    f"[{'PASS' if r.passed else 'FAIL'}] {rel:52s} {method:9s} "
                    f"{r.orig_bytes/1048576:6.1f}M -> {r.quant_bytes/1048576:5.1f}M ({r.ratio:.2f}x) "
                    f"CUDA:{r.cuda_ms_fp32}->{r.cuda_ms_quant}ms | {sm}"
                )
            sam_vis = (method, sm, vis, (enc_src.stat().st_size + dec_src.stat().st_size) / 1048576, (enc_dst.stat().st_size + dec_dst.stat().st_size) / 1048576)
            break
        print(f"  [FAIL] SAM2 pair {method} failed gate ({sm}, folded={folded_ok})")
    if sam_vis and sam_vis[2]:
        m, sm, vis, o_mb, q_mb = sam_vis
        vis_rows.append(("SAM2 Hiera-Tiny", f"{m} {o_mb:.0f}M->{q_mb:.0f}M mIoU={sm['mean_mask_iou']:.4f}", vis))

    # 3. Depth Anything V2 Small
    res, vis = convert_and_verify_single(
        "models/pretrained/depth/depth_anything_v2_small.onnx",
        "depth",
        "int8_fold",
        lambda s, d: eval_depth(s, d, body_imgs, args.device_id),
    )
    if vis:
        vis_rows.append(("DepthAnythingV2-S", f"{res.method} {res.orig_bytes/1048576:.0f}M->{res.quant_bytes/1048576:.0f}M cos={res.metrics['min_cos']}", vis))

    # 4. Face Parsing SegNeXt-22 (pixel agreement between models)
    res, vis = convert_and_verify_single(
        "models/custom/face_parsing_segnext22.onnx",
        "face_parsing",
        "fp16_fold",
        lambda s, d: eval_seg(s, d, face_imgs, 512, 512, True, args.device_id, min_agree=99.95),
    )
    if vis:
        vis_rows.append(("FaceParsing22", f"{res.method} {res.orig_bytes/1048576:.0f}M->{res.quant_bytes/1048576:.0f}M agree={res.metrics['min_argmax_agree_pct']}%", vis))

    # 5. Body Shaping v1 family (3 models -> int8_fold with strict gate)
    convert_and_verify_single(
        "models/custom/body_shaping_v1.onnx",
        "body_shaping",
        "int8_fold",
        lambda s, d: (*eval_body_shaping_v1(s, d, body_imgs, args.device_id), None),
    )
    res, vis = convert_and_verify_single(
        "models/custom/body_shaping_local_v1.onnx",
        "body_shaping",
        "int8_fold",
        lambda s, d: eval_seg(s, d, body_imgs, 384, 512, False, args.device_id, min_agree=99.8),
    )
    if vis:
        vis_rows.append(("BodyShapingLocal", f"{res.method} {res.orig_bytes/1048576:.0f}M->{res.quant_bytes/1048576:.0f}M agree={res.metrics['min_argmax_agree_pct']}%", vis))

    convert_and_verify_single(
        "ml/exports/body_condition_v1/body_condition_v1.onnx",
        "body_shaping",
        "int8_fold",
        lambda s, d: (*eval_body_condition_v1(s, d, face_imgs, args.device_id), None),
    )

    # 6. Retouch UNets (int8_fold with automatic fp16_fold fallback)
    print(f"\n--- Quantizing {len(retouch_rels)} Retouch UNet models ---")
    for rel in retouch_rels:
        bench_cpu = Path(rel).name in vis_retouch_keys
        res, vis = convert_and_verify_single(
            rel,
            "retouch",
            "int8_fold",
            lambda s, d, bc=bench_cpu: eval_retouch(s, d, face_imgs, args.device_id, bench_cpu=bc),
        )
        if Path(rel).name in vis_retouch_keys and vis:
            vis_rows.append((
                f"Retouch:{Path(rel).stem}",
                f"{res.method} {res.orig_bytes/1048576:.1f}M->{res.quant_bytes/1048576:.1f}M {psnr_label(res.metrics)}",
                vis,
            ))

    save_comparison_sheets(vis_rows, qa_dir)

    failed = [r for r in results if not r.passed]
    orig_total = sum(r.orig_bytes for r in results)
    quant_total = sum(r.quant_bytes for r in results)
    summary = {
        "scope": "quantization_consistency_and_folding",
        "effect_evaluation": "not_evaluated",
        "baseline_review": [r.rel_path for r in failed if r.metrics.get("baseline_review")],
        "missing_samples": [r.rel_path for r in failed if r.metrics.get("error") == "retouch_samples_unavailable"],
        "total_models_quantized": len(results),
        "passed": len(results) - len(failed),
        "failed": [r.rel_path for r in failed],
        "orig_total_mib": round(orig_total / 1048576.0, 2),
        "quant_total_mib": round(quant_total / 1048576.0, 2),
        "saved_mib": round((orig_total - quant_total) / 1048576.0, 2),
        "ratio": round(quant_total / orig_total, 4),
        "methods_count": {
            "int8_fold": sum(1 for r in results if r.method == "int8_fold"),
            "fp16_fold": sum(1 for r in results if r.method == "fp16_fold"),
        },
        "models": [asdict(r) for r in results],
    }
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"\n=== QUANTIZATION CONSISTENCY ONLY (task quality unevaluated) ===\n"
        f"Baseline review: {summary['baseline_review']} | Missing samples: {summary['missing_samples']}\n"
        f"Quantized: {summary['passed']}/{summary['total_models_quantized']} passed "
        f"(int8_fold={summary['methods_count']['int8_fold']}, fp16_fold={summary['methods_count']['fp16_fold']})\n"
        f"Total size: {summary['orig_total_mib']:.1f} MiB -> {summary['quant_total_mib']:.1f} MiB "
        f"(saved {summary['saved_mib']:.1f} MiB, {summary['ratio']:.2f}x)\n"
        f"Report: {report_path}"
    )
    if failed:
        raise SystemExit(f"Quantization gate failed for: {[r.rel_path for r in failed]}")

    if args.apply:
        print("\n--- Applying verified quantized models (with FP32 backup) ---")
        manifest_path = ROOT / "config/model-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_by_fn = {m["filename"]: m for m in manifest["models"]}

        for r in results:
            src = ROOT / r.rel_path
            staged = out_models / r.rel_path
            bak = backup_dir / r.rel_path
            if not bak.exists():
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, bak)
            tmp_target = src.with_suffix(".onnx.tmp")
            shutil.copy2(staged, tmp_target)
            os.replace(tmp_target, src)

            # Update .onnx.export.json if present (retouch models)
            exp_json = Path(str(src) + ".export.json")
            if exp_json.is_file():
                exp_bak = backup_dir / (r.rel_path + ".export.json")
                if not exp_bak.exists():
                    exp_bak.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(exp_json, exp_bak)
                doc = json.loads(exp_json.read_text(encoding="utf-8"))
                doc["onnx_bytes"] = r.quant_bytes
                doc["onnx_sha256"] = r.quant_sha256
                doc["quantization"] = {
                    "method": r.method,
                    "orig_fp32_bytes": r.orig_bytes,
                    "orig_fp32_sha256": r.orig_sha256,
                    "metrics": r.metrics,
                }
                exp_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            # Update config/model-manifest.json if listed
            fn = src.name
            if fn in manifest_by_fn:
                rec = manifest_by_fn[fn]
                rec["artifact"]["bytes"] = r.quant_bytes
                rec["artifact"]["sha256"] = r.quant_sha256

        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Applied {len(results)} quantized models, updated export reports & {manifest_path}")


if __name__ == "__main__":
    main()
