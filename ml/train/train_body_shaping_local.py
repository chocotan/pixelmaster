#!/usr/bin/env python3
"""Independent body_shaping_local_v1 supervision, resumable training and checked export."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from body_shaping_local import (
    ARCHITECTURE_V1, MODEL_TYPES, CLASSES, HEIGHT, WIDTH, MEAN, STD,
    architecture_from_metadata, build_model, validate_architecture,
)

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml"
RUNS = ML / "runs/body_shaping_local_v1"
DEFAULT_CONFIG = ML / "config/body_shaping_local_v1/train.json"
SCHEMA = "body_shaping_local_v1"
MINIMUM_SOURCES = 10_000
TARGET_SOURCES = 30_000


def ml_path(value: str | Path) -> Path:
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_relative_to(ML.resolve()):
        raise ValueError(f"training materials must remain inside ml/: {path}")
    return path


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def read_sample(content: bytes, path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            if sorted(archive.files) != ["image", "mask"]:
                raise ValueError("NPZ must have exactly image/mask")
            sample = {key: archive[key] for key in archive.files}
        image, mask = sample["image"], sample["mask"]
        if image.dtype != np.float32 or image.shape != (3, HEIGHT, WIDTH):
            raise ValueError("image must be float32 [3,512,384]")
        if not np.isfinite(image).all():
            raise ValueError("image contains non-finite values")
        if np.any((image < 0) | (image > 1)):
            raise ValueError("image must be RGB in [0,1]")
        if mask.dtype != np.int64 or mask.shape != (HEIGHT, WIDTH):
            raise ValueError("mask must be int64 [512,384]")
        if np.any((mask < 0) | (mask >= CLASSES)):
            raise ValueError("mask labels must be in 0..10")
        return sample
    except (ValueError, OSError, EOFError) as exc:
        raise ValueError(f"invalid sample {path}: {exc}") from exc


@dataclass(frozen=True)
class Record:
    id: str
    source_id: str
    group_id: str
    split: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class PreparedManifest:
    path: Path
    records: tuple[Record, ...]
    sha256: str
    data_hash: str


def load_manifest(path: Path, minimum_sources: int = MINIMUM_SOURCES) -> PreparedManifest:
    """Validate all splits and bytes before initializing any training device."""
    if type(minimum_sources) is not int or minimum_sources < 1:
        raise ValueError("minimum_sources must be a positive integer")
    path = ml_path(path)
    content = path.read_bytes()
    manifest = json.loads(content)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError(f"manifest schema must be {SCHEMA}")
    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("manifest items must be a nonempty list")
    ids, paths = set(), set()
    groups, sources, rows = {}, {}, []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("manifest item must be an object")
        for key in ("id", "source_id", "group_id", "split", "path"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"item {key} must be a nonempty string")
        if item["id"] in ids:
            raise ValueError(f"duplicate id: {item['id']}")
        ids.add(item["id"])
        split = item["split"]
        if split not in ("train", "val", "test"):
            raise ValueError(f"invalid split: {split}")
        for key, seen in (("group_id", groups), ("source_id", sources)):
            if seen.setdefault(item[key], split) != split:
                raise ValueError(f"cross-split {key} leakage: {item[key]}")
        sample_path = ml_path(path.parent / item["path"])
        if sample_path.suffix != ".npz":
            raise ValueError("sample path must end in .npz")
        if sample_path in paths:
            raise ValueError(f"duplicate sample path: {sample_path}")
        paths.add(sample_path)
        rows.append((item, sample_path))
    train_sources = {item["source_id"] for item, _ in rows if item["split"] == "train"}
    if len(train_sources) < minimum_sources:
        raise ValueError(f"train independent sources {len(train_sources)} < minimum_sources {minimum_sources}")
    if not any(item["split"] == "val" for item, _ in rows):
        raise ValueError("a predeclared nonempty val split is required")
    hasher, records = hashlib.sha256(content), []
    for item, sample_path in rows:
        sample_bytes = sample_path.read_bytes()
        read_sample(sample_bytes, sample_path)
        sample_hash = digest(sample_bytes)
        hasher.update(bytes.fromhex(sample_hash))
        records.append(Record(item["id"], item["source_id"], item["group_id"],
                              item["split"], sample_path, sample_hash))
    return PreparedManifest(path, tuple(records), digest(content), hasher.hexdigest())


class BodyShapingLocalDataset(Dataset):
    def __init__(self, manifest: PreparedManifest, split: str) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"invalid split: {split}")
        self.records = tuple(row for row in manifest.records if row.split == split)
        if not self.records:
            raise ValueError(f"empty {split} split")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.records[index]
        content = row.path.read_bytes()
        if digest(content) != row.sha256:
            raise ValueError(f"sample changed after preflight: {row.path}")
        return {key: torch.from_numpy(np.ascontiguousarray(value))
                for key, value in read_sample(content, row.path).items()}


def check_supervision(logits: torch.Tensor, target: torch.Tensor) -> None:
    if logits.ndim != 4 or logits.shape[0] < 1 or logits.shape[1] != CLASSES or logits.dtype != torch.float32:
        raise ValueError("logits must be float32 [B,11,H,W]")
    if min(logits.shape[2:]) < 1 or target.shape != (logits.shape[0], *logits.shape[2:]) or target.dtype != torch.int64:
        raise ValueError("target must be int64 [B,H,W] aligned with logits")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits must be finite")
    if not bool(((target >= 0) & (target < CLASSES)).all()):
        raise ValueError("target labels must be in 0..10")


def supervised_loss(logits: torch.Tensor, target: torch.Tensor, dice_weight: float) -> tuple:
    check_supervision(logits, target)
    if not math.isfinite(dice_weight) or dice_weight < 0:
        raise ValueError("dice_weight must be finite and nonnegative")
    ce = F.cross_entropy(logits, target)
    probabilities = logits.softmax(1)[:, 1:]
    one_hot = F.one_hot(target, CLASSES).permute(0, 3, 1, 2)[:, 1:].to(logits.dtype)
    dims = (0, 2, 3)
    intersection = (probabilities * one_hot).sum(dims)
    denominator = probabilities.sum(dims) + one_hot.sum(dims)
    dice = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return ce + dice_weight * dice, ce, dice


class SegmentationMetrics:
    def __init__(self) -> None:
        self.confusion = torch.zeros(CLASSES, CLASSES, dtype=torch.int64)
        self.samples = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        check_supervision(logits, target)
        prediction = logits.argmax(1)
        counts = torch.bincount((target * CLASSES + prediction).flatten(), minlength=CLASSES**2)
        self.confusion += counts.reshape(CLASSES, CLASSES).cpu()
        self.samples += target.shape[0]

    def result(self) -> dict:
        matrix = self.confusion
        pixels = int(matrix.sum())
        if not pixels:
            raise ValueError("cannot report empty metrics")
        intersection = matrix.diag()
        union = matrix.sum(0) + matrix.sum(1) - intersection
        ious = [float(intersection[i]) / int(union[i]) if union[i] else None for i in range(CLASSES)]
        present = [value for value in ious if value is not None]
        hand_true = int(matrix[[5, 6], :].sum())
        hand_predicted = int(matrix[:, [5, 6]].sum())
        hand_intersection = int(matrix[[5, 6]][:, [5, 6]].sum())
        hand_union = hand_true + hand_predicted - hand_intersection
        return {"per_class_IoU": ious, "mIoU": sum(present) / len(present),
                "class5_IoU": ious[5], "class6_IoU": ious[6],
                "hand_IoU": hand_intersection / hand_union if hand_union else None,
                "pixel_accuracy": float(intersection.sum()) / pixels,
                "pixels": pixels, "samples": self.samples, "confusion_matrix": matrix.tolist()}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, dice_weight: float) -> dict:
    model.eval()
    metrics, total_loss, samples = SegmentationMetrics(), 0.0, 0
    for batch in loader:
        image, mask = batch["image"].to(device), batch["mask"].to(device)
        logits = model(image)
        loss, _, _ = supervised_loss(logits, mask, dice_weight)
        total_loss += float(loss) * mask.shape[0]
        samples += mask.shape[0]
        metrics.update(logits, mask)
    return metrics.result() | {"loss": total_loss / samples}


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_checkpoint(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def reserve_run(path: Path, resume: bool) -> Path:
    path = ml_path(path)
    if not path.is_relative_to(RUNS.resolve()) or path == RUNS.resolve():
        raise ValueError("run-dir must be a new ml/runs/body_shaping_local_v1/<run_id> directory")
    if resume:
        if not (path / "checkpoint_last.pt").is_file():
            raise ValueError("--resume requires this run's checkpoint_last.pt")
    else:
        path.mkdir(parents=True, exist_ok=False)
    return path


def source_hashes(architecture: str = ARCHITECTURE_V1) -> dict[str, str]:
    names = ["body_shaping_local.py", "train_body_shaping_local.py"]
    if validate_architecture(architecture) != ARCHITECTURE_V1:
        names.append("body_shaping_local_hybrid.py")
    return {name: digest(Path(__file__).with_name(name).read_bytes()) for name in names}


def rng_state(device: torch.device) -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def validate_precision(device: torch.device, precision: str) -> None:
    if precision == "fp32":
        return
    if precision != "bf16":
        raise ValueError("precision must be fp32 or bf16")
    if device.type != "cuda" or device.index is None:
        raise ValueError("bf16 requires explicit cuda:<index>")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 is not supported on the selected CUDA device")


def set_epoch_lr(optimizer: torch.optim.Optimizer, base_lr: float, epoch: int) -> float:
    lr = base_lr * 0.1 ** (epoch // 30)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def training_contract(args: argparse.Namespace) -> dict:
    return {name: getattr(args, name) for name in (
        "batch", "lr", "weight_decay", "dice_weight", "seed", "minimum_sources", "precision",
    )} | {"debug": args.max_steps is not None, "architecture": validate_architecture(args.architecture),
         "input": ["float32", ["B", 3, HEIGHT, WIDTH]], "output": ["float32", ["B", CLASSES, HEIGHT, WIDTH]],
         "mean_rgb01": list(MEAN), "std_rgb01": list(STD), "lr_schedule": {"step_size": 30, "gamma": 0.1}}


def validate_resume(checkpoint: dict, manifest: PreparedManifest, contract: dict, scripts: dict,
                    config_sha256: str | None = None) -> None:
    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("checkpoint is not body_shaping_local_v1")
    if architecture_from_metadata(checkpoint) != architecture_from_metadata({"contract": contract, "scripts": scripts}):
        raise ValueError("resume architecture mismatch; use a new run")
    saved_contract = checkpoint.get("contract")
    if isinstance(saved_contract, dict) and "architecture" not in saved_contract:
        saved_contract = saved_contract | {"architecture": ARCHITECTURE_V1}
    for key, actual, expected in (("data_hash", checkpoint.get("data_hash"), manifest.data_hash),
                                  ("contract", saved_contract, contract), ("scripts", checkpoint.get("scripts"), scripts)):
        if actual != expected:
            raise ValueError(f"resume {key} mismatch; use a new run")
    if "config_sha256" in checkpoint and config_sha256 is not None and checkpoint["config_sha256"] != config_sha256:
        raise ValueError("resume config_sha256 mismatch; use a new run")


def export_onnx(model: nn.Module, path: Path, *, metadata: dict | None = None) -> dict:
    """Export a candidate only after fixed ABI and <=1e-4 CPU ORT parity pass."""
    import copy
    import onnx
    from onnx import numpy_helper
    import onnxruntime as ort

    architecture = next((name for name, kind in MODEL_TYPES.items() if type(model) is kind), None)
    if architecture is None:
        raise ValueError("unsupported local export model class")
    if metadata is not None:
        if architecture_from_metadata(metadata) != architecture:
            raise ValueError("export model/architecture metadata mismatch")
        if "scripts" in metadata and metadata["scripts"] != source_hashes(architecture):
            raise ValueError("export source metadata mismatch")
    path = ml_path(path)
    relative = path.relative_to(RUNS.resolve()) if path.is_relative_to(RUNS.resolve()) else None
    if relative is None or len(relative.parts) < 3 or relative.parts[1] != "exports" or path.suffix != ".onnx":
        raise ValueError("export must remain inside ml/runs/body_shaping_local_v1/<run_id>/exports/")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.stem + ".unverified.onnx")
    if pending.exists():
        raise FileExistsError(pending)
    cpu_model = copy.deepcopy(model).cpu().float().eval()
    generator = torch.Generator().manual_seed(915)
    example = torch.rand(1, 3, HEIGHT, WIDTH, generator=generator)
    try:
        with torch.no_grad():
            torch.onnx.export(cpu_model, (example,), str(pending), opset_version=17, dynamo=False,
                              input_names=["image"], output_names=["logits"],
                              dynamic_axes={name: {0: "batch"} for name in ("image", "logits")})
        graph = onnx.shape_inference.infer_shapes(onnx.load(str(pending)), strict_mode=True)
        onnx.checker.check_model(graph, full_check=True)
        if [(op.domain, op.version) for op in graph.opset_import] != [("", 17)]:
            raise ValueError("export must use only ONNX opset 17")
        inputs, outputs = list(graph.graph.input), list(graph.graph.output)
        if [v.name for v in inputs] != ["image"] or [v.name for v in outputs] != ["logits"]:
            raise ValueError("ONNX input/output names mismatch")
        for value, channels in ((inputs[0], 3), (outputs[0], CLASSES)):
            tensor = value.type.tensor_type
            dims = tensor.shape.dim
            if tensor.elem_type != onnx.TensorProto.FLOAT or len(dims) != 4 or dims[0].dim_param != "batch":
                raise ValueError(f"ONNX type/batch mismatch: {value.name}")
            if [dim.dim_value for dim in dims[1:]] != [channels, HEIGHT, WIDTH]:
                raise ValueError(f"ONNX fixed dimensions mismatch: {value.name}")
        tensors = list(graph.graph.initializer)
        for node in graph.graph.node:
            tensors.extend(attr.t for attr in node.attribute if attr.type == onnx.AttributeProto.TENSOR)
        if any(not np.isfinite(numpy_helper.to_array(tensor)).all() for tensor in tensors):
            raise ValueError("non-finite ONNX tensor")
        onnx.save(graph, str(pending))
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        session = ort.InferenceSession(str(pending), options, providers=["CPUExecutionProvider"])
        checks = []
        for case, batch in (("random", 1), ("random", 2), ("ramp_checker", 2)):
            image = torch.rand(batch, 3, HEIGHT, WIDTH, generator=generator)
            if case == "ramp_checker":
                y = torch.linspace(0, 1, HEIGHT).view(HEIGHT, 1).expand(HEIGHT, WIDTH)
                x = torch.linspace(0, 1, WIDTH).view(1, WIDTH).expand(HEIGHT, WIDTH)
                checker = ((torch.arange(HEIGHT)[:, None] // 19 + torch.arange(WIDTH)[None, :] // 13) % 2).float()
                image[0] = torch.stack((x, y, checker))
                image[1] = 1 - image[0]
            with torch.no_grad():
                reference = cpu_model(image).numpy()
            actual = session.run(["logits"], {"image": image.numpy()})[0]
            expected = (batch, CLASSES, HEIGHT, WIDTH)
            if actual.dtype != np.float32 or actual.shape != expected or reference.shape != expected:
                raise ValueError("wrong dtype or shape export output")
            if not np.isfinite(actual).all() or not np.isfinite(reference).all():
                raise ValueError("non-finite export output")
            error = float(np.max(np.abs(actual - reference)))
            if error > 1e-4:
                raise ValueError(f"CPU ORT maxerr {error:.9g} exceeds 1e-4; export rejected")
            checks.append({"case": case, "batch": batch, "max_abs_error": error})
        report = {"schema": SCHEMA, "opset": 17, "provider": "CPUExecutionProvider", "tolerance": 1e-4,
                  "precision": "float32", "torch_version": str(torch.__version__),
                  "onnx_version": onnx.__version__, "onnxruntime_version": ort.__version__,
                  "checks": checks, "onnx_sha256": digest(pending.read_bytes()), "validated": True,
                  "actual_architecture": architecture, "scripts": source_hashes(architecture),
                  "config_sha256": metadata.get("config_sha256") if metadata is not None else None}
        os.replace(pending, path)
        write_json(path.with_suffix(".json"), report)
        return report
    finally:
        pending.unlink(missing_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    selected, _ = selector.parse_known_args(argv)
    config_path = ml_path(selected.config)
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    defaults = {"architecture": ARCHITECTURE_V1, "epochs": 60, "batch": 4, "workers": 4, "lr": 3e-4, "weight_decay": 1e-4,
                "dice_weight": 0.5, "seed": 71, "minimum_sources": MINIMUM_SOURCES, "checkpoint_every": 100,
                "precision": "fp32"}
    if not isinstance(config, dict) or set(config) - set(defaults):
        raise ValueError("unknown training config fields")
    defaults.update(config)
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    parser.add_argument("--architecture", choices=tuple(MODEL_TYPES), default=defaults["architecture"],
                        help="fresh model architecture; must agree with an explicitly configured architecture")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", required=True, help="explicit cpu or cuda:<index>; never auto-selects")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default=defaults["precision"],
                        help="training forward precision; bf16 requires supported explicit CUDA")
    for key in ("epochs", "batch", "workers", "seed", "minimum_sources", "checkpoint_every"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=defaults[key])
    for key in ("lr", "weight_decay", "dice_weight"):
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=defaults[key])
    parser.add_argument("--max-steps", "--maxsteps", dest="max_steps", type=int,
                        help="total optimizer-step limit; marks the entire run DEBUG")
    parser.add_argument("--resume", action="store_true", help="resume only run-dir/checkpoint_last.pt")
    parser.add_argument("--export", action="store_true", help="CPU-validate and export best validation checkpoint")
    parser.add_argument("--export-only", action="store_true", help="requires --resume; export best without updates")
    args = parser.parse_args(argv)
    args.config = config_path
    args.config_sha256 = digest(config_bytes)
    validate_architecture(args.architecture)
    if "architecture" in config and args.architecture != config["architecture"]:
        parser.error("architecture conflicts with selected config")
    for name in ("epochs", "batch", "minimum_sources", "checkpoint_every"):
        if type(getattr(args, name)) is not int or getattr(args, name) < 1:
            parser.error(f"{name} must be a positive integer")
    if type(args.workers) is not int or args.workers < 0 or type(args.seed) is not int or not 0 <= args.seed < 2**32:
        parser.error("workers must be nonnegative and seed must be in [0, 2**32)")
    for name in ("lr", "weight_decay", "dice_weight"):
        value = getattr(args, name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (name == "lr" and value == 0):
            parser.error(f"invalid {name}")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.minimum_sources < MINIMUM_SOURCES and args.max_steps is None:
        parser.error("normal training requires minimum-sources >= 10000; lower values require --max-steps DEBUG")
    if args.export_only and not args.resume:
        parser.error("--export-only requires --resume")
    if args.device != "cpu" and not (args.device.startswith("cuda:") and args.device[5:].isascii() and args.device[5:].isdigit()):
        parser.error("device must be cpu or explicit cuda:<index>")
    if args.precision not in ("fp32", "bf16") or (args.precision == "bf16" and args.device == "cpu"):
        parser.error("precision must be fp32, or bf16 with explicit cuda:<index>")
    args.manifest, args.run_dir = ml_path(args.manifest), ml_path(args.run_dir)
    return args


def train(args: argparse.Namespace) -> None:
    if args.max_steps is None and args.minimum_sources < MINIMUM_SOURCES:
        raise ValueError("normal training requires at least 10000 independent train sources")
    run = reserve_run(args.run_dir, args.resume)
    lock = run / ".training.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    logger = logging.getLogger(f"body_shaping_local.{run.name}.{time.time_ns()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = (logging.FileHandler(run / "train.log", encoding="utf-8"), logging.StreamHandler(sys.stdout))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    events = (run / "metrics.jsonl").open("a", encoding="utf-8")

    def event(kind: str, **values) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(), "event": kind,
                  "debug": args.max_steps is not None, **values}
        events.write(json.dumps(record, allow_nan=False) + "\n")
        events.flush()
        logger.info("%s %s", kind, json.dumps(values, allow_nan=False))

    safe_to_save, checkpoint = False, None

    def terminate(signum, frame) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    previous_sigterm = signal.signal(signal.SIGTERM, terminate)
    try:
        attempt = run / "attempts" / str(time.time_ns())
        attempt.mkdir(parents=True, exist_ok=False)
        contract = training_contract(args)
        architecture = contract["architecture"]
        scripts = source_hashes(architecture)
        for name in scripts:
            (attempt / name).write_bytes(Path(__file__).with_name(name).read_bytes())
        config_bytes = args.config.read_bytes()
        if digest(config_bytes) != args.config_sha256:
            raise ValueError("config changed after argument parsing")
        (attempt / "train.json").write_bytes(config_bytes)
        metadata = {"schema": SCHEMA, "actual_architecture": architecture, "config_sha256": args.config_sha256,
                    "args": {key: str(value) if isinstance(value, Path) else value
                                                for key, value in vars(args).items()},
                    "scripts": scripts, "contract": contract, "seed": args.seed, "debug": args.max_steps is not None,
                    "python": sys.version, "platform": platform.platform(),
                    "dependencies": {name: importlib.metadata.version(name) for name in ("torch", "numpy")},
                    "requested_device": args.device, "target_train_sources": TARGET_SOURCES,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "precision": args.precision, "lr_schedule": contract["lr_schedule"],
                    "storage_precision": "float32"}
        write_json(attempt / "metadata.json", metadata)
        write_json(run / "status.json", {"status": "preflight", "attempt": attempt.name, "debug": contract["debug"]})
        event("preflight", attempt=attempt.name)
        manifest = load_manifest(args.manifest, args.minimum_sources)
        train_data, val_data = BodyShapingLocalDataset(manifest, "train"), BodyShapingLocalDataset(manifest, "val")
        previous = None
        if args.resume:
            previous = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
            validate_resume(previous, manifest, contract, scripts, args.config_sha256)
        device = torch.device(args.device)
        if device.type == "cpu":
            torch.set_num_threads(2)
        else:
            torch.cuda.set_device(device)
        validate_precision(device, args.precision)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.random.default_generator.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        model = build_model(architecture_from_metadata(previous if previous is not None else metadata)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        progress = {"epoch": 0, "next_batch": 0, "global_step": 0, "best_val": None}
        if previous is not None:
            model.load_state_dict(previous["model"], strict=True)
            optimizer.load_state_dict(previous["optimizer"])
            progress.update(previous["progress"])
            restore_rng(previous["rng"], device)
        metadata.update({"data_hash": manifest.data_hash, "manifest_sha256": manifest.sha256,
                         "actual_device": str(device),
                         "device_name": (platform.processor() or "CPU") if device.type == "cpu"
                                        else torch.cuda.get_device_name(device),
                         "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                         "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                         "parameters": sum(parameter.numel() for parameter in model.parameters()),
                         "splits": {split: {"items": sum(row.split == split for row in manifest.records),
                                            "sources": len({row.source_id for row in manifest.records if row.split == split})}
                                    for split in ("train", "val", "test")}})
        write_json(attempt / "metadata.json", metadata)

        def checkpoint() -> dict:
            return {"schema": SCHEMA, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "progress": dict(progress), "rng": rng_state(device), "data_hash": manifest.data_hash,
                    "contract": contract, "scripts": scripts, "actual_architecture": architecture,
                    "config_sha256": args.config_sha256}

        if not args.resume:
            atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
        safe_to_save = True
        if not args.export_only:
            if progress["epoch"] >= args.epochs or (args.max_steps is not None and progress["global_step"] >= args.max_steps):
                raise ValueError("resume must increase epochs/max-steps beyond saved progress (or use --export-only)")
            event("training_started", **progress, data_hash=manifest.data_hash, device=str(device))
            write_json(run / "status.json", {"status": "training", "debug": contract["debug"]})
            val_loader = DataLoader(val_data, batch_size=args.batch, num_workers=args.workers,
                                    shuffle=False, generator=torch.Generator().manual_seed(args.seed))
            while progress["epoch"] < args.epochs:
                epoch = progress["epoch"]
                lr = set_epoch_lr(optimizer, args.lr, epoch)
                order = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
                remaining = order[progress["next_batch"] * args.batch:]
                loader = DataLoader(train_data, batch_size=args.batch, sampler=remaining,
                                    num_workers=args.workers, generator=torch.Generator().manual_seed(args.seed + epoch))
                model.train()
                for batch in loader:
                    safe_to_save = False
                    image, mask = batch["image"].to(device), batch["mask"].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                        logits = model(image)
                    loss, ce, dice = supervised_loss(logits.float(), mask, args.dice_weight)
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("non-finite training loss")
                    loss.backward()
                    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                    if not gradients or not bool(torch.stack([torch.isfinite(gradient).all() for gradient in gradients]).all()):
                        raise ValueError("missing or non-finite training gradients")
                    optimizer.step()
                    if not bool(torch.stack([torch.isfinite(parameter).all() for parameter in model.parameters()]).all()):
                        raise ValueError("non-finite model parameters")
                    progress["next_batch"] += 1
                    progress["global_step"] += 1
                    safe_to_save = True
                    event("train_step", epoch=epoch, step=progress["global_step"], lr=lr, loss=float(loss.detach()),
                          cross_entropy=float(ce.detach()), foreground_dice_loss=float(dice.detach()))
                    if progress["global_step"] % args.checkpoint_every == 0:
                        atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
                    if args.max_steps is not None and progress["global_step"] >= args.max_steps:
                        break
                metrics = evaluate(model, val_loader, device, args.dice_weight)
                event("validation", epoch=epoch, step=progress["global_step"], **metrics)
                if progress["next_batch"] >= math.ceil(len(train_data) / args.batch):
                    progress["epoch"] += 1
                    progress["next_batch"] = 0
                if progress["best_val"] is None or metrics["mIoU"] > progress["best_val"]:
                    best = checkpoint()
                    best["progress"]["best_val"] = metrics["mIoU"]
                    best["validation"] = metrics
                    atomic_checkpoint(run / "checkpoint_best.pt", best)
                    progress["best_val"] = metrics["mIoU"]
                atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
                if args.max_steps is not None and progress["global_step"] >= args.max_steps:
                    break
        if args.export or args.export_only:
            best = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            validate_resume(best, manifest, contract, scripts, args.config_sha256)
            export_model = build_model(architecture_from_metadata(best))
            export_model.load_state_dict(best["model"], strict=True)
            output = run / "exports" / f"body_shaping_local_v1_step_{best['progress']['global_step']:09d}.onnx"
            report = export_onnx(export_model, output, metadata=best)
            report["debug"] = contract["debug"]
            write_json(output.with_suffix(".json"), report)
            event("onnx_validated", path=str(output.relative_to(ROOT)), **report)
        status = "debug_complete" if contract["debug"] else "complete"
        write_json(run / "status.json", {"status": status, "exit_code": 0, "debug": contract["debug"], **progress})
        event(status, **progress)
    except BaseException as exc:
        logger.exception("body_shaping_local_v1 attempt failed")
        # Never overwrite the last valid checkpoint after a partially executed step.
        if safe_to_save and checkpoint is not None:
            atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
        write_json(run / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                         "error": str(exc), "exit_code": 130 if isinstance(exc, KeyboardInterrupt) else 1,
                                         "debug": args.max_steps is not None})
        event("exception", type=type(exc).__name__, message=str(exc))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        events.close()
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        lock.unlink(missing_ok=True)


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
