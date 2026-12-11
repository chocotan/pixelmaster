#!/usr/bin/env python3
"""Supervised, from-scratch body_shaping_v1 training and checked CPU ONNX export."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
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

from body_shaping import (
    DEFAULT_ARCHITECTURE, SASA_ARCHITECTURE, SIZE, build_body_shaping, checkpoint_architecture,
)
from body_shaping_inputs import VERSION as INPUT_VERSION

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml"
RUNS = ML / "runs/body_shaping_v1"
DEFAULT_CONFIG = ML / "config/body_shaping_v1/train.json"
MINIMUM_SOURCES = 10_000
SCHEMA = "body_shaping_v1"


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
            if set(archive.files) != {"image", "skeleton", "condition", "flow"}:
                raise ValueError("NPZ must have exactly image/skeleton/condition/flow")
            sample = {key: archive[key] for key in archive.files}
        for key, channels in (("image", 3), ("skeleton", 14), ("flow", 2)):
            array = sample[key]
            if array.dtype != np.float32 or array.shape != (channels, SIZE, SIZE):
                raise ValueError(f"{key} must be float32 [{channels},256,256]")
            if not np.isfinite(array).all():
                raise ValueError(f"{key} contains non-finite values")
            if key != "flow" and (np.any(array < 0) or np.any(array > 1)):
                raise ValueError(f"{key} must be in [0,1]")
        condition = sample["condition"]
        if condition.dtype != np.int64 or condition.shape != (1,):
            raise ValueError("condition must be int64 [1]")
        if int(condition[0]) not in (0, 1, 2):
            raise ValueError("condition must be 0, 1, or 2")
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
    """Check every split and sample before any model/device is initialized."""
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
    groups, sources = {}, {}
    rows = []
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
            previous = seen.setdefault(item[key], split)
            if previous != split:
                raise ValueError(f"cross-split {key} leakage: {item[key]}")
        sample_path = Path(item["path"])
        sample_path = ml_path(path.parent / sample_path)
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
    hasher = hashlib.sha256(content)
    records = []
    for item, sample_path in rows:
        sample_bytes = sample_path.read_bytes()
        read_sample(sample_bytes, sample_path)
        sample_hash = digest(sample_bytes)
        hasher.update(bytes.fromhex(sample_hash))
        records.append(Record(item["id"], item["source_id"], item["group_id"],
                              item["split"], sample_path, sample_hash))
    return PreparedManifest(path, tuple(records), digest(content), hasher.hexdigest())


class BodyShapingDataset(Dataset):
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
        sample = read_sample(content, row.path)
        return {key: torch.from_numpy(np.ascontiguousarray(value))
                if key != "condition" else torch.tensor(int(value[0]), dtype=torch.int64)
                for key, value in sample.items()}


def gradient_error(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Compare finite differences, rather than penalizing valid target deformation.
    dx = F.l1_loss(prediction[..., 1:] - prediction[..., :-1], target[..., 1:] - target[..., :-1])
    dy = F.l1_loss(prediction[..., 1:, :] - prediction[..., :-1, :],
                   target[..., 1:, :] - target[..., :-1, :])
    return (dx + dy) * 0.5


def supervised_loss(prediction: torch.Tensor, target: torch.Tensor, gradient_weight: float) -> tuple:
    l1 = F.l1_loss(prediction, target)
    gradient = gradient_error(prediction, target)
    return l1 + gradient_weight * gradient, l1, gradient


class FlowMetrics:
    def __init__(self, active_threshold: float) -> None:
        self.threshold = active_threshold
        self.pixels = self.active_pixels = self.samples = 0
        self.epe = self.active_epe = self.identity = self.identity_active = self.gradient = 0.0

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        if not bool(torch.isfinite(prediction).all() & torch.isfinite(target).all()):
            raise ValueError("non-finite flow in metrics")
        error = torch.linalg.vector_norm(prediction - target, dim=1)
        identity = torch.linalg.vector_norm(target, dim=1)
        active = identity > self.threshold
        self.pixels += error.numel()
        self.active_pixels += int(active.sum())
        self.epe += float(error.sum(dtype=torch.float64))
        self.identity += float(identity.sum(dtype=torch.float64))
        self.active_epe += float(error[active].sum(dtype=torch.float64))
        self.identity_active += float(identity[active].sum(dtype=torch.float64))
        self.gradient += float(gradient_error(prediction, target)) * target.shape[0]
        self.samples += target.shape[0]

    def result(self) -> dict:
        if not self.pixels:
            raise ValueError("cannot report empty metrics")
        result = {
            "EPE": self.epe / self.pixels,
            "active_EPE": self.active_epe / self.active_pixels if self.active_pixels else None,
            "identity_EPE": self.identity / self.pixels,
            "identity_active_EPE": self.identity_active / self.active_pixels if self.active_pixels else None,
            "gradient_error": self.gradient / self.samples,
            "pixels": self.pixels, "active_pixels": self.active_pixels, "samples": self.samples,
            "active_threshold": self.threshold,
        }
        result["selection_score"] = result["EPE"] + (result["active_EPE"] or 0.0)
        if any(isinstance(value, float) and not math.isfinite(value) for value in result.values()):
            raise ValueError("non-finite aggregate metrics")
        return result


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float) -> dict:
    model.eval()
    metrics = FlowMetrics(threshold)
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        metrics.update(model(batch["image"], batch["skeleton"], batch["condition"]), batch["flow"])
    return metrics.result()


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
        raise ValueError("run-dir must be a new ml/runs/body_shaping_v1/<run_id> directory")
    if resume:
        if not (path / "checkpoint_last.pt").is_file():
            raise ValueError("--resume requires this run's checkpoint_last.pt")
    else:
        path.mkdir(parents=True, exist_ok=False)
    return path


def source_hashes(architecture: str = DEFAULT_ARCHITECTURE) -> dict[str, str]:
    checkpoint_architecture({"architecture": architecture})
    names = ["body_shaping.py", "train_body_shaping.py", "body_shaping_inputs.py"]
    if architecture == SASA_ARCHITECTURE:
        names.append("body_shaping_sasa.py")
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
        "batch", "lr", "weight_decay", "gradient_weight", "active_threshold", "seed", "minimum_sources", "precision",
    )} | {"debug": args.max_steps is not None, "architecture": args.architecture,
          "input_protocol": INPUT_VERSION, "lr_schedule": {"step_size": 30, "gamma": 0.1}}


def validate_resume(checkpoint: dict, manifest: PreparedManifest, contract: dict, scripts: dict) -> None:
    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("checkpoint is not body_shaping_v1")
    architecture = checkpoint_architecture(checkpoint)
    expected_architecture = checkpoint_architecture({"contract": contract})
    if architecture != expected_architecture:
        raise ValueError(f"resume architecture mismatch: {architecture} != {expected_architecture}; use a new run")
    saved_contract = dict(checkpoint.get("contract", {}))
    saved_contract.setdefault("architecture", architecture)
    if saved_contract != contract:
        raise ValueError("resume contract mismatch; use a new run")
    for key, expected in (("data_hash", manifest.data_hash), ("scripts", scripts)):
        if checkpoint.get(key) != expected:
            raise ValueError(f"resume {key} mismatch; use a new run")


def export_onnx(model: nn.Module, path: Path) -> dict:
    """Publish inside a run only after fixed ABI and <=1e-4 CPU ORT parity pass."""
    import copy
    import onnx
    from onnx import numpy_helper
    import onnxruntime as ort

    architecture = checkpoint_architecture({"actual_architecture": model.architecture})
    path = ml_path(path)
    if not path.is_relative_to(RUNS.resolve()):
        raise ValueError("export must remain inside the body_shaping_v1 run")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.stem + ".unverified.onnx")
    cpu_model = copy.deepcopy(model).cpu().float().eval()
    generator = torch.Generator().manual_seed(915)
    example = (torch.rand(1, 3, SIZE, SIZE, generator=generator),
               torch.rand(1, 14, SIZE, SIZE, generator=generator), torch.tensor([0], dtype=torch.int64))
    try:
        with torch.no_grad():
            torch.onnx.export(
                cpu_model, example, str(pending), opset_version=17, dynamo=False,
                input_names=["image", "skeleton", "condition"], output_names=["flow"],
                dynamic_axes={name: {0: "batch"} for name in ("image", "skeleton", "condition", "flow")},
            )
        graph = onnx.shape_inference.infer_shapes(onnx.load(str(pending)), strict_mode=True, data_prop=True)
        onnx.save(graph, str(pending))
        onnx.checker.check_model(graph, full_check=True)
        if [(op.domain, op.version) for op in graph.opset_import] != [("", 17)]:
            raise ValueError("export must use only ONNX opset 17")
        inputs = list(graph.graph.input)
        outputs = list(graph.graph.output)
        if [value.name for value in inputs] != ["image", "skeleton", "condition"] or [v.name for v in outputs] != ["flow"]:
            raise ValueError("ONNX input/output names mismatch")
        for value, channels, dtype in ((inputs[0], 3, onnx.TensorProto.FLOAT),
                                       (inputs[1], 14, onnx.TensorProto.FLOAT),
                                       (inputs[2], None, onnx.TensorProto.INT64),
                                       (outputs[0], 2, onnx.TensorProto.FLOAT)):
            tensor = value.type.tensor_type
            dims = tensor.shape.dim
            expected = [] if channels is None else [channels, SIZE, SIZE]
            if tensor.elem_type != dtype or len(dims) != len(expected) + 1 or dims[0].dim_param != "batch":
                raise ValueError(f"ONNX type/batch mismatch: {value.name}")
            if [dim.dim_value for dim in dims[1:]] != expected:
                raise ValueError(f"ONNX fixed dimensions mismatch: {value.name}")
        if not any(node.op_type == "OneHot" for node in graph.graph.node):
            raise ValueError("categorical OneHot condition path missing")
        tensors = list(graph.graph.initializer)
        for node in graph.graph.node:
            tensors.extend(attr.t for attr in node.attribute if attr.type == onnx.AttributeProto.TENSOR)
        if any(not np.isfinite(numpy_helper.to_array(tensor)).all() for tensor in tensors):
            raise ValueError("non-finite ONNX tensor")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(pending), options, providers=["CPUExecutionProvider"])
        checks = []
        for conditions in ([0], [1], [2], [0, 2]):
            batch = len(conditions)
            image = torch.rand(batch, 3, SIZE, SIZE, generator=generator)
            skeleton = torch.rand(batch, 14, SIZE, SIZE, generator=generator)
            condition = torch.tensor(conditions, dtype=torch.int64)
            with torch.no_grad():
                reference = cpu_model(image, skeleton, condition).numpy()
            actual = session.run(["flow"], {"image": image.numpy(), "skeleton": skeleton.numpy(),
                                          "condition": condition.numpy()})[0]
            if actual.shape != (batch, 2, SIZE, SIZE) or not np.isfinite(actual).all() or not np.isfinite(reference).all():
                raise ValueError("non-finite or wrong-shape export output")
            error = float(np.max(np.abs(actual - reference)))
            if error > 1e-4:
                raise ValueError(f"CPU ORT maxerr {error:.9g} exceeds 1e-4; export rejected")
            checks.append({"batch": batch, "conditions": conditions, "max_abs_error": error})
        report = {"schema": SCHEMA, "actual_architecture": architecture,
                  "opset": 17, "provider": "CPUExecutionProvider", "tolerance": 1e-4,
                  "checks": checks, "onnx_sha256": digest(pending.read_bytes()), "validated": True}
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
    config = json.loads(config_path.read_text(encoding="utf-8"))
    defaults = {"architecture": DEFAULT_ARCHITECTURE,
                "epochs": 60, "batch": 8, "workers": 4, "lr": 3e-4, "weight_decay": 1e-4,
                "gradient_weight": 0.2, "active_threshold": 1e-3, "seed": 71,
                "minimum_sources": MINIMUM_SOURCES, "checkpoint_every": 100, "precision": "fp32"}
    if not isinstance(config, dict) or set(config) - set(defaults):
        raise ValueError("unknown training config fields")
    defaults.update(config)
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", required=True, help="explicit cpu or cuda:<index>; never auto-selects")
    parser.add_argument("--architecture", choices=(DEFAULT_ARCHITECTURE, SASA_ARCHITECTURE),
                        default=defaults["architecture"])
    parser.add_argument("--precision", choices=("fp32", "bf16"), default=defaults["precision"],
                        help="training forward precision; bf16 requires supported explicit CUDA")
    for key in ("epochs", "batch", "workers", "seed", "minimum_sources", "checkpoint_every"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=defaults[key])
    for key in ("lr", "weight_decay", "gradient_weight", "active_threshold"):
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=defaults[key])
    parser.add_argument("--max-steps", "--maxsteps", dest="max_steps", type=int,
                        help="total optimizer-step limit; marks the entire run DEBUG")
    parser.add_argument("--resume", action="store_true", help="resume only run-dir/checkpoint_last.pt")
    parser.add_argument("--export", action="store_true", help="CPU-validate and export best validation checkpoint")
    parser.add_argument("--export-only", action="store_true", help="requires --resume; export best without updates")
    args = parser.parse_args(argv)
    args.config = config_path
    if args.architecture not in (DEFAULT_ARCHITECTURE, SASA_ARCHITECTURE):
        parser.error("unknown body shaping architecture")
    for name in ("epochs", "batch", "minimum_sources", "checkpoint_every"):
        if type(getattr(args, name)) is not int or getattr(args, name) < 1:
            parser.error(f"{name} must be a positive integer")
    if type(args.workers) is not int or args.workers < 0 or type(args.seed) is not int or not 0 <= args.seed < 2**32:
        parser.error("workers must be nonnegative and seed must be in [0, 2**32)")
    for name in ("lr", "weight_decay", "gradient_weight", "active_threshold"):
        value = getattr(args, name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (name == "lr" and value == 0):
            parser.error(f"invalid {name}")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.minimum_sources < MINIMUM_SOURCES and args.max_steps is None:
        parser.error("normal training requires minimum-sources >= 10000; lower values require --max-steps DEBUG")
    if args.export_only and not args.resume:
        parser.error("--export-only requires --resume")
    if args.device != "cpu" and not (args.device.startswith("cuda:") and args.device[5:].isdigit()):
        parser.error("device must be cpu or explicit cuda:<index>")
    if args.precision not in ("fp32", "bf16") or (args.precision == "bf16" and args.device == "cpu"):
        parser.error("precision must be fp32, or bf16 with explicit cuda:<index>")
    args.manifest = ml_path(args.manifest)
    args.run_dir = ml_path(args.run_dir)
    return args


def train(args: argparse.Namespace) -> None:
    run = reserve_run(args.run_dir, args.resume)
    lock = run / ".training.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    logger = logging.getLogger(f"body_shaping.{run.name}.{time.time_ns()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    file_handler = logging.FileHandler(run / "train.log", encoding="utf-8")
    stream_handler = logging.StreamHandler(sys.stdout)
    for handler in (file_handler, stream_handler):
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    events = (run / "metrics.jsonl").open("a", encoding="utf-8")

    def event(kind: str, **values) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(), "event": kind,
                  "debug": args.max_steps is not None, **values}
        events.write(json.dumps(record, allow_nan=False) + "\n")
        events.flush()
        logger.info("%s %s", kind, json.dumps(values, allow_nan=False))

    safe_to_save = False
    checkpoint = None

    def terminate(signum, frame) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    previous_sigterm = signal.signal(signal.SIGTERM, terminate)
    try:
        attempt = run / "attempts" / f"{time.time_ns()}"
        attempt.mkdir(parents=True, exist_ok=False)
        contract = training_contract(args)
        scripts = source_hashes(contract["architecture"])
        for name in scripts:
            (attempt / name).write_bytes(Path(__file__).with_name(name).read_bytes())
        config_bytes = args.config.read_bytes()
        (attempt / "train.json").write_bytes(config_bytes)
        config_sha256 = digest(config_bytes)
        metadata = {"schema": SCHEMA, "args": {key: str(value) if isinstance(value, Path) else value
                                                for key, value in vars(args).items()},
                    "scripts": scripts, "config_sha256": config_sha256,
                    "contract": contract, "seed": args.seed, "debug": args.max_steps is not None,
                    "python": sys.version, "platform": platform.platform(),
                    "dependencies": {name: str(importlib.import_module(name).__version__)
                                     for name in ("torch", "numpy", "onnx", "onnxruntime")},
                    "requested_device": args.device,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "input_protocol": INPUT_VERSION,
                    "precision": args.precision, "lr_schedule": contract["lr_schedule"],
                    "storage_precision": "float32",
                    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}
        write_json(attempt / "metadata.json", metadata)
        write_json(run / "status.json", {"status": "preflight", "attempt": attempt.name})
        event("preflight", attempt=attempt.name)
        manifest = load_manifest(args.manifest, args.minimum_sources)
        train_data = BodyShapingDataset(manifest, "train")
        val_data = BodyShapingDataset(manifest, "val")
        previous = None
        if args.resume:
            previous = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
            validate_resume(previous, manifest, contract, scripts)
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
        architecture = checkpoint_architecture(previous) if previous is not None else contract["architecture"]
        model = build_body_shaping(architecture).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        progress = {"epoch": 0, "next_batch": 0, "global_step": 0, "best_val": None}
        if previous is not None:
            model.load_state_dict(previous["model"], strict=True)
            optimizer.load_state_dict(previous["optimizer"])
            progress.update(previous["progress"])
            restore_rng(previous["rng"], device)
        metadata.update({"data_hash": manifest.data_hash, "manifest_sha256": manifest.sha256,
                         "actual_architecture": model.architecture,
                         "actual_device": str(device),
                         "device_name": platform.processor() or "CPU" if device.type == "cpu"
                                        else torch.cuda.get_device_name(device),
                         "parameters": sum(parameter.numel() for parameter in model.parameters()),
                         "splits": {split: {"items": sum(row.split == split for row in manifest.records),
                                            "sources": len({row.source_id for row in manifest.records if row.split == split})}
                                    for split in ("train", "val", "test")}})
        write_json(attempt / "metadata.json", metadata)

        def checkpoint() -> dict:
            return {"schema": SCHEMA, "actual_architecture": model.architecture,
                    "config_sha256": config_sha256,
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "progress": dict(progress), "rng": rng_state(device), "data_hash": manifest.data_hash,
                    "contract": contract, "scripts": scripts}

        if not args.resume:
            atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
        safe_to_save = True
        if not args.export_only:
            if progress["epoch"] >= args.epochs or (args.max_steps is not None and progress["global_step"] >= args.max_steps):
                raise ValueError("resume must increase epochs/max-steps beyond saved progress (or use --export-only)")
            event("training_started", **progress, data_hash=manifest.data_hash, device=str(device))
            write_json(run / "status.json", {"status": "training", "debug": args.max_steps is not None})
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
                    batch = {key: value.to(device) for key, value in batch.items()}
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                        prediction = model(batch["image"], batch["skeleton"], batch["condition"])
                    loss, l1, gradient = supervised_loss(prediction.float(), batch["flow"], args.gradient_weight)
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("non-finite training loss")
                    loss.backward()
                    finite_gradients = torch.stack([torch.isfinite(parameter.grad).all()
                                                    for parameter in model.parameters() if parameter.grad is not None]).all()
                    if not bool(finite_gradients):
                        raise ValueError("non-finite training gradients")
                    optimizer.step()
                    if not bool(torch.stack([torch.isfinite(parameter).all() for parameter in model.parameters()]).all()):
                        raise ValueError("non-finite model parameters")
                    progress["next_batch"] += 1
                    progress["global_step"] += 1
                    safe_to_save = True
                    event("train_step", epoch=epoch, step=progress["global_step"], lr=lr, loss=float(loss.detach()),
                          l1=float(l1.detach()), gradient_error=float(gradient.detach()))
                    if progress["global_step"] % args.checkpoint_every == 0:
                        atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
                    if args.max_steps is not None and progress["global_step"] >= args.max_steps:
                        break
                metrics = evaluate(model, val_loader, device, args.active_threshold)
                event("validation", epoch=epoch, step=progress["global_step"], **metrics)
                if progress["next_batch"] >= math.ceil(len(train_data) / args.batch):
                    progress["epoch"] += 1
                    progress["next_batch"] = 0
                if progress["best_val"] is None or metrics["selection_score"] < progress["best_val"]:
                    best = checkpoint()
                    best["progress"]["best_val"] = metrics["selection_score"]
                    best["validation"] = metrics
                    atomic_checkpoint(run / "checkpoint_best.pt", best)
                    progress["best_val"] = metrics["selection_score"]
                atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
                if args.max_steps is not None and progress["global_step"] >= args.max_steps:
                    break
        if args.export or args.export_only:
            best = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            validate_resume(best, manifest, contract, scripts)
            export_model = build_body_shaping(checkpoint_architecture(best))
            export_model.load_state_dict(best["model"], strict=True)
            output = run / "exports" / f"body_shaping_v1_step_{best['progress']['global_step']:09d}.onnx"
            report = export_onnx(export_model, output)
            event("onnx_validated", path=str(output.relative_to(ROOT)), **report)
        status = "debug_complete" if args.max_steps is not None else "complete"
        write_json(run / "status.json", {"status": status, "exit_code": 0, **progress})
        event(status, **progress)
    except BaseException as exc:
        logger.exception("body_shaping_v1 attempt failed")
        # A partially executed optimizer step must never replace a valid checkpoint.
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
        for handler in (file_handler, stream_handler):
            logger.removeHandler(handler)
            handler.close()
        lock.unlink(missing_ok=True)


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
