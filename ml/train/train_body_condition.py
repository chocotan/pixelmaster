#!/usr/bin/env python3
"""Train own RGB01 numeric condition student from frozen teacher-logit NPZs."""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from body_condition import (ARCHITECTURE, SPATIAL_ARCHITECTURE, SIZE,
                            build_body_condition, condition_architecture, raw_class)
from body_condition_inputs import VERSION as INPUT_VERSION
# These helpers have no run allocation or training side effects. Never import reserve_run/RUNS.
from train_body_shaping import (
    ml_path, digest, write_json, atomic_checkpoint, rng_state, restore_rng, set_epoch_lr,
)

ML = Path(__file__).resolve().parents[1]
ROOT = ML.parent
RUNS = ML / "runs/body_condition_v1"
SCHEMA = "body_condition_v1"
MINIMUM_SOURCES = 10_000
DEFAULT_CONFIG = ML / "config/body_condition_v1/train.json"


def read_sample(content: bytes, path: Path) -> dict[str, np.ndarray]:
    try:
        loaded = np.load(io.BytesIO(content), allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ValueError("sample must be an NPZ archive")
        with loaded as archive:
            if len(archive.files) != 2 or set(archive.files) != {"image", "logits"}:
                raise ValueError("NPZ must have exactly image/logits")
            sample = {key: archive[key] for key in archive.files}
        for key, shape in (("image", (3, SIZE, SIZE)), ("logits", (2,))):
            value = sample[key]
            if value.dtype != np.float32 or value.shape != shape:
                raise ValueError(f"{key} must be float32 {shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"{key} must be finite")
        if (sample["image"] < 0).any() or (sample["image"] > 1).any():
            raise ValueError("image must be RGB01 in [0,1]")
        return sample
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"invalid sample {path}: {error}") from error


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
    if type(minimum_sources) is not int or minimum_sources < 1:
        raise ValueError("minimum_sources must be positive integer")
    path = ml_path(path)
    content = path.read_bytes()
    manifest = json.loads(content)
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "items"} or manifest["schema"] != SCHEMA:
        raise ValueError("manifest must have exactly schema=body_condition_v1 and items")
    if not isinstance(manifest["items"], list) or not manifest["items"]:
        raise ValueError("manifest items must be nonempty list")
    ids, paths, sources, groups, source_groups = set(), set(), {}, {}, {}
    records = []
    hasher = hashlib.sha256(content)
    for item in manifest["items"]:
        keys = {"id", "source_id", "group_id", "split", "path"}
        if not isinstance(item, dict) or set(item) != keys:
            raise ValueError("item must have exactly id/source_id/group_id/split/path")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in keys):
            raise ValueError("item fields must be nonempty strings")
        if item["id"] in ids:
            raise ValueError("duplicate id")
        ids.add(item["id"])
        split = item["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("invalid split")
        for key, seen in (("source_id", sources), ("group_id", groups)):
            if seen.setdefault(item[key], split) != split:
                raise ValueError(f"cross-split {key} leakage")
        if source_groups.setdefault(item["source_id"], item["group_id"]) != item["group_id"]:
            raise ValueError("one source_id must have one group_id")
        sample_path = ml_path(path.parent / item["path"])
        if sample_path.suffix != ".npz" or sample_path in paths:
            raise ValueError("sample path must be unique .npz")
        paths.add(sample_path)
        sample_bytes = sample_path.read_bytes()
        read_sample(sample_bytes, sample_path)
        sample_hash = digest(sample_bytes)
        hasher.update(bytes.fromhex(sample_hash))
        records.append(Record(item["id"], item["source_id"], item["group_id"], split, sample_path, sample_hash))
    count = len({row.source_id for row in records if row.split == "train"})
    if count < minimum_sources:
        raise ValueError(f"train independent sources {count} < minimum_sources {minimum_sources}")
    if not any(row.split == "val" for row in records):
        raise ValueError("nonempty val split required")
    return PreparedManifest(path, tuple(records), digest(content), hasher.hexdigest())


class BodyConditionDataset(Dataset):
    def __init__(self, manifest: PreparedManifest, split: str):
        if split not in ("train", "val", "test"):
            raise ValueError("invalid split")
        self.records = tuple(row for row in manifest.records if row.split == split)
        if not self.records:
            raise ValueError(f"empty {split} split")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        content = row.path.read_bytes()
        if digest(content) != row.sha256:
            raise ValueError(f"sample changed after preflight: {row.path}")
        return {key: torch.from_numpy(np.ascontiguousarray(value))
                for key, value in read_sample(content, row.path).items()}


def distillation_loss(logits: torch.Tensor, teacher: torch.Tensor) -> tuple:
    logits, teacher = logits.float(), teacher.float()
    if logits.ndim != 2 or logits.shape != teacher.shape or logits.shape[0] < 1 or logits.shape[1] != 2:
        raise ValueError("student/teacher logits must both be [B,2]")
    if not bool(torch.isfinite(logits).all() & torch.isfinite(teacher).all()):
        raise ValueError("non-finite logits")
    ce = F.cross_entropy(logits, raw_class(teacher))
    kl = F.kl_div(F.log_softmax(logits / 2.0, dim=1),
                  F.log_softmax(teacher / 2.0, dim=1), log_target=True, reduction="batchmean")
    return ce + kl*4.0, ce, kl


class ConditionMetrics:
    def __init__(self):
        self.confusion = torch.zeros(2, 2, dtype=torch.float32)
        self.kl = torch.zeros((), dtype=torch.float32)
        self.strong_correct = self.strong_count = self.samples = 0

    @torch.no_grad()
    def update(self, logits, teacher):
        _, _, kl = distillation_loss(logits, teacher)
        if not bool(torch.isfinite(kl)):
            raise ValueError("non-finite softKL")
        predicted, target = raw_class(logits.float()), raw_class(teacher.float())
        counts = torch.bincount(target*2 + predicted, minlength=4).reshape(2, 2)
        self.confusion += counts.cpu().float()
        self.kl += kl.cpu()*logits.shape[0]
        strong = (teacher[:, 1].float() - teacher[:, 0].float()).abs() >= 2.0
        self.strong_count += int(strong.sum())
        self.strong_correct += int(((predicted == target) & strong).sum())
        self.samples += logits.shape[0]

    def result(self):
        if not self.samples:
            raise ValueError("cannot report empty metrics")
        support = self.confusion.sum(1)
        result = {"Agreement": float(self.confusion.diag().sum() / self.samples),
                  "perClassRecall": [float(self.confusion[c, c] / support[c]) if support[c] else None for c in range(2)],
                  "classSupport": [int(n) for n in support], "softKL": float(self.kl / self.samples),
                  "teacherStrongMargin": {"threshold": 2.0, "samples": self.strong_count,
                      "Agreement": float(np.float32(self.strong_correct) / np.float32(self.strong_count))
                                   if self.strong_count else None}, "samples": self.samples}
        json.dumps(result, allow_nan=False)
        return result


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    metrics = ConditionMetrics()
    for batch in loader:
        metrics.update(model(batch["image"].to(device)).float(), batch["logits"].to(device))
    return metrics.result()


def source_hashes() -> dict[str, str]:
    # Include the entire local import closure of the reused pure helper module.
    names = ("body_condition.py", "body_condition_inputs.py", "train_body_condition.py",
             "train_body_shaping.py", "body_shaping.py", "body_shaping_inputs.py")
    return {name: digest(Path(__file__).with_name(name).read_bytes()) for name in names}


def reserve_run(path: Path, resume: bool) -> Path:
    path = ml_path(path)
    if not path.is_relative_to(RUNS.resolve()) or path == RUNS.resolve():
        raise ValueError("run-dir must be ml/runs/body_condition_v1/<run_id>")
    if resume:
        if not (path / "checkpoint_last.pt").is_file():
            raise ValueError("--resume requires this run's checkpoint_last.pt")
    else:
        path.mkdir(parents=True, exist_ok=False)
    return path


def training_contract(args):
    architecture = condition_architecture({"architecture": getattr(args, "architecture", ARCHITECTURE)})
    contract = {key: getattr(args, key) for key in ("batch", "lr", "weight_decay", "seed", "minimum_sources", "precision", "device")} | {
        "schema": SCHEMA, "architecture": architecture, "input_protocol": INPUT_VERSION,
        "loss": "CE(raw_teacher_tie0)+4*KL(teacher_T2||student_T2)",
        "debug": args.max_steps is not None, "lr_schedule": {"step_size": 30, "gamma": 0.1},
        "config_sha256": digest(args.config.read_bytes())}
    if architecture == SPATIAL_ARCHITECTURE:
        import torchvision.models.shufflenetv2 as backbone
        contract["backbone"] = {"library": "torchvision", "version": importlib.metadata.version("torchvision"),
                                "shufflenetv2_source_sha256": digest(Path(backbone.__file__).read_bytes())}
    return contract


def validate_resume(checkpoint, manifest, contract, scripts):
    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("checkpoint is not body_condition_v1")
    architecture = condition_architecture(checkpoint)
    if architecture != condition_architecture(contract):
        raise ValueError("resume architecture mismatch; use a new run")
    saved_contract = dict(checkpoint.get("contract", {}), architecture=architecture)
    for key, actual, expected in (("data_hash", checkpoint.get("data_hash"), manifest.data_hash),
                                  ("contract", saved_contract, contract),
                                  ("scripts", checkpoint.get("scripts"), scripts)):
        if actual != expected:
            raise ValueError(f"resume {key} mismatch; use a new run")
    progress = checkpoint.get("progress", {})
    for key in ("epoch", "next_batch", "global_step"):
        if type(progress.get(key)) is not int or progress[key] < 0:
            raise ValueError("invalid checkpoint epoch/batch cursor")
    train_count = sum(row.split == "train" for row in manifest.records)
    batches = math.ceil(train_count / contract["batch"])
    if (progress["next_batch"] > batches
            or progress["global_step"] != progress["epoch"]*batches + progress["next_batch"]):
        raise ValueError("invalid checkpoint batch cursor")
    if progress.get("best_val") is not None and (type(progress["best_val"]) not in (int, float)
            or not math.isfinite(progress["best_val"]) or not 0 <= progress["best_val"] <= 1):
        raise ValueError("invalid checkpoint best validation Agreement")


def export_onnx(model: nn.Module, path: Path, *, provenance: dict) -> dict:
    """CPU-only fixed spatial/dynamic batch parity; publish only checked own candidate."""
    architecture = condition_architecture(provenance)
    if getattr(model, "architecture", architecture) != architecture:
        raise ValueError("export model/provenance architecture mismatch")
    import onnx
    import onnxruntime as ort

    path = ml_path(path)
    if not path.is_relative_to(RUNS.resolve()) or "exports" not in path.relative_to(RUNS.resolve()).parts:
        raise ValueError("export must be inside this task's run/exports")
    if path.suffix != ".onnx" or path.exists() or path.with_suffix(".json").exists():
        raise ValueError("export must be a new .onnx candidate")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.stem + ".unverified.onnx")
    if pending.exists():
        raise FileExistsError(pending)
    cpu = copy.deepcopy(model).cpu().float().eval()
    generator = torch.Generator().manual_seed(915)
    try:
        torch.onnx.export(cpu, torch.rand(1, 3, SIZE, SIZE, generator=generator), str(pending),
                          input_names=["image"], output_names=["logits"], opset_version=17,
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
        graph = onnx.load(str(pending))
        onnx.checker.check_model(graph, full_check=True)
        for value, name, shape in ((graph.graph.input[0], "image", ("batch", 3, SIZE, SIZE)),
                                   (graph.graph.output[0], "logits", ("batch", 2))):
            dims = tuple(d.dim_param if d.dim_param else d.dim_value for d in value.type.tensor_type.shape.dim)
            if value.name != name or dims != shape or value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
                raise ValueError("ONNX ABI mismatch")
        if len(graph.graph.input) != 1 or len(graph.graph.output) != 1:
            raise ValueError("ONNX must have exactly image/logits")
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        session = ort.InferenceSession(str(pending), sess_options=options, providers=["CPUExecutionProvider"])
        reports = []
        y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
        gradient = torch.stack((x/95.0, y/95.0, (x+y)/190.0)).float()[None]
        chess = ((x+y) % 2).float()[None, None].expand(1, 3, -1, -1).contiguous()
        with torch.no_grad():
            for batch in (1, 2):
                for name, image in (("random", torch.rand(batch, 3, SIZE, SIZE, generator=generator)),
                                     ("gradient", gradient.repeat(batch, 1, 1, 1)),
                                     ("chess", chess.repeat(batch, 1, 1, 1))):
                    expected = cpu(image).numpy()
                    actual = session.run(["logits"], {"image": image.numpy()})[0]
                    if actual.shape != (batch, 2) or actual.dtype != np.float32:
                        raise ValueError("invalid ONNX logits")
                    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                        raise ValueError("non-finite export output")
                    error = float(np.max(np.abs(expected - actual)))
                    if error > 1e-4:
                        raise ValueError(f"ONNX parity {error} > 1e-4")
                    reports.append({"case": name, "batch": batch, "max_abs": error})
        report = {"schema": SCHEMA, "architecture": architecture, "input_protocol": INPUT_VERSION, "device": "cpu",
                  "threshold": 1e-4, "cases": reports, "sha256": digest(pending.read_bytes()),
                  "candidate_only": True, "provenance": provenance,
                  "dependencies": {"torch": torch.__version__, "numpy": np.__version__,
                                   "onnx": onnx.__version__, "onnxruntime": ort.__version__}}
        os.replace(pending, path)
        write_json(path.with_suffix(".json"), report)
        return report
    finally:
        pending.unlink(missing_ok=True)


def parse_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    selected, _ = selector.parse_known_args(argv)
    config_path = ml_path(selected.config)
    config = json.loads(config_path.read_text())
    defaults = {"epochs": 40, "batch": 128, "workers": 0, "seed": 71, "minimum_sources": 10000,
                "checkpoint_every": 100, "lr": 3e-4, "weight_decay": 1e-4}
    if not isinstance(config, dict) or set(config) - (set(defaults) | {"architecture"}):
        raise ValueError("unknown config fields; precision is CLI-only")
    architecture = condition_architecture(config)
    defaults.update({key: value for key, value in config.items() if key != "architecture"})
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    parser.set_defaults(architecture=architecture)
    for name in ("manifest", "run-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", required=True, help="cpu or explicit cuda:<index>")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    for key, value in defaults.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float if key in ("lr", "weight_decay") else int, default=value)
    parser.add_argument("--max-steps", "--maxsteps", dest="max_steps", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export", action="store_true", help="export own best validation checkpoint")
    parser.add_argument("--export-only", action="store_true", help="requires --resume; no training updates")
    args = parser.parse_args(argv)
    for name in ("epochs", "batch", "minimum_sources", "checkpoint_every"):
        if type(getattr(args, name)) is not int or getattr(args, name) < 1:
            parser.error(f"{name} must be positive integer")
    if type(args.workers) is not int or args.workers < 0 or type(args.seed) is not int or not 0 <= args.seed < 2**32:
        parser.error("workers >= 0 and integer seed in [0,2**32) required")
    if any(type(getattr(args, key)) not in (int, float) or not math.isfinite(getattr(args, key))
           or getattr(args, key) < 0 for key in ("lr", "weight_decay")) or args.lr == 0:
        parser.error("invalid lr/weight-decay")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.minimum_sources < MINIMUM_SOURCES and args.max_steps is None:
        parser.error("minimum-sources below 10000 requires --max-steps DEBUG")
    if args.device != "cpu" and not (args.device.startswith("cuda:") and args.device[5:].isdigit()):
        parser.error("device must be cpu or explicit cuda:<index>")
    if args.precision == "bf16" and args.device == "cpu":
        parser.error("bf16 requires supported explicit CUDA")
    if args.export_only and not args.resume:
        parser.error("--export-only requires --resume")
    if args.export_only and args.device != "cpu":
        parser.error("--export-only requires --device cpu (candidate validation never needs CUDA)")
    if args.device == "cpu" and args.workers > 0:
        parser.error("bounded CPU runs require --workers 0 (torch uses at most two threads)")
    args.config, args.manifest, args.run_dir = config_path, ml_path(args.manifest), ml_path(args.run_dir)
    return args


def train(args):
    run = reserve_run(args.run_dir, args.resume)
    lock = run / ".training.lock"
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    events = (run / "metrics.jsonl").open("a", encoding="utf-8")
    log = (run / "train.log").open("a", encoding="utf-8")
    checkpoint, safe_to_save = None, False

    def event(kind, **values):
        row = {"time": datetime.now(timezone.utc).isoformat(), "event": kind,
               "debug": args.max_steps is not None, **values}
        text = json.dumps(row, allow_nan=False)
        for stream in (events, log):
            stream.write(text + "\n")
            stream.flush()
        print(text, flush=True)

    def terminate(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    previous_sigterm = signal.signal(signal.SIGTERM, terminate)
    try:
        attempt = run / "attempts" / str(time.time_ns())
        attempt.mkdir(parents=True)
        scripts, contract = source_hashes(), training_contract(args)
        for name in scripts:
            (attempt / name).write_bytes(Path(__file__).with_name(name).read_bytes())
        (attempt / "train.json").write_bytes(args.config.read_bytes())
        metadata = {"schema": SCHEMA, "scripts": scripts, "contract": contract, "python": sys.version,
                    "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "platform": platform.platform(), "debug": args.max_steps is not None,
                    "dependencies": {name: importlib.metadata.version(name) for name in
                        (("torch", "numpy", "torchvision") if contract["architecture"] == SPATIAL_ARCHITECTURE
                         else ("torch", "numpy"))}}
        write_json(attempt / "metadata.json", metadata)
        manifest = load_manifest(args.manifest, args.minimum_sources)
        train_data, val_data = BodyConditionDataset(manifest, "train"), BodyConditionDataset(manifest, "val")
        previous = None
        if args.resume:
            previous = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
            if args.export_only:
                # No optimization occurs: validate the saved training device/precision, export on CPU.
                saved = previous.get("contract", {})
                contract.update({key: saved.get(key) for key in ("device", "precision")})
                metadata["contract"] = contract
            validate_resume(previous, manifest, contract, scripts)
        device = torch.device(args.device)
        if device.type == "cpu":
            torch.set_num_threads(2)
        else:
            torch.cuda.set_device(device)
            if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
                raise ValueError("bf16 unsupported on selected CUDA device")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.random.default_generator.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.seed)
        model = build_body_condition(condition_architecture(previous if previous is not None else contract)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        progress = {"epoch": 0, "next_batch": 0, "global_step": 0, "best_val": None}
        if previous is not None:
            model.load_state_dict(previous["model"], strict=True)
            optimizer.load_state_dict(previous["optimizer"])
            progress.update(previous["progress"])
            restore_rng(previous["rng"], device)
        metadata.update({"data_hash": manifest.data_hash, "manifest_sha256": manifest.sha256,
                         "actual_device": str(device), "device_name": platform.processor() or "CPU"
                             if device.type == "cpu" else torch.cuda.get_device_name(device),
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "threads": torch.get_num_threads(), "storage_and_loss_precision": "float32",
                         "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                         "torch_cuda_version": torch.version.cuda,
                         "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                         "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                         "splits": {split: {"items": sum(r.split == split for r in manifest.records),
                            "sources": len({r.source_id for r in manifest.records if r.split == split})}
                            for split in ("train", "val", "test")}})
        write_json(attempt / "metadata.json", metadata)
        write_json(attempt / "frozen_data.json", {"data_hash": manifest.data_hash, "records": [
            dict(vars(r), path=str(r.path.relative_to(ML))) for r in manifest.records]})
        (attempt / "manifest.json").write_bytes(manifest.path.read_bytes())

        def checkpoint():
            return {"schema": SCHEMA, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "progress": dict(progress), "rng": rng_state(device), "data_hash": manifest.data_hash,
                    "scripts": scripts, "contract": contract}

        safe_to_save = not args.export_only
        if not args.resume:
            atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
        event("ready", **progress, data_hash=manifest.data_hash, device=str(device),
              training_device=contract["device"], training_precision=contract["precision"])
        if not args.export_only:
            if progress["epoch"] >= args.epochs or (args.max_steps is not None and progress["global_step"] >= args.max_steps):
                raise ValueError("increase epochs/max-steps beyond saved cursor or use --export-only")
            val_loader = DataLoader(val_data, batch_size=args.batch, num_workers=args.workers,
                                    generator=torch.Generator().manual_seed(args.seed))
            while progress["epoch"] < args.epochs:
                epoch = progress["epoch"]
                lr = set_epoch_lr(optimizer, args.lr, epoch)
                order = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
                remaining = order[progress["next_batch"]*args.batch:]
                loader = DataLoader(train_data, batch_size=args.batch, sampler=remaining, num_workers=args.workers,
                                    generator=torch.Generator().manual_seed(args.seed + epoch))
                model.train()
                for batch in loader:
                    safe_to_save = False
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                        prediction = model(batch["image"].to(device))
                    loss, ce, kl = distillation_loss(prediction, batch["logits"].to(device))
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("non-finite loss")
                    loss.backward()
                    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                        raise ValueError("non-finite gradient")
                    optimizer.step()
                    if any(not bool(torch.isfinite(v).all()) for v in model.state_dict().values()):
                        raise ValueError("non-finite model state")
                    progress["next_batch"] += 1
                    progress["global_step"] += 1
                    safe_to_save = True
                    event("train_step", epoch=epoch, step=progress["global_step"], lr=lr,
                          loss=float(loss.detach()), CE=float(ce.detach()), softKL=float(kl.detach()))
                    if progress["global_step"] % args.checkpoint_every == 0:
                        atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
                    if args.max_steps is not None and progress["global_step"] >= args.max_steps:
                        break
                metrics = evaluate(model, val_loader, device)
                event("validation", epoch=epoch, step=progress["global_step"], **metrics)
                if progress["next_batch"] >= math.ceil(len(train_data) / args.batch):
                    progress["epoch"] += 1
                    progress["next_batch"] = 0
                if progress["best_val"] is None or metrics["Agreement"] > progress["best_val"]:
                    progress["best_val"] = metrics["Agreement"]
                    atomic_checkpoint(run / "checkpoint_best.pt", checkpoint() | {"validation": metrics})
                atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
                if args.max_steps is not None and progress["global_step"] >= args.max_steps:
                    break
        if args.export or args.export_only:
            best = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            validate_resume(best, manifest, contract, scripts)
            # Creating/exporting a candidate must not advance a resumable training RNG.
            saved_rng = rng_state(device)
            try:
                own_best = build_body_condition(condition_architecture(best))
                own_best.load_state_dict(best["model"], strict=True)
                path = run / "exports" / f"body_condition_v1_step_{best['progress']['global_step']:09d}.onnx"
                report = export_onnx(own_best, path, provenance={"debug": contract["debug"], "scripts": scripts,
                    "architecture": condition_architecture(best), "contract": contract,
                    "data_hash": manifest.data_hash, "checkpoint_sha256": digest((run / "checkpoint_best.pt").read_bytes()),
                    "validation": best["validation"], "step": best["progress"]["global_step"]})
            finally:
                restore_rng(saved_rng, device)
            event("onnx_validated", path=str(path.relative_to(ML)), report=report)
        status = "debug_complete" if contract["debug"] else "complete"
        write_json(run / "status.json", {"status": status, "debug": contract["debug"], "exit_code": 0, **progress})
        event(status, **progress)
    except BaseException as error:
        # An interrupted forward/optimizer step must not replace the last safe snapshot.
        if safe_to_save and checkpoint is not None:
            atomic_checkpoint(run / "checkpoint_last.pt", checkpoint())
        write_json(run / "status.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   "error": str(error), "exit_code": 130 if isinstance(error, KeyboardInterrupt) else 1,
                   "debug": args.max_steps is not None})
        event("exception", message=str(error), type=type(error).__name__)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        events.close()
        log.close()
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    train(parse_args())
