"""Synthetic CPU checks; temporary material lives only under ml/build/."""
from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from body_shaping_local import (
    ARCHITECTURE_V1, ARCHITECTURE_HYBRID, MODEL_TYPES, BodyShapingLocalUNet, CLASSES, HEIGHT, WIDTH, MEAN, STD,
    architecture_from_metadata, build_model,
)
from body_shaping_local_hybrid import BodyShapingLocalHybrid
import train_body_shaping_local as trainer
from train_body_shaping_local import (
    ML, MINIMUM_SOURCES, TARGET_SOURCES, SCHEMA, BodyShapingLocalDataset, SegmentationMetrics,
    atomic_checkpoint, export_onnx, load_manifest, ml_path, parse_args, read_sample,
    reserve_run, restore_rng, rng_state, set_epoch_lr, source_hashes, supervised_loss, train,
    training_contract, validate_precision, validate_resume,
)


torch.set_num_threads(2)


class TinyLocal(torch.nn.Module):
    # Test dispatch and optimizer/RNG recovery without training either real student.
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.linspace(-0.2, 0.2, CLASSES))

    def forward(self, image):
        scale = torch.rand(()) + 0.5 if self.training else 1
        return (self.bias[None, :, None, None] * scale * (image[:, :1] + 1)).expand(-1, -1, HEIGHT, WIDTH)


class TinyHybrid(TinyLocal):
    pass


class BodyShapingLocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ML / "build"
        build.mkdir(parents=True, exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(prefix="body_shaping_local_test_", dir=build)
        cls.directory = Path(cls.temporary.name)
        cls.runs = cls.directory / "runs"
        cls.runs.mkdir()
        cls.run_patch = mock.patch.object(trainer, "RUNS", cls.runs)
        cls.run_patch.start()
        cls.sample = {"image": np.full((3, HEIGHT, WIDTH), 0.25, dtype=np.float32),
                      "mask": (np.arange(HEIGHT * WIDTH).reshape(HEIGHT, WIDTH) % CLASSES).astype(np.int64)}
        cls.manifest = {"schema": SCHEMA, "items": []}
        for index, split in enumerate(("train", "train", "train", "val", "test")):
            name = f"sample_{index}.npz"
            sample = dict(cls.sample, image=np.full((3, HEIGHT, WIDTH), 0.1 * (index + 1), np.float32))
            np.savez_compressed(cls.directory / name, **sample)
            cls.manifest["items"].append({"id": str(index), "source_id": f"source_{index // 2}" if split == "train" else split,
                                          "group_id": "train_group" if split == "train" else split,
                                          "split": split, "path": name})
        cls.path = cls.directory / "manifest.json"
        cls.path.write_text(json.dumps(cls.manifest), encoding="utf-8")
        cls.prepared = load_manifest(cls.path, minimum_sources=2)

    @classmethod
    def tearDownClass(cls):
        cls.run_patch.stop()
        cls.temporary.cleanup()

    def write_manifest(self, manifest):
        path = self.directory / "variant.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def base_args(self):
        return ["--manifest", str(self.path), "--run-dir", str(self.runs / "unused"), "--device", "cpu"]

    def test_dataset_contract_hash_and_mutation(self):
        dataset = BodyShapingLocalDataset(self.prepared, "train")
        self.assertEqual(len(dataset), 3)
        sample = dataset[0]
        self.assertEqual(set(sample), {"image", "mask"})
        self.assertEqual(sample["image"].shape, (3, HEIGHT, WIDTH))
        self.assertEqual(sample["image"].dtype, torch.float32)
        self.assertEqual(sample["mask"].shape, (HEIGHT, WIDTH))
        self.assertEqual(sample["mask"].dtype, torch.int64)
        self.assertEqual(set(sample["mask"].unique().tolist()), set(range(CLASSES)))
        row = dataset.records[0]
        original = row.path.read_bytes()
        try:
            row.path.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "changed after preflight"):
                dataset[0]
        finally:
            row.path.write_bytes(original)
        self.assertEqual(load_manifest(self.path, 2).data_hash, self.prepared.data_hash)

    def test_group_source_leakage_and_minimum(self):
        self.assertEqual(MINIMUM_SOURCES, 10000)
        self.assertEqual(TARGET_SOURCES, 30000)
        with self.assertRaisesRegex(ValueError, "sources 2 < minimum_sources 10000"):
            load_manifest(self.path)
        with self.assertRaisesRegex(ValueError, "sources 2 < minimum_sources 3"):
            load_manifest(self.path, 3)
        for minimum in (0, -1, True):
            with self.subTest(minimum=minimum), self.assertRaisesRegex(ValueError, "positive integer"):
                load_manifest(self.path, minimum)
        for key in ("group_id", "source_id"):
            value = copy.deepcopy(self.manifest)
            value["items"][3][key] = value["items"][0][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "cross-split " + key):
                load_manifest(self.write_manifest(value), 1)

    def test_invalid_manifests(self):
        changes = [("id", "0", "duplicate id"), ("split", "random", "invalid split"),
                   ("path", "sample_0.npz", "duplicate sample path"), ("source_id", "", "nonempty string")]
        for key, replacement, message in changes:
            value = copy.deepcopy(self.manifest)
            value["items"][1][key] = replacement
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                load_manifest(self.write_manifest(value), 1)
        for value, reason in ((dict(self.manifest, schema="body_parser29"), "schema"),
                              (dict(self.manifest, items=[]), "nonempty"),
                              (dict(self.manifest, items=[row for row in self.manifest["items"] if row["split"] != "val"]), "val split")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                load_manifest(self.write_manifest(value), 1)
        with self.assertRaisesRegex(ValueError, "inside ml"):
            ml_path(ML.parent / "outside.npz")

    def test_invalid_samples(self):
        variants = [("image", np.zeros((HEIGHT, WIDTH, 3), np.float32), "image must"),
                    ("image", self.sample["image"].astype(np.float64), "image must"),
                    ("mask", np.zeros((1, HEIGHT, WIDTH), np.int64), "mask must"),
                    ("mask", self.sample["mask"].astype(np.int32), "mask must"),
                    ("mask", self.sample["mask"].astype(np.float32), "mask must"),
                    ("mask", np.full((HEIGHT, WIDTH), -1, np.int64), "0..10"),
                    ("mask", np.full((HEIGHT, WIDTH), 11, np.int64), "0..10")]
        for bad in (np.nan, np.inf, -np.inf, -0.01, 1.01):
            image = self.sample["image"].copy()
            image.flat[0] = bad
            variants.append(("image", image, "non-finite" if not np.isfinite(bad) else r"\[0,1\]"))
        invalid = self.directory / "invalid.npz"
        for key, replacement, reason in variants:
            with self.subTest(key=key, reason=reason):
                np.savez_compressed(invalid, **dict(self.sample, **{key: replacement}))
                with self.assertRaisesRegex(ValueError, reason):
                    read_sample(invalid.read_bytes(), invalid)
        for value in ({"image": self.sample["image"]}, dict(self.sample, flow=np.zeros(1))):
            np.savez_compressed(invalid, **value)
            with self.assertRaisesRegex(ValueError, "exactly image/mask"):
                read_sample(invalid.read_bytes(), invalid)
        manifest = copy.deepcopy(self.manifest)
        manifest["items"][4]["path"] = "invalid.npz"
        with self.assertRaisesRegex(ValueError, "exactly image/mask"):
            load_manifest(self.write_manifest(manifest), 1)

    def test_model_shape_normalization_and_gradient(self):
        torch.random.default_generator.manual_seed(4)
        model = BodyShapingLocalUNet()
        image = torch.rand(1, 3, HEIGHT, WIDTH, requires_grad=True)
        captured = []
        handle = model.enc1.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
        logits = model(image)
        handle.remove()
        self.assertEqual(logits.shape, (1, CLASSES, HEIGHT, WIDTH))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.isfinite(logits).all())
        mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        std = torch.tensor(STD).view(1, 3, 1, 1)
        torch.testing.assert_close(captured[0], (image.detach() - mean) / std, rtol=0, atol=0)
        logits.square().mean().backward()
        self.assertGreater(float(image.grad.abs().sum()), 0)
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
        self.assertEqual(model.head.out_channels, 11)
        self.assertEqual([model.enc1[0].out_channels, model.enc2[0].out_channels, model.enc3[0].out_channels,
                          model.enc4[0].out_channels, model.middle[0].out_channels], [24, 48, 96, 192, 256])

    def test_model_input_rejection(self):
        model = BodyShapingLocalUNet()
        image = torch.zeros(1, 3, HEIGHT, WIDTH)
        bad_nan = image.clone()
        bad_nan[0, 0, 0, 0] = float("nan")
        for value, reason in ((image[:, :, :-1], "image must"), (image.double(), "float32"),
                              (image[:0], "B >= 1"), (image + 1.01, r"\[0,1\]"), (bad_nan, "finite")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                model(value)

    def test_loss_gradients_and_exact_metrics(self):
        target = torch.tensor([[[0, 5], [6, 1]]], dtype=torch.int64)
        logits = torch.zeros(1, CLASSES, 2, 2, requires_grad=True)
        loss, ce, dice = supervised_loss(logits, target, 0.5)
        self.assertAlmostEqual(float(ce.detach()), float(np.log(CLASSES)), places=6)
        self.assertAlmostEqual(float(loss.detach()), float(ce.detach() + 0.5 * dice.detach()), places=6)
        self.assertTrue(0 <= float(dice.detach()) <= 1)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)
        prediction = torch.tensor([[[0, 6], [6, 0]]])
        actual = torch.nn.functional.one_hot(prediction, CLASSES).permute(0, 3, 1, 2).float()
        metrics = SegmentationMetrics()
        metrics.update(actual, target)
        result = metrics.result()
        self.assertEqual(result["pixels"], 4)
        self.assertEqual(result["pixel_accuracy"], 0.5)
        self.assertEqual(result["per_class_IoU"][0], 0.5)
        self.assertEqual(result["class5_IoU"], 0)
        self.assertEqual(result["class6_IoU"], 0.5)
        self.assertEqual(result["hand_IoU"], 1)
        self.assertEqual(result["mIoU"], 0.25)
        self.assertIsNone(result["per_class_IoU"][2])
        metrics.update(actual.expand(2, -1, -1, -1), target.expand(2, -1, -1))
        self.assertEqual(metrics.result()["pixels"], 12)
        self.assertEqual(metrics.result()["samples"], 3)
        self.assertEqual(metrics.result()["pixel_accuracy"], 0.5)
        perfect = SegmentationMetrics()
        perfect.update(torch.nn.functional.one_hot(target, CLASSES).permute(0, 3, 1, 2).float(), target)
        self.assertEqual(perfect.result()["mIoU"], 1)
        empty_hand = SegmentationMetrics()
        empty_hand.update(torch.zeros_like(actual), torch.zeros_like(target))
        self.assertIsNone(empty_hand.result()["hand_IoU"])
        with self.assertRaisesRegex(ValueError, "empty"):
            SegmentationMetrics().result()
        for bad_logits, bad_target, reason in ((actual.double(), target, "float32"),
                                               (actual, target.float(), "int64"), (actual, target + 11, "0..10"),
                                               (actual * float("nan"), target, "finite")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                supervised_loss(bad_logits, bad_target, 0.5)

    def test_cli_hard_gate_and_debug(self):
        normal = parse_args(self.base_args())
        self.assertEqual(normal.minimum_sources, MINIMUM_SOURCES)
        self.assertFalse(training_contract(normal)["debug"])
        for extra in (["--minimum-sources", "1"], ["--max-steps", "0"], ["--workers", "-1"],
                      ["--device", "cuda"], ["--export-only"], ["--lr", "nan"], ["--dice-weight", "-1"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(self.base_args() + extra)
        debug = parse_args(self.base_args() + ["--maxsteps", "2", "--minimum-sources", "1"])
        self.assertEqual(debug.max_steps, 2)
        self.assertTrue(training_contract(debug)["debug"])
        config = self.directory / "low_gate.json"
        config.write_text('{"minimum_sources": 1}', encoding="utf-8")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(self.base_args() + ["--config", str(config)])
        normal.minimum_sources = 1
        with self.assertRaisesRegex(ValueError, "10000"):
            train(normal)

    def test_precision_and_fixed_epoch_lr(self):
        args = parse_args(self.base_args())
        self.assertEqual(args.precision, "fp32")
        validate_precision(torch.device("cpu"), "fp32")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(self.base_args() + ["--precision", "bf16"])
        for device in ("cpu", "cuda"):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "explicit cuda"):
                validate_precision(torch.device(device), "bf16")
        with mock.patch("torch.cuda.is_bf16_supported", return_value=False), \
                self.assertRaisesRegex(ValueError, "not supported"):
            validate_precision(torch.device("cuda:0"), "bf16")
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(()))], lr=args.lr)
        for epoch, factor in ((29, 1), (30, 0.1), (59, 0.1), (60, 0.01)):
            with self.subTest(epoch=epoch):
                self.assertAlmostEqual(set_epoch_lr(optimizer, args.lr, epoch), args.lr * factor)
                self.assertAlmostEqual(optimizer.param_groups[0]["lr"], args.lr * factor)
        self.assertEqual(training_contract(args)["lr_schedule"], {"step_size": 30, "gamma": 0.1})
        self.assertEqual(training_contract(args), training_contract(parse_args(self.base_args() + ["--epochs", "120"])))

    def test_run_and_checkpoint_contract(self):
        run = self.runs / "checkpoint"
        reserve_run(run, False)
        with self.assertRaises(FileExistsError):
            reserve_run(run, False)
        with self.assertRaisesRegex(ValueError, "checkpoint_last"):
            reserve_run(run, True)
        with self.assertRaisesRegex(ValueError, "run-dir"):
            reserve_run(self.directory / "wrong", False)
        args = parse_args(self.base_args())
        checkpoint = {"schema": SCHEMA, "data_hash": self.prepared.data_hash,
                      "contract": training_contract(args), "scripts": source_hashes(),
                      "progress": {"epoch": 2, "next_batch": 1, "global_step": 7, "best_val": 0.25},
                      "rng": rng_state(torch.device("cpu"))}
        atomic_checkpoint(run / "checkpoint_last.pt", checkpoint)
        loaded = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
        validate_resume(loaded, self.prepared, training_contract(args), source_hashes())
        self.assertEqual(loaded["progress"], checkpoint["progress"])
        self.assertEqual(reserve_run(run, True), run)
        expected = (random.random(), np.random.rand(), torch.rand(1))
        restore_rng(loaded["rng"], torch.device("cpu"))
        actual = (random.random(), np.random.rand(), torch.rand(1))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2])
        for key in ("schema", "data_hash", "contract", "scripts"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_resume(dict(loaded, **{key: "mismatch"}), self.prepared, training_contract(args), source_hashes())

        for key, value in (("precision", "bf16"), ("lr_schedule", {"step_size": 31, "gamma": 0.1}),
                           ("lr_schedule", {"step_size": 30, "gamma": 0.2})):
            changed = copy.deepcopy(loaded)
            changed["contract"][key] = value
            with self.subTest(contract_key=key, value=value), self.assertRaisesRegex(ValueError, "contract mismatch"):
                validate_resume(changed, self.prepared, training_contract(args), source_hashes())

    def test_synthetic_debug_exact_resume_and_failure_recovery(self):
        def args(name, steps, resume=False, epochs=1):
            extra = ["--run-dir", str(self.runs / name), "--epochs", str(epochs), "--workers", "0", "--batch", "1",
                     "--max-steps", str(steps), "--minimum-sources", "1", "--checkpoint-every", "1"]
            return parse_args(self.base_args() + extra + (["--resume"] if resume else []))

        with mock.patch.dict(MODEL_TYPES, {ARCHITECTURE_V1: TinyLocal}), redirect_stdout(io.StringIO()):
            train(args("reference", 3))
            train(args("resumed", 1))
            partial = torch.load(self.runs / "resumed/checkpoint_last.pt", weights_only=False)
            self.assertEqual(partial["progress"]["next_batch"], 1)
            self.assertEqual(partial["progress"]["epoch"], 0)
            train(args("resumed", 3, resume=True))
        reference = torch.load(self.runs / "reference/checkpoint_last.pt", weights_only=False)
        resumed = torch.load(self.runs / "resumed/checkpoint_last.pt", weights_only=False)
        self.assertEqual(reference["progress"], resumed["progress"])
        self.assertEqual(resumed["progress"]["epoch"], 1)
        torch.testing.assert_close(reference["model"]["bias"], resumed["model"]["bias"], rtol=0, atol=0)
        torch.testing.assert_close(reference["optimizer"]["state"][0]["exp_avg"], resumed["optimizer"]["state"][0]["exp_avg"], rtol=0, atol=0)
        status = json.loads((self.runs / "resumed/status.json").read_text())
        self.assertEqual(status["status"], "debug_complete")
        self.assertEqual(status["exit_code"], 0)
        records = [json.loads(line) for line in (self.runs / "resumed/metrics.jsonl").read_text().splitlines()]
        self.assertTrue(all(row["debug"] for row in records))
        self.assertEqual([row["step"] for row in records if row["event"] == "train_step"], [1, 2, 3])
        self.assertEqual(len(list((self.runs / "resumed/attempts").iterdir())), 2)
        self.assertEqual(len(resumed["contract"]["mean_rgb01"]), 3)
        self.assertEqual(resumed["contract"]["precision"], "fp32")
        self.assertTrue(all(row["lr"] == args("unused", 3).lr for row in records if row["event"] == "train_step"))
        metadata = json.loads(next((self.runs / "resumed/attempts").iterdir()).joinpath("metadata.json").read_text())
        self.assertEqual(metadata["contract"], resumed["contract"])
        self.assertIn("cuda_visible_devices", metadata)
        initial = copy.deepcopy(partial)
        initial["model"] = TinyLocal().state_dict()
        initial["optimizer"] = torch.optim.AdamW(TinyLocal().parameters(), lr=args("unused", 3).lr,
                                                 weight_decay=args("unused", 3).weight_decay).state_dict()
        initial["progress"] = {"epoch": 30, "next_batch": 0, "global_step": 0, "best_val": None}
        for name in ("epoch30_reference", "epoch30_resumed"):
            reserve_run(self.runs / name, False)
            atomic_checkpoint(self.runs / name / "checkpoint_last.pt", initial)
        with mock.patch.dict(MODEL_TYPES, {ARCHITECTURE_V1: TinyLocal}), redirect_stdout(io.StringIO()):
            train(args("epoch30_reference", 3, resume=True, epochs=31))
            train(args("epoch30_resumed", 1, resume=True, epochs=31))
            mid = torch.load(self.runs / "epoch30_resumed/checkpoint_last.pt", weights_only=False)
            self.assertEqual((mid["progress"]["epoch"], mid["progress"]["next_batch"]), (30, 1))
            mid["optimizer"]["param_groups"][0]["lr"] = 7.0
            atomic_checkpoint(self.runs / "epoch30_resumed/checkpoint_last.pt", mid)
            train(args("epoch30_resumed", 3, resume=True, epochs=62))
        full = torch.load(self.runs / "epoch30_reference/checkpoint_last.pt", weights_only=False)
        split = torch.load(self.runs / "epoch30_resumed/checkpoint_last.pt", weights_only=False)
        self.assertEqual(full["progress"], split["progress"])
        torch.testing.assert_close(full["model"]["bias"], split["model"]["bias"], rtol=0, atol=0)
        torch.testing.assert_close(full["optimizer"]["state"][0]["exp_avg"],
                                   split["optimizer"]["state"][0]["exp_avg"], rtol=0, atol=0)
        rows = [json.loads(line) for line in (self.runs / "epoch30_resumed/metrics.jsonl").read_text().splitlines()]
        self.assertTrue(all(row["lr"] == args("unused", 3).lr * 0.1 for row in rows if row["event"] == "train_step"))
        calls, original = 0, TinyLocal.forward

        def fail_second(model, *inputs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("synthetic interruption")
            return original(model, *inputs)

        with mock.patch.dict(MODEL_TYPES, {ARCHITECTURE_V1: TinyLocal}), \
                mock.patch.object(TinyLocal, "forward", fail_second), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                train(args("failed", 3))
        self.assertFalse((self.runs / "failed/.training.lock").exists())
        self.assertEqual(json.loads((self.runs / "failed/status.json").read_text())["status"], "failed")
        failed = torch.load(self.runs / "failed/checkpoint_last.pt", weights_only=False)
        self.assertEqual(failed["progress"]["global_step"], 1)
        with mock.patch.dict(MODEL_TYPES, {ARCHITECTURE_V1: TinyLocal}), redirect_stdout(io.StringIO()):
            train(args("failed", 3, resume=True))
        recovered = torch.load(self.runs / "failed/checkpoint_last.pt", weights_only=False)
        torch.testing.assert_close(reference["model"]["bias"], recovered["model"]["bias"], rtol=0, atol=0)

    def test_architecture_selector_and_legacy_seed_equivalence(self):
        normal = parse_args(self.base_args())
        self.assertEqual(normal.architecture, ARCHITECTURE_V1)
        config = ML / "config/body_shaping_local_v1/train-hybrid-v2.json"
        hybrid = parse_args(self.base_args() + ["--config", str(config)])
        self.assertEqual((hybrid.architecture, hybrid.epochs, hybrid.seed, hybrid.batch, hybrid.workers),
                         (ARCHITECTURE_HYBRID, 60, 71, 8, 8))
        self.assertNotIn("precision", json.loads(config.read_text()))
        self.assertEqual(hybrid.config_sha256, trainer.digest(config.read_bytes()))
        self.assertEqual(training_contract(hybrid)["lr_schedule"], {"step_size": 30, "gamma": 0.1})
        override = parse_args(self.base_args() + ["--config", str(config), "--batch", "2", "--workers", "0"])
        self.assertEqual((override.batch, override.workers), (2, 0))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(self.base_args() + ["--config", str(config), "--architecture", ARCHITECTURE_V1])
        for value in ("unknown", None, 7):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "unknown local architecture"):
                build_model(value)
        bad_config = self.directory / "unknown_arch.json"
        bad_config.write_text('{"architecture": "unknown"}')
        with self.assertRaisesRegex(ValueError, "unknown local architecture"):
            parse_args(self.base_args() + ["--config", str(bad_config)])
        image = torch.rand(1, 3, HEIGHT, WIDTH, generator=torch.Generator().manual_seed(19))
        torch.random.default_generator.manual_seed(71)
        original = BodyShapingLocalUNet().eval()
        torch.random.default_generator.manual_seed(71)
        selected = build_model().eval()
        self.assertIs(type(selected), BodyShapingLocalUNet)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(selected.state_dict()[key], value, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(selected(image), original(image), rtol=0, atol=0)
        candidate = build_model(ARCHITECTURE_HYBRID)
        self.assertIs(type(candidate), BodyShapingLocalHybrid)
        self.assertEqual(sum(parameter.numel() for parameter in candidate.parameters()), 5_882_875)

    def test_metadata_legacy_conflicts_and_cross_architecture_resume(self):
        args = parse_args(self.base_args())
        contract = training_contract(args)
        scripts = source_hashes()
        self.assertEqual(architecture_from_metadata({}), ARCHITECTURE_V1)
        legacy = {"schema": SCHEMA, "data_hash": self.prepared.data_hash,
                  "contract": {key: value for key, value in contract.items() if key != "architecture"}, "scripts": scripts}
        self.assertEqual(architecture_from_metadata(legacy), ARCHITECTURE_V1)
        validate_resume(legacy, self.prepared, contract, scripts)
        for metadata in ({"architecture": "unknown"}, {"actual_architecture": None},
                         {"contract": {"architecture": "unknown"}}, {"contract": []},
                         {"actual_architecture": ARCHITECTURE_V1, "contract": {"architecture": ARCHITECTURE_HYBRID}},
                         {"actual_architecture": ARCHITECTURE_HYBRID, "args": {"architecture": ARCHITECTURE_V1}},
                         {"scripts": {"unexpected.py": "sha"}},
                         {"scripts": source_hashes(ARCHITECTURE_HYBRID)}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                architecture_from_metadata(metadata)
        hybrid_contract = contract | {"architecture": ARCHITECTURE_HYBRID}
        hybrid_scripts = source_hashes(ARCHITECTURE_HYBRID)
        hybrid = legacy | {"actual_architecture": ARCHITECTURE_HYBRID, "contract": hybrid_contract,
                           "scripts": hybrid_scripts, "config_sha256": args.config_sha256}
        validate_resume(hybrid, self.prepared, hybrid_contract, hybrid_scripts, args.config_sha256)
        for checkpoint, expected, sources in ((legacy, hybrid_contract, hybrid_scripts), (hybrid, contract, scripts)):
            with self.subTest(expected=expected["architecture"]), self.assertRaisesRegex(ValueError, "architecture mismatch"):
                validate_resume(checkpoint, self.prepared, expected, sources)
        with self.assertRaisesRegex(ValueError, "config_sha256 mismatch"):
            validate_resume(hybrid, self.prepared, hybrid_contract, hybrid_scripts, "different-config")
        with self.assertRaisesRegex(ValueError, "source metadata mismatch"):
            validate_resume(hybrid | {"scripts": scripts}, self.prepared, hybrid_contract, hybrid_scripts)
        with self.assertRaisesRegex(ValueError, "scripts mismatch"):
            validate_resume(hybrid | {"scripts": hybrid_scripts | {"body_shaping_local_hybrid.py": "different-source"}},
                            self.prepared, hybrid_contract, hybrid_scripts)

    def test_tiny_factory_train_resume_and_own_best_export_dispatch(self):
        for architecture, kind in ((ARCHITECTURE_V1, TinyLocal), (ARCHITECTURE_HYBRID, TinyHybrid)):
            run = self.runs / architecture
            extra = ["--architecture", architecture, "--run-dir", str(run), "--workers", "0", "--batch", "1",
                     "--epochs", "1", "--max-steps", "1", "--minimum-sources", "1"]
            args = parse_args(self.base_args() + extra + ["--export"])
            observed = []

            def export(model, path, *, metadata):
                self.assertIs(type(model), kind)
                self.assertEqual(architecture_from_metadata(metadata), architecture)
                self.assertEqual(metadata["config_sha256"], args.config_sha256)
                observed.append(copy.deepcopy(model.state_dict()))
                path.parent.mkdir(parents=True, exist_ok=True)
                return {"validated": True, "actual_architecture": architecture,
                        "config_sha256": metadata["config_sha256"], "scripts": metadata["scripts"]}

            with self.subTest(architecture=architecture), \
                    mock.patch.dict(MODEL_TYPES, {ARCHITECTURE_V1: TinyLocal, ARCHITECTURE_HYBRID: TinyHybrid}), \
                    mock.patch.object(trainer, "build_model", wraps=build_model) as factory, \
                    mock.patch.object(trainer, "export_onnx", side_effect=export), \
                    mock.patch.object(trainer, "evaluate", wraps=trainer.evaluate) as evaluate, redirect_stdout(io.StringIO()):
                train(args)
                best = torch.load(run / "checkpoint_best.pt", weights_only=False)
                last = torch.load(run / "checkpoint_last.pt", weights_only=False)
                # Export-only must use the own-best weights rather than the last state.
                last["model"]["bias"] = last["model"]["bias"] + 10
                atomic_checkpoint(run / "checkpoint_last.pt", last)
                train(parse_args(self.base_args() + extra + ["--resume", "--export-only"]))
                self.assertEqual(factory.call_args_list, [mock.call(architecture)] * 4)
                self.assertEqual(evaluate.call_count, 1)
                self.assertEqual(len(observed), 2)
                for state in observed:
                    torch.testing.assert_close(state["bias"], best["model"]["bias"], rtol=0, atol=0)
                metadata = json.loads(next((run / "attempts").iterdir()).joinpath("metadata.json").read_text())
                self.assertEqual(metadata["actual_architecture"], architecture)
                self.assertEqual(metadata["config_sha256"], args.config_sha256)
                self.assertEqual(metadata["scripts"], source_hashes(architecture))
                self.assertEqual(set(path.name for path in next((run / "attempts").iterdir()).glob("*.py")),
                                 set(source_hashes(architecture)))
                original_checkpoint = (run / "checkpoint_last.pt").read_bytes()
                other = ARCHITECTURE_HYBRID if architecture == ARCHITECTURE_V1 else ARCHITECTURE_V1
                with self.assertRaisesRegex(ValueError, "architecture mismatch"):
                    train(parse_args(self.base_args() + extra + ["--resume", "--export-only", "--architecture", other]))
                self.assertEqual((run / "checkpoint_last.pt").read_bytes(), original_checkpoint)
                self.assertFalse((run / ".training.lock").exists())

    def test_cpu_hybrid_trainer_export(self):
        import onnx

        args = parse_args(self.base_args() + ["--config", str(ML / "config/body_shaping_local_v1/train-hybrid-v2.json")])
        metadata = {"actual_architecture": args.architecture, "contract": training_contract(args),
                    "scripts": source_hashes(args.architecture), "config_sha256": args.config_sha256}
        torch.random.default_generator.manual_seed(71)
        model = build_model(architecture_from_metadata(metadata)).eval()
        path = self.runs / "hybrid_onnx/exports/candidate.onnx"
        report = export_onnx(model, path, metadata=metadata)
        self.assertEqual(report["actual_architecture"], ARCHITECTURE_HYBRID)
        self.assertEqual(report["scripts"], metadata["scripts"])
        self.assertEqual(report["config_sha256"], args.config_sha256)
        self.assertTrue(all(check["max_abs_error"] <= 1e-4 for check in report["checks"]))
        graph = onnx.load(str(path))
        self.assertNotIn("ArgMax", [node.op_type for node in graph.graph.node])
        self.assertEqual([dim.dim_value for dim in graph.graph.output[0].type.tensor_type.shape.dim[1:]],
                         [CLASSES, HEIGHT, WIDTH])
        with self.assertRaisesRegex(ValueError, "model/architecture metadata mismatch"):
            export_onnx(model, path.with_name("mismatch.onnx"), metadata={"actual_architecture": ARCHITECTURE_V1})
        stale = metadata | {"scripts": metadata["scripts"] | {"body_shaping_local_hybrid.py": "stale-source"}}
        with self.assertRaisesRegex(ValueError, "export source metadata mismatch"):
            export_onnx(model, path.with_name("stale.onnx"), metadata=stale)

    @unittest.skipUnless(os.environ.get("BODY_SHAPING_BF16_SELF_CHECK") == "1", "explicit synthetic A4000 check only")
    def test_synthetic_real_student_cuda_bf16(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU-74e85e08-6cf7-5998-be2a-c49682fe4a26")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        validate_precision(device, "bf16")
        run = self.runs / "synthetic_bf16"
        args = parse_args(self.base_args() + ["--run-dir", str(run), "--device", "cuda:0", "--precision", "bf16",
                          "--epochs", "1", "--batch", "1", "--workers", "0", "--max-steps", "1", "--minimum-sources", "1"])
        observed = []
        original = BodyShapingLocalUNet.forward

        def forward(model, *inputs):
            output = original(model, *inputs)
            observed.append((model.training, torch.is_autocast_enabled("cuda"), output.dtype))
            return output

        def loss(logits, target, weight):
            self.assertFalse(torch.is_autocast_enabled("cuda"))
            self.assertEqual(logits.dtype, torch.float32)
            return supervised_loss(logits, target, weight)

        with mock.patch.object(BodyShapingLocalUNet, "forward", forward), \
                mock.patch.object(trainer, "supervised_loss", side_effect=loss), redirect_stdout(io.StringIO()):
            train(args)
        self.assertEqual(observed, [(True, True, torch.bfloat16), (False, False, torch.float32)])
        saved = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
        self.assertTrue(saved["contract"]["debug"])
        self.assertEqual(saved["contract"]["precision"], "bf16")
        self.assertTrue(all(value.dtype == torch.float32 for value in saved["model"].values()))
        self.assertTrue(all(value.dtype == torch.float32 for state in saved["optimizer"]["state"].values()
                            for value in state.values() if isinstance(value, torch.Tensor)))

    def test_cpu_onnx_abi_and_parity(self):
        path = self.runs / "onnx/exports/candidate.onnx"
        torch.random.default_generator.manual_seed(15)
        model = BodyShapingLocalUNet().eval()
        report = export_onnx(model, path)
        self.assertTrue(report["validated"])
        self.assertEqual(report["actual_architecture"], ARCHITECTURE_V1)
        self.assertEqual(report["scripts"], source_hashes())
        self.assertTrue(path.is_file())
        self.assertEqual({row["batch"] for row in report["checks"]}, {1, 2})
        self.assertEqual({row["case"] for row in report["checks"]}, {"random", "ramp_checker"})
        self.assertTrue(all(row["max_abs_error"] <= 1e-4 for row in report["checks"]))
        self.assertEqual(json.loads(path.with_suffix(".json").read_text()), report)
        with self.assertRaises(FileExistsError):
            export_onnx(model, path)
        with self.assertRaisesRegex(ValueError, "exports"):
            export_onnx(model, self.directory / "outside.onnx")
        import onnxruntime as ort
        original_session = ort.InferenceSession

        class BadParity:
            def __init__(self, *args, **kwargs):
                self.actual = original_session(*args, **kwargs)

            def run(self, *args, **kwargs):
                return [self.actual.run(*args, **kwargs)[0] + np.float32(0.001)]

        rejected = path.with_name("rejected.onnx")
        with mock.patch.object(ort, "InferenceSession", BadParity), self.assertRaisesRegex(ValueError, "exceeds 1e-4"):
            export_onnx(model, rejected)
        self.assertFalse(rejected.exists())
        self.assertFalse(rejected.with_suffix(".json").exists())
        self.assertFalse(rejected.with_name("rejected.unverified.onnx").exists())


if __name__ == "__main__":
    unittest.main()
