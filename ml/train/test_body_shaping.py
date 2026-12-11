"""Bounded CPU checks; all temporary fixtures stay under ml/ and are removed."""
from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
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

from body_shaping import (
    DEFAULT_ARCHITECTURE, SASA_ARCHITECTURE, BodyShapingUNet, SIZE,
    build_body_shaping, checkpoint_architecture,
)
from train_body_shaping import (
    ML, RUNS, MINIMUM_SOURCES, BodyShapingDataset, FlowMetrics,
    atomic_checkpoint, export_onnx, gradient_error, load_manifest, ml_path,
    parse_args, reserve_run, restore_rng, rng_state, set_epoch_lr, source_hashes,
    supervised_loss, train, training_contract, validate_precision, validate_resume,
)


torch.set_num_threads(2)


class BodyShapingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="body_shaping_test_", dir=ML)
        cls.directory = Path(cls.temporary.name)
        cls.sample = {
            "image": np.full((3, SIZE, SIZE), 0.25, dtype=np.float32),
            "skeleton": np.zeros((14, SIZE, SIZE), dtype=np.float32),
            "condition": np.array([1], dtype=np.int64),
            "flow": np.zeros((2, SIZE, SIZE), dtype=np.float32),
        }
        cls.manifest = {"schema": "body_shaping_v1", "items": []}
        for index, split in enumerate(("train", "train", "train", "val", "test")):
            name = f"sample_{index}.npz"
            sample = dict(cls.sample, condition=np.array([index % 3], dtype=np.int64))
            np.savez_compressed(cls.directory / name, **sample)
            cls.manifest["items"].append({"id": str(index), "source_id": f"source_{index // 2}" if split == "train" else split,
                                          "group_id": "train_group" if split == "train" else split,
                                          "split": split, "path": name})
        cls.path = cls.directory / "manifest.json"
        cls.path.write_text(json.dumps(cls.manifest), encoding="utf-8")
        cls.prepared = load_manifest(cls.path, minimum_sources=2)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def write_manifest(self, value):
        path = self.directory / "variant.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_dataset_exact_inputs_and_frozen_content(self):
        dataset = BodyShapingDataset(self.prepared, "train")
        self.assertEqual(len(dataset), 3)
        sample = dataset[0]
        self.assertEqual(set(sample), {"image", "skeleton", "condition", "flow"})
        self.assertEqual(sample["image"].shape, (3, SIZE, SIZE))
        self.assertEqual(sample["skeleton"].shape, (14, SIZE, SIZE))
        self.assertEqual(sample["flow"].shape, (2, SIZE, SIZE))
        self.assertEqual(sample["condition"].shape, ())
        self.assertEqual(sample["condition"].dtype, torch.int64)
        self.assertEqual(sample["image"].dtype, torch.float32)
        self.assertTrue(torch.all(sample["image"] == 0.25))
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
        self.assertEqual(batch["condition"].shape, (2,))
        record = dataset.records[0]
        content = record.path.read_bytes()
        try:
            record.path.write_bytes(content + b"changed")
            with self.assertRaisesRegex(ValueError, "changed after preflight"):
                dataset[0]
        finally:
            record.path.write_bytes(content)
        self.assertEqual(load_manifest(self.path, 2).data_hash, self.prepared.data_hash)

    def test_group_and_source_leakage_rejected(self):
        for key in ("group_id", "source_id"):
            manifest = copy.deepcopy(self.manifest)
            manifest["items"][3][key] = manifest["items"][0][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "cross-split " + key):
                load_manifest(self.write_manifest(manifest), 1)

    def test_minimum_independent_sources_rejected(self):
        self.assertEqual(MINIMUM_SOURCES, 10000)
        with self.assertRaisesRegex(ValueError, "sources 2 < minimum_sources 10000"):
            load_manifest(self.path)
        with self.assertRaisesRegex(ValueError, "sources 2 < minimum_sources 3"):
            load_manifest(self.path, 3)
        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                load_manifest(self.path, value)

    def test_invalid_manifest_rejected(self):
        cases = []
        manifest = copy.deepcopy(self.manifest)
        manifest["schema"] = "old_schema"
        cases.append((manifest, "schema"))
        manifest = copy.deepcopy(self.manifest)
        manifest["items"][1]["id"] = manifest["items"][0]["id"]
        cases.append((manifest, "duplicate id"))
        manifest = copy.deepcopy(self.manifest)
        manifest["items"][0]["split"] = "random"
        cases.append((manifest, "invalid split"))
        manifest = copy.deepcopy(self.manifest)
        manifest["items"][1]["path"] = manifest["items"][0]["path"]
        cases.append((manifest, "duplicate sample path"))
        manifest = copy.deepcopy(self.manifest)
        manifest["items"][0]["source_id"] = ""
        cases.append((manifest, "nonempty string"))
        manifest = copy.deepcopy(self.manifest)
        manifest["items"] = [row for row in manifest["items"] if row["split"] != "val"]
        cases.append((manifest, "val split"))
        for manifest, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                load_manifest(self.write_manifest(manifest), 1)
        with self.assertRaisesRegex(ValueError, "inside ml"):
            ml_path(ML.parent / "outside_training.npz")

    def test_sample_shape_dtype_finite_condition_rejected(self):
        variants = [
            ("image", np.zeros((SIZE, SIZE, 3), np.float32), "image must"),
            ("skeleton", np.zeros((13, SIZE, SIZE), np.float32), "skeleton must"),
            ("flow", np.zeros((2, SIZE, SIZE - 1), np.float32), "flow must"),
            ("image", self.sample["image"].astype(np.float64), "image must"),
            ("image", np.full((3, SIZE, SIZE), -0.01, np.float32), r"\[0,1\]"),
            ("skeleton", np.full((14, SIZE, SIZE), 1.01, np.float32), r"\[0,1\]"),
            ("condition", np.array(1, np.int64), "int64"),
            ("condition", np.array([1.0], np.float32), "int64"),
            ("condition", np.array([0, 1], np.int64), "int64"),
            ("condition", np.array([-1], np.int64), "0, 1, or 2"),
            ("condition", np.array([3], np.int64), "0, 1, or 2"),
        ]
        for key in ("image", "skeleton", "flow"):
            for bad in (np.nan, np.inf, -np.inf):
                array = self.sample[key].copy()
                array.flat[0] = bad
                variants.append((key, array, "non-finite"))
        for key, value, reason in variants:
            sample = dict(self.sample, **{key: value})
            np.savez_compressed(self.directory / "invalid.npz", **sample)
            manifest = copy.deepcopy(self.manifest)
            manifest["items"][0]["path"] = "invalid.npz"
            with self.subTest(key=key, reason=reason), self.assertRaisesRegex(ValueError, reason):
                load_manifest(self.write_manifest(manifest), 1)
        for keys in ({"image", "skeleton", "condition"}, set(self.sample) | {"mask"}):
            sample = {key: self.sample.get(key, np.zeros(1, np.float32)) for key in keys}
            np.savez_compressed(self.directory / "invalid.npz", **sample)
            with self.assertRaisesRegex(ValueError, "exactly image"):
                load_manifest(self.write_manifest(manifest), 1)

    def test_network_shape_categorical_and_skeleton_paths(self):
        torch.random.default_generator.manual_seed(3)
        model = BodyShapingUNet()
        image = torch.rand(1, 3, SIZE, SIZE).expand(3, -1, -1, -1).clone().requires_grad_()
        skeleton = torch.rand(1, 14, SIZE, SIZE).expand(3, -1, -1, -1).clone().requires_grad_()
        flow = model(image, skeleton, torch.tensor([0, 1, 2]))
        self.assertEqual(flow.shape, (3, 2, SIZE, SIZE))
        self.assertTrue(torch.isfinite(flow).all())
        self.assertGreater(float((flow[0] - flow[1]).detach().abs().max()), 1e-7)
        self.assertGreater(float((flow[1] - flow[2]).detach().abs().max()), 1e-7)
        flow.square().mean().backward()
        condition_gradient = model.enc1[0].weight.grad[:, 17:20].transpose(0, 1).flatten(1).abs().sum(1)
        self.assertTrue(torch.all(condition_gradient > 0))
        self.assertGreater(float(skeleton.grad.abs().sum()), 0)
        self.assertGreater(float(image.grad.abs().sum()), 0)

    def test_architecture_builder_and_legacy_exact_initialization(self):
        torch.random.default_generator.manual_seed(71)
        direct = BodyShapingUNet().eval()
        expected_rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(71)
        selected = build_body_shaping().eval()
        self.assertIsInstance(selected, BodyShapingUNet)
        self.assertEqual(selected.architecture, DEFAULT_ARCHITECTURE)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        for key, value in direct.state_dict().items():
            self.assertTrue(torch.equal(value, selected.state_dict()[key]), key)
        generator = torch.Generator().manual_seed(915)
        inputs = (torch.rand(1, 3, SIZE, SIZE, generator=generator),
                  torch.rand(1, 14, SIZE, SIZE, generator=generator), torch.tensor([2]))
        with torch.no_grad():
            self.assertTrue(torch.equal(direct(*inputs), selected(*inputs)))
        sasa = build_body_shaping(SASA_ARCHITECTURE)
        self.assertEqual(type(sasa).__name__, "BodyShapingSASA")
        self.assertEqual(sasa.architecture, SASA_ARCHITECTURE)
        self.assertEqual(sasa.enc1.first[0][0].in_channels, 3 + 14)
        self.assertNotIn("body_shaping_sasa.py", source_hashes())
        scripts = source_hashes(SASA_ARCHITECTURE)
        self.assertIn("body_shaping_sasa.py", scripts)
        for name, sha256 in scripts.items():
            self.assertEqual(sha256, hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "unknown.*architecture"):
            build_body_shaping("future_flow")

    def test_checkpoint_architecture_resolution_and_resume_rejection(self):
        contract = training_contract(parse_args(self.base_args()))
        scripts = source_hashes()
        saved = {"schema": "body_shaping_v1", "contract": contract,
                 "scripts": scripts, "data_hash": self.prepared.data_hash}
        for metadata in ({}, {"contract": {}}, saved):
            self.assertEqual(checkpoint_architecture(metadata), DEFAULT_ARCHITECTURE)
        legacy = copy.deepcopy(saved)
        del legacy["contract"]["architecture"]
        validate_resume(legacy, self.prepared, contract, scripts)
        sasa_contract = dict(contract, architecture=SASA_ARCHITECTURE)
        sasa = dict(saved, contract=sasa_contract, actual_architecture=SASA_ARCHITECTURE)
        self.assertEqual(checkpoint_architecture(sasa), SASA_ARCHITECTURE)
        validate_resume(sasa, self.prepared, sasa_contract, scripts)
        for checkpoint, expected in ((saved, sasa_contract), (sasa, contract)):
            with self.assertRaisesRegex(ValueError, "resume architecture mismatch"):
                validate_resume(checkpoint, self.prepared, expected, scripts)
        for value in ("future_flow", None, 1):
            for location in ("architecture", "actual_architecture", "contract"):
                metadata = {location: {"architecture": value} if location == "contract" else value}
                with self.subTest(value=value, location=location), self.assertRaisesRegex(ValueError, "unknown.*architecture"):
                    checkpoint_architecture(metadata)
        for field in ("architecture", "actual_architecture"):
            mismatch = dict(saved, **{field: SASA_ARCHITECTURE})
            with self.assertRaisesRegex(ValueError, "architecture metadata mismatch"):
                validate_resume(mismatch, self.prepared, contract, scripts)
        changed_source = dict(saved, scripts={**scripts, "body_shaping.py": "different"})
        with self.assertRaisesRegex(ValueError, "scripts mismatch"):
            validate_resume(changed_source, self.prepared, contract, scripts)

    def test_network_input_validation(self):
        model = BodyShapingUNet()
        image = torch.zeros(1, 3, SIZE, SIZE)
        skeleton = torch.zeros(1, 14, SIZE, SIZE)
        condition = torch.tensor([0])
        for inputs, message in (
            ((image[:, :, :-1], skeleton, condition), "image"),
            ((image, skeleton[:, :13], condition), "skeleton"),
            ((image.double(), skeleton, condition), "float32"),
            ((image, skeleton, condition.float()), "int64"),
            ((image, skeleton, condition[:, None]), "int64"),
            ((image, skeleton, torch.tensor([3])), "only 0, 1, 2"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                model(*inputs)

    def test_loss_and_pixel_weighted_metrics(self):
        target = torch.zeros(1, 2, 4, 4)
        target[:, 0] = 3
        target[:, 1] = 4
        zero = torch.zeros_like(target, requires_grad=True)
        loss, l1, gradient = supervised_loss(zero, target, 0.2)
        self.assertEqual(float(loss.detach()), 3.5)
        self.assertEqual(float(l1.detach()), 3.5)
        self.assertEqual(float(gradient.detach()), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(zero.grad).all())
        metrics = FlowMetrics(0.001)
        metrics.update(torch.zeros_like(target), target)
        metrics.update(torch.zeros(2, 2, 4, 4), torch.zeros(2, 2, 4, 4))
        actual = metrics.result()
        self.assertAlmostEqual(actual["EPE"], 5 / 3)
        self.assertAlmostEqual(actual["active_EPE"], 5)
        self.assertAlmostEqual(actual["identity_EPE"], 5 / 3)
        self.assertAlmostEqual(actual["identity_active_EPE"], 5)
        self.assertAlmostEqual(actual["selection_score"], 5 / 3 + 5)
        self.assertEqual(actual["active_pixels"], 16)
        self.assertEqual(actual["samples"], 3)
        metrics = FlowMetrics(0.001)
        metrics.update(target, target)
        self.assertEqual(metrics.result()["EPE"], 0)
        self.assertEqual(metrics.result()["gradient_error"], 0)
        metrics = FlowMetrics(0.001)
        metrics.update(torch.zeros_like(target), torch.zeros_like(target))
        self.assertIsNone(metrics.result()["active_EPE"])
        ramp = torch.arange(4).expand(1, 2, 4, 4).float()
        self.assertEqual(float(gradient_error(ramp, torch.zeros_like(ramp))), 0.5)
        bad = target.clone()
        bad[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            metrics.update(bad, target)

    def base_args(self):
        return ["--manifest", str(self.path), "--run-dir", str(RUNS / "unit_only"), "--device", "cpu"]

    def test_cli_normal_training_hard_gate_and_debug_label(self):
        normal = parse_args(self.base_args())
        self.assertEqual(normal.minimum_sources, 10000)
        self.assertEqual(normal.architecture, DEFAULT_ARCHITECTURE)
        self.assertFalse(training_contract(normal)["debug"])
        invalid = (["--minimum-sources", "1"], ["--max-steps", "0"], ["--workers", "-1"],
                   ["--device", "cuda"], ["--export-only"], ["--lr", "nan"], ["--architecture", "future_flow"])
        for extra in invalid:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(self.base_args() + extra)
        debug = parse_args(self.base_args() + ["--maxsteps", "2", "--minimum-sources", "1"])
        self.assertEqual(debug.max_steps, 2)
        self.assertTrue(training_contract(debug)["debug"])
        config = self.directory / "low_gate.json"
        config.write_text('{"minimum_sources": 1}', encoding="utf-8")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(self.base_args() + ["--config", str(config)])

    def test_sasa_formal_config_keeps_training_gates(self):
        config = ML / "config/body_shaping_v1/train-sasa-v2.json"
        fields = json.loads(config.read_text())
        self.assertNotIn("precision", fields)
        self.assertNotIn("device", fields)
        selected = parse_args(self.base_args() + ["--config", str(config)])
        legacy = parse_args(self.base_args())
        self.assertEqual((selected.architecture, selected.batch), (SASA_ARCHITECTURE, 4))
        self.assertEqual(selected.minimum_sources, MINIMUM_SOURCES)
        for key in ("epochs", "seed", "lr", "weight_decay", "gradient_weight", "active_threshold", "checkpoint_every"):
            self.assertEqual(getattr(selected, key), getattr(legacy, key), key)
        self.assertEqual(training_contract(selected)["architecture"], SASA_ARCHITECTURE)
        self.assertFalse(training_contract(selected)["debug"])
        invalid = self.directory / "unknown_architecture.json"
        invalid.write_text('{"architecture": "future_flow"}', encoding="utf-8")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(self.base_args() + ["--config", str(invalid)])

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
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.AdamW([parameter], lr=args.lr)
        for epoch, factor in ((29, 1), (30, 0.1), (59, 0.1), (60, 0.01)):
            with self.subTest(epoch=epoch):
                self.assertAlmostEqual(set_epoch_lr(optimizer, args.lr, epoch), args.lr * factor)
                self.assertAlmostEqual(optimizer.param_groups[0]["lr"], args.lr * factor)
        self.assertEqual(training_contract(args)["lr_schedule"], {"step_size": 30, "gamma": 0.1})
        extended = parse_args(self.base_args() + ["--epochs", "120"])
        self.assertEqual(training_contract(args), training_contract(extended))

    def test_run_refuses_overwrite_and_checkpoint_resume_contract(self):
        RUNS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit_", dir=RUNS) as directory:
            run = Path(directory) / "new"
            self.assertEqual(reserve_run(run, False), run)
            with self.assertRaises(FileExistsError):
                reserve_run(run, False)
            with self.assertRaisesRegex(ValueError, "checkpoint_last"):
                reserve_run(run, True)
            args = parse_args(self.base_args())
            checkpoint = {"schema": "body_shaping_v1", "data_hash": self.prepared.data_hash,
                          "contract": training_contract(args), "scripts": source_hashes(),
                          "progress": {"epoch": 2, "next_batch": 1, "global_step": 7, "best_val": 1.25},
                          "rng": rng_state(torch.device("cpu"))}
            atomic_checkpoint(run / "checkpoint_last.pt", checkpoint)
            loaded = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
            validate_resume(loaded, self.prepared, training_contract(args), source_hashes())
            self.assertEqual(loaded["progress"], checkpoint["progress"])
            self.assertEqual(reserve_run(run, True), run)
            self.assertFalse((run / "checkpoint_last.pt.tmp").exists())
            expected = (random.random(), np.random.rand(), torch.rand(1))
            restore_rng(loaded["rng"], torch.device("cpu"))
            actual = (random.random(), np.random.rand(), torch.rand(1))
            self.assertEqual(expected[:2], actual[:2])
            torch.testing.assert_close(expected[2], actual[2])
            for field in ("schema", "data_hash", "contract", "scripts"):
                changed = dict(loaded, **{field: "mismatch"})
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validate_resume(changed, self.prepared, training_contract(args), source_hashes())

            for key, value in (("precision", "bf16"), ("lr_schedule", {"step_size": 31, "gamma": 0.1}),
                               ("lr_schedule", {"step_size": 30, "gamma": 0.2})):
                changed = copy.deepcopy(loaded)
                changed["contract"][key] = value
                with self.subTest(contract_key=key, value=value), self.assertRaisesRegex(ValueError, "contract mismatch"):
                    validate_resume(changed, self.prepared, training_contract(args), source_hashes())

    def test_debug_scheduler_failure_and_exact_mid_epoch_resume(self):
        class TinyFlow(torch.nn.Module):
            # Exercise trainer state, without training the student network.
            architecture = DEFAULT_ARCHITECTURE

            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.tensor([0.02, -0.03]))

            def forward(self, image, skeleton, condition):
                return (self.bias[None, :, None, None] * (condition[:, None, None, None] + 1)).expand(
                    image.shape[0], 2, SIZE, SIZE)

        RUNS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit_scheduler_", dir=RUNS) as directory:
            parent = Path(directory)

            def args(name, limit, resume=False, epochs=1):
                extra = ["--run-dir", str(parent / name), "--epochs", str(epochs), "--workers", "0", "--batch", "1",
                         "--max-steps", str(limit), "--minimum-sources", "1", "--checkpoint-every", "1"]
                return parse_args(self.base_args() + extra + (["--resume"] if resume else []))

            with mock.patch("train_body_shaping.build_body_shaping", side_effect=lambda architecture: TinyFlow()), redirect_stdout(io.StringIO()):
                train(args("reference", 3))
                train(args("resumed", 1))
                partial = torch.load(parent / "resumed/checkpoint_last.pt", weights_only=False)
                self.assertEqual(partial["progress"]["next_batch"], 1)
                self.assertEqual(partial["progress"]["epoch"], 0)
                train(args("resumed", 3, resume=True))
            reference = torch.load(parent / "reference/checkpoint_last.pt", weights_only=False)
            resumed = torch.load(parent / "resumed/checkpoint_last.pt", weights_only=False)
            self.assertEqual(reference["progress"], resumed["progress"])
            self.assertEqual(resumed["progress"]["epoch"], 1)
            self.assertEqual(resumed["progress"]["global_step"], 3)
            torch.testing.assert_close(reference["model"]["bias"], resumed["model"]["bias"], rtol=0, atol=0)
            self.assertEqual(len(list((parent / "resumed/attempts").iterdir())), 2)
            status = json.loads((parent / "resumed/status.json").read_text())
            self.assertEqual(status["status"], "debug_complete")
            self.assertEqual(status["exit_code"], 0)
            records = [json.loads(line) for line in (parent / "resumed/metrics.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["debug"] for row in records))
            self.assertEqual([row["step"] for row in records if row["event"] == "train_step"], [1, 2, 3])
            self.assertTrue(all(row["lr"] == args("unused", 3).lr for row in records if row["event"] == "train_step"))
            self.assertEqual(resumed["contract"]["precision"], "fp32")
            metadata = json.loads(next((parent / "resumed/attempts").iterdir()).joinpath("metadata.json").read_text())
            self.assertEqual(metadata["contract"], resumed["contract"])
            self.assertIn("cuda_visible_devices", metadata)
            initial = copy.deepcopy(partial)
            initial["model"] = TinyFlow().state_dict()
            initial["optimizer"] = torch.optim.AdamW(TinyFlow().parameters(), lr=args("unused", 3).lr,
                                                     weight_decay=args("unused", 3).weight_decay).state_dict()
            initial["progress"] = {"epoch": 30, "next_batch": 0, "global_step": 0, "best_val": None}
            for name in ("epoch30_reference", "epoch30_resumed"):
                reserve_run(parent / name, False)
                atomic_checkpoint(parent / name / "checkpoint_last.pt", initial)
            with mock.patch("train_body_shaping.build_body_shaping", side_effect=lambda architecture: TinyFlow()), redirect_stdout(io.StringIO()):
                train(args("epoch30_reference", 3, resume=True, epochs=31))
                train(args("epoch30_resumed", 1, resume=True, epochs=31))
                mid = torch.load(parent / "epoch30_resumed/checkpoint_last.pt", weights_only=False)
                self.assertEqual((mid["progress"]["epoch"], mid["progress"]["next_batch"]), (30, 1))
                mid["optimizer"]["param_groups"][0]["lr"] = 7.0
                atomic_checkpoint(parent / "epoch30_resumed/checkpoint_last.pt", mid)
                train(args("epoch30_resumed", 3, resume=True, epochs=62))
            full = torch.load(parent / "epoch30_reference/checkpoint_last.pt", weights_only=False)
            split = torch.load(parent / "epoch30_resumed/checkpoint_last.pt", weights_only=False)
            self.assertEqual(full["progress"], split["progress"])
            torch.testing.assert_close(full["model"]["bias"], split["model"]["bias"], rtol=0, atol=0)
            torch.testing.assert_close(full["optimizer"]["state"][0]["exp_avg"],
                                       split["optimizer"]["state"][0]["exp_avg"], rtol=0, atol=0)
            rows = [json.loads(line) for line in (parent / "epoch30_resumed/metrics.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["lr"] == args("unused", 3).lr * 0.1 for row in rows if row["event"] == "train_step"))
            calls = 0
            original = TinyFlow.forward

            def fail_second(model, *inputs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("synthetic interruption")
                return original(model, *inputs)

            with mock.patch("train_body_shaping.build_body_shaping", side_effect=lambda architecture: TinyFlow()), \
                    mock.patch.object(TinyFlow, "forward", fail_second), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    train(args("failed", 3))
            self.assertFalse((parent / "failed/.training.lock").exists())
            status = json.loads((parent / "failed/status.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["exit_code"], 1)
            failed = torch.load(parent / "failed/checkpoint_last.pt", weights_only=False)
            self.assertEqual(failed["progress"]["global_step"], 1)
            with mock.patch("train_body_shaping.build_body_shaping", side_effect=lambda architecture: TinyFlow()), redirect_stdout(io.StringIO()):
                train(args("failed", 3, resume=True))
            recovered = torch.load(parent / "failed/checkpoint_last.pt", weights_only=False)
            torch.testing.assert_close(reference["model"]["bias"], recovered["model"]["bias"], rtol=0, atol=0)

    def test_both_architectures_save_resume_and_export_own_best(self):
        class TinyFlow(torch.nn.Module):
            def __init__(self, architecture):
                super().__init__()
                self.architecture = architecture
                self.bias = torch.nn.Parameter(torch.tensor([0.02, -0.03]))

            def forward(self, image, skeleton, condition):
                return (self.bias[None, :, None, None] * (condition[:, None, None, None] + 1)).expand(
                    image.shape[0], 2, SIZE, SIZE)

        RUNS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit_architecture_", dir=RUNS) as directory:
            for architecture in (DEFAULT_ARCHITECTURE, SASA_ARCHITECTURE):
                with self.subTest(architecture=architecture):
                    run = Path(directory) / architecture

                    def args(limit, *extra):
                        return parse_args(self.base_args() + ["--run-dir", str(run), "--architecture", architecture,
                            "--epochs", "1", "--workers", "0", "--batch", "1", "--max-steps", str(limit),
                            "--minimum-sources", "1", "--checkpoint-every", "1", *extra])

                    def export_best(model, path):
                        best = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
                        self.assertEqual(model.architecture, checkpoint_architecture(best))
                        self.assertEqual(path.parent, run / "exports")
                        torch.testing.assert_close(model.bias, best["model"]["bias"], rtol=0, atol=0)
                        return {"validated": True, "actual_architecture": model.architecture}

                    with mock.patch("train_body_shaping.build_body_shaping", side_effect=TinyFlow) as builder, \
                            mock.patch("train_body_shaping.export_onnx", side_effect=export_best) as exporter, \
                            redirect_stdout(io.StringIO()):
                        train(args(1, "--export"))
                        train(args(2, "--resume"))
                        last = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
                        best = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
                        best["model"]["bias"] = torch.tensor([0.125, -0.25])
                        atomic_checkpoint(run / "checkpoint_best.pt", best)
                        train(args(2, "--resume", "--export-only"))
                    self.assertEqual(builder.call_args_list, [mock.call(architecture)] * 5)
                    self.assertEqual(exporter.call_count, 2)
                    self.assertEqual(last["progress"]["global_step"], 2)
                    self.assertTrue(last["contract"]["debug"])
                    self.assertEqual(last["actual_architecture"], architecture)
                    self.assertEqual(last["contract"]["architecture"], architecture)
                    self.assertEqual(last["scripts"], source_hashes(architecture))
                    self.assertEqual(last["config_sha256"], hashlib.sha256(args(2).config.read_bytes()).hexdigest())
                    for attempt in (run / "attempts").iterdir():
                        metadata = json.loads((attempt / "metadata.json").read_text())
                        self.assertEqual(metadata["actual_architecture"], architecture)
                        self.assertEqual(metadata["config_sha256"], last["config_sha256"])
                        for name, sha256 in last["scripts"].items():
                            self.assertEqual(hashlib.sha256((attempt / name).read_bytes()).hexdigest(), sha256)
                    after_export = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
                    self.assertEqual(after_export["progress"], last["progress"])
                    torch.testing.assert_close(after_export["model"]["bias"], last["model"]["bias"], rtol=0, atol=0)
                    other = SASA_ARCHITECTURE if architecture == DEFAULT_ARCHITECTURE else DEFAULT_ARCHITECTURE
                    with mock.patch("train_body_shaping.build_body_shaping") as rejected_builder, \
                            redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "resume architecture mismatch"):
                        train(parse_args(self.base_args() + ["--run-dir", str(run), "--architecture", other,
                            "--resume", "--max-steps", "3", "--minimum-sources", "1", "--batch", "1"]))
                    rejected_builder.assert_not_called()
                    self.assertFalse((run / ".training.lock").exists())

    @unittest.skipUnless(os.environ.get("BODY_SHAPING_BF16_SELF_CHECK") == "1", "explicit synthetic A4000 check only")
    def test_synthetic_real_student_cuda_bf16(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU-74e85e08-6cf7-5998-be2a-c49682fe4a26")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        validate_precision(device, "bf16")
        RUNS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="synthetic_bf16_", dir=RUNS) as directory:
            run = Path(directory) / "debug"
            args = parse_args(self.base_args() + ["--run-dir", str(run), "--device", "cuda:0", "--precision", "bf16",
                              "--epochs", "1", "--batch", "1", "--workers", "0", "--max-steps", "1", "--minimum-sources", "1"])
            observed = []
            original = BodyShapingUNet.forward

            def forward(model, *inputs):
                output = original(model, *inputs)
                observed.append((model.training, torch.is_autocast_enabled("cuda"), output.dtype))
                return output

            def loss(prediction, target, weight):
                self.assertFalse(torch.is_autocast_enabled("cuda"))
                self.assertEqual(prediction.dtype, torch.float32)
                return supervised_loss(prediction, target, weight)

            with mock.patch.object(BodyShapingUNet, "forward", forward), \
                    mock.patch("train_body_shaping.supervised_loss", side_effect=loss), redirect_stdout(io.StringIO()):
                train(args)
            self.assertEqual(observed, [(True, True, torch.bfloat16), (False, False, torch.float32)])
            saved = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
            self.assertTrue(saved["contract"]["debug"])
            self.assertEqual(saved["contract"]["precision"], "bf16")
            self.assertTrue(all(value.dtype == torch.float32 for value in saved["model"].values()))
            self.assertTrue(all(value.dtype == torch.float32 for state in saved["optimizer"]["state"].values()
                                for value in state.values() if isinstance(value, torch.Tensor)))

    def test_sasa_cpu_onnx_abi_and_parity(self):
        import onnx

        RUNS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit_sasa_export_", dir=RUNS) as directory:
            torch.random.default_generator.manual_seed(71)
            model = build_body_shaping(SASA_ARCHITECTURE).eval()
            with torch.no_grad():
                model.attention.gamma.fill_(0.01)
            path = Path(directory) / "sasa.onnx"
            report = export_onnx(model, path)
            self.assertEqual(report["actual_architecture"], SASA_ARCHITECTURE)
            self.assertEqual(report["tolerance"], 1e-4)
            self.assertTrue(all(row["max_abs_error"] <= 1e-4 for row in report["checks"]))
            self.assertEqual({row["batch"] for row in report["checks"]}, {1, 2})
            graph = onnx.load(str(path))
            dims = graph.graph.output[0].type.tensor_type.shape.dim
            self.assertEqual(dims[0].dim_param, "batch")
            self.assertEqual([dim.dim_value for dim in dims[1:]], [2, SIZE, SIZE])
            self.assertEqual(json.loads(path.with_suffix(".json").read_text()), report)

    def test_cpu_onnx_abi_and_parity(self):
        RUNS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit_export_", dir=RUNS) as directory:
            path = Path(directory) / "candidate.onnx"
            model = BodyShapingUNet().eval()
            report = export_onnx(model, path)
            self.assertTrue(report["validated"])
            self.assertEqual(report["actual_architecture"], DEFAULT_ARCHITECTURE)
            self.assertTrue(path.is_file())
            self.assertEqual({row["batch"] for row in report["checks"]}, {1, 2})
            self.assertTrue(all(row["max_abs_error"] <= 1e-4 for row in report["checks"]))
            with self.assertRaises(FileExistsError):
                export_onnx(model, path)
            import onnxruntime as ort
            original = ort.InferenceSession

            def wrong_session(*args, **kwargs):
                session = original(*args, **kwargs)
                wrapper = mock.Mock()
                wrapper.run.side_effect = lambda *a, **kw: [session.run(*a, **kw)[0] + np.float32(0.01)]
                return wrapper

            rejected = Path(directory) / "rejected.onnx"
            with mock.patch.object(ort, "InferenceSession", side_effect=wrong_session):
                with self.assertRaisesRegex(ValueError, "exceeds 1e-4"):
                    export_onnx(model, rejected)
            self.assertFalse(rejected.exists())
            self.assertFalse(rejected.with_suffix(".json").exists())
            self.assertFalse(rejected.with_name("rejected.unverified.onnx").exists())


if __name__ == "__main__":
    unittest.main()
