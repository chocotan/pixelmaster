"""Bounded CPU checks: real CNN gradients, strict data, exact Tiny resume/ONNX.

CUDA must be hidden by caller. torch/ORT use <=2 threads, workers=0. Synthetic
fixtures, selfcheck runs and receipts stay inside ml/, never a private teacher.
"""
from __future__ import annotations

import copy
from contextlib import redirect_stdout, redirect_stderr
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
from torch import nn

from body_condition import (ARCHITECTURE, SPATIAL_ARCHITECTURE, BodyConditionNet, BodyConditionSpatialNet,
                            build_body_condition, condition_architecture, raw_class, body_condition)
import train_body_condition as trainer

ML, RUNS = trainer.ML, trainer.RUNS
QA = ML / "qa/body_condition_v1/trainer_cpu"
torch.set_num_threads(2)
if torch.get_num_interop_threads() > 2:
    torch.set_num_interop_threads(1)


class Tiny(nn.Module):
    """TEST ONLY: dropout makes RNG restoration observable; not a student weight."""
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(.3)
        self.head = nn.Linear(3, 2)

    def forward(self, image):
        return self.head(self.dropout(image.mean((2, 3)))).float()


class ConditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        QA.mkdir(parents=True, exist_ok=True)
        RUNS.mkdir(parents=True, exist_ok=True)
        cls.directory = Path(tempfile.mkdtemp(prefix="synthetic_", dir=QA))
        cls.sample = {"image": np.full((3, 96, 96), .25, np.float32), "logits": np.array([1, -1], np.float32)}
        cls.manifest = {"schema": "body_condition_v1", "items": []}
        for index, split in enumerate(("train", "train", "train", "val", "test")):
            filename = f"sample_{index}.npz"
            sample = {"image": np.full((3, 96, 96), .1*(index+1), np.float32),
                      "logits": np.array([2, -2] if index % 2 == 0 else [-2, 2], np.float32)}
            np.savez_compressed(cls.directory/filename, **sample)
            cls.manifest["items"].append({"id": str(index), "source_id": f"source_{index}",
                                         "group_id": f"person_{index}", "split": split, "path": filename})
        cls.path = cls.directory/"manifest.json"
        cls.path.write_text(json.dumps(cls.manifest))
        cls.prepared = trainer.load_manifest(cls.path, 1)

    def variant(self, manifest):
        path = self.directory/"variant.json"
        path.write_text(json.dumps(manifest))
        return path

    def args(self, run, *extra):
        return trainer.parse_args(["--manifest", str(self.path), "--run-dir", str(run), "--device", "cpu",
            "--epochs", "2", "--batch", "2", "--minimum-sources", "1", "--maxsteps", "4",
            "--checkpoint-every", "1", *extra])

    def new_run(self, suffix):
        # Reserve through trainer, so the normal new-run collision protection is exercised.
        return RUNS/("selfcheck_"+self.directory.name+"_"+suffix)

    def test_dataset_freezes_bytes_paths_and_true_source_count(self):
        dataset = trainer.BodyConditionDataset(self.prepared, "train")
        self.assertEqual(len(dataset), 3)
        self.assertEqual(set(dataset[0]), {"image", "logits"})
        self.assertEqual(dataset[0]["image"].dtype, torch.float32)
        row = dataset.records[0]
        content = row.path.read_bytes()
        try:
            row.path.write_bytes(content+b"changed")
            with self.assertRaisesRegex(ValueError, "changed after preflight"):
                dataset[0]
        finally:
            row.path.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "sources 3 < minimum_sources 10000"):
            trainer.load_manifest(self.path)
        multi_face = copy.deepcopy(self.manifest)
        for row in multi_face["items"][:3]:
            row.update(source_id="one_original_photo", group_id="one_person")
        with self.assertRaisesRegex(ValueError, "sources 1 < minimum_sources 2"):
            trainer.load_manifest(self.variant(multi_face), 2)
        for value in (0, -1, True):
            with self.assertRaises(ValueError):
                trainer.load_manifest(self.path, value)
        with self.assertRaisesRegex(ValueError, "inside ml"):
            trainer.ml_path(ML.parent/"invalid.npz")
        with self.assertRaises(ValueError):
            trainer.reserve_run(ML/"runs/body_shaping_v1/no_touch", False)

    def test_strict_manifest_and_split_isolation(self):
        variants = []
        for key in ("source_id", "group_id"):
            value = copy.deepcopy(self.manifest)
            value["items"][3][key] = value["items"][0][key]
            variants.append(value)
        for key, replacement in (("id", "1"), ("split", "unknown"), ("source_id", ""),
                                 ("path", "sample_1.npz"), ("path", str(ML.parent/"escape.npz"))):
            value = copy.deepcopy(self.manifest)
            value["items"][0][key] = replacement
            variants.append(value)
        value = copy.deepcopy(self.manifest)
        value["items"] = [r for r in value["items"] if r["split"] != "val"]
        variants.append(value)
        for value in ({"schema": "old", "items": []}, {**self.manifest, "extra": 1},
                      {"schema": "body_condition_v1", "items": []}):
            variants.append(value)
        value = copy.deepcopy(self.manifest)
        value["items"][0]["unexpected"] = 1
        variants.append(value)
        for index, value in enumerate(variants):
            with self.subTest(index=index), self.assertRaises(ValueError):
                trainer.load_manifest(self.variant(value), 1)

    def test_strict_npz_dtype_shape_finite_range_and_keys(self):
        variants = []
        for key in ("image", "logits"):
            variants.append(dict(self.sample, **{key: self.sample[key].astype(np.float64)}))
            variants.append(dict(self.sample, **{key: self.sample[key][..., :-1]}))
            for bad in (np.nan, np.inf, -np.inf):
                value = self.sample[key].copy()
                value.flat[0] = bad
                variants.append(dict(self.sample, **{key: value}))
        for bad in (-.01, 1.01):
            variants.append(dict(self.sample, image=np.full((3, 96, 96), bad, np.float32)))
        variants += [{"image": self.sample["image"]}, {**self.sample, "extra": np.zeros(1)}]
        buffer = io.BytesIO()
        np.save(buffer, self.sample["image"])
        with self.assertRaisesRegex(ValueError, "NPZ archive"):
            trainer.read_sample(buffer.getvalue(), self.directory/"bad.npz")
        for index, value in enumerate(variants):
            buffer = io.BytesIO()
            np.savez(buffer, **value)
            with self.subTest(index=index), self.assertRaises(ValueError):
                trainer.read_sample(buffer.getvalue(), self.directory/"bad.npz")

    def test_real_cnn_forward_backward_and_fresh_weights(self):
        torch.random.default_generator.manual_seed(7)
        model = BodyConditionNet()
        self.assertLess(sum(p.numel() for p in model.parameters()), 1_000_000)
        self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in model.modules()), 4)
        image = torch.rand(2, 3, 96, 96, requires_grad=True)
        logits = model(image)
        self.assertEqual((logits.dtype, logits.shape), (torch.float32, (2, 2)))
        loss, _, _ = trainer.distillation_loss(logits, torch.tensor([[3., -2.], [-1., 4.]]))
        loss.backward()
        self.assertGreater(float(image.grad.abs().sum()), 0)
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertFalse(torch.equal(model.classifier.weight, BodyConditionNet().classifier.weight))
        for bad in (torch.zeros(0, 3, 96, 96), image[:, :, :-1].detach(), image.detach().double(),
                    torch.full_like(image, float("nan")), torch.full_like(image, 1.1)):
            with self.assertRaises(ValueError):
                model(bad)

    def test_spatial_shapes_parameters_gradients_and_no_pooling(self):
        from torchvision import models
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        with mock.patch.object(models, "shufflenet_v2_x1_0", wraps=models.shufflenet_v2_x1_0) as factory:
            model = build_body_condition(SPATIAL_ARCHITECTURE)
        factory.assert_called_once_with(weights=None)
        self.assertIsInstance(model, BodyConditionSpatialNet)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 845286)
        convolutions = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        self.assertEqual(len(convolutions), 56)
        self.assertEqual(sum(m.groups == m.in_channels and m.kernel_size == (3, 3) for m in convolutions), 19)
        self.assertEqual(sum(m.groups == 1 for m in convolutions), 37)
        self.assertFalse(any(isinstance(m, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)) for m in model.modules()))
        expected = {"conv1": (2, 24, 48, 48)}
        for stage, repeats, channels, size in ((2, 4, 116, 24), (3, 8, 232, 12), (4, 4, 464, 6)):
            expected.update({f"stage{stage}.{i}": (2, channels, size, size) for i in range(repeats)})
            expected[f"stage{stage}"] = (2, channels, size, size)
        expected.update(reduce=(2, 128, 6, 6), classifier=(2, 2))
        shapes, handles = {}, []
        for name, module in model.named_modules():
            if name in expected:
                handles.append(module.register_forward_hook(
                    lambda module, args, output, name=name: shapes.__setitem__(name, tuple(output.shape))))
        image = torch.rand(2, 3, 96, 96, requires_grad=True)
        try:
            logits = model.train()(image)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(shapes, expected)
        self.assertEqual(logits.dtype, torch.float32)
        loss, _, _ = trainer.distillation_loss(logits, torch.tensor([[3., -2.], [-1., 4.]]))
        loss.backward()
        self.assertGreater(float(image.grad.abs().sum()), 0)
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        with torch.no_grad():
            self.assertEqual(model.eval()(image.detach()).shape, (2, 2))
        for bad in (torch.zeros(0, 3, 96, 96), image[:, :, :-1].detach(), image.detach().double(),
                    torch.full_like(image, float("nan")), torch.full_like(image, -.1)):
            with self.assertRaises(ValueError):
                model(bad)
        fused = copy.deepcopy(model).eval()
        for module in list(fused.modules()):
            if isinstance(module, nn.Sequential):
                for i in range(len(module) - 1):
                    if isinstance(module[i], nn.Conv2d) and isinstance(module[i+1], nn.BatchNorm2d):
                        module[i], module[i+1] = fuse_conv_bn_eval(module[i], module[i+1]), nn.Identity()
        self.assertEqual(sum(p.numel() for p in fused.parameters()), 838092)
        with torch.no_grad():
            torch.testing.assert_close(fused(image.detach()), model(image.detach()), rtol=1e-4, atol=1e-6)
            graph = str(torch.jit.trace(model, image.detach()).inlined_graph)
        for operation in ("aten::max_pool", "aten::avg_pool", "aten::adaptive_avg_pool", "aten::mean"):
            self.assertNotIn(operation, graph)

    def test_spatial_branch_order_and_concat_then_group2_shuffle(self):
        import torchvision.models.shufflenetv2 as backbone

        model = build_body_condition(SPATIAL_ARCHITECTURE).eval()
        self.assertEqual([len(model.stage2), len(model.stage3), len(model.stage4)], [4, 8, 4])
        with torch.no_grad():
            for stage, inputs, size in ((model.stage2, 24, 24), (model.stage3, 116, 12), (model.stage4, 232, 6)):
                for block, channels, side in ((stage[0], inputs, size * 2), (stage[1], stage[0].branch2[5].out_channels * 2, size)):
                    image = torch.rand(2, channels, side, side)
                    self.assertEqual([type(m) for m in block.branch2], [nn.Conv2d, nn.BatchNorm2d, nn.ReLU,
                        nn.Conv2d, nn.BatchNorm2d, nn.Conv2d, nn.BatchNorm2d, nn.ReLU])
                    if block.stride == 2:
                        self.assertEqual([type(m) for m in block.branch1], [nn.Conv2d, nn.BatchNorm2d,
                            nn.Conv2d, nn.BatchNorm2d, nn.ReLU])
                        self.assertEqual(block.branch1[0].stride, (2, 2))
                        concat = torch.cat((block.branch1(image), block.branch2(image)), 1)
                    else:
                        self.assertEqual(block.stride, 1)
                        self.assertEqual(len(block.branch1), 0)
                        identity, branch = image.chunk(2, 1)
                        concat = torch.cat((identity, block.branch2(branch)), 1)
                    self.assertEqual(block.branch2[3].stride, (block.stride, block.stride))
                    with mock.patch.object(backbone, "channel_shuffle", wraps=backbone.channel_shuffle) as shuffle:
                        actual = block(image)
                    self.assertEqual(shuffle.call_count, 1)
                    torch.testing.assert_close(shuffle.call_args.args[0], concat, rtol=0, atol=0)
                    self.assertEqual(shuffle.call_args.args[1], 2)
                    order = torch.arange(concat.shape[1]).reshape(2, -1).T.flatten()
                    torch.testing.assert_close(actual, concat[:, order], rtol=0, atol=0)

    def test_architecture_metadata_v1_defaults_strict_unknown_and_resume(self):
        for metadata in ({}, {"contract": {}}, {"architecture": ARCHITECTURE},
                         {"contract": {"architecture": ARCHITECTURE}}):
            self.assertEqual(condition_architecture(metadata), ARCHITECTURE)
            self.assertIsInstance(build_body_condition(condition_architecture(metadata)), BodyConditionNet)
        self.assertEqual(condition_architecture({"contract": {"architecture": SPATIAL_ARCHITECTURE}}), SPATIAL_ARCHITECTURE)
        for bad in (None, "", "v1", "unknown", [], {}):
            with self.subTest(architecture=bad), self.assertRaisesRegex(ValueError, "unknown condition architecture"):
                build_body_condition(bad)
        for metadata in ({"contract": None}, {"architecture": ARCHITECTURE,
                         "contract": {"architecture": SPATIAL_ARCHITECTURE}}):
            with self.assertRaises(ValueError):
                condition_architecture(metadata)
        original = BodyConditionNet().eval()
        restored = build_body_condition(condition_architecture({})).eval()
        restored.load_state_dict(original.state_dict(), strict=True)
        image = torch.rand(2, 3, 96, 96)
        with torch.no_grad():
            torch.testing.assert_close(restored(image), original(image), rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in restored.parameters()), 219482)
        args = self.args(self.new_run("architecture"))
        self.assertEqual(args.architecture, ARCHITECTURE)
        scripts, contract = trainer.source_hashes(), trainer.training_contract(args)
        checkpoint = {"schema": trainer.SCHEMA, "data_hash": self.prepared.data_hash,
                      "contract": dict(contract), "scripts": scripts,
                      "progress": {"epoch": 0, "next_batch": 0, "global_step": 0}}
        del checkpoint["contract"]["architecture"]
        trainer.validate_resume(checkpoint, self.prepared, contract, scripts)
        v2_args = self.args(self.new_run("architecture_v2"), "--config",
                            str(ML / "config/body_condition_v1/train-shufflenet-spatial-v2.json"))
        self.assertEqual(v2_args.architecture, SPATIAL_ARCHITECTURE)
        v2_contract = trainer.training_contract(v2_args)
        self.assertEqual(len(v2_contract["backbone"]["shufflenetv2_source_sha256"]), 64)
        for saved, expected in ((checkpoint, v2_contract),
                                (dict(checkpoint, contract=v2_contract), contract)):
            with self.assertRaisesRegex(ValueError, "resume architecture mismatch"):
                trainer.validate_resume(saved, self.prepared, expected, scripts)
        bad_config = self.directory / "unknown_architecture.json"
        bad_config.write_text(json.dumps({"architecture": "unrecognized"}))
        with self.assertRaisesRegex(ValueError, "unknown condition architecture"):
            self.args(self.new_run("unknown_architecture"), "--config", str(bad_config))
        with self.assertRaisesRegex(ValueError, "architecture mismatch"):
            trainer.export_onnx(original, self.directory / "never.onnx",
                                provenance={"architecture": SPATIAL_ARCHITECTURE})

    def test_spatial_trainer_resume_and_cpu_export_builder_dispatch(self):
        run = self.new_run("spatial_dispatch")
        config = str(ML / "config/body_condition_v1/train-shufflenet-spatial-v2.json")
        transcript = io.StringIO()
        with mock.patch.object(trainer, "build_body_condition", wraps=build_body_condition) as factory, \
             mock.patch.object(trainer, "export_onnx", return_value={"export_mocked": True}) as export, \
             mock.patch.object(torch.cuda, "set_device", side_effect=AssertionError("CUDA touched")), \
             redirect_stdout(transcript):
            trainer.train(self.args(run, "--config", config, "--maxsteps", "1"))
            trainer.train(self.args(run, "--config", config, "--resume", "--maxsteps", "2"))
            before = (run / "checkpoint_last.pt").read_bytes()
            trainer.train(self.args(run, "--config", config, "--resume", "--maxsteps", "2", "--export-only"))
        self.assertEqual((run / "checkpoint_last.pt").read_bytes(), before)
        self.assertEqual([call.args for call in factory.call_args_list], [(SPATIAL_ARCHITECTURE,)] * 4)
        export.assert_called_once()
        self.assertIsInstance(export.call_args.args[0], BodyConditionSpatialNet)
        provenance = export.call_args.kwargs["provenance"]
        self.assertEqual(condition_architecture(provenance), SPATIAL_ARCHITECTURE)
        self.assertEqual(provenance["scripts"], trainer.source_hashes())
        self.assertEqual(provenance["contract"]["config_sha256"], trainer.digest(Path(config).read_bytes()))
        for metadata_path in (run / "attempts").glob("*/metadata.json"):
            metadata = json.loads(metadata_path.read_bytes())
            self.assertEqual(condition_architecture(metadata), SPATIAL_ARCHITECTURE)
            self.assertEqual(metadata["parameters"], 845286)
            self.assertIn("torchvision", metadata["dependencies"])
        (self.directory / "spatial_dispatch.log").write_text(transcript.getvalue())

    def test_numeric_mapping_fixed_fp32_loss_and_metrics(self):
        teacher = torch.tensor([[0., 0.], [-1., 4.], [3., -1.], [1., 1.]])
        student = torch.tensor([[0., 0.], [5., 1.], [3., -1.], [0., 1.]], requires_grad=True)
        self.assertEqual(raw_class(teacher).tolist(), [0, 1, 0, 0])
        self.assertEqual(body_condition(teacher).tolist(), [1, 0, 1, 1])
        loss, ce, kl = trainer.distillation_loss(student, teacher)
        self.assertEqual(loss.dtype, torch.float32)
        expected_kl = (torch.softmax(teacher/2, 1) *
                       (torch.log_softmax(teacher/2, 1)-torch.log_softmax(student/2, 1))).sum(1).mean()
        torch.testing.assert_close(kl, expected_kl)
        torch.testing.assert_close(loss, ce+4*expected_kl)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        metrics = trainer.ConditionMetrics()
        metrics.update(student[:1].detach(), teacher[:1])
        metrics.update(student[1:].detach(), teacher[1:])
        result = metrics.result()
        self.assertEqual(result["Agreement"], .5)
        np.testing.assert_allclose(result["perClassRecall"], [2/3, 0], atol=1e-7)
        self.assertEqual(result["teacherStrongMargin"], {"threshold": 2., "samples": 2, "Agreement": .5})
        self.assertAlmostEqual(result["softKL"], float(kl.detach()), places=6)
        for bad in (torch.zeros(2, 3), torch.full((2, 2), float("nan"))):
            with self.assertRaises(ValueError):
                trainer.distillation_loss(bad, torch.zeros(2, 2))

    def test_cli_debug_precision_and_contract_rejection(self):
        run = self.new_run("cli")
        args = self.args(run)
        scripts, contract = trainer.source_hashes(), trainer.training_contract(args)
        checkpoint = {"schema": trainer.SCHEMA, "data_hash": self.prepared.data_hash,
                      "contract": contract, "scripts": scripts,
                      "progress": {"epoch": 0, "next_batch": 0, "global_step": 0}}
        trainer.validate_resume(checkpoint, self.prepared, contract, scripts)
        for key in ("schema", "data_hash", "contract", "scripts", "progress"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                trainer.validate_resume(dict(checkpoint, **{key: {}}), self.prepared, contract, scripts)
        with redirect_stderr(io.StringIO()):
            for extra in (("--device", "cuda"), ("--precision", "bf16"), ("--workers", "1"),
                          ("--batch", "0"), ("--export-only",)):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    self.args(run, *extra)
            with self.assertRaises(SystemExit):
                trainer.parse_args(["--manifest", str(self.path), "--run-dir", str(run), "--device", "cpu", "--minimum-sources", "1"])
        optimizer = torch.optim.AdamW(Tiny().parameters(), lr=3e-4)
        self.assertEqual(trainer.set_epoch_lr(optimizer, 3e-4, 29), 3e-4)
        self.assertAlmostEqual(trainer.set_epoch_lr(optimizer, 3e-4, 30), 3e-5)
        random.seed(71)
        np.random.seed(71)
        state = trainer.rng_state(torch.device("cpu"))
        draws = (random.random(), np.random.random(), torch.rand(3))
        trainer.restore_rng(state, torch.device("cpu"))
        self.assertEqual((random.random(), np.random.random()), draws[:2])
        torch.testing.assert_close(torch.rand(3), draws[2], rtol=0, atol=0)

    def test_tiny_exact_mid_epoch_resume_and_cpu_export_dispatch(self):
        full, partial = self.new_run("full"), self.new_run("resumed")
        transcript = io.StringIO()
        receipt = {"status": "running", "device": "cpu", "threads": 2, "test_only_tiny": True,
                   "scripts": trainer.source_hashes(), "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        try:
            with mock.patch.object(trainer, "build_body_condition", side_effect=lambda architecture: Tiny()), \
                 mock.patch.object(trainer, "condition_architecture", return_value="TEST_ONLY_TINY_DROPOUT"), \
                 mock.patch.object(trainer, "export_onnx", return_value={"export_mocked": True}) as export, \
                 redirect_stdout(transcript):
                trainer.train(self.args(full))
                trainer.train(self.args(partial, "--maxsteps", "1"))
                first = torch.load(partial/"checkpoint_last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(first["progress"]["next_batch"], 1)
                self.assertEqual(first["progress"]["epoch"], 0)
                before = (partial/"checkpoint_last.pt").read_bytes()
                with mock.patch.object(trainer, "distillation_loss", side_effect=ValueError("injected unsafe step")):
                    with self.assertRaisesRegex(ValueError, "injected unsafe step"):
                        trainer.train(self.args(partial, "--resume"))
                self.assertEqual((partial/"checkpoint_last.pt").read_bytes(), before)
                trainer.train(self.args(partial, "--resume"))
                a = torch.load(full/"checkpoint_last.pt", map_location="cpu", weights_only=False)
                b = torch.load(partial/"checkpoint_last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(a["progress"], b["progress"])
                for key in a["model"]:
                    torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
                torch.testing.assert_close(a["rng"]["torch"], b["rng"]["torch"], rtol=0, atol=0)
                self.assertEqual(a["rng"]["python"], b["rng"]["python"])
                np.testing.assert_array_equal(a["rng"]["numpy"][1], b["rng"]["numpy"][1])
                for state_id in a["optimizer"]["state"]:
                    for key, value in a["optimizer"]["state"][state_id].items():
                        torch.testing.assert_close(value, b["optimizer"]["state"][state_id][key], rtol=0, atol=0)
                before = (partial/"checkpoint_last.pt").read_bytes()
                trainer.train(self.args(partial, "--resume", "--export-only"))
                self.assertEqual(before, (partial/"checkpoint_last.pt").read_bytes())
                # Simulate only a saved CUDA contract; no GPU or CUDA tensors are created.
                cpu_export = trainer.reserve_run(self.new_run("saved_cuda_contract_cpu_export"), False)
                for name in ("checkpoint_last.pt", "checkpoint_best.pt"):
                    saved = torch.load(partial/name, map_location="cpu", weights_only=False)
                    saved["contract"].update(device="cuda:0", precision="bf16")
                    trainer.atomic_checkpoint(cpu_export/name, saved)
                saved_bytes = (cpu_export/"checkpoint_last.pt").read_bytes()
                with mock.patch.object(torch.cuda, "set_device", side_effect=AssertionError("CUDA touched")):
                    trainer.train(self.args(cpu_export, "--resume", "--export-only"))
                self.assertEqual(saved_bytes, (cpu_export/"checkpoint_last.pt").read_bytes())
            self.assertEqual(export.call_count, 2)
            report = {"export_mocked": True, "provenance": export.call_args.kwargs["provenance"]}
            self.assertTrue(report["provenance"]["debug"])
            self.assertEqual(report["provenance"]["architecture"], "TEST_ONLY_TINY_DROPOUT")
            for run in (full, partial):
                self.assertEqual(json.loads((run/"status.json").read_text())["status"], "debug_complete")
                events = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
                self.assertFalse(any(e["event"] == "test" for e in events))
                metadata = json.loads(next((run/"attempts").glob("*/metadata.json")).read_text())
                self.assertEqual(metadata["actual_device"], "cpu")
                for attempt in (run/"attempts").iterdir():
                    for name, expected in receipt["scripts"].items():
                        self.assertEqual(hashlib.sha256((attempt/name).read_bytes()).hexdigest(), expected)
            receipt.update(status="passed", exact_resume=True, unsafe_step_preserved_checkpoint=True,
                           full_run=str(full.relative_to(ML)), resumed_run=str(partial.relative_to(ML)),
                           saved_cuda_contract_exported_on_cpu=True, export=report)
        except Exception as error:
            receipt.update(status="failed", error=str(error))
            raise
        finally:
            (self.directory/"train_selfcheck.log").write_text(transcript.getvalue())
            (self.directory/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
            print(f"Condition CPU trainer receipt: {self.directory.relative_to(ML)}/receipt.json", flush=True)

    @unittest.skipUnless(os.environ.get("PM_CONDITION_ONNX_TESTS") == "1", "opt-in ONNX execution; synthetic source stage skips it")
    def test_real_cnn_cpu_export_and_nonfinite_rejection(self):
        run = trainer.reserve_run(self.new_run("cnn_export"), False)
        report = trainer.export_onnx(BodyConditionNet(), run/"exports/random_selfcheck.onnx",
                                    provenance={"debug": True, "random_initialized": True, "test_only": True})
        self.assertEqual(len(report["cases"]), 6)
        spatial = trainer.export_onnx(BodyConditionSpatialNet(), run/"exports/spatial_random_selfcheck.onnx",
                                     provenance={"debug": True, "random_initialized": True, "test_only": True,
                                                 "architecture": SPATIAL_ARCHITECTURE})
        self.assertEqual(spatial["architecture"], SPATIAL_ARCHITECTURE)
        self.assertEqual(len(spatial["cases"]), 6)
        bad = BodyConditionNet()
        with torch.no_grad():
            bad.classifier.weight[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            trainer.export_onnx(bad, run/"exports/nonfinite.onnx", provenance={"debug": True})
        self.assertFalse((run/"exports/nonfinite.onnx").exists())
        self.assertFalse((run/"exports/nonfinite.unverified.onnx").exists())


if __name__ == "__main__":
    unittest.main()
