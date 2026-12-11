"""Synthetic CPU checks only; optional random-model ONNX parity never loads weights."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from body_shaping import CONDITIONS, SIZE
from body_shaping_sasa import BodyShapingSASA, SASA, _ResidualStage


QA = Path(__file__).resolve().parents[1] / "qa/body_shaping_v1/sasa_candidate_v1"
torch.set_num_threads(2)


class BodyShapingSASATests(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(131)
        self.model = BodyShapingSASA().cpu().eval()
        self.generator = torch.Generator(device="cpu").manual_seed(915)

    def inputs(self, conditions=(0,)):
        batch = len(conditions)
        return (torch.rand(batch, 3, SIZE, SIZE, generator=self.generator),
                torch.rand(batch, 14, SIZE, SIZE, generator=self.generator),
                torch.tensor(conditions, dtype=torch.int64))

    def test_structure_and_actual_parameter_count(self):
        parameters = list(self.model.parameters())
        self.assertEqual(sum(value.numel() for value in parameters), 15_766_313)
        self.assertTrue(all(value.requires_grad and value.dtype == torch.float32
                            and value.device.type == "cpu" for value in parameters))
        convs = [value for value in self.model.modules() if isinstance(value, nn.Conv2d)]
        norms = [value for value in self.model.modules() if isinstance(value, nn.InstanceNorm2d)]
        activations = [value for value in self.model.modules() if isinstance(value, nn.LeakyReLU)]
        self.assertEqual((len(convs), len(norms), len(activations)), (28, 21, 21))
        self.assertTrue(all(not norm.affine and not norm.track_running_stats
                            and norm.eps == 1e-5 for norm in norms))
        self.assertEqual(sum(value.numel() for norm in norms for value in norm.parameters()), 0)
        self.assertTrue(all(value.negative_slope == 0.01 for value in activations))
        downs = (self.model.down1, self.model.down2, self.model.down3)
        for down, channels in zip(downs, (64, 128, 256)):
            self.assertEqual((down.in_channels, down.out_channels, down.groups), (channels,) * 3)
            self.assertEqual((down.kernel_size, down.stride, down.padding), ((3, 3), (2, 2), (1, 1)))
            self.assertIsNone(down.bias)
        self.assertEqual(sum(value.weight.numel() for value in downs), 4032)
        self.assertEqual(sum(value.numel() for value in self.model.buffers()), 0)
        self.assertEqual(self.model.attention.gamma.shape, torch.Size([]))
        self.assertEqual(self.model.attention.gamma.item(), 0)
        self.assertEqual(self.model.head.kernel_size, (3, 3))

    def test_stage_add_has_no_activation(self):
        stage = _ResidualStage(17, 64)
        x = torch.zeros(1, 17, 2, 2)
        z = torch.full((1, 64, 2, 2), -2.0)
        residual = torch.ones_like(z)
        with mock.patch.object(stage.first, "forward", return_value=z), \
                mock.patch.object(stage.residual, "forward", return_value=residual) as second:
            torch.testing.assert_close(stage(x), -torch.ones_like(z), rtol=0, atol=0)
            self.assertIs(second.call_args.args[0], z)

    def test_shapes_one_skip_three_bicubic_and_late_condition(self):
        image, skeleton, _ = self.inputs()
        inputs = (image.expand(3, -1, -1, -1), skeleton.expand(3, -1, -1, -1), torch.arange(CONDITIONS))
        seen = {}

        def capture(name):
            def hook(module, args, output):
                seen[name] = (args[0], output)
            return hook

        names = ("enc1", "down1", "enc2", "down2", "enc3", "down3", "enc4", "attention",
                 "dec1", "dec2", "dec3", "dec4", "dec5", "head")
        hooks = [getattr(self.model, name).register_forward_hook(capture(name)) for name in names]
        try:
            with torch.no_grad(), mock.patch("body_shaping_sasa.torch.cat", wraps=torch.cat) as cats, \
                    mock.patch("body_shaping_sasa.F.interpolate", wraps=F.interpolate) as resize:
                flow = self.model(*inputs)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(flow.shape, (3, 2, SIZE, SIZE))
        self.assertEqual(flow.dtype, torch.float32)
        self.assertTrue(torch.isfinite(flow).all())
        expected = ((64, 256), (64, 128), (128, 128), (128, 64), (256, 64), (256, 32),
                    (512, 32), (512, 32), (256, 32), (128, 64), (128, 128), (64, 128), (2, 256), (2, 256))
        for name, (channels, side) in zip(names, expected):
            self.assertEqual(seen[name][1].shape, (3, channels, side, side), name)
        self.assertEqual(seen["enc1"][0].shape, (3, 17, 256, 256))
        for name in ("enc1", "enc2", "enc3", "enc4", "attention"):
            torch.testing.assert_close(seen[name][1][0], seen[name][1][1], rtol=0, atol=0)
            torch.testing.assert_close(seen[name][1][1], seen[name][1][2], rtol=0, atol=0)
        expected_condition = F.one_hot(inputs[2], num_classes=3).float()[:, :, None, None].expand(-1, -1, 32, 32)
        torch.testing.assert_close(seen["dec1"][0][:, 512:], expected_condition, rtol=0, atol=0)
        self.assertGreater(float((flow[0] - flow[1]).abs().max()), 1e-7)
        self.assertGreater(float((flow[1] - flow[2]).abs().max()), 1e-7)
        self.assertEqual(cats.call_count, 3)  # Input, late condition and the only encoder skip.
        self.assertIs(cats.call_args_list[2].args[0][1], seen["enc2"][1])
        self.assertEqual([call.kwargs for call in resize.call_args_list], [
            {"size": size, "mode": "bicubic", "align_corners": True}
            for size in ((64, 64), (128, 128), (256, 256))
        ])
        impulse = torch.tensor([0., 1., 0., 0.]).reshape(1, 1, 1, 4)
        cubic = F.interpolate(impulse, size=(1, 5), mode="bicubic", align_corners=True)
        # Analytic Keys cubic samples for coefficient -0.75, including a negative lobe.
        torch.testing.assert_close(cubic.flatten(), torch.tensor([0., .87890625, .59375, -.10546875, 0.]),
                                   rtol=0, atol=1e-7)

    def test_gamma_zero_finite_gradients_and_live_input_paths(self):
        self.model.train()
        image, skeleton, condition = self.inputs((2,))
        image.requires_grad_()
        skeleton.requires_grad_()
        flow = self.model(image, skeleton, condition)
        flow.square().mean().backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for value in (image, skeleton):
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(float(value.grad.abs().sum()), 0)
        self.assertGreater(float(self.model.attention.gamma.grad.abs()), 0)
        for projection in (self.model.attention.query, self.model.attention.key, self.model.attention.value):
            self.assertEqual(float(projection.weight.grad.abs().max()), 0)
        self.assertGreater(float(self.model.dec1[0].weight.grad[:, 512:].abs().sum()), 0)
        for down in (self.model.down1, self.model.down2, self.model.down3):
            self.assertGreater(float(down.weight.grad.abs().sum()), 0)

    def test_attention_formula_sample_centering_and_active_projection_gradients(self):
        attention = SASA()
        with torch.no_grad():
            attention.gamma.fill_(0.17)
        x = torch.randn(2, 512, 3, 4, generator=self.generator)
        x[1] = x[1] * 2 + 1
        actual = attention(x)
        references = []
        for sample in x:
            q = attention.query(sample[None])[0].flatten(1).T
            k = attention.key(sample[None])[0].flatten(1)
            v = attention.value(sample[None])[0].flatten(1)
            energy = torch.einsum("ic,cj->ij", q, k)
            affinity = torch.sigmoid(energy - energy.mean())
            mixed = torch.einsum("cj,ij->ci", v, affinity).reshape_as(sample)
            references.append(sample + attention.gamma * mixed)
        torch.testing.assert_close(actual, torch.stack(references), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual[:1], attention(x[:1]), rtol=1e-5, atol=1e-5)
        changed = x.clone()
        changed[1] = 3 - changed[1]
        torch.testing.assert_close(actual[:1], attention(changed)[:1], rtol=0, atol=0)
        actual.square().mean().backward()
        for name, parameter in attention.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_full_model_batch_independence_with_nonzero_gamma(self):
        with torch.no_grad():
            self.model.attention.gamma.fill_(0.01)
            inputs = self.inputs((0, 2))
            together = self.model(*inputs)
            for index in range(2):
                alone = self.model(*(value[index:index + 1] for value in inputs))
                torch.testing.assert_close(together[index:index + 1], alone, rtol=1e-5, atol=1e-4)

    def test_raw_head_has_no_gain_tanh_or_clamp(self):
        with torch.no_grad():
            self.model.head.weight.zero_()
            self.model.head.bias.copy_(torch.tensor([12.0, -13.0]))
            flow = self.model(*self.inputs())
        torch.testing.assert_close(flow[:, 0], torch.full_like(flow[:, 0], 12), rtol=0, atol=0)
        torch.testing.assert_close(flow[:, 1], torch.full_like(flow[:, 1], -13), rtol=0, atol=0)
        self.assertEqual(flow.dtype, torch.float32)

    def test_invalid_inputs_rejected_before_encoder(self):
        image, skeleton, condition = self.inputs()
        variants = [
            ((None, skeleton, condition), "must be tensors"),
            ((image[0], skeleton, condition), "image must"),
            ((image[:0], skeleton[:0], condition[:0]), "B >= 1"),
            ((image[:, :, :-1], skeleton, condition), "image must"),
            ((image, skeleton[:, :13], condition), "skeleton must"),
            ((image, skeleton.expand(2, -1, -1, -1), condition), "skeleton must"),
            ((image.double(), skeleton, condition), "image must be float32"),
            ((image, skeleton.half(), condition), "skeleton must be float32"),
            ((image, skeleton, condition.float()), "int64"),
            ((image, skeleton, condition[:, None]), "int64"),
            ((image, skeleton, torch.tensor([-1])), "only 0, 1, 2"),
            ((image, skeleton, torch.tensor([3])), "only 0, 1, 2"),
            ((image, skeleton.to("meta"), condition), "same device"),
            ((image, skeleton, condition.to("meta")), "same device"),
        ]
        for index, original in enumerate((image, skeleton)):
            for bad, reason in ((float("nan"), "finite"), (float("inf"), "finite"),
                                (-float("inf"), "finite"), (-.01, r"\[0,1\]"), (1.01, r"\[0,1\]")):
                args = [image, skeleton, condition]
                args[index] = original.clone()
                args[index].view(-1)[0] = bad
                variants.append((args, reason))
        with mock.patch.object(self.model.enc1, "forward", side_effect=AssertionError("encoder reached")):
            for inputs, reason in variants:
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    self.model(*inputs)

    @unittest.skipUnless(os.environ.get("BODY_SHAPING_SASA_ONNX_SELF_CHECK") == "1",
                         "explicit random-model CPU ONNX check only")
    def test_random_model_onnx_six_synthetic_cases(self):
        import onnx
        import onnxruntime as ort

        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        QA.mkdir(parents=True, exist_ok=True)
        report = {"synthetic_only": True, "trained": False, "opset": 17,
                  "provider": "CPUExecutionProvider", "threads": 2, "tolerance": 1e-4,
                  "seed": 131, "gamma_nonzero_for_attention_check": 0.01, "checks": [], "validated": False}
        try:
            with tempfile.TemporaryDirectory(prefix="random_onnx_", dir=QA) as directory:
                path = Path(directory) / "candidate.onnx"
                with torch.no_grad():
                    self.model.attention.gamma.fill_(0.01)
                    torch.onnx.export(
                        self.model, self.inputs(), str(path), opset_version=17, dynamo=False,
                        input_names=["image", "skeleton", "condition"], output_names=["flow"],
                        dynamic_axes={name: {0: "batch"} for name in ("image", "skeleton", "condition", "flow")},
                    )
                graph = onnx.shape_inference.infer_shapes(onnx.load(str(path)), strict_mode=True, data_prop=True)
                onnx.checker.check_model(graph, full_check=True)
                onnx.save(graph, str(path))
                self.assertEqual([(value.domain, value.version) for value in graph.opset_import], [("", 17)])
                self.assertEqual([value.name for value in graph.graph.input], ["image", "skeleton", "condition"])
                self.assertEqual([value.name for value in graph.graph.output], ["flow"])
                for value, channels, dtype in ((graph.graph.input[0], 3, onnx.TensorProto.FLOAT),
                                               (graph.graph.input[1], 14, onnx.TensorProto.FLOAT),
                                               (graph.graph.input[2], None, onnx.TensorProto.INT64),
                                               (graph.graph.output[0], 2, onnx.TensorProto.FLOAT)):
                    tensor = value.type.tensor_type
                    self.assertEqual(tensor.elem_type, dtype)
                    self.assertEqual(tensor.shape.dim[0].dim_param, "batch")
                    self.assertEqual([dim.dim_value for dim in tensor.shape.dim[1:]],
                                     [] if channels is None else [channels, SIZE, SIZE])
                ops = [node.op_type for node in graph.graph.node]
                for op, count in (("Conv", 28), ("InstanceNormalization", 21), ("LeakyRelu", 21),
                                  ("Resize", 3), ("OneHot", 1), ("MatMul", 2),
                                  ("Sigmoid", 1), ("ReduceMean", 1)):
                    self.assertEqual(ops.count(op), count, op)
                self.assertEqual(sum(node.op_type == "Concat" and any(
                    attr.name == "axis" and attr.i == 1 for attr in node.attribute
                ) for node in graph.graph.node), 3)
                self.assertFalse({"Softmax", "Tanh", "Clip"} & set(ops))
                for node in graph.graph.node:
                    attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
                    if node.op_type == "Resize":
                        self.assertEqual(attrs["mode"], b"cubic")
                        self.assertEqual(attrs["coordinate_transformation_mode"], b"align_corners")
                        self.assertEqual(attrs["cubic_coeff_a"], -0.75)
                    if node.op_type == "ReduceMean":
                        self.assertEqual(attrs["axes"], [1, 2])
                        self.assertEqual(attrs["keepdims"], 1)
                self.assertTrue(all(np.isfinite(onnx.numpy_helper.to_array(value)).all()
                                    for value in graph.graph.initializer))
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                for conditions in ((0,), (1,), (2,), (0, 1), (1, 2), (2, 0)):
                    inputs = self.inputs(conditions)
                    with torch.no_grad():
                        reference = self.model(*inputs).numpy()
                    actual = session.run(["flow"], dict(zip(("image", "skeleton", "condition"),
                                                           (value.numpy() for value in inputs))))[0]
                    self.assertEqual(actual.shape, reference.shape)
                    self.assertEqual(actual.dtype, np.float32)
                    self.assertTrue(np.isfinite(actual).all() and np.isfinite(reference).all())
                    error = float(np.max(np.abs(actual - reference)))
                    report["checks"].append({"batch": len(conditions), "conditions": list(conditions),
                                             "max_abs_error": error})
                    self.assertLessEqual(error, 1e-4)
                report["onnx_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                report["validated"] = True
        except Exception as exc:
            report["error"] = repr(exc)
            raise
        finally:
            (QA / "onnx_parity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    unittest.main()
