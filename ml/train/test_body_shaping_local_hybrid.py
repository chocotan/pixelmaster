"""Synthetic CPU-only checks for the independent hybrid candidate; no training/data.

Optional own-random-weight ONNX parity: PM_LOCAL_HYBRID_ONNX=1. Temporary export
material stays under ml/build/ and is removed. No teacher or private QA dependency.
"""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import body_shaping_local_hybrid as hybrid
from body_shaping_local_hybrid import (
    BodyShapingLocalHybrid, CLASSES, HEIGHT, WIDTH, MEAN, STD,
    _AxialAttention, _MobileBlock, _SqueezeExcite, _resize,
)


torch.set_num_threads(2)


def rgb01_image(batch: int) -> torch.Tensor:
    return torch.rand(batch, 3, HEIGHT, WIDTH)


def axis_reference(q, k, v, pq, pk, mean_axis):
    """Explicit per-batch/head reference; independently expresses token ordering."""
    q, k, v = q.mean(mean_axis) + pq, k.mean(mean_axis) + pk, v.mean(mean_axis)
    batch, channels, length = q.shape
    key_dim, value_dim = channels // 8, v.shape[1] // 8
    output = torch.empty(batch, 2 * channels, length, dtype=q.dtype)
    for b in range(batch):
        for head in range(8):
            keys = slice(head * key_dim, (head + 1) * key_dim)
            values = slice(head * value_dim, (head + 1) * value_dim)
            scores = q[b, keys].T @ k[b, keys] / key_dim ** 0.5
            probabilities = (scores - scores.max(dim=1, keepdim=True).values).exp()
            probabilities = probabilities / probabilities.sum(dim=1, keepdim=True)
            output[b, values] = (probabilities @ v[b, values].T).T
    return output


class BodyShapingLocalHybridTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(103)

    def test_every_conv_slot_and_parameter_count(self):
        model = BodyShapingLocalHybrid()
        # (in, out, kernel, stride, groups, bias): all 120 slots, no private graph.
        expected = [(3, 16, 3, 2, 1, False)]
        stages = [(16, 16, 16, 3, 1, 4), (16, 64, 32, 3, 2, 0),
                  (32, 96, 32, 3, 1, 0), (32, 128, 64, 5, 2, 32),
                  (64, 240, 64, 5, 1, 60), (64, 384, 128, 5, 2, 96),
                  (128, 384, 128, 5, 1, 96), (128, 768, 192, 5, 2, 192),
                  (192, 768, 192, 5, 1, 192)]

        def mobile(spec):
            inputs, expand, outputs, kernel, stride, reduced = spec
            expected.extend([(inputs, expand, 1, 1, 1, False),
                             (expand, expand, kernel, stride, expand, False)])
            if reduced:
                expected.extend([(expand, reduced, 1, 1, 1, True), (reduced, expand, 1, 1, 1, True)])
            expected.append((expand, outputs, 1, 1, 1, False))

        def attention_stage(c, hidden):
            for _ in range(3):
                expected.extend([(c, c, 3, 2, c, False), (c, c, 1, 1, 1, False),
                                 (c, c, 1, 1, 1, False), (c, 2*c, 1, 1, 1, False),
                                 (4*c, 4*c, 3, 1, 4*c, False), (4*c, c, 1, 1, 1, False),
                                 (2*c, 2*c, 1, 1, 1, False), (2*c, 2*c, 1, 1, 1, False),
                                 (2*c, c, 1, 1, 1, False), (c, hidden, 1, 1, 1, False),
                                 (hidden, hidden, 3, 1, hidden, True), (hidden, c, 1, 1, 1, False)])

        for spec in stages[:7]:
            mobile(spec)
        attention_stage(128, 256)
        for spec in stages[7:]:
            mobile(spec)
        attention_stage(192, 768)
        expected.extend([(64, 256, 1, 1, 1, False), (128, 256, 1, 1, 1, False),
                         (192, 256, 1, 1, 1, False), (192, 256, 1, 1, 1, False),
                         (256, 256, 1, 1, 256, False), (256, 11, 1, 1, 1, True)])
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        actual = [(m.in_channels, m.out_channels, *m.kernel_size[:1], *m.stride[:1],
                   m.groups, m.bias is not None) for m in convs]
        self.assertEqual(actual, expected)
        self.assertEqual(len(convs), 120)
        self.assertEqual(sum(m.groups > 1 for m in convs), 28)
        self.assertEqual(sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()), 98)
        self.assertEqual(sum(m.bias is not None for m in convs), 21)
        for conv in convs:
            self.assertEqual(conv.padding, tuple(k // 2 for k in conv.kernel_size))
            self.assertEqual(conv.dilation, (1, 1))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5_882_875)
        positions = [p for name, p in model.named_parameters()
                     if name.rsplit('.', 1)[-1] in ('row_q', 'row_k', 'column_q', 'column_k')]
        self.assertEqual(len(positions), 24)
        self.assertEqual(sum(p.numel() for p in positions), 37_632)
        self.assertEqual(Counter(tuple(p.shape) for p in positions),
                         {(1, 128, 16): 6, (1, 128, 12): 6, (1, 192, 8): 6, (1, 192, 6): 6})
        torch.manual_seed(104)
        fresh = BodyShapingLocalHybrid()
        self.assertFalse(torch.equal(model.trans1[0].attention.row_q, fresh.trans1[0].attention.row_q))
        self.assertFalse(torch.equal(model.stem[0][0].weight, fresh.stem[0][0].weight))

    def test_full_shapes_raw_logits_gradients_and_resize_modes(self):
        model = BodyShapingLocalHybrid().train()
        captured = {}
        handles = []
        expected = {'stem': (16, 256, 192), 'smb1': (32, 128, 96), 'smb2': (64, 64, 48),
                    'smb3': (128, 32, 24), 'trans1': (128, 32, 24), 'smb4': (192, 16, 12),
                    'trans2': (192, 16, 12), 'injection': (256, 64, 48), 'head': (11, 64, 48)}
        for name in expected:
            handles.append(getattr(model, name).register_forward_hook(
                lambda module, inputs, output, name=name: captured.__setitem__(name, tuple(output.shape))))
        stem_input = []
        handles.append(model.stem.register_forward_pre_hook(lambda module, args: stem_input.append(args[0])))
        image = rgb01_image(2)
        # All 256 u8 codes in each RGB channel, using the current RGB01 scale.
        codes = (torch.arange(256).view(1, 1, 256) + torch.tensor([0, 73, 151]).view(1, 3, 1)) % 256
        image[:, :, 0, :256] = codes.float() * np.float32(1.0 / 255.0)
        image.requires_grad_()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.assertEqual(MEAN, (0.485, 0.456, 0.406))
        self.assertEqual(STD, (0.229, 0.224, 0.225))
        torch.testing.assert_close(model.mean, mean, rtol=0, atol=0)
        torch.testing.assert_close(model.std, std, rtol=0, atol=0)
        self.assertNotIn('mean', dict(model.named_parameters()))
        self.assertNotIn('std', dict(model.named_parameters()))
        self.assertEqual(model.mean.dtype, torch.float32)
        self.assertEqual(model.std.dtype, torch.float32)
        self.assertFalse(model.mean.requires_grad or model.std.requires_grad)
        try:
            with mock.patch.object(hybrid.F, 'interpolate', wraps=F.interpolate) as resize:
                logits = model(image)
            self.assertEqual(len(resize.call_args_list), 11)
            for call in resize.call_args_list:
                self.assertEqual(call.kwargs['mode'], 'bilinear')
                self.assertIs(call.kwargs['align_corners'], False)
            normalized = (image.detach() - mean) / std
            self.assertEqual(len(stem_input), 1)
            torch.testing.assert_close(stem_input[0].detach(), normalized, rtol=0, atol=0)
            self.assertFalse(torch.equal(stem_input[0].detach(), image.detach()))
            self.assertFalse(torch.equal(stem_input[0].detach(), (normalized - mean) / std))
            # Equivalent RGB255 expression uses only public scalar constants.
            rgb255_mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1)
            rgb255_std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1)
            golden = ((codes.float() - rgb255_mean) / rgb255_std).expand(2, -1, -1)
            actual = stem_input[0].detach()[:, :, 0, :256]
            torch.testing.assert_close(actual, golden, rtol=0, atol=1e-6)
            print(f'RGB01/u8 normalization max_abs_error={float((actual - golden).abs().max()):.9g} threshold=1e-6')
            self.assertEqual(captured, {name: (2, *shape) for name, shape in expected.items()})
            self.assertEqual(logits.shape, (2, CLASSES, HEIGHT, WIDTH))
            self.assertEqual(logits.dtype, torch.float32)
            self.assertTrue(torch.isfinite(logits).all())
            self.assertFalse(torch.equal(logits, logits.round()))
            self.assertFalse(torch.allclose(logits.sum(1), torch.ones_like(logits[:, 0])))
            labels = torch.arange(2 * HEIGHT * WIDTH).reshape(2, HEIGHT, WIDTH) % CLASSES
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(image.grad).all())
            self.assertGreater(float(image.grad.abs().sum()), 0.0)
            for name, parameter in model.named_parameters():
                with self.subTest(parameter=name):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    if name.rsplit('.', 1)[-1] in ('row_q', 'row_k', 'column_q', 'column_k'):
                        self.assertGreater(float(parameter.grad.abs().sum()), 0.0)
        finally:
            for handle in handles:
                handle.remove()

    def test_mobile_and_hybrid_residuals_and_activations(self):
        model = BodyShapingLocalHybrid().eval()
        blocks = [m for m in model.modules() if isinstance(m, _MobileBlock)]
        self.assertEqual([m.residual for m in blocks], [True, False, True, False, True, False, True, False, True])
        self.assertEqual([type(m.activation) for m in blocks], [nn.ReLU]*3 + [nn.Hardswish]*6)
        self.assertEqual(blocks[0].expand[0].weight.shape, (16, 16, 1, 1))
        with torch.no_grad():
            for block in blocks:
                block.project[0].weight.zero_()
                x = torch.randn(2, block.expand[0].in_channels, 8, 6)
                output = block(x)
                if block.residual:
                    torch.testing.assert_close(output, x, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)
            for block in (model.trans1[0], model.trans2[0]):
                block.attention.local_pw[0].weight.zero_()
                block.fc2[0].weight.zero_()
                h, w = block.attention.row_q.shape[-1], block.attention.column_q.shape[-1]
                x = torch.randn(2, block.fc1[0].in_channels, h*2, w*2)
                torch.testing.assert_close(block(x), x, rtol=0, atol=0)

    def test_se_slope_is_one_fifth(self):
        se = _SqueezeExcite(7, 1)
        with torch.no_grad():
            se.reduce.weight.zero_()
            se.reduce.bias.zero_()
            se.expand.weight.zero_()
            se.expand.bias.copy_(torch.tensor([-10., -2.5, -1., 0., 1., 2.5, 10.]))
        output = se(torch.ones(1, 7, 2, 3))
        expected = torch.tensor([0., 0., 0.3, 0.5, 0.7, 1., 1.]).view(1, 7, 1, 1).expand_as(output)
        torch.testing.assert_close(output, expected, rtol=0, atol=1e-7)

    def test_row_column_math_and_pre_activation_gates(self):
        for c, h, w in ((128, 16, 12), (192, 8, 6)):
            with self.subTest(channels=c):
                attention = _AxialAttention(c, h, w).double().eval()
                q, k = torch.randn(2, c, h, w, dtype=torch.float64), torch.randn(2, c, h, w, dtype=torch.float64)
                v = torch.randn(2, 2*c, h, w, dtype=torch.float64)
                for axis, pq, pk in ((-1, attention.row_q, attention.row_k),
                                     (-2, attention.column_q, attention.column_k)):
                    actual = attention._axis_attention(q, k, v, pq, pk, axis)
                    expected = axis_reference(q, k, v, pq, pk, axis)
                    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                with torch.no_grad():
                    x = torch.randn(2, c, h*2, w*2, dtype=torch.float64)
                    small = attention.stride(x)
                    q, k, v = attention.to_q(small), attention.to_k(small), attention.to_v(small)
                    row = axis_reference(q, k, v, attention.row_q, attention.row_k, -1).unsqueeze(-1)
                    column = axis_reference(q, k, v, attention.column_q, attention.column_k, -2).unsqueeze(-2)
                    row = attention.encode_row(row.clamp(0, 6))
                    column = attention.encode_column(column.clamp(0, 6))
                    gate = attention.project((v + row + column).clamp(0, 6))
                    local = attention.local_pw(attention.local_dw(torch.cat((q, k, v), 1)).clamp(0, 6))
                    expected = F.interpolate(((gate + 3)/6).clamp(0, 1) * local,
                                             size=(h*2, w*2), mode='bilinear', align_corners=False)
                    torch.testing.assert_close(attention(x), expected, rtol=1e-12, atol=1e-12)

    def test_injection_order_and_mlp_dw_branch(self):
        model = BodyShapingLocalHybrid().eval()
        with torch.no_grad():
            low = torch.randn(2, 64, 8, 6)
            middle = torch.randn(2, 128, 4, 3)
            high = torch.randn(2, 192, 2, 2) * 4
            inject = model.injection
            middle_gate = inject.gate_middle(_resize(middle, (8, 6))).sigmoid()
            high_gate = _resize(inject.gate_high(high).sigmoid(), (8, 6))
            expected = middle_gate * high_gate * inject.embed_low(low) + _resize(inject.embed_high(high), (8, 6))
            torch.testing.assert_close(inject(low, middle, high), expected, rtol=0, atol=0)
            # Moving sigmoid after resize must produce a different gate.
            wrong_gate = _resize(inject.gate_high(high), (8, 6)).sigmoid()
            self.assertGreater(float((wrong_gate - high_gate).abs().max()), 1e-3)
            for block in (model.trans1[0], model.trans2[0]):
                h, w = block.attention.row_q.shape[-1], block.attention.column_q.shape[-1]
                x = torch.randn(2, block.fc1[0].in_channels, h*2, w*2)
                residual = x + block.attention(x)
                expected = residual + block.fc2(block.depthwise(block.fc1(residual)).clamp(0, 6))
                torch.testing.assert_close(block(x), expected, rtol=0, atol=0)

    def test_half_pixel_single_impulse_and_singleton(self):
        impulse = torch.zeros(1, 1, 2, 3)
        impulse[0, 0, 0, 1] = 1
        expected = torch.tensor([1., .75, .25, 0.])[:, None] * torch.tensor([0., .25, .75, .75, .25, 0.])[None, :]
        torch.testing.assert_close(_resize(impulse, (4, 6))[0, 0], expected, rtol=0, atol=0)
        singleton = torch.full((2, 3, 1, 1), 7.)
        torch.testing.assert_close(_resize(singleton, (5, 7)), torch.full((2, 3, 5, 7), 7.), rtol=0, atol=1e-6)

    def test_input_rejections_and_rgb01_extremes(self):
        model = BodyShapingLocalHybrid().eval()
        for image in (None, np.zeros((1, 3, HEIGHT, WIDTH), np.float32), torch.empty(3, HEIGHT, WIDTH),
                      torch.empty(0, 3, HEIGHT, WIDTH), torch.empty(1, 1, HEIGHT, WIDTH),
                      torch.empty(1, 3, WIDTH, HEIGHT), torch.empty(1, 3, HEIGHT, WIDTH, dtype=torch.float64),
                      torch.empty(1, 3, HEIGHT, WIDTH, dtype=torch.uint8)):
            with self.subTest(shape=getattr(image, 'shape', None)), self.assertRaisesRegex(ValueError, 'float32'):
                model(image)
        for batch in range(2):
            for channel in range(3):
                for bad in (float('nan'), float('inf'), -float('inf'), -1e-7, 1.0 + 1e-7):
                    image = torch.full((2, 3, HEIGHT, WIDTH), 0.5)
                    image[batch, channel, -1, -1] = bad
                    with self.subTest(sample=batch, channel=channel, value=bad), self.assertRaisesRegex(ValueError, r'finite|\[0,1\]'):
                        model(image)
        with torch.no_grad():
            for value in (0.0, 1.0):
                self.assertTrue(torch.isfinite(model(torch.full((2, 3, HEIGHT, WIDTH), value))).all())

    @unittest.skipUnless(os.environ.get('PM_LOCAL_HYBRID_ONNX') == '1', 'opt-in own-random-weight ONNX parity')
    def test_onnx_own_weights_cpu_parity(self):
        import onnx
        import onnxruntime as ort

        model = BodyShapingLocalHybrid().eval()
        build = Path(__file__).resolve().parents[1] / 'build'
        build.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='local_hybrid_onnx_', dir=build) as directory:
            path = Path(directory) / 'random_candidate.onnx'
            torch.onnx.export(model, rgb01_image(1), str(path), input_names=['image'], output_names=['logits'],
                              dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17, dynamo=False)
            graph = onnx.load(path)
            onnx.checker.check_model(graph)
            producers = {name: node for node in graph.graph.node for name in node.output}
            first_conv = next(node for node in graph.graph.node if node.op_type == 'Conv')
            divide = producers[first_conv.input[0]]
            self.assertEqual(divide.op_type, 'Div')
            subtract = producers[divide.input[0]]
            self.assertEqual(subtract.op_type, 'Sub')
            self.assertEqual(subtract.input[0], 'image')
            self.assertEqual(sum(node.op_type == 'Sub' for node in graph.graph.node), 1)
            buffers = {value.name: onnx.numpy_helper.to_array(value) for value in graph.graph.initializer}
            np.testing.assert_array_equal(buffers[subtract.input[1]], model.mean.numpy())
            np.testing.assert_array_equal(buffers[divide.input[1]], model.std.numpy())
            self.assertNotIn('ArgMax', [node.op_type for node in graph.graph.node])
            resizes = [node for node in graph.graph.node if node.op_type == 'Resize']
            self.assertEqual(len(resizes), 11)
            for node in resizes:
                attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
                self.assertEqual(attrs['mode'], b'linear')
                self.assertEqual(attrs['coordinate_transformation_mode'], b'half_pixel')
            options = ort.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
            session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
            session.disable_fallback()
            self.assertEqual(session.get_providers(), ['CPUExecutionProvider'])
            self.assertEqual(len(session.get_inputs()), 1)
            self.assertEqual(len(session.get_outputs()), 1)
            self.assertEqual(session.get_inputs()[0].type, 'tensor(float)')
            self.assertEqual(session.get_inputs()[0].name, 'image')
            self.assertEqual(session.get_inputs()[0].shape, ['batch', 3, HEIGHT, WIDTH])
            self.assertEqual(session.get_outputs()[0].name, 'logits')
            self.assertEqual(session.get_outputs()[0].shape, ['batch', CLASSES, HEIGHT, WIDTH])
            self.assertEqual(session.get_outputs()[0].type, 'tensor(float)')
            for batch in (1, 2):
                image = rgb01_image(batch)
                with torch.no_grad():
                    expected = model(image).numpy()
                actual = session.run(['logits'], {'image': image.numpy()})[0]
                self.assertTrue(np.isfinite(actual).all())
                error = float(np.abs(actual - expected).max())
                self.assertLessEqual(error, 1e-4)
                print(f'own-random ONNX CPU batch={batch} max_abs_error={error:.9g}')


if __name__ == '__main__':
    unittest.main()
