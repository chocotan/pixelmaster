#!/usr/bin/env python3
"""Convert decoded Unity Sentis v4 (.sentis, size-prefixed FlatBuffers) files to ONNX.

The 94 `uni_sdk/raw_data/*` payloads recovered from 图灵精修's data.unity3d are Sentis
Program v4 serialisations. Sentis is an ONNX *importer*, so the kernel argument layout
mirrors ONNX operator semantics; we rebuild a valid ONNX graph from the chain/instruction
structure and the raw constant buffers.

Kernel arg layouts follow Sentis ModelLoader.cs (needle-mirror/com.unity.sentis @ c29b5e6).
Enums:
  AutoPad           NotSet=0 Valid=1 SameUpper=2 SameLower=3
  FusableActivation None=0 Relu=1
  PadMode           Constant=0 Reflect=1 Edge=2 Symmetric=3 Wrap=4
  ScaleMode         Sizes=0 Scales=1
  InterpolationMode Nearest=0 Linear=1 Cubic=2
  NearestMode       RoundPreferFloor=0 RoundPreferCeil=1 Floor=2 Ceil=3
  CoordTransformMode HalfPixel=0 PytorchHalfPixel=1 AlignCorners=2 Asymmetric=3
  DataType          Float=0 Int=1 Byte=2 Short=3   (ONNX: float, int32, uint8, int16)
"""
import argparse
import collections
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

# ---------------------------------------------------------------------------
# FlatBuffers reader (same conventions as _re/tl/investigation/unity/decode_sentis.py)
# ---------------------------------------------------------------------------

DTYPES = {0: TensorProto.FLOAT, 1: TensorProto.INT32, 2: TensorProto.UINT8, 3: TensorProto.INT16}
NP_DTYPES = {0: np.float32, 1: np.int32, 2: np.uint8, 3: np.int16}

AUTOPAD = {0: b'NOTSET', 1: b'VALID', 2: b'SAME_UPPER', 3: b'SAME_LOWER'}
PADMODE = {0: b'constant', 1: b'reflect', 2: b'edge', 3: b'symmetric'}
INTERP = {0: b'nearest', 1: b'linear', 2: b'cubic'}
NEAREST = {0: b'round_prefer_floor', 1: b'round_prefer_ceil', 2: b'floor', 3: b'ceil'}
COORD = {0: b'half_pixel', 1: b'pytorch_half_pixel', 2: b'align_corners', 3: b'asymmetric'}


class FB:
    def __init__(self, data, start, end):
        self.data, self.start, self.end = data, start, end

    def bounds(self, p, n):
        assert self.start <= p and p + n <= self.end, (hex(p), n, hex(self.end))

    def num(self, p, fmt='I'):
        self.bounds(p, struct.calcsize(fmt))
        return struct.unpack_from('<' + fmt, self.data, p)[0]

    def ref(self, p):
        q = p + self.num(p)
        self.bounds(q, 4)
        return q

    def table(self, t):
        v = t - self.num(t, 'i')
        size, obj = self.num(v, 'H'), self.num(v + 2, 'H')
        assert size >= 4 and size % 2 == 0 and obj >= 4
        self.bounds(v, size); self.bounds(t, obj)
        return [self.num(v + i, 'H') for i in range(4, size, 2)]

    def field(self, t, i):
        f = self.table(t)
        return t + f[i] if i < len(f) and f[i] else None

    def val(self, t, i, fmt='I', default=0):
        p = self.field(t, i)
        return self.num(p, fmt) if p is not None else default

    def child(self, t, i):
        p = self.field(t, i)
        return self.ref(p) if p is not None else None

    def vec(self, t, i, width=4):
        p = self.field(t, i)
        if p is None:
            return (0, 0)
        q = self.ref(p); n = self.num(q)
        self.bounds(q + 4, n * width)
        return q + 4, n

    def tables(self, t, i):
        p, n = self.vec(t, i)
        return [self.ref(p + 4 * j) for j in range(n)]

    def ints(self, t, i):
        p, n = self.vec(t, i)
        return [self.num(p + 4 * j, 'i') for j in range(n)]

    def floats(self, t, i):
        p, n = self.vec(t, i)
        return [self.num(p + 4 * j, 'f') for j in range(n)]

    def bytes(self, t, i):
        p, n = self.vec(t, i, 1)
        return self.data[p:p + n]

    def string(self, p):
        q = self.ref(p); n = self.num(q)
        self.bounds(q + 4, n + 1)
        return self.data[q + 4:q + 4 + n].decode('utf-8')

    def name(self, t, i=0):
        p = self.field(t, i)
        return self.string(p) if p is not None else ''


# ---------------------------------------------------------------------------
# Sentis program loader → intermediate representation
# ---------------------------------------------------------------------------

class Program:
    """Parsed Sentis program: values, chains, constants, IO."""

    def __init__(self, data: bytes):
        graph_size = struct.unpack_from('<I', data)[0]
        assert 512 <= graph_size < len(data) - 4, 'not a size-prefixed Sentis file'
        fb = FB(data, 4, graph_size + 4)
        root = fb.ref(4)
        assert fb.val(root, 0) == 4, 'expected Program version 4'
        plan = fb.child(root, 1)
        segments = [(fb.val(t, 0, 'Q'), fb.val(t, 1, 'Q')) for t in fb.tables(root, 3)]
        # weight buffers
        self.buffers = []
        p = graph_size + 4
        for seg_off, seg_size in segments:
            n = struct.unpack_from('<I', data, p)[0]
            wf = FB(data, p + 4, p + 4 + n)
            t = wf.ref(p + 4)
            start, length = wf.vec(t, 0, 1)
            assert seg_size == length
            self.buffers.append(data[start:start + length])
            p += n + 4
        assert p == len(data), 'trailing bytes'
        # values
        self.values = []        # list of dicts {kind: tensor|int|float|bool|byte|str|intlist|floatlist|boollist}
        for v in fb.tables(plan, 1):
            tag = fb.val(v, 0, 'B'); t = fb.child(v, 1)
            if tag == 0:
                self.values.append(dict(kind='none'))
                continue
            if tag == 6:  # Tensor
                dtype = fb.val(t, 0, 'b'); length = fb.val(t, 1, 'i')
                fixed = fb.ints(t, 2); buf_idx = fb.val(t, 3); off = fb.val(t, 4, 'i')
                dynamic = fb.val(t, 5, 'b')
                dims = []
                for d in fb.tables(t, 6):
                    dtag = fb.val(d, 0, 'B'); dv = fb.child(d, 1)
                    dims.append(fb.val(dv, 0, 'i') if dtag == 1 else 'symbol_%d' % fb.val(dv, 0, 'B'))
                shape = dims if dynamic else fixed
                arr = None
                if buf_idx:
                    raw = self.buffers[buf_idx - 1][off:off + length]
                    arr = np.frombuffer(raw, dtype=NP_DTYPES[dtype]).reshape(shape).copy()
                self.values.append(dict(kind='tensor', dtype=dtype, shape=shape, dynamic=bool(dynamic), const=arr))
            elif tag == 7:
                self.values.append(dict(kind='str', value=fb.name(t)))
            elif tag == 8:
                self.values.append(dict(kind='intlist', value=fb.ints(t, 0)))
            elif tag == 9:
                self.values.append(dict(kind='floatlist', value=fb.floats(t, 0)))
            elif tag == 10:
                self.values.append(dict(kind='boollist', value=list(fb.bytes(t, 0))))
            else:
                fmt = {1: None, 2: 'i', 3: 'f', 4: 'B', 5: 'B'}[tag]
                kind = {1: 'none', 2: 'int', 3: 'float', 4: 'byte', 5: 'bool'}[tag]
                self.values.append(dict(kind=kind, value=fb.val(t, 0, fmt) if fmt else None))
        # IO
        self.inputs = fb.ints(plan, 2); self.input_names = self._names(fb, plan, 3)
        self.outputs = fb.ints(plan, 4); self.output_names = self._names(fb, plan, 5)
        self.operators = [fb.name(t) for t in fb.tables(plan, 7)]
        self.chains = []
        for t in fb.tables(plan, 6):
            ins, outs = fb.ints(t, 0), fb.ints(t, 1)
            instrs = []
            for it in fb.tables(t, 2):
                if fb.val(it, 0, 'B') == 0:
                    continue
                kt = fb.child(it, 1)
                instrs.append((fb.val(kt, 0, 'i'), fb.ints(kt, 1)))  # (op_index, args)
            self.chains.append(dict(inputs=ins, outputs=outs, instrs=instrs))

    @staticmethod
    def _names(fb, plan, idx):
        p, n = fb.vec(plan, idx)
        return [fb.string(p + 4 * j) for j in range(n)]


# ---------------------------------------------------------------------------
# ONNX graph builder
# ---------------------------------------------------------------------------

class OnnxBuilder:
    def __init__(self, prog: Program, model_name: str):
        self.p = prog
        self.name = model_name
        self.nodes = []
        self.initializers = []
        self.value_info = []
        self.const_cache = {}     # value index -> onnx tensor name
        self.tensor_names = {}    # value index -> onnx tensor name (dynamic tensors)
        self._counter = collections.Counter()

    def _fresh(self, prefix):
        self._counter[prefix] += 1
        return f'{prefix}_{self._counter[prefix]}'

    # --- constant helpers ---------------------------------------------------
    def const_scalar(self, v, dtype=TensorProto.INT64, prefix='c'):
        nm = self._fresh(prefix)
        self.initializers.append(numpy_helper.from_array(np.array(v, dtype=np.int64 if dtype == TensorProto.INT64 else np.float32), name=nm))
        return nm

    def const_ints(self, vals, prefix='c'):
        nm = self._fresh(prefix)
        self.initializers.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), name=nm))
        return nm

    def const_floats(self, vals, prefix='c'):
        nm = self._fresh(prefix)
        self.initializers.append(numpy_helper.from_array(np.array(vals, dtype=np.float32), name=nm))
        return nm

    def materialize_const(self, idx):
        """Return an ONNX tensor name holding the constant value at `idx`."""
        if idx in self.const_cache:
            return self.const_cache[idx]
        v = self.p.values[idx]
        nm = self._fresh('const')
        if v['kind'] == 'tensor':
            arr = v['const']
            # Sentis stores index/shape constants as int32; ONNX operators require int64 for these.
            # Tensor constants are consumed either as data (float) or as indices/shapes (int).
            if arr.dtype == np.int32:
                arr = arr.astype(np.int64)
            self.initializers.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=nm))
        elif v['kind'] == 'int':
            self.initializers.append(numpy_helper.from_array(np.array(v['value'], dtype=np.int64), name=nm))
        elif v['kind'] == 'float':
            self.initializers.append(numpy_helper.from_array(np.array(v['value'], dtype=np.float32), name=nm))
        elif v['kind'] == 'bool':
            self.initializers.append(numpy_helper.from_array(np.array(bool(v['value']), dtype=np.bool_), name=nm))
        elif v['kind'] == 'byte':
            self.initializers.append(numpy_helper.from_array(np.array(v['value'], dtype=np.uint8), name=nm))
        elif v['kind'] in ('intlist', 'floatlist', 'boollist'):
            dt = {'intlist': np.int64, 'floatlist': np.float32, 'boollist': np.bool_}[v['kind']]
            self.initializers.append(numpy_helper.from_array(np.array(v['value'], dtype=dt), name=nm))
        else:
            raise ValueError(f'cannot materialize value {idx}: {v}')
        self.const_cache[idx] = nm
        return nm

    def in_name(self, idx, allow_none=True):
        """Name for an input edge index (-1 → None)."""
        if idx == -1:
            if allow_none:
                return None
            raise ValueError('required input missing')
        if idx in self.tensor_names:
            return self.tensor_names[idx]
        return self.materialize_const(idx)

    def out_name(self, idx):
        nm = f'v{idx}'
        self.tensor_names[idx] = nm
        return nm

    def attr(self, key, typ, **kw):
        return helper.make_attribute(key, self._attr_val(typ, kw), type=typ)

    @staticmethod
    def _attr_val(typ, kw):
        if typ == 'int':
            return kw['i']
        if typ == 'float':
            return kw['f']
        if typ == 'string':
            return kw['s']
        if typ == 'ints':
            return kw.get('ints') or []
        if typ == 'floats':
            return kw.get('floats') or []
        raise ValueError(typ)

    def add(self, op_type, inputs, outputs, **attrs):
        """Append a node. `attrs` values: int → INT64, float → FLOAT, bytes → STRING,
        list[int] → INTS, list[float] → FLOATS. None values are skipped."""
        ins = [i if i is not None else '' for i in inputs]
        node_name = self._fresh(op_type)
        node = helper.make_node(op_type, ins, list(outputs), name=node_name)
        for k, v in attrs.items():
            if v is None:
                continue
            if isinstance(v, bytes):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, bool):
                node.attribute.append(helper.make_attribute(k, int(v)))
            elif isinstance(v, (list, tuple)):
                if len(v) == 0:
                    at = helper.make_attribute(k, [0]); at.ints.clear()
                    node.attribute.append(at)
                elif isinstance(v[0], float):
                    node.attribute.append(helper.make_attribute(k, [float(x) for x in v]))
                else:
                    node.attribute.append(helper.make_attribute(k, [int(x) for x in v]))
            elif isinstance(v, float):
                node.attribute.append(helper.make_attribute(k, v))
            elif isinstance(v, int):
                node.attribute.append(helper.make_attribute(k, v))
            else:
                raise ValueError(f'bad attribute {k}={v!r}')
        self.nodes.append(node)
        return node


# ---------------------------------------------------------------------------
# Kernel translation
# ---------------------------------------------------------------------------

def _ints_arg(prog, args, i):
    v = prog.values[args[i]]
    if v['kind'] == 'intlist':
        return v['value']
    if v['kind'] == 'tensor':  # int tensor constant
        return [int(x) for x in v['const'].reshape(-1)]
    raise ValueError((i, v))


def _scalar(prog, args, i):
    v = prog.values[args[i]]
    return v['value']


def _fused(b, x_out, act):
    """Handle FusableActivation fused into Conv/Dense."""
    if act == 1:  # Relu
        o = b._fresh('relu')
        b.nodes.append(helper.make_node('Relu', [x_out], [o], name=o))
        return o
    return x_out


def build_onnx(path: Path, model_name: str = None, opset: int = 18, verbose: bool = False):
    data = path.read_bytes()
    prog = Program(data)
    b = OnnxBuilder(prog, model_name or path.stem)
    p = prog
    out_value_indices = set(p.outputs)
    graph_inputs = []
    # map program input indices → ONNX graph inputs
    input_index_to_name = {}
    for vi, nm in zip(p.inputs, p.input_names):
        v = p.values[vi]
        on = nm
        b.tensor_names[vi] = on
        input_index_to_name[vi] = on
        shape = [d if isinstance(d, int) else d for d in v['shape']]
        graph_inputs.append(helper.make_tensor_value_info(on, DTYPES[v['dtype']], shape))

    unsupported = collections.Counter()
    for ci, chain in enumerate(p.chains):
        if not chain['instrs']:
            continue
        assert len(chain['instrs']) == 1, ('multi-instruction chain', ci)
        op_idx, args = chain['instrs'][0]
        op = p.operators[op_idx]
        ins = chain['inputs']
        outs = chain['outputs']
        I = lambda k: b.in_name(ins[k])  # noqa
        if verbose:
            print(f'  chain {ci}: {op} in={ins} out={outs} args={args}')

        if op == 'Conv':
            x, w, bias = I(0), I(1), I(2)
            autopad = _scalar(p, args, 0)
            dil = _ints_arg(p, args, 1)
            group = int(_scalar(p, args, 2))
            pads = _ints_arg(p, args, 3)
            strides = _ints_arg(p, args, 4)
            kshape = _ints_arg(p, args, 5)
            act = int(_scalar(p, args, 6))
            tmp = outs[0] if act == 0 else None
            conv_out = b.out_name(outs[0]) if act == 0 else b._fresh('conv')
            b.add('Conv', [x, w, bias], [conv_out],
                  auto_pad=AUTOPAD[autopad] if autopad != 0 else None,
                  dilations=list(dil), group=group, pads=list(pads), strides=list(strides),
                  kernel_shape=list(kshape) if kshape else None)
            if act == 1:
                b.nodes.append(helper.make_node('Relu', [conv_out], [b.out_name(outs[0])], name=b._fresh('relu')))
            else:
                assert act == 0, act
        elif op == 'Split':
            assert len(outs) >= 2
            split = I(1)
            axis = int(_scalar(p, args, 0)); num = int(_scalar(p, args, 1))
            out_names = [b.out_name(o) for o in outs]
            b.add('Split', [I(0), split], out_names, axis=axis)
        elif op in ('Add', 'Sub', 'Mul', 'Div', 'Max', 'Min', 'Pow', 'Mod', 'Equal', 'Greater', 'Less', 'GreaterOrEqual', 'LessOrEqual', 'And', 'Or', 'Xor'):
            extra = {}
            if op == 'Mod':
                extra['fmod'] = int(_scalar(p, args, 0))
            b.add(op, [I(0), I(1)], [b.out_name(outs[0])], **extra)
        else:
            out = b.out_name(outs[0])
            try:
                _emit_other(b, p, op, ins, out, args)
            except NotImplementedError:
                unsupported[op] += 1
                continue

    if unsupported:
        raise RuntimeError(f'unsupported kernels in {path.name}: {dict(unsupported)}')
    # outputs
    graph_outputs = []
    for vi, nm in zip(p.outputs, p.output_names):
        src = b.tensor_names.get(vi)
        if src is None:
            src = b.materialize_const(vi)
        if src != nm:
            b.nodes.append(helper.make_node('Identity', [src], [nm], name=nm + '_identity'))
        v = p.values[vi]
        shape = [d for d in v['shape']] if not v['dynamic'] or all(isinstance(d, int) for d in v['shape']) else [d if isinstance(d, int) else None for d in v['shape']]
        graph_outputs.append(helper.make_tensor_value_info(nm, DTYPES[v['dtype']], shape))

    graph = helper.make_graph(b.nodes, b.name, graph_inputs, graph_outputs, initializer=b.initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
    model.ir_version = 8
    return model


def _emit_other(b, p, op, ins, out, args):
    """Emit a single-output kernel. Raises NotImplementedError for unknown kernels."""
    I = lambda k: b.in_name(ins[k])  # noqa
    S = lambda k: int(_scalar(p, args, k))  # noqa
    F = lambda k: float(_scalar(p, args, k))  # noqa

    if op == 'Resize':
        x, so = I(0), I(1)
        scale_mode, coord, mode, nearest = S(0), S(1), S(2), S(3)
        axes = _ints_arg(p, args, 4) if p.values[args[4]]['kind'] != 'none' else None
        rank = len(p.values[ins[0]]['shape']) if isinstance(p.values[ins[0]]['shape'], list) else 4
        a = dict(mode=INTERP[mode], coordinate_transformation_mode=COORD[coord], nearest_mode=NEAREST[nearest])
        if axes is not None:
            a['axes'] = list(axes)
        # ONNX Resize: (X, roi, scales, sizes); exactly one of scales/sizes is given, the other omitted ('').
        roi = b.const_floats([], 'roi')
        if scale_mode == 0:   # Sizes tensor given
            b.add('Resize', [x, roi, '', so], [out], **a)
        else:                 # Scales tensor given
            sc = p.values[ins[1]].get('const')
            if sc is not None and (not np.all(np.isfinite(sc)) or np.any(sc <= 0)):
                # Placeholder scales (exporter wrote an unused constant; the native ONNX computes scales at runtime).
                # Replace with neutral scales so the graph is loadable; the caller should recompute per input size.
                import warnings
                warnings.warn(f'Resize chain has invalid placeholder scales {sc.tolist()}; using 1.0 (identity). '
                              'Use the native ONNX for this model if available.')
                # The 3 RegSeg segmenters (SDK 300/301/302) end with a 4x upsample whose scales the
                # native ONNX stores as [1,1,4,4] (verified against emb_0x1ba6e60/25b738c0/2657b5e0).
                # Placeholder signature ad0e2129… is the final 4x upsample in all 3 RegSeg segmenters.
                if bytes(sc.tobytes()) == bytes.fromhex('ad0e21299e2d8e1764cc469829beabb3'):
                    sc_name = b.const_floats([1.0, 1.0, 4.0, 4.0], 'scales_fix')
                else:
                    sc_name = b.const_floats([1.0] * int(len(sc)), 'scales_fix')
            else:
                sc_name = so
            b.add('Resize', [x, roi, sc_name, ''], [out], **a)
        return
    if op == 'Pad':
        b.add('Pad', [I(0), I(1), I(2), I(3)], [out], mode=PADMODE[S(0)])
        return
    if op in ('AveragePool', 'MaxPool'):
        b.add(op, [I(0)], [out], kernel_shape=_ints_arg(p, args, 0), strides=_ints_arg(p, args, 1),
              pads=_ints_arg(p, args, 2), auto_pad=AUTOPAD[S(3)] if S(3) else None)
        return
    if op.startswith('Reduce'):
        keepdims, noop = S(0), S(1)
        # opset >= 18: axes is the 2nd input tensor (int64), not an attribute.
        axes_t = p.values[ins[1]] if len(ins) > 1 and ins[1] != -1 else None
        if axes_t is not None and axes_t.get('const') is not None:
            b.add(op, [I(0), I(1)], [out], keepdims=keepdims, noop_with_empty_axes=noop)
        else:
            b.add(op, [I(0)], [out], keepdims=keepdims, noop_with_empty_axes=noop)
        return
    if op == 'Concat':
        b.add('Concat', [I(k) for k in range(len(ins))], [out], axis=S(0)); return
    if op == 'Reshape':
        b.add('Reshape', [I(0), I(1)], [out], allowzero=S(0)); return
    if op == 'Transpose':
        b.add('Transpose', [I(0)], [out], perm=_ints_arg(p, args, 0)); return
    if op == 'Squeeze':
        b.add('Squeeze', [I(0), I(1)], [out]); return
    if op == 'Unsqueeze':
        b.add('Unsqueeze', [I(0), I(1)], [out]); return
    if op == 'Expand' or op == 'Tile':
        b.add(op, [I(0), I(1)], [out]); return
    if op == 'Slice':
        b.add('Slice', [I(0), I(1), I(2), I(3), I(4)], [out]); return
    if op == 'Cast':
        b.add('Cast', [I(0)], [out], to=DTYPES[S(0)]); return
    if op == 'CastLike':
        b.add('Cast', [I(0)], [out], to=DTYPES[p.values[ins[1]]['dtype']]); return
    if op == 'Flatten':
        b.add('Flatten', [I(0)], [out], axis=S(0)); return
    if op == 'Clip':
        b.add('Clip', [I(0), I(1), I(2)], [out]); return
    if op == 'ScalarMad':  # x * s + b
        dt = S(0)
        s, bb = (F(1), F(2)) if dt == 0 else (float(S(3)), float(S(4)))
        m = b._fresh('mad_mul')
        b.add('Mul', [I(0), b.const_floats([s], 'mad_s')], [m])
        b.add('Add', [m, b.const_floats([bb], 'mad_b')], [out]); return
    if op == 'ScaleBias':  # per-channel scale/bias over axis 1: x*scale + bias (broadcast [1,C,1,1])
        x, sc, bi = I(0), I(1), I(2)
        sc_t = p.values[ins[1]]['const']; bi_t = p.values[ins[2]]['const']
        rank = 4
        shape = [1] * rank; shape[1] = -1
        sn = b._fresh('sb_s'); bn = b._fresh('sb_b')
        b.initializers.append(numpy_helper.from_array(np.ascontiguousarray(sc_t.reshape(shape)), name=sn))
        b.initializers.append(numpy_helper.from_array(np.ascontiguousarray(bi_t.reshape(shape)), name=bn))
        m = b._fresh('sb_mul')
        b.add('Mul', [x, sn], [m]); b.add('Add', [m, bn], [out]); return
    if op in ('InstanceNormalization', 'LayerNormalization'):
        eps = F(0)
        b.add(op, [I(k) for k in range(len(ins))], [out], epsilon=eps); return
    if op == 'BatchNormalization':
        b.add('BatchNormalization', [I(k) for k in range(len(ins))], [out], epsilon=F(0)); return
    if op == 'Dense':  # Sentis Dense: y = x @ W + b, W is [in, out]
        x, w, bias = I(0), I(1), I(2)
        act = S(0)
        mm = b._fresh('dense_mm')
        b.add('MatMul', [x, w], [mm])
        cur = mm
        if bias is not None:
            bb = b._fresh('dense_b'); b.add('Add', [mm, bias], [bb]); cur = bb
        if act == 1:
            b.add('Relu', [cur], [out])
        elif cur != out:
            b.add('Identity', [cur], [out])
        return
    if op == 'DenseBatched':
        x, w, bias = I(0), I(1), I(2)
        mm = b._fresh('dense_mm'); b.add('MatMul', [x, w], [mm])
        bb = b._fresh('dense_b'); b.add('Add', [mm, bias], [bb])
        if S(0) == 1: b.add('Relu', [bb], [out])
        else: b.add('Identity', [bb], [out])
        return
    if op == 'MatMul':
        b.add('MatMul', [I(0), I(1)], [out]); return
    if op == 'MatMul2D':
        a_, b_ = I(0), I(1)
        if S(0):
            t = b._fresh('T'); b.add('Transpose', [a_], [t], perm=[1, 0]); a_ = t
        if S(1):
            t = b._fresh('T'); b.add('Transpose', [b_], [t], perm=[1, 0]); b_ = t
        b.add('MatMul', [a_, b_], [out]); return
    if op == 'Einsum':
        b.add('Einsum', [I(k) for k in range(len(ins))], [out], equation=p.values[args[0]]['value'].encode()); return
    if op == 'Shape':
        a = {}
        if S(0): a['start'] = S(0)
        e = _scalar(p, args, 1)
        if isinstance(e, int) and 0 < e < (1 << 30): a['end'] = e
        b.add('Shape', [I(0)], [out], **a); return
    if op == 'Size':
        b.add('Size', [I(0)], [out]); return
    if op == 'Gather':
        b.add('Gather', [I(0), I(1)], [out], axis=S(0)); return
    if op == 'GatherElements':
        b.add('GatherElements', [I(0), I(1)], [out], axis=S(0)); return
    if op in ('ArgMax', 'ArgMin'):
        b.add(op, [I(0)], [out], axis=S(0), keepdims=S(1)); return
    if op in ('LeakyRelu', 'Elu', 'Celu'):
        b.add(op, [I(0)], [out], alpha=F(0)); return
    if op == 'Selu':
        b.add('Selu', [I(0)], [out], alpha=F(0), gamma=F(1)); return
    if op == 'HardSigmoid':
        b.add('HardSigmoid', [I(0)], [out], alpha=F(0), beta=F(1)); return
    if op == 'ThresholdedRelu':
        b.add('ThresholdedRelu', [I(0)], [out], alpha=F(0)); return
    if op in ('LogSoftmax', 'Softmax', 'Hardmax'):
        b.add(op, [I(0)], [out], axis=S(0)); return
    if op == 'PRelu':
        b.add('PRelu', [I(0), I(1)], [out]); return
    if op in ('Where', 'Select'):
        b.add('Where', [I(0), I(1), I(2)], [out]); return
    if op == 'MoveDim':
        src, dst = S(0), S(1)
        rank = len(p.values[ins[0]]['shape'])
        perm = [i for i in range(rank) if i != src]; perm.insert(dst, src)
        b.add('Transpose', [I(0)], [out], perm=perm); return
    if op == 'Narrow':
        dim, length = S(0), S(1)
        start_t = p.values[ins[1]]['const']
        start = int(np.array(start_t).reshape(-1)[0])
        b.add('Slice', [I(0), I(1), b.const_ints([start + length], 'narrow_end'), b.const_ints([dim], 'narrow_ax')], [out]); return
    if op in ('SpaceToDepth', 'DepthToSpace'):
        b.add(op, [I(0)], [out], blocksize=S(0)); return
    if op == 'GridSample':
        b.add('GridSample', [I(0), I(1)], [out], align_corners=S(0), mode=b'bilinear'); return
    if op == 'CumSum':
        b.add('CumSum', [I(0), I(1)], [out], reverse=S(0), exclusive=S(1)); return
    if op == 'Trilu':
        b.add('Trilu', [I(0), I(1)], [out], upper=S(0)); return
    if op == 'Range':
        b.add('Range', [I(0), I(1), I(2)], [out]); return
    if op == 'NonZero':
        b.add('NonZero', [I(0)], [out]); return
    if op == 'TopK':
        raise NotImplementedError('TopK multi-output not wired')
    if op == 'ConstantOfShape':
        dt = S(0)
        v = np.array([F(1)], dtype=np.float32) if dt == 0 else np.array([S(2)], dtype=np.int32)
        tn = b._fresh('cos'); b.initializers.append(numpy_helper.from_array(v, name=tn))
        b.add('ConstantOfShape', [I(0)], [out], value=tn); return
    if op == 'OneHot':
        b.add('OneHot', [I(0), I(1), I(2)], [out], axis=S(0)); return
    if op == 'LRN':
        b.add('LRN', [I(0)], [out], alpha=F(0), beta=F(1), bias=F(2), size=S(3)); return
    if op == 'NonMaxSuppression':
        b.add('NonMaxSuppression', [I(k) for k in range(len(ins))], [out], center_point_box=S(0)); return
    # unary activations / math
    if op == 'Swish':
        b.add('Sigmoid', [I(0)], [b._fresh('sw_sg')])
        sg = b.nodes[-1].output[0]
        b.add('Mul', [I(0), sg], [out]); return
    if op == 'Gelu' or op == 'GeluFast':
        b.add('Gelu', [I(0)], [out]); return
    if op == 'Relu6':
        b.add('Clip', [I(0), b.const_floats([0.0], 'r6lo'), b.const_floats([6.0], 'r6hi')], [out]); return
    if op in ('Relu', 'Sigmoid', 'Tanh', 'Erf', 'HardSwish', 'Softplus', 'Softsign', 'Abs', 'Ceil', 'Exp',
              'Floor', 'Log', 'Neg', 'Reciprocal', 'Round', 'Sign', 'Sqrt', 'Square', 'Identity',
              'GlobalAveragePool', 'GlobalMaxPool', 'Not', 'IsNaN', 'HardSwish'):
        b.add(op, [I(0)], [out]); return
    raise NotImplementedError(op)


def main():
    ap = argparse.ArgumentParser(description='Convert decoded Sentis v4 .sentis files to ONNX')
    ap.add_argument('inputs', nargs='+', help='.sentis files or directories')
    ap.add_argument('-o', '--out', required=True, help='output directory')
    ap.add_argument('--opset', type=int, default=18)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', nargs='*', help='only these GUIDs / stems')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i in args.inputs:
        p = Path(i)
        files += sorted(p.glob('*.sentis')) if p.is_dir() else [p]
    if args.only:
        only = set(args.only)
        files = [f for f in files if f.stem in only]
    if args.limit:
        files = files[:args.limit]
    report = []
    for f in files:
        try:
            m = build_onnx(f, opset=args.opset, verbose=args.verbose)
            onnx.checker.check_model(m)
            dst = out_dir / (f.stem + '.onnx')
            onnx.save(m, dst)
            report.append(dict(file=f.name, status='ok', nodes=len(m.graph.node), path=str(dst)))
            print(f'OK   {f.name}: {len(m.graph.node)} nodes', flush=True)
        except Exception as e:
            report.append(dict(file=f.name, status='error', error=repr(e)))
            print(f'FAIL {f.name}: {e!r}', flush=True)
    (out_dir / '_conversion_report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    ok = sum(r['status'] == 'ok' for r in report)
    print(f'\n{ok}/{len(report)} converted → {out_dir}')
    return 0 if ok == len(report) else 1


if __name__ == '__main__':
    sys.exit(main())
