"""Freeze the SegNeXt22 Hamburger NMF basis for independent ORT sessions.

Run from the repository root with numpy and onnx installed, for example

    python ml/scripts/export_face_parsing_segnext22_deterministic.py \
        --source pm-native/models/custom/face_parsing_segnext22.onnx \
        --output ml/evaluations/face_parsing/det-v2/face_parsing_segnext22_det_v2.onnx

Use a new output file. Validate on real samples before promoting the result.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper, shape_inference


SOURCE_SHA256 = "9573db10bfb82aa998a2fcc5409b7c669f3654d48b3f04f6d99e9a71ba158ae6"
SEED = 20261215
BASIS_OP = "/decode_head/hamburger/ham/RandomUniformLike"


def tensor_shape(info):
    tensor = info.type.tensor_type
    if tensor.elem_type != TensorProto.FLOAT:
        raise ValueError(f"Expected float32 for {info.name}")
    return [dim.dim_value for dim in tensor.shape.dim]


def signature(graph):
    image, = graph.input
    logits, = graph.output
    return {tensor.name: tensor_shape(tensor) for tensor in (image, logits)}


def freeze_basis(model):
    graph = model.graph
    if signature(graph) != {"image": [1, 3, 512, 512], "logits": [1, 22, 512, 512]}:
        raise ValueError("Unexpected source tensor contract")
    random, = [node for node in graph.node if node.op_type.startswith("Random")]
    if random.name != BASIS_OP or random.op_type != "RandomUniformLike":
        raise ValueError("Expected a single Hamburger RandomUniformLike")
    name, = random.output
    inferred = shape_inference.infer_shapes(model, data_prop=True)
    basis, = [info for info in inferred.graph.value_info if info.name == name]
    shape = tensor_shape(basis)
    if shape != [1, 512, 16]:
        raise ValueError(f"Unexpected NMF basis shape {shape}")
    # Retain the original ReduceL2, Clip, Expand and Div normalization path.
    rng = np.random.Generator(np.random.PCG64(SEED))
    data = rng.random(shape, dtype=np.float32)
    fixed = helper.make_node(
        "Constant", [], [name], name="/decode_head/hamburger/ham/FixedBasis",
        value=numpy_helper.from_array(data),
    )
    random.CopyFrom(fixed)
    # The shipped graph calls these image/logits. Publish the documented names.
    rename = {"image": "input", "logits": "output"}
    for info in (*graph.input, *graph.output, *graph.value_info):
        info.name = rename.get(info.name, info.name)
    for node in graph.node:
        for names in (node.input, node.output):
            for index, value in enumerate(names):
                if value in rename:
                    names[index] = rename[value]
    checker.check_model(model, full_check=True)
    return {"shape": shape, "dtype": "float32", "generator": "PCG64", "seed": SEED,
            "sha256": hashlib.sha256(data.astype("<f4").tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Wrong source revision. Expected the original SegNeXt22 fp16fold artifact")
    model = onnx.load_model_from_string(raw)
    source_signature = signature(model.graph)
    basis = freeze_basis(model)
    encoded = model.SerializeToString(deterministic=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(encoded)
    print(json.dumps({
        "source": {"sha256": SOURCE_SHA256, "bytes": len(raw), "signature": source_signature},
        "result": {"sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded),
                   "signature": signature(model.graph), "filename": args.output.name},
        "basis": basis, "opset": model.opset_import[0].version, "nodes": len(model.graph.node),
        "onnx": onnx.__version__, "numpy": np.__version__,
    }, indent=2))


if __name__ == "__main__":
    main()
