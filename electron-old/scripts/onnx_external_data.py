"""Check ONNX external weight names without loading weights or requiring ONNX at packaging time."""

from collections.abc import Iterable
from mmap import ACCESS_READ, mmap
from pathlib import Path


# Only follow message fields that can contain TensorProto (onnx.proto).
_CHILDREN = {
    "model": {7: "graph", 20: "training_info", 25: "function"},
    "training_info": {1: "graph", 2: "graph"},
    "function": {7: "node", 11: "attribute"},
    "graph": {1: "node", 5: "tensor", 15: "sparse"},
    "node": {5: "attribute"},
    "attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse", 23: "sparse"},
    "sparse": {1: "tensor", 2: "tensor"},
}


def valid_sibling(name: str, model: str) -> bool:
    return (name not in ("", ".", "..", model) and Path(name).name == name
            and not any(c in name for c in ("\\", ":", "\0")))


def _varint(data: mmap, end: int) -> int:
    value = 0
    for shift in range(0, 70, 7):
        if data.tell() >= end:
            break
        byte = data.read_byte()
        if shift == 63 and byte > 1:
            break
        value |= (byte & 127) << shift
        if byte < 128:
            return value
    raise ValueError("invalid protobuf varint")


def _fields(data: mmap, end: int):
    """Yield field number, wire type and either the varint or the field end; skip unread payloads."""
    while data.tell() < end:
        number, wire = divmod(_varint(data, end), 8)
        if not 0 < number < 2**29 or wire not in (0, 1, 2, 5):
            raise ValueError("invalid protobuf tag")
        if wire == 0:
            yield number, wire, _varint(data, end)
            continue
        size = _varint(data, end) if wire == 2 else (8 if wire == 1 else 4)
        stop = data.tell() + size
        if stop > end:
            raise ValueError("truncated protobuf field")
        yield number, wire, stop
        data.seek(stop)


def _string_entry(data: mmap, end: int) -> tuple[str, str]:
    entry = {}
    for field, kind, stop in _fields(data, end):
        if field in (1, 2):
            if kind != 2 or field in entry:
                raise ValueError("invalid ONNX string entry")
            entry[field] = data[data.tell():stop].decode("utf-8")
    if not entry.get(1):
        raise ValueError("missing ONNX metadata key")
    return entry[1], entry.get(2, "")


def _tensor(data: mmap, end: int, names: set[str]) -> None:
    storage = None
    metadata = {}
    for number, wire, value in _fields(data, end):
        if number == 14:  # data_location
            if wire != 0 or storage is not None or value not in (0, 1):
                raise ValueError("invalid ONNX data_location")
            storage = value
        elif number == 13:  # external_data: repeated StringStringEntryProto
            if wire != 2:
                raise ValueError("invalid ONNX external_data")
            key, text = _string_entry(data, value)
            if key in metadata:
                raise ValueError("duplicate ONNX external_data key")
            metadata[key] = text
    if storage or metadata:
        if storage != 1 or not metadata.get("location"):
            raise ValueError("expected EXTERNAL tensor with one nonempty location")
        names.add(metadata["location"])


def _walk(data: mmap, end: int, message: str, names: set[str]) -> None:
    has_graph = False
    for number, wire, stop in _fields(data, end):
        child = _CHILDREN[message].get(number)
        if child is None:
            continue
        if wire != 2:
            raise ValueError(f"invalid ONNX {child} field")
        if child == "tensor":
            _tensor(data, stop, names)
        else:
            has_graph |= child == "graph"
            _walk(data, stop, child, names)
    if message == "model" and not has_graph:
        raise ValueError("missing ONNX graph")


def verify_external_data(path: Path, declared: Iterable[str]) -> None:
    """Compare exact sibling names per model. Never open a path supplied by the graph."""
    names: set[str] = set()
    with path.open("rb") as source, mmap(source.fileno(), 0, access=ACCESS_READ) as data:
        _walk(data, len(data), "model", names)
    for name in names:
        if not valid_sibling(name, path.name):
            raise ValueError(f"unsafe ONNX external weight location: {name!r}")
    expected = set(declared)
    if names != expected:
        raise ValueError(f"ONNX externalData mismatch: unregistered={sorted(names - expected)}, "
                         f"unused={sorted(expected - names)}")


def verify_release_model(path: Path, declared: Iterable[str]) -> None:
    """An explicit restriction embedded in the reviewed graph also blocks release."""
    verify_external_data(path, declared)
    metadata = {}
    with path.open("rb") as source, mmap(source.fileno(), 0, access=ACCESS_READ) as data:
        for number, wire, end in _fields(data, len(data)):
            if number != 14:  # ModelProto.metadata_props
                continue
            if wire != 2:
                raise ValueError(f"{path}: invalid ONNX metadata_props")
            key, value = _string_entry(data, end)
            if key in metadata:
                raise ValueError(f"{path}: duplicate ONNX metadata {key}")
            metadata[key] = value
    if (metadata.get("research_candidate", "false").lower() != "false"
            or metadata.get("deployment_allowed", "true").lower() != "true"):
        raise ValueError(f"{path}: ONNX metadata does not permit deployment")
