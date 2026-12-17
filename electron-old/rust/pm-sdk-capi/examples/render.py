#!/usr/bin/env python3
"""Use the PixelMaster SDK C ABI directly via ctypes; Python stdlib only.

Example:
  python3 render.py --library ../target/release/libpm_sdk_capi.so \
    --config config.json --photo portrait.ARW --preview preview.ppm \
    --recipe recipe.json --export-options export.json --analyze

Omit --analyze for a decode/adjust/render workflow that does not require new AI
inference. Existing analysis caches are restored by the shared SDK itself.
"""
import argparse
import ctypes as C
import json
from pathlib import Path


class Frame(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("abi_version", C.c_uint32),
        ("width", C.c_uint32),
        ("height", C.c_uint32),
        ("stride_bytes", C.c_uint64),
        ("data_len", C.c_uint64),
        ("pixel_format", C.c_uint32),
        ("color_space", C.c_uint32),
        ("origin_x", C.c_uint32),
        ("origin_y", C.c_uint32),
        ("full_width", C.c_uint32),
        ("full_height", C.c_uint32),
        ("gpu_ms", C.c_double),
        ("data", C.POINTER(C.c_uint8)),
    ]


class SDK:
    """Ownership-only binding: all processing and state live in the SDK."""

    def __init__(self, library):
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.handle = C.c_void_p()
        specs = {
            "abi_version": ([], C.c_uint32),
            "session_create": ([C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)], C.c_int32),
            "session_destroy": ([C.c_void_p], None),
            "last_error": ([C.c_void_p], C.c_void_p),
            "default_recipe": ([C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)], C.c_int32),
            "capabilities": ([C.c_void_p, C.POINTER(C.c_void_p)], C.c_int32),
            "probe_backend": ([C.c_void_p, C.POINTER(C.c_void_p)], C.c_int32),
            "open": ([C.c_void_p, C.c_char_p, C.POINTER(C.c_void_p)], C.c_int32),
            "analyze": ([C.c_void_p, C.c_int32, C.POINTER(C.c_void_p)], C.c_int32),
            "render_preview": ([C.c_void_p, C.c_char_p, C.c_uint32, C.c_uint32, C.c_int32, C.POINTER(C.POINTER(Frame))], C.c_int32),
            "render_region": ([C.c_void_p, C.c_char_p, C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint32, C.c_int32, C.POINTER(C.POINTER(Frame))], C.c_int32),
            "export": ([C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p)], C.c_int32),
            "string_free": ([C.c_void_p], None),
            "frame_free": ([C.POINTER(Frame)], None),
        }
        for name, (arguments, result) in specs.items():
            function = getattr(self.lib, "pm_sdk_v1_" + name)
            function.argtypes, function.restype = arguments, result
        if self.lib.pm_sdk_v1_abi_version() != 1:
            raise RuntimeError("incompatible SDK ABI")

    @staticmethod
    def encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")

    def take_string(self, pointer):
        if not pointer.value:
            return None
        try:
            return C.string_at(pointer).decode("utf-8")
        finally:
            self.lib.pm_sdk_v1_string_free(pointer)

    def check(self, status):
        if status:
            error = self.lib.pm_sdk_v1_last_error(self.handle)
            message = C.string_at(error).decode("utf-8") if error else "no session error available"
            raise RuntimeError(f"SDK status {status}: {message}")

    def create(self, config):
        error = C.c_void_p()
        status = self.lib.pm_sdk_v1_session_create(self.encode(config), C.byref(self.handle), C.byref(error))
        message = self.take_string(error)
        if status:
            raise RuntimeError(f"create status {status}: {message}")
        return self

    def default_recipe(self):
        output, error = C.c_void_p(), C.c_void_p()
        status = self.lib.pm_sdk_v1_default_recipe(C.byref(output), C.byref(error))
        message = self.take_string(error)
        if status:
            raise RuntimeError(f"default recipe status {status}: {message}")
        return json.loads(self.take_string(output))

    def metadata(self, operation, *arguments):
        output = C.c_void_p()
        try:
            self.check(operation(self.handle, *arguments, C.byref(output)))
            return json.loads(C.string_at(output).decode("utf-8"))
        finally:
            self.lib.pm_sdk_v1_string_free(output)

    def save_preview(self, recipe, destination, max_edge=1600):
        pointer = C.POINTER(Frame)()
        try:
            self.check(self.lib.pm_sdk_v1_render_preview(self.handle, self.encode(recipe), max_edge, max_edge, 0, C.byref(pointer)))
            frame = pointer.contents
            if (frame.abi_version != 1 or frame.struct_size < C.sizeof(Frame)
                    or frame.pixel_format != 1 or frame.color_space != 1
                    or frame.stride_bytes != frame.width * 4
                    or frame.data_len != frame.stride_bytes * frame.height
                    or not frame.data):
                raise RuntimeError("unsupported SDK frame layout")
            rgba = C.string_at(frame.data, frame.data_len)
            rgb = bytearray(frame.width * frame.height * 3)
            rgb[0::3], rgb[1::3], rgb[2::3] = rgba[0::4], rgba[1::4], rgba[2::4]
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("wb") as file:
                file.write(f"P6\n{frame.width} {frame.height}\n255\n".encode("ascii"))
                file.write(rgb)
            return {"width": frame.width, "height": frame.height, "gpuMs": frame.gpu_ms}
        finally:
            self.lib.pm_sdk_v1_frame_free(pointer)

    def close(self):
        if self.handle.value:
            self.lib.pm_sdk_v1_session_destroy(self.handle)
            self.handle = C.c_void_p()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--photo", required=True)
    parser.add_argument("--preview", required=True)
    parser.add_argument("--recipe")
    parser.add_argument("--export-options")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--max-edge", type=int, default=1600)
    args = parser.parse_args()
    if not 1 <= args.max_edge <= 10_000:
        parser.error("--max-edge must be 1..10000")
    sdk = SDK(args.library)
    try:
        sdk.create(load_json(args.config))
        print("capabilities:", sdk.metadata(sdk.lib.pm_sdk_v1_capabilities))
        print("backend:", sdk.metadata(sdk.lib.pm_sdk_v1_probe_backend))
        print("photo:", sdk.metadata(sdk.lib.pm_sdk_v1_open, str(Path(args.photo).resolve()).encode("utf-8")))
        if args.analyze:
            print("analysis:", sdk.metadata(sdk.lib.pm_sdk_v1_analyze, 0))
        recipe = load_json(args.recipe) if args.recipe else sdk.default_recipe()
        print("preview:", sdk.save_preview(recipe, args.preview, args.max_edge))
        if args.export_options:
            print("export:", sdk.metadata(sdk.lib.pm_sdk_v1_export, sdk.encode(recipe), sdk.encode(load_json(args.export_options))))
    finally:
        sdk.close()


if __name__ == "__main__":
    main()
