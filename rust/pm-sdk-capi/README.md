# PixelMaster SDK C ABI v1

This crate exposes the public `pm-sdk` session through a versioned C ABI. It
contains ownership/validation glue only: decoding, analysis, caches, effects,
preview, region rendering and export remain implemented by the SDK. The C and
Python examples load the same shared library directly and need no Electron.

## Build

Once the SDK crates are registered in the parent workspace, build from the
repository root:

```sh
cargo build --release --manifest-path rust/Cargo.toml -p pm-sdk-capi
cargo test --manifest-path rust/Cargo.toml -p pm-sdk-capi
```

Linux output: `rust/target/release/libpm_sdk_capi.so`. Other supported native
platforms use their usual `.dylib`/`.dll` names. Building a language wrapper does
not by itself qualify or bundle workers/models for another platform.

The public contract is `include/pm_sdk.h`. ABI generation is **1**, independent
of the package's 0.1.0 development version. Exported symbols contain `_v1_` so a
future incompatible ABI can coexist. The header statically checks frame field
layout on C11/C++11 compilers. The v1 frame is 72 bytes on 64-bit hosts.

## Inputs and errors

All input strings are borrowed NUL-terminated UTF-8. Configuration and recipe
objects use the SDK's camelCase JSON schema. Generate defaults with
`pm_sdk_v1_default_recipe`, then edit/save that JSON instead of duplicating
parameter defaults in every client.

Example explicit configuration (replace the absolute paths):

```json
{
  "renderBackend": "wgpu",
  "modelsDir": "/absolute/models",
  "cacheDir": "/absolute/cache",
  "ortLibrary": "/absolute/runtime/libonnxruntime.so",
  "backend": "cpu"
}
```

The default build includes wgpu and renders in process without a worker.
`renderBackend` defaults to `wgpu`; an explicit value overrides
`PM_RENDER_BACKEND`. Explicit `halide` returns a retirement error.
`runtimeDir` and `workerPath` are removed and rejected as unknown JSON fields,
including `null`; there are no compatibility aliases.
`backend` defaults to `cpu` for analysis, retouch and RawNIND while rendering
stays on wgpu. Explicit `auto` is preserved and can fail provider calibration
or resource budgets; it is never silently rewritten to CPU. Legacy `cuda`,
`metal` and `opencl` backend selections are rejected.
Models and the ORT library are needed when running AI analysis, but a basic
render/export workflow can operate without new model inference. `cacheDir:null`
disables disk caching. Model redistribution remains subject to each model's
existing manifest/license constraints.

Every operation returns an `int32_t` status:

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Invalid argument, null pointer, bad bounds or nonfinite/out-of-f32 value |
| 2 | Malformed JSON or invalid JSON schema |
| 3 | Unsupported recipe version |
| 4 | Public SDK operation failed |
| 5 | A Rust panic was caught at the ABI boundary |

A non-UTF-8 input string is code 1; well-formed UTF-8 that is invalid JSON/schema
is code 2. JSON floats must be finite and fit f32 before conversion into the SDK
parameter block. The SDK's public recipe validator also checks semantic recipe
constraints. Frame requests are bounded to 100 megapixels and signed 32-bit
coordinates. These checks reject invalid requests before GPU work is begun.

Metadata JSON is returned directly from the shared SDK. Call
`pm_sdk_v1_capabilities(session, &json)` to query SDK/ABI/recipe/render/AOT/analysis
versions, pixel/color contracts, configured cache/models and missing model names.
C v1 lists `jpg`, `png` and `tiff` in `exportFormats`. `pm_sdk_v1_export` also
accepts `jpeg` and `tif`. The `hdrExport` object keeps its JSON shape with an
empty `supportedScopes` array. The backend scopes also exclude HDR export.
This query is valid on a default lazy session and starts no GPU or inference.
Capabilities report wgpu's compiled scopes and Halide as retired with no scopes.
`pm_sdk_v1_probe_backend` separately starts/probes the configured backend and
reports actual device identity.

On a session operation failure, `pm_sdk_v1_last_error` returns borrowed UTF-8
text. The getter does not clear it. It is replaced/cleared by the next operation
or invalidated by destruction. Creation and default-recipe functions instead
have optional allocated error outputs, since they may fail without a session.
All returned JSON and allocated errors must be released by
`pm_sdk_v1_string_free`; never use `free` or free borrowed `last_error` text.

## Frames and lifetimes

- Frames contain top-left-origin, tightly packed **RGBA8**, encoded **sRGB** RGB,
  straight alpha; they are SDR display/export pixels, not F16/HDR buffers.
- `stride_bytes == width*4`; `data_len == stride_bytes*height`.
- A full preview reports `(origin_x,origin_y)=(0,0)` and its own width/height as
  `full_width/full_height`. Obtain original-photo dimensions from `open` JSON.
- Region frames report their native full-render-canvas origin and extent.
- Frame storage is independently owned and remains valid across other session
  operations and after session destruction. Release the frame once using
  `pm_sdk_v1_frame_free`; do not free `frame->data` separately or mutate fields.
- Every function using the **same session** must be serialized, including
  `last_error` and destruction. Different sessions can be owned by different
  threads subject to SDK/runtime limits.
- NULL is accepted by all free/destroy functions. Stale/arbitrary pointers,
  double frees, or destroying an active session violate the C caller contract.
  Panic guards cannot make invalid pointers or process signals recoverable.

## Direct C example

From the repository root on Linux:

```sh
cc -std=c11 -Wall -Wextra -Werror \
  -I rust/pm-sdk-capi/include \
  rust/pm-sdk-capi/examples/render.c \
  -L rust/target/release -lpm_sdk_capi \
  -Wl,-rpath,"$PWD/rust/target/release" -o /tmp/pm-sdk-c-example

/tmp/pm-sdk-c-example config.json portrait.ARW /tmp/preview.ppm
```

Optional positions are a recipe file, export-options file, and `--analyze`:

```sh
/tmp/pm-sdk-c-example config.json portrait.ARW /tmp/preview.ppm \
  recipe.json export-options.json --analyze
```

Use `-` as either optional JSON-file placeholder. Export options are explicit:

```json
{"path":"/absolute/output/result.jpg","format":"jpg","quality":95}
```

The preview example writes RGB PPM without an image library; production export
uses the SDK's JPEG/PNG/TIFF path. This example does not implement image effects.

## Python ctypes example

The Python example requires only the standard library and the same built SDK
shared library:

```sh
python3 rust/pm-sdk-capi/examples/render.py \
  --library rust/target/release/libpm_sdk_capi.so \
  --config config.json --photo portrait.ARW --preview /tmp/preview.ppm \
  --recipe recipe.json --export-options export-options.json --analyze
```

Omit `--analyze` when no new AI inference is desired. The SDK itself restores
valid cached analysis on `open`. JSON pointers use `ctypes.c_void_p` ownership so
Python does not silently convert/free C strings incorrectly. Borrowed frames
are copied before `frame_free`.

## Boundary tests

Rust unit/integration tests do not need model weights, an ORT dylib, or workers.
They cover ownership/free functions, fixed layouts, null/invalid pointers within
the documented contract, invalid UTF-8/JSON, unsupported recipe versions,
nonfinite/overflow values, dimensions, region overflow, export bounds and
persistent per-session errors. Image quality and cross-backend pixels are tested
by the shared SDK/core, not duplicated in this binding.
