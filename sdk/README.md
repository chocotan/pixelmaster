# PixelMaster SDK 0.1

PixelMaster's decoding, camera color processing, AI analysis/cache, masks, face repair, geometry, preview and export are owned by `pm-sdk::Session`. Electron's `pm-napi` bridge forwards processing calls to that same session. The SDK has no GUI/Electron/project-center dependency.

## Entry points

| API | Source / artifact | Use |
|---|---|---|
| Rust | `rust/pm-sdk` | Typed `Session`, `Recipe`, `SdkConfig`, frames and cooperative cancellation/progress |
| Node | `sdk/node`, `@pixelmaster/sdk` local npm archive | Independent Node service/script or Electron host, same native SDK |
| CLI | `rust/pm-sdk-cli`, `pixelmaster` | Headless analyze, preview, full export and recipe replay |
| C ABI v1 | `rust/pm-sdk-capi`, `libpm_sdk_capi.so`, `pm_sdk.h` | C/C++, ctypes/Python, C# P/Invoke, other native FFI hosts |

Qt and GPUI retain their existing adapters in this release; they can migrate to the same SDK through C/Rust respectively. Electron is the migrated production caller. No claim is made that those legacy adapters have already been replaced.

## Build and local distribution

```sh
cargo build --release --manifest-path rust/Cargo.toml \
  -p pm-sdk-cli -p pm-sdk-capi -p pm-napi

python3 scripts/package-sdk.py \
  --out build/pixelmaster-sdk-0.1.0-linux-x64
```

The packager refuses to overwrite an existing directory. It creates CLI, C shared library, header, C/Python examples, Node package including N-API binary, a local npm `.tgz`, config/recipe templates, notices and checksums. It copies no model weights or ONNX Runtime. This closure targets Linux x86-64; macOS/Windows qualification is separate.

System dependencies include the system LibRaw and JPEG/C++ libraries used by this build. `ldd lib/libpm_sdk_capi.so` and `ldd bin/pixelmaster` show the exact requirements on Linux. The default build includes the in-process wgpu renderer and requires a compatible GPU at first render/probe. `backend: "cpu"` explicitly selects CPU for AI analysis, retouch and RawNIND; it does not turn rendering into a CPU renderer. No Halide worker is built, started or required by the SDK.

## Configuration and relocation

A source-checkout configuration for testing can use absolute paths:

```json
{
  "renderBackend": "wgpu",
  "modelsDir": "/path/to/authorized/models",
  "ortLibrary": "/path/to/libonnxruntime.so",
  "cacheDir": "/path/to/persistent/cache",
  "backend": "cpu"
}
```

`renderBackend` defaults to **wgpu**. An explicit JSON/Rust value overrides `PM_RENDER_BACKEND`; unknown environment values return errors. Explicit `renderBackend: "halide"` or `PM_RENDER_BACKEND=halide` returns a retirement error before device creation, with no automatic fallback. The legacy enum/string value remains deserializable to give this explicit diagnostic.

`runtimeDir` and `workerPath` are removed. Configuration JSON rejects either field, including `null`; there are no compatibility aliases. The SDK neither discovers nor spawns a Halide worker. `SdkConfig::default()` reads no environment, discovers no repository and creates no GPU device. The explicit `SdkConfig::from_environment() -> Result<SdkConfig>` reads supported paths (`PM_MODELS`, `PM_RETOUCH_MODELS`, `PM_AI_CACHE_DIR`, `ORT_DYLIB_PATH`) and rejects `PM_RUNTIME_DIR` or `PM_HALIDE_WORKER` whenever present, including empty values. Remove those retired variables rather than setting them to an empty string. N-API construction (with or without JSON) and `scripts/start-electron.sh` propagate this retirement error before device creation.

`backend` defaults to `cpu` for photo-analysis models, local retouch endpoints and the owned RawNIND session, matching the accepted Linux route; rendering stays on wgpu GPU. Explicit `auto` is preserved and may fail provider calibration/resource checks; there is no silent policy rewrite. Legacy `cuda`, `metal` and `opencl` selections return errors. The SDK and N-API compile the `wgpu-backend` Cargo feature by default; build N-API with `cargo build --manifest-path rust/Cargo.toml -p pm-napi --release`. Capability queries and session construction remain lazy and never probe a GPU. Unsupported operations retain explicit errors.

`SdkConfig::from_file()` resolves relative resources against the configuration file directory. CLI uses it, so moving the entire distribution or invoking it from an unrelated cwd works. The Node example implements this same file-loading convention; direct Node/Rust/C configuration objects resolve relative paths once at session construction.

`retouchModelsDir` enables configured local retouch endpoints (`PM_RETOUCH_MODELS` with `from_environment()`). Enabled stages consume the strength-mixed float RGB output of their actual upstream dependencies; intermediate model results are not rounded to RGB8. Endpoint caches include upstream strengths, geometry, masks, model/provider identity and quality; changing an upstream dependency invalidates the affected downstream stages. Preview and native export are distinct views and are not promised pixel-identical. Weights remain external host-provided resources.

Face and body HLF instead share the native prepared RGB8 DAG with different presets. The independent controls are `faceHlSmooth` / `faceHlHigh` / `faceHlLow` and `retouchBodyHLSmooth` / `bodyHlHigh` / `bodyHlLow`, in 0..100 units; amount is nonlinear, and a zero main amount bypasses that branch. `retouchBodyHLSmooth` never invokes `body_hlsmooth.onnx`. The project exit preserves mask-zero pixels and alpha and restores the source HDR residual once; this is not original-photo or local-Halide gold parity.

Neutral gray preserves identity and small signed model residuals without a fixed brightness bias. The UI label remains “质感磨皮” (`retouchNeutralGray`), with independent native children “中性灰平整” (`skinSmooth`) and “中性灰立体” (`neutralGrayStereoscopic`); those children do not enable the model parent. Body neutral gray (`retouchBodyNeutralGray`) uses `sat(2*m*d/100)/sat(2*m)` for mask `m` and degree `d`, with zero mask protected and no second soft-mask multiplication. Its flattening/stereoscopic body channels are not bound, so endpoint fidelity does not establish visible effects or whole-body coverage. See the [stable processing and preview boundaries](../docs/technical/architecture.md#高低频与中性灰) and [execution resource contract](../docs/technical/execution-resource-contract.md).

The Node SDK, CLI and C v1 disable persistent analysis caching when `cacheDir` is omitted or `null`. Supply a directory to enable it. The native bridge used directly by Electron inherits `PM_AI_CACHE_DIR` or the user cache directory when the field is absent. Passing `null` to that bridge explicitly disables the cache. Separate sessions can use separate cache roots without changing environment variables. Cache entries include photo/model/pipeline identity, reject old analysis revisions, and publish atomically with independent temporary files. Installing/replacing models invalidates affected entries. `ortLibrary` is configured without changing `ORT_DYLIB_PATH`; because ORT is process-wide, conflicting libraries in one process are rejected.

## Independent CLI

```sh
/path/to/sdk/bin/pixelmaster defaults > recipe.json
/path/to/sdk/bin/pixelmaster probe --config /path/to/sdk/sdk.json
/path/to/sdk/bin/pixelmaster analyze portrait.ARW --config sdk-models.json
/path/to/sdk/bin/pixelmaster render portrait.ARW \
  --config sdk-models.json --recipe recipe.json --analyze --output result.jpg
/path/to/sdk/bin/pixelmaster render portrait.ARW \
  --config sdk-models.json --recipe recipe.json --preview 2048 --output preview.png
```

`defaults` produces the complete version-1 recipe and adjustment defaults. Render without `--preview` exports the full cropped/rotated output; preview is bounded and preserves aspect ratio. `--analyze` restores cache or runs models; `analyze --force` bypasses cache. Stdout is a JSON result; failures go to stderr and return a nonzero exit code.

## Rust

Add a path dependency to `rust/pm-sdk` in the source tree. This is a source crate; no crates.io publication is implied.

```rust,no_run
use pm_sdk::{Session, SdkConfig, Recipe, ExportOptions};
let mut session = Session::new(SdkConfig::from_file("sdk.json")?)?;
session.open("portrait.ARW")?;
let analysis = session.analyze(false)?;
let mut recipe = Recipe::default();
recipe.params.blemish = 60.0;
recipe.params.skin_smooth = 20.0;
session.export(&recipe, ExportOptions {
    path: "result.jpg".into(), format: "jpg".into(), quality: 95,
})?;
session.close();
# Ok::<(), anyhow::Error>(())
```

A session owns one active photo and one in-process wgpu renderer. Use separate sessions for independent photos and release them promptly. Rust methods require a mutable session for transitions; Node serializes each session through a mutex; C callers must serialize calls on a handle. Returned frames own their pixels independently of sessions. Resource release is deterministic through `close()` or drop/destroy.

`CancellationToken` is a thread-safe cooperative token; it can interrupt between decoding, inference, upload, rendering and encoding phases, but does not preempt individual GPU/ONNX kernels. Reset it before reuse. Rust `set_progress_handler()` reports coarse stages/fractions. Progress callbacks run synchronously and must not re-enter the same session.

## Recipes and image contracts

A recipe consists of `version: 1`, `params`, global `curves`, per-record `localCurves`, and optional `dcpProfilePath`. `Recipe::from_file()` resolves DCP paths relative to the recipe file. Future recipe versions fail explicitly. Curve records, finite normalized curve points and x order are validated. App-only unknown project metadata remains outside the SDK recipe.

Images returned by preview/region APIs are **owned tightly packed RGBA8, encoded sRGB, straight alpha, top-left origin**; row stride is width×4 bytes. Region coordinates are in the cropped/rotated output canvas. HDR-related adjustment parameters still produce SDR display pixels through these APIs; no floating HDR buffer format is promised by ABI v1. PNG/JPEG/TIFF exports use the same SDK processing pipeline, with full resolution independent of preview limits. The CLI and C v1 support JPEG, PNG and TIFF. Rust and Node also support `format: "exr"`, which requires `hdrEnabled: true` and writes the renderer's real straight RGBA32F output with linear Rec.709/sRGB primaries, D65, 100-nit reference white and peak metadata. It does not convert a preview's RGBA8 buffer into HDR. Active AI retouch composition, overlays and manual tools currently return an explicit unsupported error for EXR; they are never silently omitted. Source/pool limits still apply. Linux bounded export has completed a real 10000×10000 EXR/PNG run through the public backend; this is not a 100MP Halide pixel comparison or an all-effects SDK certification. Private spool creation currently requires Linux's verified anonymous-file backing; macOS and Windows return an explicit unsupported error before opening a spool path. Metal/DX12 rendering and safe native spool support still require qualification on those platforms. Exports use a same-directory temporary file and commit only after encoding and cancellation checks succeed; a failed export preserves the old destination. Export refuses to overwrite the opened source photograph.

Neutral comparison resets adjustments/curves while preserving crop geometry. DCP selection comes from the recipe; an absent DCP clears a previously selected one. The legacy Electron bridge preserves its old separate `setDcpProfile` call by explicitly copying that selected profile into the recipe it submits.

Manual liquify state has its own `version: 2`, separate from recipe/ABI v1: it saves the actual displacement/freeze fields and edge pinning, not a dab replay. Import rejects v1 explicitly; matching dimensions restore directly and cross-size imports resample. The frontend submits strokes/commands and displays backend-rendered frames. Photo changes wait for the manual-tool drain/save barrier; failures abort the change without discarding the current state. Source previews, edited results and the currently presented snapshot have distinct readiness and dependency checks; see [manual liquify and preview](../docs/technical/architecture.md#手工液化与预览).

Capabilities report SDK ABI/recipe/render/AOT/analysis versions, pixel format, cache configuration and missing model files. Wgpu reports compiled scopes without probing hardware; retired Halide reports `compiled: false` and no supported scopes. `AnalysisSummary` distinguishes masks from actual model repair through `hasRetouchPatches`, and includes warnings when faces exist but no model repair patch was produced. Face detection success alone is not a promise of model repair. Basic color/crop/export work without AI models; configure models and call `analyze()` before AI-dependent effects when no cached analysis was restored.

## Node, C and Python

See `node/README.md` / `node/index.d.ts`, or the source equivalents under `sdk/node`. Install the generated `.tgz` with npm into an independent project. No Electron dependency is installed by that package.

C header and ABI ownership/error documentation are in `include/pm_sdk.h`; examples are `examples/render.c` and `examples/render.py`. Build a C client with `-I/path/to/sdk/include -L/path/to/sdk/lib -lpm_sdk_capi` and an rpath or loader path for that directory. The Python example uses ctypes to load the same library, with no Python inference implementation.

## Validation

Migration evidence is recorded under `build/evidence/sdk-extraction/`, with CLI and C/Python evidence under `build/evidence/sdk-cli/` and `build/evidence/sdk-capi/`. The migration retains pre-refactor N-API pixel buffers for real RAW comparison, including neutral/color/portrait/geometry/crop. Core CPU tests cover lazy configuration/capabilities without GPU probing, explicit retired-backend rejection, strict retired worker/runtime JSON and environment rejection, environment-independent defaults, cache-root isolation, concurrent atomic cache writers, recipe version/curve validation and cancellation isolation. C tests cover ownership, nulls, JSON/version errors, and panic containment.

Model weights retain the usage/distribution restrictions in [Models and licenses](../docs/user/models-and-licenses.md). Separating this SDK does not change those rights. Models/ORT are intentionally separate host-provided resources.
