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
  --workers build/backend-workers-v50 \
  --out build/pixelmaster-sdk-0.1.0-linux-x64
```

The packager refuses to overwrite an existing directory. It creates CLI, C shared library, header, C/Python examples, Node package including N-API binary, a local npm `.tgz`, a worker runtime manifest, config/recipe templates, notices and checksums. It copies no model weights or ONNX Runtime. The current prebuilt target is Linux x86-64; other platforms require their own decoder/runtime/workers and validation.

System dependencies include the system LibRaw and JPEG/C++ libraries used by this build. `ldd lib/libpm_sdk_capi.so` and `ldd bin/pixelmaster` show the exact requirements on the current platform. CUDA/OpenCL workers require their vendor runtime. CPU can be selected explicitly without a GPU. Halide is AOT: consumers need neither the Halide SDK nor a compiler to run these prebuilt workers.

## Configuration and relocation

A source-checkout configuration for testing can use absolute paths:

```json
{
  "runtimeDir": "/path/to/pixelmaster/build/backend-workers-v50",
  "modelsDir": "/path/to/authorized/models",
  "ortLibrary": "/path/to/libonnxruntime.so",
  "cacheDir": "/path/to/persistent/cache",
  "backend": "auto"
}
```

`runtimeDir` contains `pm-halide-worker-cuda`, `pm-halide-worker-opencl`, and/or `pm-halide-worker-cpu`, directly or under `workers/`. It is not a checkout search root. An optional `runtime.json` must declare compatible `sdkAbiVersion: 1`. Worker selection also executes the engine's existing protocol/render probes and embedded AOT revision checks.

`workerPath` pins one exact worker and bypasses directory selection. `backend` is `auto`, `cuda`, `opencl`, or `cpu`. Auto uses CUDA → OpenCL → CPU. Explicit selection reports failure instead of switching to a different backend. `SdkConfig::default()` does not discover a repository or mutate process environment; pass resource paths. `SdkConfig::from_environment()` is an opt-in convenience for existing launchers (`PM_RUNTIME_DIR`, `PM_HALIDE_WORKER`, `PM_MODELS`, `PM_AI_CACHE_DIR`, `ORT_DYLIB_PATH`).

`SdkConfig::from_file()` resolves relative resources against the configuration file directory. CLI uses it, so moving the entire distribution or invoking it from an unrelated cwd works. The Node example implements this same file-loading convention; direct Node/Rust/C configuration objects resolve relative paths once at session construction.

`studentModelsDir` optionally enables eight fixed local research skin endpoints (`PM_STUDENT_MODELS` with `from_environment()`). The original three recipe parameters are `studentTextured`, `studentNeutralGray`, and `studentBlemish`, all 0..100 and default 0. Execution is sequential: blemish → textured → neutral gray. Each model receives the preceding stage's strength-mixed float RGB result; intermediate outputs are not rounded to 8-bit. Endpoint caches track earlier strengths: changing an earlier stage recomputes enabled downstream stages, while the last stage's own strength reuses its endpoint. See [the cascade fix and brightness comparison](../docs/plans/student-model-cascade.md). They are whole-image effects in sRGB: interactive predictions use a stable preview capped at 1024 pixels on the long edge, zoomed regions use local context, and exports retain native resolution. Each view caches endpoints independently so comparison/zoom cannot evict slider predictions. CUDA is preferred with explicit CPU fallback; `new_research` retains the CPU reference. Large-image preview and native export are not pixel-identical. See [the performance fix](../docs/plans/student-model-performance.md) and `scripts/start-student-electron.sh` for GPU startup. Weight files and training evidence remain external and are not bundled. Setup, verified artifact identities, memory behavior and current limitations for the original three are in [the integration record](../docs/plans/student-model-integration.md).

Five additional controls default to zero: `studentFlw`, `studentFaceSkinUnify`, `studentBodyHLSmooth`, `studentBodyNeutralGray`, and `studentEyeHxs`. They follow the original three in that order and consume the preceding strength-mixed float result. Heads and bodies use 512×512 ROIs, each eye uses a 256×256 ROI, and endpoint differences are mapped back to the current native or preview image without replacing its original detail. Source semantic masks follow crop, rotation and flips; zero-mask pixels and supplied iris support are protected exactly. Body neutral gray uses `sat(2*m*d/100)/sat(2*m)` rather than ordinary strength mixing. Nonlinear face/body reshaping and long legs currently return an explicit error while a new local model is enabled. The SDK prepares portrait analysis when needed. Keep the complete local `pixelmaster2` directory available: three four-channel models live in sibling `runs-*` directories outside `exports`. See [the five-feature integration record](../docs/plans/student-feature-models.md) for pinned artifacts, ROI/mask adaptations and validation.

`cacheDir` omitted disables disk cache. Separate sessions can use separate cache roots without changing environment variables. Cache entries include photo/model/pipeline identity, reject old analysis revisions, and publish atomically with independent temporary files. Installing/replacing models invalidates affected entries. `ortLibrary` is configured without changing `ORT_DYLIB_PATH`; because ORT is process-wide, conflicting libraries in one process are rejected.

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

A session owns one active photo and one worker. Use separate sessions for independent photos and release them promptly. Rust methods require a mutable session for transitions; Node serializes each session through a mutex; C callers must serialize calls on a handle. Returned frames own their pixels independently of sessions. Resource release is deterministic through `close()` or drop/destroy.

`CancellationToken` is a thread-safe cooperative token; it can interrupt between decoding, inference, upload, rendering and encoding phases, but does not preempt individual GPU/ONNX kernels. Reset it before reuse. Rust `set_progress_handler()` reports coarse stages/fractions. Progress callbacks run synchronously and must not re-enter the same session.

## Recipes and image contracts

A recipe consists of `version: 1`, `params`, global `curves`, per-record `localCurves`, and optional `dcpProfilePath`. `Recipe::from_file()` resolves DCP paths relative to the recipe file. Future recipe versions fail explicitly. Curve records, finite normalized curve points and x order are validated. App-only unknown project metadata remains outside the SDK recipe.

Images returned by preview/region APIs are **owned tightly packed RGBA8, encoded sRGB, straight alpha, top-left origin**; row stride is width×4 bytes. Region coordinates are in the cropped/rotated output canvas. HDR-related adjustment parameters still produce SDR display pixels through these APIs; no floating HDR buffer format is promised by ABI v1. PNG/JPEG/TIFF exports use the same SDK processing pipeline, with full resolution independent of preview limits. Export refuses to overwrite the opened source photograph.

Neutral comparison resets adjustments/curves while preserving crop geometry. DCP selection comes from the recipe; an absent DCP clears a previously selected one. The legacy Electron bridge preserves its old separate `setDcpProfile` call by explicitly copying that selected profile into the recipe it submits.

Capabilities report SDK ABI/recipe/render/AOT/analysis versions, pixel format, cache configuration and missing model files. `AnalysisSummary` distinguishes masks from actual model repair through `hasRetouchPatches`, and includes warnings when faces exist but no model repair patch was produced. Face detection success alone is not a promise of model repair. Basic color/crop/export work without AI models; configure models and call `analyze()` before AI-dependent effects when no cached analysis was restored.

## Node, C and Python

See `node/README.md` / `node/index.d.ts`, or the source equivalents under `sdk/node`. Install the generated `.tgz` with npm into an independent project. No Electron dependency is installed by that package.

C header and ABI ownership/error documentation are in `include/pm_sdk.h`; examples are `examples/render.c` and `examples/render.py`. Build a C client with `-I/path/to/sdk/include -L/path/to/sdk/lib -lpm_sdk_capi` and an rpath or loader path for that directory. The Python example uses ctypes to load the same library, with no Python inference implementation.

## Validation

Migration evidence is recorded under `build/evidence/sdk-extraction/`, with CLI and C/Python evidence under `build/evidence/sdk-cli/` and `build/evidence/sdk-capi/`. The migration retains pre-refactor N-API pixel buffers for real RAW comparison, including neutral/color/portrait/geometry/crop. Core tests cover explicit configuration, cache-root isolation, concurrent atomic cache writers, recipe version/curve validation, cancellation isolation and runtime version rejection. C tests cover ownership, nulls, JSON/version errors, and panic containment.

Model weights retain the usage/distribution restrictions in `docs/08-模型来源与合规清单.md`. Separating this SDK does not change those rights. Models/ORT are intentionally separate host-provided resources.
