# Unified PixelMaster SDK implementation and acceptance

Completed 2026-11-30. SDK source is `src-tauri/pm-sdk`, CLI is `src-tauri/pm-sdk-cli`, C ABI is `src-tauri/pm-sdk-capi`, Node package source is `sdk/node`. Public integration/build/configuration documentation is `sdk/README.md`.

## Implemented architecture

- `pm-sdk::Session` owns worker selection, decoded source, RAW/DCP state, AI analysis and persistent cache restoration, semantic/portrait masks, automatic retouch patches, geometry, denoise preparation, curves, preview/region render, export and resource lifetime.
- Electron's N-API bridge forwards these operations to the SDK. It no longer owns a renderer, analyzer, model-directory discovery, mask math, or a second processing session state. App-specific project/preset/profile-directory operations remain in the adapter. Superseded `pm-napi/src/masks.rs` was removed after its implementation moved to SDK ownership.
- SDK construction is lazy. Runtime, model, cache and ORT paths can be explicit. No checkout discovery occurs inside the SDK. The desktop launch layer provides legacy repository discovery. File-based config/recipe resource paths resolve against those files, not invocation cwd.
- Per-session cache roots require no environment mutation. Cache writes have per-process/sequence temporary names for concurrent writers. ORT library configuration is explicit and process-wide, rejects conflicts, and does not modify environment variables.
- Recipe v1 serializes adjustments, global/local curves and DCP path. Unknown recipe versions and invalid curve records fail explicitly. C ABI v1 provides ownership-safe strings/frames and stable error statuses. Preview/region outputs are owned packed straight RGBA8 sRGB with documented extents and lifetime.
- Node's `PixelMaster.open()` creates an independent session/photo; close/cancel/reset APIs are provided. Rust additionally provides cooperative cancellation tokens and coarse progress callbacks. Individual ONNX/GPU kernels are not preempted.
- The SDK reports capabilities and actual retouch-patch availability. Successful face detection alone does not claim that model repair succeeded. Export refuses the opened source path.

## Validation performed

### Migration fidelity

Before extraction, the actual N-API addon, source adapter and RAW preview buffers were preserved under `build/evidence/sdk-extraction/`. Five recipes were evaluated: neutral, portrait repair/flattening, color/skin temperature/tint, facial geometry, and crop.

The migrated desktop bridge and standalone Node package each returned **byte-identical RGBA buffers** to the pre-extraction baseline for all five recipes. Evidence: `equivalence.json`, `equivalence.log`, `baseline-*.rgba`, and `recipe-*.json`.

Node checks also passed for independent session state, retained output-frame ownership, cancellation/reset, closed-session rejection, explicit runtime requirement, and source-overwrite refusal.

### Automated tests

Final root test run (`final-tests.log`):

- pm-ai: 87 library tests passed, 1 ignored; 3 active integration tests passed, other existing model-dependent tests remain explicitly ignored.
- SDK contracts: 5 passed.
- C ABI: 9 unit + 5 integration tests passed.
- CLI: 8 passed.
- Electron: typecheck, 4 tests and production bundle build passed.
- Packaged Node SDK integration test passed after offline local npm installation in an unrelated `/tmp` consumer project.

All new SDK/adapter targets built in release mode. Rust example `pm-sdk --example render` successfully exported the actual RAW through the typed public SDK.

### CLI and C/Python

Independent child acceptance reports are in `build/evidence/sdk-cli/REPORT.md` and `build/evidence/sdk-capi/REPORT.md`.

CLI completed 22 positive/negative command cases, including RAW cache analysis, PNG/JPEG preview, 4688×7028 full export, invocation from `/tmp`, config-relative paths, bad options and bad recipes. C and Python directly loaded the same shared library and produced byte-identical preview/export files. C/Python region/frame lifetime checks passed. C11/C++11 header layout checks and example compilation passed.

The C ABI subsequently added capability querying; the final library (not an older intermediate hash recorded in early C evidence) is the one included in the distribution checksums.

### Distribution

`build/pixelmaster-sdk-0.1.0-linux-x64/` contains CLI, shared library, header, examples, local Node npm archive, verified prebuilt workers, configuration/default recipe templates, notices and checksums. Models and ORT are not copied.

`package-verification.json` records running the bundle from `/tmp`: packaged-worker probe, basic RAW preview, fresh AI analysis (`fromCache=false`, actual repair patches present), cached analysis (`fromCache=true`), offline npm install, external Node consumer preview/full export and Node API integration tests. `backend-checks.json` also records successful explicit CPU and OpenCL real RAW previews; automatic selection used CUDA/RTX 5090. All bundled file checksums were checked against `SHA256SUMS.json` after the tests.

### Desktop

The real Electron IPC test passed (`electron-smoke.log`): RAW open, AI/cache, portrait labels, adjusted preview, native region and complete 4688×7028 JPEG export. This isolated Xvfb test used its 2D canvas fallback; production pixel processing still used the selected Halide worker.

The updated live desktop application was also inspected through Electron CDP using the agent-browser workflow. The actual portrait tab displayed cached analysis; the face-repair slider was operated and undone. `desktop-sdk.png` and `desktop-snapshot.txt` record the live state. The screenshot was read to inspect the actual preview. The packaged CLI preview was also read and inspected.

## Explicit boundaries

This delivery validates the prebuilt Linux x86-64 runtime on this machine and the public Rust/Node/CLI/C interfaces. It does not claim Windows/macOS qualification or new SDK wrappers for every language. Python is demonstrated through ctypes. Existing Qt/GPUI adapters remain available and have not been migrated in this release; Electron is the current migrated application.

No model weights or model training changes are included. The existing model provenance/usage restrictions remain unchanged. SDK caches use the existing photo/model metadata identity and pipeline revision boundary; they are not a cryptographic re-hash of every input file on every open. SDK/CLI/C entrypoints use the same processing implementation, not independent algorithm copies.
