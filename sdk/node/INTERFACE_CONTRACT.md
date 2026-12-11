# SDK / NAPI / Node interface contract

`PixelMaster.capabilities()` describes a fresh lazy session. Wgpu is built and selected by default. Construction and capabilities never create a GPU device or worker; `rendererIdentity` is `null` until that session has an engine. `renderBackends` reports wgpu's compiled scopes and retired Halide as `compiled: false` with no supported scopes. Explicit `renderBackend: 'halide'` (or an unoverridden `PM_RENDER_BACKEND=halide`) returns a retirement error, never a fallback. Removed `runtimeDir`/`workerPath` fields are rejected at the JSON boundary, including `null`; there are no aliases. Native construction rejects retired `PM_RUNTIME_DIR`/`PM_HALIDE_WORKER` variables whenever present, including empty values. `backend` defaults to `'cpu'` for analysis, retouch and RawNIND, matching the accepted Linux route; rendering stays on wgpu GPU. Explicit `'auto'` is preserved and remains subject to provider calibration/resource checks. Use `await photo.capabilities()` for an opened photo's observed identity; its nested keys match the existing native `GpuIdentity` contract (snake_case, including `backend`, `name`, `uuid`). Closing the native session returns identity to `null`.

The ABI remains 1. Existing `pixelFormat: 'rgba8'` and `colorSpace: 'srgb'` describe owned straight-alpha **preview** pixels. `exportFormats` lists canonical `jpg`, `png`, `tiff`, `exr`; existing jpeg/tif aliases remain accepted. `renderBackends[].compiled` means the route is in this addon, not that hardware has been probed. Uncompiled routes have no supported scopes. Runtime configuration, device availability, source extent and the documented limitations still apply.

`hdrExport` describes EXR export: RGBA F32, linear Rec.709/D65, reference white 100 nit, straight alpha. Current public image decode/storage is RGBA F16; F32 output does not restore precision lost during that decode. HDR is an export path, not a Float preview API. The current SDK rejects active HDR overlays, AI retouch and manual tool composition. Wgpu full-frame pixel-buffer APIs use the existing extent envelope (4096 by 8192, at most 25,165,824 pixels); bounded file export is a separate route that requires Linux private spools and sufficient host/disk/GPU budgets. Metal/DX12 and non-Linux private spools are not qualified. These limitations are public capability data, not acceptance logs.

`photo.export()` and native `exportRecipe` / `exportPhoto` return optional `hdrColorMetadata`: `{ primaries, whiteXy, referenceWhiteNits, peakLinear, transfer }`. All values come from the actual encoded `HdrFrame.color`, not from recomputing a recipe peak. SDR returns no metadata (native JS may expose null or omit it). Old serialized SDK results without this field remain readable. Old addons may omit the new capability fields.

```js
const photo = await sdk.open('photo.png');
photo.onProgress((error, event) => {
  if (error) { handleError(error); return; }
  updateProgress(event);
});
const capabilities = await photo.capabilities();
photo.setAdjustments({ hdrEnabled: true, hdrMaxEv: 0.5 });
const result = await photo.export({ path: 'photo.exr' });
console.log(result.hdrColorMetadata?.peakLinear);
photo.onProgress(null); // Replacement also releases the preceding registration.
await photo.close();   // Clears callback before native resources are closed.
```

`onProgress` uses the existing native error-first callback unchanged. Notifications are nonblocking, TSFN is unreferenced, and polling (`bridge.getProgress()`, `clearProgress()`) remains available. The wrapper stores no callback or event-listener collection. A native addon without `setProgressCallback` throws an explicit unsupported error. Registration errors and callback error arguments are propagated unchanged. A callback already queued before clear/close may still run; clearing prevents future dispatch. As with the native API, application callback exceptions belong to the host's normal uncaught-exception policy.

Cancellation uses a typed `SdkCancellation` error (including through anyhow context), mapped to NAPI `Cancelled`; unknown error chains retain `GenericFailure`. Each operation captures the native cancellation generation before waiting for the Session mutex. `cancel()` advances that generation and latches the running operation's legacy NN bool; `resetCancellation()` permits future requests and never revives queued/running old requests. A successful file commit remains successful if a later progress callback cancels. `seq` remains notification order only.

`Photo.revisionSnapshot()` reads actual accepted backend state and SDK-owned RAW lineage without initializing an absent source, GPU, worker, analysis or model. No source returns null. Wgpu reports source content identity, independent native sidecar producer revisions/keys, accepted graph keys and adapter-owned curves/RAW amount. The legacy Halide snapshot union remains in ABI v1 for compatibility, but no production SDK session creates a Halide backend. It does not fabricate an AOT worker or common epoch. Nonparticipating RAW AI/tensor/aux state is null. Snapshot integers are decimal strings to preserve u64 keys in JavaScript. SDK analysis/retouch payload keys identify scoped content, not independent version counters; Rust `capture_revision_witness`/`verify_revision_witness` additionally retain and compare the exact immutable analysis Arc. These readouts do not claim a unified cross-backend/global transaction epoch.

## Explicit remaining snapshot contract

The public bridge currently maintains an immutable analysis handle for warp-grid evaluation, a cancellation token, and progress notifications. It does **not** route one atomic backend snapshot containing observed renderer generation plus independent source, AI transaction, tensor and auxiliary publication revisions. Some backends expose individual internal revisions, but the selected backend abstraction does not provide a complete uniform snapshot route. A future API needs actual backend-provided revision values and defined acquisition/commit timing for each version; progress counts cannot substitute. Existing caller guards remain unchanged. This interface delivery makes no unified-epoch or typed-cancellation claim.

## Reproducible local verification

Current Linux default-addon CPU smoke (after the parent builds `pm-napi` without feature overrides):

```sh
PM_SDK_NATIVE_ADDON="$PWD/electron/native/pm_napi.node" \
  node --test sdk/node/test/default-native.test.cjs
```

Point `PM_SDK_NATIVE_ADDON` to the parent-built/copied default `pm_napi.node`. This smoke creates no renderer, worker, model or GPU: it checks default capabilities, lazy snapshots, retirement errors, config precedence and stale worker/runtime independence.

The prior `ml/tools/run_interface_contract.py` default/Halide-versus-opt-in-wgpu matrix is historical pre-retirement evidence, not the current default-addon acceptance command. It reuses the 130 builder, frozen Rust workspace and fixed local native provider pins. Cargo uses offline/locked mode and separate default/wgpu targets. Both actual Node 24 and installed Electron in Node-host mode rerun the original seven checks plus public capability, EV .5/3 metadata and callback contracts. A Rust readback probe compares encoded EXR attributes to NAPI results and reads SDR dimensions; the original EXR F32/non-half-alpha and pixel gates remain required. Two long comparison images are emitted by the original real-photo pipeline. Production addons are hashed before building and after verification and never overwritten.

The independent registered/unregistered whole-source snapshots retain concurrent owner changes. A passing frozen interface test does not override a nonquiet main-source gate, certify Electron GUI, full 100MP exports, physical VRAM or performance.
