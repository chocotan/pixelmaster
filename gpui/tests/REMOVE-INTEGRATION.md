# Remove module handoff

The production graph lives in `src-tauri/pm-halide-worker/halide/generator/graph/remove.h`
and is registered by `remove_cache.cpp` in the existing AOT worker. The native JIT
check now includes that production header directly. The original handoff guidance
below describes its contracts; passing the JIT check alone does not establish UI
or production worker acceptance.

## Current verification evidence

- CUDA development worker build and its generator/color contracts: exit 0.
- `eye_repairs_change_pupils_and_preserve_outside_pixels`: exit 0, 1 passed;
  real AOT red/pet pupil darkening, catchlight, unchanged outside pixels and
  byte-identical preview/export.
- `production_lama_model_smoke` with the manifest-verified model and packaged
  ONNX runtime: exit 0, 1 passed, including `.pmp` save/load, photo switching
  and replay into a fresh worker with preview/export equality.
- `remove_export_then_empty_export_reloads_clean_source`: exit 0, including
  cumulative repairs, automatic/manual coexistence, rollback, empty-document
  cleanup and cancelled/replaced-source tensor rejection.
- Native test of the production graph: exit 0, Clone/Heal/Remove/eye/catchlight,
  dust, feather, opacity, ROI/order and full-frame/tile byte parity.

New Find Dust and Visualize Spots generators, sealed diagnostic protocol and
GPUI subscriptions are awaiting their current AOT and pixel smoke results.
Interactive UI acceptance and updated CPU/OpenCL artifact gates remain pending.
OpenCL has no available runtime device; its previous build evidence predates
these new generators.

## UI / document API

- Add `mod remove;` to `gpui/src/main.rs`, `pub mod remove;` to panels/mod.rs.
- Share `Entity<panels::remove::RemoveSession>` between `RemovePanel::new(session,cx)`
  and `RemoveCanvas::new(session,cx)`.
- Mount `RemoveCanvas` as the last positioned image child only when Remove is active.
  Call `set_geometry(ImageViewport { x,y,width,height }, local_origin, [source_w,source_h], cx)`
  with window-space image bounds and parent-relative origin, including fit/zoom/pan.
  Preserve CanvasView panning in other modes. The overlay handles drawing,
  interpolation, Alt-click source editing, target-pin dragging, and release outside.
- Subscribe to `RemoveChange(RemoveDocument)`: persist it in the active PhotoState,
  queue a bridge command with that photo's epoch, and keep dirty/project undo behavior.
  Store only the document; generated pixel data is a revisioned worker cache.
- Subscribe to `RemoveRequest`: `FindDust` runs the bounded diagnostic analysis;
  `RefreshSource { index, avoid }` ranks sources excluding the old source radius;
  `Visualize { enabled, threshold }` renders a temporary diagnostic display. Return
  resolved source offsets into the document and call `changed`. Diagnostic bytes
  must never replace Inpaint or be used by export.
- On photo switch call `replace_document`; set `tool.lama_available` from the actual
  model/session state, and write renderer failures to `tool.error`.

## Single-worker graph integration

`generator/graph/remove.h` is the production Halide graph extension in the
existing cache AOT generator (not a new process, not JIT in the app). Register
bounded cache entry points for `source_scores`, `spot`, `pupil`/`eye`, `dust`,
`visualize`, and `patch`. Keep production schedules in the existing generator.
Input to spot/eye is full-source-coordinate scene-linear RGB. Diagnostics take
normalized display RGB after color/tone. `points(i,0/1)` are source pixel coordinates,
radius is normalized radius times original long edge (minimum 1 pixel), dx/dy are
normalized offsets times original width/height INDEPENDENTLY. Never multiply both
offset components by long edge. The graph accounts for pixel centers with -0.5
bilinear index conversion.

For each edited document replay from the immutable original source in order. The
next operation must read the already repaired source, including earlier patches
outside its own target ROI. Resolve automatic source scores once from a fixed
full-frame proxy and persist the offset; crop/preview/export must reuse it. Call
`ranked_source_offsets` on the 48 Halide scalar scores. If no annulus fits, use a
clamped deterministic neighboring source, or report that manual Alt source selection
is required; do not let preview and export search independently.

`spot` returns actual RGB and coverage. Heal/Remove perform normalized separable
Gaussian convolution of target minus source over the stroke surroundings; Clone
copies bilinear source RGB. Zero feather uses an explicit hard disc (no division by
zero). Supply full image reads for Gaussian support and displaced sampling; a
target-only ROI is insufficient. Cache schedules must cap allocations/kernel spans
under the existing resource budget and report unsupported oversized work as an error.
The graph itself has no unbounded host allocation or alternate pixel fallback.

Replay results are packed by `patch(result, union_coverage)`. Feather/opacity are
already blended in linear light; alpha therefore marks binary edited support so
the existing Inpaint compositor does not blend them twice. **Flatten all overlapping
patches into disjoint tiles with cumulative coverage** before publishing: existing
Inpaint lookup is later-rectangle-wins and a transparent newer rectangle can hide
an older patch. Keep original source RGB outside support byte-identical. This is
especially important for deletion/reordering and overlapping feathered strokes.

Implement `RemoveRenderer` in the serial bridge worker. `apply_document` validates
the document and generated ROI/byte lengths, discards stale source identities, and
publishes exactly once. `publish` borrows `[([u32;4], &[u8])] from `RepairPatch` and
calls existing `ProductHalideEngine::set_inpaint_patches`. The bridge must check
photo epoch before evaluation AND publication, and keep source switch/publication
on the same serialized queue. If publication can race a source load, add a facade
method that accepts expected `(source_id,source_revision)` under source_transition;
the existing source_identity + set_inpaint calls alone are not an atomic guard.

The existing Inpaint envelope is 16 tiles of maximum 1024x1024; the document limit
(128 operations) does not bypass it. Over-budget documents must fail transactionally
and keep the previous accepted cache, with a visible error. Preview/export share
the same accepted Inpaint revision and the existing warp-aware compositor.

## AI boundary

Preserve existing portrait retouch and its patches. LaMa is an explicit additional
mode, not upstream generative Remove. Use existing `LamaInpaint` as
`PreparedModelExecutor` through `tensor_boundary::execute_halide_ai`: Halide owns
mask rasterization, ROI preparation and restored patch composition, ONNX owns
inference. Do not call the old direct `infer(RgbImage,GrayImage)` Rust pixel path
from this integration. ProductHalideEngine currently keeps its HalideEngine private;
expose a bounded prepared-transaction method or add the transaction to the existing
worker bridge. Combine retouch and manual Remove in the accepted cumulative patch
history rather than allowing one to overwrite the other's sidecar. No models or
ONNX files are added by this branch; an installed model must prove availability.

## Upstream capability and attribution

Pinned LightCraft commit: `b70ae1741e8236757377ca85eecaafb8788a82ab` (MIT).
Notice: `LightCraft-MIT.txt`. Upstream read-only checkout matched the pin.

| Source | SHA-256 | Adaptation |
| --- | --- | --- |
| crates/pipeline/src/spots.rs | 6d3d3f8371e9f24fcd9b7cb4075bf05c25c56e0336a0beec7f8679e5048b10dd | ring ranking, normalized surrounding-tone heal, clone feather converted to Halide; pixel-center convention corrected |
| crates/pipeline/src/redeye.rs | cc22f0cd77d2a97a320a0660699bd65806a4cedb3ab46fcbb7546fc637880d51 | 40x40 pupil grid, red/pet gates, darkening/catchlight converted to Halide |
| crates/develop/src/settings.rs | 8df6fad19e7810dc498ce4d4cec8edb0e035922150caa4a9394f2b1d290189f9 | normalized source-relative model; combined ordered spot/eye history |

Also adapted `pipeline/src/{visualize,dust}.rs` high-pass and dust/texture thresholds
from the same commit (record their hashes in the main upstream ledger when moving
the graph). Host dust grouping works on already extracted candidate point geometry.
Differences: Halide separable Gaussian vs upstream raster Gaussian, original GPUI
interface, unified operation order, explicit alpha packing. No parity against an
Adobe algorithm or output is claimed. Upstream Remove is auto-source Heal, **not
generative fill**. Implemented upstream tools: Remove/Heal/Clone, source refresh,
Find Dust, Visualize Spots with threshold, Red Eye/Pet Eye with pupil size, darken
and catchlight, delete selected/all. No upstream unavailable generative capability
is fabricated.

## Reproducible checks and remaining acceptance

```sh
cargo test --offline --manifest-path gpui/tests/remove_contract/Cargo.toml
c++ -std=c++17 -O1 -I"$PM_HALIDE_ROOT/include" gpui/tests/remove_native.cpp \
  -L"$PM_HALIDE_ROOT/lib" -Wl,-rpath,"$PM_HALIDE_ROOT/lib" \
  -lHalide -lpthread -ldl -o /tmp/remove-native-check
/tmp/remove-native-check /tmp/remove-patch.rgba
```

Native JIT exists only in this test, using the existing verified Halide SDK. Tests
exercise real patch bytes, non-square sampling, exact outside support, displaced
source outside ROI, forward/reverse repeated operation order, Gaussian healing,
automatic Remove, red/pet-eye + catchlight, dust candidate filtering and
whole/tile RGBA equality. Rust tests exercise geometry, serialization, hostile
input, stale identity, refreshed sources, dust shape grouping and gestures.
`remove_ui_compile.rs` type-checks both actual GPUI views against gpui-kit 0.6.

After worker integration the main session must additionally run the product's
real accepted-sidecar preview/export contracts, explicit restart/replay tests,
interactive rendering/selection checks without controlling the user's desktop,
and benchmark AOT cache bounds. Graph tile equality has passed; a fully wired
product preview/export roundtrip has not been claimed by this branch.
