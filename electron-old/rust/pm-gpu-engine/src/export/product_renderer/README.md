# Bounded production export integration

The QA package at `ml/tools/bounded_export_probe/` now normally depends on the registered
`pm-gpu-engine` and `pm-engine` crates. It does not include production sources with `#[path]`.
The parent owns root registration; this worker does not edit root/Cargo/SDK/Core algorithms.
Historical pre-registration probe wiring/execution is retained under
`ml/qa/wgpu-phase3/bounded-export/historical-registration-probe/` and is not public-entry evidence.

Parent root hooks:

```rust
// pm-gpu-engine/src/export/mod.rs
pub mod product_renderer;

// engine/src/backend/wgpu_adapter.rs
#[path = "wgpu_backend/bounded_export.rs"]
pub mod bounded_export;
// Re-export its three public APIs through backend/mod.rs as needed by SDK.
```

The only new WGSL component is `source_mip.wgsl`. Register the exact
`source_mip_shader_source()` result against that disk file. Its uniform is 32 bytes;
`source_mip_actual_disk_shader_and_uniform512` parses, validates, and saves the actual source.
All other GPU work calls the existing S1/S2/S4/S5/S6Tile/S7 builders/factories.
`pose.rs` compiles the original `sidecars/portrait_pose.rs` directly from disk: no copied pose math.

## Typed API and stage order

1. Capture `JobSnapshot` and implement `JobSnapshotCurrent`. Pins represent the real source,
   analysis/prepared/guide, masks/local controls, repair, warp, curves/DCP, AI/tensor,
   provider/model, executable/shader/assets/device, and cancellation generation.
   Explicit absence must be hashed as a real material state, never an all-zero placeholder.
   `commit` must hold the owner's publication lock across its final current check and rename.
2. Lend the engine's **existing** `TexturePool` and `LutRegistry`; retain source, guide,
   old frames/assets, runtime buffers and sidecars under their existing reservations.
   Supply the SAME `Arc<dyn CheckpointLedger>` used for all retained source/runtime/spools.
   This API does not create a second pool or overwrite its staging/sidecar reservations.
3. `OriginalLinearReader` is a read-only hook to existing SourceBuild: F32 reader windows are
   copied directly; F16 decoding/gamma cleanup uses existing S0. No full F32 source clone.
4. `SourceMipFactory::prepare` evaluates original-density ceil-half GPU windows, retains only
   the selected and first <=512 guide mip, and unlinks intermediate levels at last use.
   Level zero remains in the original reader. `prepare_detail_guide` calls the ORIGINAL S2
   guide producer on that global mip. `measure_tone_statistics` and
   `measure_global_portrait_statistics` call the original global analysis producers.
   `measure_original_poses` calls Core's original source-semantic pose producer.
5. `S1S2Factory::prepare` writes actual scene-linear F32 scene and global F32 SourceFields into
   two private typed rasters. It uses GPU-proved S1 integer tap windows, the real signed halo,
   accepted repair composition and the global local-dehaze grid. The fields identity comes
   from `source_fields_producer`, including original source/geometry/mask/warp/shader/device
   dependencies; it is not a dummy geometry revision. An active repair/local grid without
   its real input is an error.
6. Build the real `PortraitStreamPlan`/`StreamEpoch` using those descriptors and the actual
   original mask/semantic/occupancy/statistics materials. `PreparedS2Canvas::run_portrait`
   consumes these rasters and runs the existing entire S3 DAG, including checkpoint,
   dominant, and Moisture OriginalCanvas. S2 rasters are released after S3's last use.
7. Obtain the candidate's `OutputReader`; pass its ACTUAL `max_window_pixels()` as
   `ProductResources.prepared_window_pixels`. S6's upstream W can exceed that lease;
   the renderer gathers W in separately guarded row blocks rather than expanding S3's lease.
8. Construct `ExportProductRenderer` with `ProductResources` and `ProductWindows`.
   It recomputes original S1 scene/fields/straight alpha for the required signed W halo,
   consumes the real S3 scene, and executes S4 -> S5 -> S6TileFactory -> S7. HDR uses separate
   F32 display, R32 headroom, F32 fields and original S1 alpha. SDR uses the existing legacy
   F32-input/F16-RNE S6 boundary and byte quantization; it does not add another rendition.
9. The existing `ExportJob`'s source is the ORIGINAL selected mip, with the ORIGINAL snapshot
   source identity. `renderer.source_windows()` supplies its actual tap-proof planner.
   The prepared S3 reader is a separate typed resource, not relabelled as the original source.
   Use `execute_to_raster` with the final output raster and then
   `engine::bounded_export::encode_bounded_export` with the requested file format.

`ExportResult` exposes `path`, `width`, `height`, `bytes`, `output: OutputContract`,
`report: ExportReport`, and `snapshot: JobSnapshot`. It also retains the encoded-output disk
lease for its owner. SDK should preserve/transfer that owner at its file-publication boundary
rather than manufacture an uncharged retained intermediate.

The current engine facade has no public immutable resource snapshot/lending API for the
existing private pool, registry and source. Parent integration must supply that **pure resource
hook**; creating a new small pool or a second registry that overwrites the existing registry's
asset accounting is invalid. Accepted typed spool entries also need the parent's existing graph
cache publication hook; this module intentionally does not mutate the old graph on failure.

## Transaction and encoder behavior

`TypedRaster` reserves disk before creating a 0600 private file; it verifies inode, link count,
length and sealed mtime/ctime, accepts only exact plan-order core coverage, and exposes a reader
only after full coverage + sync. Clones retain the same FD owner and quota until the last reader
is dropped. Failure or final owner drop unlinks only the file whose inode it owns, closes the FD,
then releases quota. No external clonable FD is exposed.

`PrivateOutput` creates a private file in the target directory, reserves a hard output bound,
checks every write/seek, syncs before publication, validates unchanged old-target identity, and
renames only under `JobSnapshotCurrent::commit`. Earlier errors leave the old target untouched.
All temporary files are removed by their owners on failure. No fallible encoding work follows
rename.

EXR calls the installed exr crate's sequential, lossless F32 scanline block writer and preserves
Rec.709/D65, linear transfer, 100 nit reference white and `2^EV` peak metadata. JPEG calls the
installed jpeg-encoder's baseline interleaved row API; progressive/optimized whole-frame paths
are disabled. Installed image PNG/TIFF facades only accept whole slices, so the no-new-dependency
fallback serializes standard lossless uncompressed PNG row blocks and baseline straight RGBA8
TIFF seek/row blocks. Formats are never silently substituted.

`ExportReport` is the existing conservative MemoryAudit report. Actual pool peaks come from the
real shared pool; actual host/disk reservations come from the supplied ledger. Physical process
RSS/PSS/VRAM and allocated disk blocks are separate measured acceptance artifacts, never inferred
from MemoryAudit.

## Verification and remaining acceptance boundaries

- True PNG/TIFF/JPEG/EXR encoding and independent decoder checks pass; EXR F32/alpha is bit exact.
- Cancellation/stale/current failure before encode/block/commit, byte quota failure, target
  replacement, old-target sentinel, incomplete/overlapping raster, nonfinite pixels, short read,
  final reader/FD/quota release, and actual odd GPU mip reductions have tests.
- Full 4MP photography runs use the original S2 global guide/stats, original semantic->pose
  producer, parent-qualified HDR input banks and nonzero warp/bokeh, all S3 stages, S4-S7, then
  actual EXR + PNG. Each attempt and failed attempt has its own retained directory.
- Earlier two-grid 4MP raw Float/alpha comparisons passed before switching from the S6 component
  pose fixture to the original pose producer. The full production-material two-grid comparison
  must be rerun and distinguished from that earlier technical comparison.
- The original 55-case/StrictFloat/native AOT quality matrix, graph-cache/SDK/public source
  snapshot integration, real OS ENOSPC/device-destroy fault matrix and native100MP comparison
  are separate gates; do not claim them from the above tests. The full100MP runner explicitly
  records whether Core/native quality comparison occurred.

Run `bash ml/tools/run_bounded_export_acceptance.sh` for the real100MP job. It defaults to the
otherwise idle GPU1, freezes the actual executable, includes active RAW/SDK/unregistered sources
in SourceGate, monitors real NVIDIA process VRAM and host/disk usage, and validates the resulting
PNG using independent std zlib/CRC row decoding. It does not train/download/build AOT.
