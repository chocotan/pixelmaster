# Bounded production export

`WgpuBackend::export_file_with_snapshot` in
`rust/engine/src/backend/wgpu_backend/bounded_export.rs` validates the job,
selects the output contract, packs controls and requests the current GPU
resources. [with_product_renderer](product_job.rs) runs S1–S7 for a complete
canvas using tiles with a requested core edge of 1–512 pixels.

## Ownership and stage order

1. [JobSnapshot](snapshot.rs) pins the source, analysis, parameters, sidecars,
   device, executable, shaders, assets, model and cancellation generation.
   The caller implements `JobSnapshotCurrent` to reject stale work and hold
   its publication lock through the final check and rename.
2. [ExportResourceBorrow](export_resources.rs) lends the existing pool,
   registry, source, sidecars, device and revision witness. Source readers,
   runtime resources and intermediate files share one checkpoint ledger.
   Retained resources remain charged while the job borrows them.
3. [SourceMipFactory](mips.rs) builds ceil-half mip windows with the
   [mip shader](source_mip.wgsl). Level zero stays in the original reader.
   The first mip with both sides at most 512 pixels supplies the global
   detail guide and [portrait statistics](statistics.rs). Tone statistics
   use the original linear reader. [Face poses](pose.rs) come from source
   semantics. Each tile sees the same global measurements.
4. [S1S2Factory](prepare.rs) gathers source pixels using the geometry tap
   bounds and signed filter halo. It composes accepted repairs between S1
   and S2 and applies the active denoise and dehaze operations. The job
   selects F16 or F32 stage precision from the source, HDR and active effects.
   Prepared scene and source-coordinate fields have distinct raster identities.
5. [PreparedS2Canvas::run_portrait](portrait.rs) runs the [S3 stream](../portrait_stream/README.md).
   Face exclusions apply to the S3 mask reader. S4 and S6 use the original
   selected face bank. The S3 output reader reports `max_window_pixels()`,
   which limits each read even when a later stage needs a larger window.
6. [ExportProductRenderer](renderer.rs) uses the original source and the
   separate prepared portrait scene. It reconstructs the required S1 fields
   and alpha, then runs S4, S5, tiled S6 and S7. HDR passes bounded display
   RGB through S6 in F32 with a separate headroom plane. SDR selects the
   linear F16 or F32 S6 input according to the working format and writes
   the final RGBA8 raster.
7. `render_bounded_export` invokes [execute_to_raster](transaction.rs) and the
   requested file encoder while the same source and GPU resources are lent.

## Storage and publication

[TypedRaster](raster.rs) reserves storage before writing. It requires exact
plan-order coverage, seals the complete file and checks the backing identity,
length and sealed timestamp on reads. Reader clones share ownership. The last
owner closes the backing before releasing quota. An unverified cleanup keeps
the reservation charged.

`PrivateOutput` creates a private file in the target directory. Writes and
seeks must fit the reserved bound. Commit syncs the encoded file, rechecks
the snapshot and prior target identity, then renames under the caller's guard.
An earlier error leaves the previous target in place. `ExportResult` retains
the disk lease with the path, dimensions, byte length, output contract,
resource report and snapshot.

The engine streams JPEG rows, PNG compressed image data, TIFF Deflate strips
or lossless F32 OpenEXR scanlines as requested. EXR requires HDR controls
and an F32 final raster. The HDR contract carries Rec.709 primaries, D65,
100 nit reference white and the selected peak exposure.

## Checks

Run the existing tile, source-window and shader checks from the workspace
root with

```sh
cargo test --locked -p pm-gpu-engine --test export --test source_window --test shaders
```

These checks cover planning, bounds and revision handling. Ignored cases
need a separate GPU or saved fixtures. An allocation plan alone cannot
establish physical memory usage, encoder behavior or image parity for a
complete export.
