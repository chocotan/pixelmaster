# Production S3 byte-DAG streaming

`PortraitStreamPlan::new(composition_plan, epoch, edge)` owns the actual production
`CompositionPlan`. Only immutable metadata getters were added to composition.
`edge` is 1..512; full canvas remains <=16384 per side / 100,000,000 pixels.

Consumer API (all types exported from this module):

```rust,ignore
let plan = PortraitStreamPlan::new(composition, current_epoch.clone(), 512)?;
let candidate = plan.run(ctx, one_pool, &mut verified_inputs,
    private_directory, same_checkpoint_ledger.clone(), |epoch, event| {
        // Check source/analysis/geometry/repair/parameters/AI/tensor/device/
        // cancellation/IO-current revisions here against the locked current state.
        current_epoch.require(epoch)?;
        check_cancelled_and_current(event)
    })?;
// Each output reader read is <= edge² F32 straight-alpha pixels.
// The original production exit decoded once and restored HDR residual once.
let mut candidate = candidate;
let reader = candidate.output()?;
// Publish under the caller's existing Frame/Graph/cache publication lock:
candidate.accept(ctx, &current_epoch, &verified_inputs, current_guard,
    |complete| replace_accepted_once(complete))?;
```

`StreamInputs` requires actual verified S2 linear source, source-domain face/body
RGBA8 mask, actual canvas RGBA32F SourceFields, real original occupancy (including
its real 1x1 empty state), dense or ROI1 source semantics (four 150-byte taps per pixel at most) for body unification,
and existing `PortraitStatistics`. `SemanticReader` is a distinct typed bank;
local RGB/masks/F32 output planes use `PlaneDescriptor`, never fake source descriptors.
All source readers verify immutable open-file/path identity, length and revisions.
`StreamEpoch` pins complete parameters, prepared/checkpoint epochs, statistics,
all material descriptors, upstream pins and optional complete moisture epoch.

Production byte Moisture uses `MaskProjection::SourceFields`. For quarter-turns
and mirrors the reader exposes the working bytes and field tuples on the source
axes, then restores the result to display order. The UV values inside each tuple
remain in the original mask coordinates. A single extra RGBA32F tile covers the
largest temporary gather and is charged to the host reservation.

Runtime:

* Prepare runs original canonical correction `prepare` and creates ORIGINAL bytes
  and native protected-mask lanes from real fields/occupancy.
* Original Fine/Coarse/Regional/Wide are from Task89 `CheckpointPlan`; dominant is
  Task98 `DominantPlan` over ORIGINAL Regional and actual prepared global masks.
* Local correction/surface/glow/unification/texture/HLF/clarity/exit dispatches
  consume the same ordered production operations and stage lifetimes.
* GPU sample functions emit exact integer source taps for sparse mask, occupancy
  and semantic IO. CPU sorts/coalesces byte addresses only. Nonlinear fields never
  become a full-canvas bounding texture or an invented zero mask.
* Moisture uses Task105 pyramid from the actual PRE-MOISTURE working byte plane,
  then the complete Task111 consumer with the same Arc ledger and one pool.
* Local footprints are individual kernel/axis bounds with original global
  coordinates. Canonical HLF reduction and constant by-value array indexing stay
  in the original production WGSL. No Host/profile/case arithmetic selection.
* Local stage files are sealed before reads and released at native last use. Each
  file owns a disk lease; foreign path identity preserves both file and charge.
* All GPU textures come from the caller's pool. Readbacks, queue uploads, uniforms,
  semantic windows, LUTs and other buffers are precharged through reserve_external.
  Host/window and spool leases use the exact same CheckpointLedger Arc as globals.
* `StreamEvent::AfterGpu` exposes borrowed bounded output bytes to QA; it cannot
  retain feedback or change production arithmetic.

Parent integration owns `export/mod.rs` and the shared RootNaga registry. Add only
`pub mod portrait_stream;` there. `actual_shader_sources()` returns every real
compiled stream module, including sparse-coordinate entrypoints. The pure
`shader_sources_from_components(&canonical_composition_sources, &unification)`
hook accepts actual production assembled components. `pipeline_plan()` and
`composition()` expose the execution readout and original nested moisture plan.
No Core/source/pool/S1/S6/SDK code is modified by this module.

QA is in `tests/portrait_stream*`; scripts/artifacts live under
`ml/tools/*portrait_stream*` and `ml/qa/wgpu-phase3/portrait-stream`.
