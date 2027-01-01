# Streaming the S3 portrait graph

[PortraitStreamPlan::new](plan.rs) takes the same `CompositionPlan` as the
full-canvas pass. The requested edge is 1–512 pixels. With semantic inputs
the plan caps the edge at 384 to fit four source taps per pixel. The full
canvas can reach 16,384 pixels per side and 100,000,000 pixels in total.

## Inputs and publication

The [product renderer](../product_renderer/product_job.rs) constructs the epoch
and calls `PreparedS2Canvas::run_portrait`. A direct caller of
[PortraitStreamPlan::run](mod.rs) supplies the current device, shared pool,
verified inputs, private spool directory, shared checkpoint ledger and a
cancellation and revision guard. `StreamCandidate::output()` lends a reader
whose `max_window_pixels()` bounds each read. For callers publishing the
candidate itself, `accept` rechecks the device, epoch, inputs and output
under the caller's publication lock.

[StreamInputs](input.rs) supplies the S2 linear scene, source-space RGBA8
face/body mask, global RGBA32F source fields and repair occupancy. Empty
occupancy uses a 1 × 1 descriptor. Per-face frequency separation requires
its own uploaded mask. Body unification uses original statistics and semantic
samples of face, body and neck skin per owner. The epoch binds the controls,
materials, source revisions, statistics and optional moisture inputs.

Production byte Moisture uses `MaskProjection::SourceFields`. For quarter-turns
and mirrors the reader exposes the working bytes and field tuples on the source
axes, then restores the result to display order. The UV values inside each tuple
remain in the original mask coordinates. A single extra RGBA32F tile covers the
largest temporary gather and is charged to the host reservation.

## Execution order and ownership

1. Prepare original bytes and protected mask lanes from the scene, fields
   and repair occupancy. `CheckpointPlan` produces the original Fine, Coarse,
   Regional and Wide planes. `DominantPlan` reads original Regional and the
   prepared global masks.
2. Follow the [composition plan](../../passes/portrait_beauty/README.md) for
   enabled operations. Moisture builds a pyramid from working bytes immediately
   before moisturizing. The [consumer](../moisture_consumer/README.md) finishes
   that stage before frequency separation. The exit restores the original HDR
   residual and alpha once.
3. GPU kernels produce integer taps for sparse masks, occupancy and semantics.
   CPU code coalesces reads. Local stages use global coordinates and per-axis
   footprints. Frequency separation uses its own resize coefficients and
   reduction domains.

The stream reserves host and spool bytes on the same `CheckpointLedger` as its
inputs. After trimming the pool, existing GPU residents plus planned buffers
and textures must fit 384 MiB. `reserve_external` charges buffers to that pool.
Sealed stage files are released at last use. A failed ownership check keeps
the corresponding reservation charged.

`pipeline_plan()` lists the execution stages. `composition()` exposes the
underlying plan. The [shader module](shader.rs) assembles the production
sources, including sparse-coordinate entry points. `StreamPoint::AfterGpu`
lets a guard inspect borrowed output bytes.

## Checks

Run the [stream checks](../../../tests/portrait_stream.rs) from the workspace
root with

```sh
cargo test --locked -p pm-gpu-engine --test portrait_stream
```

GPU and fixture-dependent comparisons marked as ignored need separate runs.
