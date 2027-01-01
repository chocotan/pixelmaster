# S3 portrait composition

[CompositionPlan](composition/plan.rs) describes the ordered portrait operations
for both full-canvas rendering and [bounded export](../../export/portrait_stream/README.md).
The graph publishes one `NodeId::PortraitBeauty` output. The plan owns the
stage order, image lifetimes and scratch requirements. The caller owns the
texture pool, immutable assets, masks and source data.

## Order and stage boundaries

[Stage construction](composition/stages.rs) selects work from the enabled
controls and available materials.

| Step | Input and output |
|---|---|
| Prepare | Quantize the repaired S2 scene into gamma-sRGB bytes and project the protected mask lanes from original source coordinates. Build Fine, Coarse, Regional and Wide references from the original bytes when needed. |
| [Correction](correction/README.md) | Use the Hessian and repair occupancy for blemishes. Under-eye correction reads the resulting bytes and coarse box reference. |
| [Surface](surface_plan.rs) | Smooth skin and adjust neutral gray using the current bytes and original references. |
| [Highlight reduction and unification](unification/README.md) | Reduce dominant colors over the original Regional plane. Combine highlight reduction and measured face/body tone transfer before the next byte write. |
| [Moisture](moisture/plan.rs) | Filter the current working bytes on a five-level pyramid using separate face and body amounts. |
| [High/low frequency separation](hlf.md) | Apply the enabled face and body controls to the moisturized bytes. |
| [Skin texture](composition/skin_texture.rs) | Apply resolved skin materials and owner-specific controls. |
| Exit | Decode the final bytes, restore `max(original_linear - 1, 0)` once and copy the original straight alpha. |

[Late-stage scheduling](composition/late.rs) keeps moisturizing before frequency
separation in both paths. Standalone operators may perform their own linear
conversion or build references. Use the composition plan for mixed controls
to avoid repeating those steps. [S4](../skin_tone/README.md) owns face
brightness and color. [S6](../beauty_makeup/README.md) owns display cosmetics.
The SDK schedules model inference and any later retouch deltas separately.

## Masks and revisions

`BeautyInputs.face_mask` is source-space RGBA8Unorm with face, protection,
body and under-eye lanes. The producer includes active-face selection in the
mask revision. S1 supplies normalized source pixel centers in the RG lanes
of RGBA32Float source fields. Sample and protect masks before byte rounding.
Keep source coordinates at full precision.

[CompositionInputs](composition/mod.rs) binds the source, geometry, mask and
repair revisions to the canvas. Active preparation requires repair occupancy,
including an explicit empty lookup when there are no repairs. Body tone
unification uses measured source statistics and revisioned person semantics.
A computed empty per-face atlas is authoritative. Reusing raw parser pixels
there can reintroduce background or a different person's skin. Skin texture
materials can independently activate work, so check the complete plan before
treating an empty portrait mask as a bypass.

## Precision and resources

The linear input can be RGBA16Float or RGBA32Float. Byte intermediates
preserve the rounding boundaries between stages. Explicit F16 image writes
use the shared nearest-even storage policy. Internal edit markers in byte
alpha are separate from the original image alpha.

- The standalone surface plan maps eight logical images to six RGBA8Uint
  allocations, totaling 24 bytes per pixel. Horizontal scratch slots become
  the Regional and Wide references at last use. The finishing stage charges
  a 64 KiB high-frequency code table.
- Moisture pads to multiples of 64, preserving source-axis phase under
  mirrors and quarter turns. Packed signed triplets use two u32 words.
  Direction and activity codes use bytes. The final mix retains division
  by 256. `MoisturePlan::temporary_bytes()` reports the reusable buffer slots.
  The local radius of 191 pixels does not bound the global pyramid guide.
  The [streaming consumer](../../export/moisture_consumer/README.md) uses
  separate guide windows and checkpoints.
- Frequency separation has distinct original, working and processing
  domains. It caps decomposition work at nine megapixels and uses integer
  triangular passes, exact resize coefficients, channel histograms and
  global means. The packed 16 MiB LOW8 spline table comes from binary64
  calculations. Bounded export reduces integer row records once in global
  coordinates.

Use the plan's physical slots, uniform sizes and asset sizes when reserving
resources. An identity plan aliases its input. Missing active dependencies,
stale revisions and failed reservations return errors.

## Checks

Run the existing stage and composition checks from the workspace root with

```sh
cargo test --locked -p pm-gpu-engine --test portrait_composition --test portrait_surface \
  --test portrait_correction --test portrait_unification --test portrait_moisture \
  --test portrait_hlf --test portrait_texture --test portrait_stream
```

These targets cover planning, controls, shader contracts and resource
lifetimes. GPU-only and fixture-dependent cases are ignored by default.
Image quality, device memory and throughput require measurements on the
intended rendering path.
