# S3 face and body tone unification

This stage combines facial highlight reduction and tone unification before
moisturizing. [S4](../../skin_tone/README.md) owns face brightness.

## Public import and ordering

```rust
use pm_gpu_engine::passes::portrait_beauty::unification::{
    UnificationParams, UnificationInputs, SemanticPackedMask,
    UnificationByteState, UnificationPlan, UnificationResources, UnificationPass,
};
```

`UnificationParams` has `face`, `body`, and `deoil` slider values. Negative native
values clamp to zero. `TryFrom<&BeautyParams>` consumes `unify[0..2]` and
`repair[2]`, and rejects unrelated active operators in the standalone wrapper.
The private GPU uniform is **864 bytes**.

The [composition plan](../composition/stages.rs) schedules the following work.

1. Prepare byte RGB and source-derived references from the repaired S2 scene.
   Keep the original fine, coarse, regional and wide references while
   correction and surface operations update the working bytes.
2. Calculate dominant colors from the original regional plane and protected
   masks. The reduction uses 2 × 12 RGBA32F rows and a 2 × 1 RGBA32F target.
3. `UnificationByteState.water_rgb` holds the current working bytes.
   `encode_byte` combines highlight reduction and unification in one floating
   expression before writing RGBA8Uint. A separate byte write between those
   operators would change mixed-control rounding. For local face edits a
   changed RGB value sets A to 255. This internal marker is independent of
   the source image alpha.
4. [Late stages](../composition/late.rs) apply moisturizing then frequency
   separation. Skin detail follows. The composition exit restores
   `max(original_linear.rgb - 1, 0)` once and copies straight alpha.

`UnificationByteState.masks` is native `[face, body, pouch, unpatched face]`.
This stage reads only face and body coverage. Upstream correction owns the
under-eye and repair-exclusion lanes.
For legacy `faceSkinUniform` playback, the composition also samples the
face plane of the existing HLF atlas when available. This plane isolates
facial skin from neck and organ coverage. The guarded byte kernels clamp
face coverage to that plane and discard values at or below 64/255.
The standalone wrapper uses existing `BeautyInputs.face_mask` (source-space
RGBA8Unorm `[face, protection, body, pouch]`) and original Surface references.
Full-canvas RGBA32Float source fields store normalized original-source pixel
centers in RG. They retain full precision.

`UnificationPass::new` is the **RGBA32Float output factory**. The explicit
`with_output_format(..., Rgba16Float)` variant is diagnostic. Both accept typed
`LinearRgba16` or `LinearRgba32` input. Only the diagnostic final F16 store uses
nearest-even packing.

## Required data and provenance

`UnificationInputs` embeds the unchanged `BeautyInputs`, a measured
`PortraitStatistics` reference, the caller's `expected_key`, source precision,
and optional `SemanticPackedMask`. Body unification requires a real semantic bank.
Face-only operation can use measured global statistics without one. Active
operations reject missing statistics, masks, fields, bank, or caller scratch.
Trusted empty coverage and inactive controls return `Bypassed` without allocating
or dispatching. The caller aliases the original input and does not read output.

`PortraitStatistics::require_key` verifies that source ID/revision,
source-analysis revision, mask revision, semantic revision, selected face and
original/denoise-blended identity all agree. Byte state additionally carries
geometry revision. No statistics are inferred from S3 output or replaced with
fabricated zero values. The original-source semantic bank uses four interleaved lanes for small groups
and ROI1 owner rectangles for larger groups, with 17 U8 channels per lane.
The 864-byte uniform holds 50 owner deltas and a global fallback at index 50. Body person
weights are native `max(channel 4, channel 13)` after bilinear sampling in full
source coordinates. Confidence resolves person-weighted measured deltas first,
then measured global deltas, then native GPU dominant CIELAB deltas.

## Physical resources

The diagnostic plan exposes nine physical `allocation_keys` in this order.

| Slots | Contents | Size/format |
|---|---|---|
| 0..5 | existing Surface reference pool, with regional/coarse-temp lifetime reuse | six full-canvas RGBA8Uint |
| 6 | dominant rows | 2×12 RGBA32Float |
| 7 | face/body dominant target | 2×1 RGBA32Float |
| 8 | deoil/unification output | full-canvas RGBA8Uint |

Total scratch is **28 × width × height + 416 bytes**. `plan.allocate(device,
&mut shared_pool)` uses actual caller-owned texture budget reservations and rolls
back partial allocations on error. The semantic bank, mask, source fields,
original and output images remain caller-owned sidecars and must be reserved in
the same pool. Byte encoding uses the supplied state and caller output in one
dispatch. The standalone pass checks shape, usage, aliasing, binding size and
device bounds and requires a complete canvas. Bounded export uses the
[portrait stream](../../../export/portrait_stream/README.md) for windowed
execution and global reduction.

## Checks

Run the existing unification, statistics and composition checks from the
workspace root with

```sh
cargo test --locked -p pm-gpu-engine --test portrait_unification --test portrait_statistics --test portrait_composition
```

The unification target checks controls, scratch planning, empty coverage and
WGSL for both output formats. Historical pixel comparisons used a maximum
delta of 1 LSB, portrait PSNR of at least 52 dB and neutral PSNR of at least
65 dB. Those comparisons need independent image evidence.
