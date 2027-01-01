# S3 blemish and under-eye correction

The [composition plan](../composition/stages.rs) schedules the active
corrections before surface processing. Blemish correction uses a 7 × 7 Hessian
followed by a masked byte write. Under-eye correction reads the coarse box
reference and the latest working bytes. Preserve the byte boundaries between
operations.

The public module exports the following types.

```rust
use pm_gpu_engine::passes::portrait_beauty::correction::{
    CorrectionPass, CorrectionParams, CorrectionByteState,
    CorrectionPlan, CorrectionResources, CorrectionKey,
};
```

## Factory boundary

`CorrectionPass::encode_byte` is the factory entry. Its `CorrectionByteState`
contains the original full-canvas `Rgba8Uint` attachments.

| Attachment | Contract |
| --- | --- |
| `source` | Native integer sRGB RGB, alpha unused |
| `fine` | Production radius-3 triangular lowpass, integer division on each axis, resolution-adaptive additional pass when stride > 1 |
| `coarse` | Production radius-9 lowpass of `fine`, with the native additional scaled pass |
| `masks` | `[face*(1-feature), body*(1-feature), pouch*face, unpatched_face]`, native byte rounding |

The last channel is zero where repair occupancy is positive. Elsewhere it
equals protected face coverage. The under-eye operator uses channels 0 and 2
and can still run on repaired areas.

The output carries post-correction RGB bytes in RGBA8Uint. The
[S3 pass](../composition/pass.rs) retains byte state through the remaining
stages and restores the original HDR residual once at the exit.

[CorrectionKey](mod.rs) binds source identity, source and mask revisions,
geometry and repair revisions, and canvas dimensions. Source identity, source
revision, mask revision and dimensions must be positive. Geometry and repair
revisions can be zero. The empty repair state at revision zero uses a
source-owned 1 × 1 zero lookup. The caller supplies the matching key in
`CorrectionResources`.

## Diagnostic linear wrapper

`CorrectionPass::encode` accepts `LinearRgba16` or `LinearRgba32` through the
existing `SourcePrecision` type and writes the caller's `Rgba16Float` or
`Rgba32Float` output. Use F32 output when retaining full linear precision.

`BeautyInputs` supplies full-source `Rgba8Unorm`
`[face, feature protection, body, pouch]`, normalized `Rg32Float` or
`Rgba32Float` source coordinates, mask/geometry revisions, full canvas and
coverage. Coordinates are loaded at full precision and never packed into
byte/F16 intermediates.

The typed `InpaintProtection` companion supplies a real full-source
`Rgba8Uint` occupancy lookup, red zero for unpatched and red positive for
covered. An actual empty lookup is valid. Missing lookup, masks or coordinates
is an error for active preparation, including pouch-only preparation, so the
prepared byte-state never invents its fourth mask channel.

Only this standalone wrapper performs `decode(corrected_byte) +
max(original_linear - 1, 0)`. Uncovered pixels retain their original RGB.
F32 output preserves F32 alpha bit-for-bit. F16 output uses explicit nearest-even
storage conversion. Byte 255 decodes to exactly one before HDR restoration.

The wrapper preserves the production outer `abs(control) > 1e-5` enable gate.
The byte graph uses positive clamped degrees without that outer gate, allowing
composition when another S3 operator enables the native graph. Negative-only
controls retain the native outer byte packing/linear decode behavior while
activating no correction operators.

## Caller resources and order

Build `CorrectionPlan::byte` or `CorrectionPlan::linear`, account for
`temporary_bytes()` and reserve `uniform_bytes()` against the same caller pool
budget before leasing `allocation_keys()` in `plan.images` order. Pass those leases in
`CorrectionResources.images`. The uniform payload is 48 bytes per actual
compute dispatch. `CorrectionParams` is 16 bytes. There is no extra LUT or
persistent data buffer. External source/output/mask/coordinate/lookup textures
and the maximum live staging buffer must also be reserved. Existing pipeline
asset reservations must be retained when adding the uniform reservation.

The default linear order is `Source, Masks, TemporaryA, Fine, Coarse,
Corrected`, then optional `TemporaryB`, `Hessian`, `Blemish`, `PouchBox` as
listed by the plan. `Blemish` scratch is needed only when pouch follows it.
The byte plan leases only `Hessian`, optional `Blemish`, and `PouchBox`.
Negative-only linear packing leases just `Source, Masks`.

All live scratch images must be disjoint from each other and all external
textures. Extents, formats, usages, D2/single-layer/single-mip/single-sample,
adapter dimension and dispatch bounds are checked before encoding. Missing
resources and stale keys return errors. The pool checks budget before each
GPU image allocation. GPU cases exercise real exhaustion and cleanup of partial
leases.

`MaskCoverage::Empty` returns `BeautyDispatch::Bypassed` with an empty plan,
zero image/uniform allocation and no GPU work. A bypass aliases the input and
leaves the requested output texture untouched.

## Hessian arithmetic

The [correction shader](../../../shaders/s3_correction.wgsl) computes green
extrema using raw `R + 2G + B` values before normalization. The red `yy`
term groups 49 taps into 16 symmetry sums. The coefficient order, intermediate
rounding and final `fma(yy, 71.4, select(0., vessel, l1*l2 > 1.))` affect byte quantization. Preserve
those operations when sharing helpers or changing compiler settings.

## Checks

Run the existing control, revision and shader checks from the workspace root
with

```sh
cargo test --locked -p pm-gpu-engine --test portrait_correction --test portrait_composition --test shaders
```

The GPU resource checks are ignored by default. Historical image comparisons
used a maximum delta of 1 LSB, portrait PSNR of at least 52 dB and neutral
PSNR of at least 65 dB. The commands above do not repeat those comparisons.
