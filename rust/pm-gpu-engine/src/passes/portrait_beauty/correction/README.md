# S3 correction leaf

This module ports the `enable_portraiture=true` CPU production chain in
`graph/portrait.h`: 7×7 Hessian → `retouch_hessian_process` → byte rounding →
`spotless_process_with_skin_mask` → byte rounding → pouch box reference →
`facial_smooth_process_v2` → byte rounding. It does not use the legacy
`tone_color.cpp` HSV `skin_value` branch.

Import the registered public module:

```rust
use pm_gpu_engine::passes::portrait_beauty::correction::{
    CorrectionPass, CorrectionParams, CorrectionByteState,
    CorrectionPlan, CorrectionResources, CorrectionKey,
};
```

## Factory boundary

`CorrectionPass::encode_byte` is the factory entry. Its `CorrectionByteState`
contains **original**, pre-correction full-canvas `Rgba8Uint` attachments:

| Attachment | Contract |
| --- | --- |
| `source` | Native integer sRGB RGB, alpha unused |
| `fine` | Production radius-3 triangular lowpass, integer division on each axis; resolution-adaptive additional pass when stride > 1 |
| `coarse` | Production radius-9 lowpass of `fine`, with the native additional scaled pass |
| `masks` | `[face*(1-feature), body*(1-feature), pouch*face, unpatched_face]`, native byte rounding |

The last channel is zero where the real inpaint lookup is covered, otherwise
it equals the protected face coverage. It is required data, not a generic face
mask. The pouch operator still uses channels 0 and 2 and is not blanket-disabled
by repair coverage.

The output is a **post-pouch `Rgba8Uint` RGB attachment**. This entry neither
reads nor writes alpha, decodes to linear, converts through F16, nor restores an
HDR residual. The parent factory should feed it to the following native-order
S3 stages and restore the original HDR residual once at the very end.

`CorrectionKey` binds source id/revision, mask revision, geometry revision,
repair revision and canvas. All keys are checked for equality; revisions for
source/mask/repair must be positive. Geometry revision zero represents identity
geometry. `CorrectionResources` must carry the current key as well.

## Diagnostic linear wrapper

`CorrectionPass::encode` accepts `LinearRgba16` or `LinearRgba32` through the
existing `SourcePrecision` type and writes the caller's `Rgba16Float` or
`Rgba32Float` output. Use F32 output when retaining full linear precision.

It reuses the unchanged `BeautyInputs`: full-source `Rgba8Unorm`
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
F32 output preserves F32 alpha bit-for-bit; F16 output uses explicit nearest-even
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
compute dispatch; `CorrectionParams` is 16 bytes. There is no extra LUT or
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
GPU image allocation; tests exercise real exhaustion and cleanup of partial
leases.

`MaskCoverage::Empty` returns `BeautyDispatch::Bypassed` with an empty plan,
zero image/uniform allocation and no GPU work. A bypass aliases the input;
the requested output texture is not populated or format-converted.

## Native verification

Run the saved, complete verification script from the project:

```sh
bash ml/tools/verify_portrait_correction.sh
```

The reference directly JIT-compiles actual `portrait::build_native_beauty`,
with the real production mask preparation and original fine/coarse/Hessian/
blemish/pouch diagnostics. Two existing photographs, including a RAW-derived
TIFF, are tested at 127×67 and 83×113. Per material, 33 native cases cover
production enable boundaries, small/intermediate/full degrees, empty/feature/
body/pouch masks, fully and partially inpaint-covered faces, source-coordinate
flip/fractional sampling, negative channels, original HDR residuals and alpha.
Each runs through four F16/F32 linear combinations plus the factory byte entry.
Masks, occupancy and coordinates are directed deterministic test fixtures; the
runtime API requires real producer data and performs no inference or fallback.
Production files, provider binary, fixture inputs/outputs and material sources
are hashed and rechecked. Tests formally import the public crate module.

Results and two long comparison sheets live only in
`ml/qa/wgpu-phase2/portrait/correction/`. Gates stay Max 1 LSB, portrait PSNR
≥52 dB and neutral PSNR ≥65 dB. Additional GPU tests cover missing data,
stale epochs, aliases, real RG32 fields, F32 alpha, exact caller reservations,
empty no-allocation and budget refusal. Complete raw/composed WGSL is validated
by Naga; there are no hidden fragment exclusions. The script also runs the
repository-wide shader scan, records its separate exit status, and preserves a
nonzero script exit if an unrelated concurrent shader fails. Passing leaf
reports and comparison artifacts are still written in that situation.

## Exact Hessian arithmetic regression

The `hessian-exact` evidence directory records the first-error repair separately
from the original leaf and composition reports. Real production LLVM on the
recorded `znver5`/FMA host moves the green-channel normalization after the raw
`R+2G+B` extrema and uses a fused high-minus-rounded-low calculation. Its red
`yy` dot product groups the 49 taps into 16 exact integer symmetry sums, folds
the normalization into each coefficient, then performs a specific SIMD/FMA
reduction. The correction shader mirrors those operations, including the final
fused `yy * 71.4 + vessel`; no epsilon or pixel/control adjustment is used.

```sh
python ml/tools/generate_hessian_exact_native.py
bash ml/tools/verify_hessian_exact_checkpoints.sh final
bash ml/tools/verify_hessian_exact_full.sh
python ml/tools/record_hessian_exact.py
```

The strict checkpoint test computes its candidate preparation from original
linear source/mask/coordinate/occupancy inputs through the public API. Native
intermediates are comparison targets only. Full regression preparation rebuilds
both genuine JIT providers and verifies every rebuilt output against the
existing hashed fixtures. It saves copies of the existing test assertions with
only evidence paths changed, leaving shared composition sources and reports
untouched. The summary retains a nonzero exit while any full-S3 gate fails.
This repair is not acceptance of Core integration or the rest of S3.

This leaf does not connect Core, sidecars, SDK/backend or the full S3 factory.
It does not claim large-source/ROI/performance acceptance. Full-canvas-only
validation is deliberate; dimensions above the device/envelope or the actual
caller budget are rejected. The previously recorded 368 cases remain separate
and are not rewritten by this verification script.
