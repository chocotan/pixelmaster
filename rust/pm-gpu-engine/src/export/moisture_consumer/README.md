# Native Moisture streaming consumer

`ConsumerPlan` reads the remaining stages directly from
`MoisturePlan::stage_metadata()`. It does not construct a second DAG. Task105
owns and computes build/down and native `linear_at` RowCarry. This module consumes
those immutable packed files and retains the owned `PyramidCandidate` through
publication. CPU code only validates/copies/gathers/serializes; every image
operation is the current production WGSL, with checked addressing substitutions.

## Exact per-dispatch footprints

All coordinates below are GLOBAL. Clamps and `inside()` tests execute before
window addressing and use original full dimensions (`ab`, `cd`, `size`). Each
output core is at most `edge × edge`. `mapped()` clips rectangle ends only after
applying the native sample-coordinate expression.

| Entry / production function | Input support per core |
| --- | --- |
| mask `init`: `ca`, eight `offsets` | binding 0: radius 3 |
| mask `init`: `cb` | binding 1 uses the same coordinates at level 4 and `x >> 1, y >> 1` at the other levels |
| mask `refine`: `mask` | binding 0: radius 2 (chroma uses a subset radius1) |
| mask `clean`: `mask` ring loop | binding 0: radius `max(7-level,3)`; max 6 |
| filter `top`: `offset`, `chroma_pixel` | binding 0: radius5 (chroma radius1) |
| filter `direction`: `offset` | binding 0: radius2; binding4 center mask |
| filter `majority`: `label` | binding 0: radius2; binding4 center mask |
| filter `directed`: `offset`, `chroma_pixel` | binding 0 uses radius 5, binding 1 uses the `x >> 1, y >> 1` guide and bindings 2/4/5 use the center |
| `up`: `at`, `interpolate` | binding0/1/4 center; binding2/3 `x >> 1,y >> 1` rectangle plus1 for interpolation |
| `finish`: `at`, `interpolate` | binding 0 uses the center and bindings 1/2/3 use half coordinates with one extra pixel for interpolation |
| `finish`: `mask_at` | GPU prepass copies the exact production projection/base/next arithmetic; CPU gathers the four original RGBA mask texels designated by GPU indices; the original `mask_at` floating interpolation/degree/byte mix executes on GPU |

The finish guide at `x >> 1, y >> 1` falls inside the interpolation footprint.
The compositor protects the face and the body in separate atlas planes.
Each mask tap retains the original neck coverage in A for face exclusion,
while B can be reduced at boundaries rejected by the body atlas.
The sixth uniform window entries address storage buffers, not by-value function
array arguments. The uniform is 224 bytes. Native tables remain 528 bytes of
storage. No shader function accepts a dynamic array by value.

`actual_shader_sources()` and `shader_sources_from_components()` return four
sources: masks, filter, byte up/finish, mask coordinate gathering. Integer helper
functions and operations are unchanged. Hook replacement counts fail closed on
production-source drift. The coordinate prepass extracts the current production
`native_divide` and mask-position block, rather than reimplementing it in Rust.

## Ownership and budgets

Callers pass the ONE external pool and SAME `Arc<dyn CheckpointLedger>` used for
Task105 and old accepted consumers. GPU buffer/implicit-upload reservations use
an independent RAII charge on that pool. Caller residents plus the analytical
texture/buffer bound must fit 384MiB, even if a larger pool was supplied. GPU
work and pending texture uploads drain before pooled objects or charges drop,
including failure/cancellation paths.

Host and disk reservations cover all consumer planes plus final working bytes;
Task105's independent persistent reservation remains owned inside the candidate.
All intermediate files are retained conservatively, so disk reservation is the
sum of their complete lengths, not an unverified peak-reuse estimate. Accepted
readers borrow the candidate and cannot outlive those leases. Public plane and
working readers expose `max_window_pixels()` and reject requests larger than
`edge²` before touching their destination; callers split larger IO requests.
Replacing an old
accepted candidate charges old + new + Task105 cumulatively. A failed deletion
identity leaves both unknown file and reservation charged.

All private files are create-new mode0600. Publication checks open-file/path
identity, length, single-link ownership and sealed mtime for ALL retained planes,
all Task105 levels and every verified input reader. `ConsumerEpoch` keys working
provenance, both amounts, mask/field descriptors/projection, output/device
revision and source/rules8/provider/model/shader pins. The caller's guard must
compare those pins to current state under its publication lock. A candidate is
bound by lifetime and object identity to the exact `GpuContext.device`; wgpu24
handle equality alone is insufficient across instances.

Standalone native GammaSrgb RGBA8 output has reserved alpha exactly zero.
Inside ordered S3 the same lane carries a binary write marker. A changed RGB
triplet must set it to 255 and an unchanged one must preserve the previous
marker. Readback verifies both conditions before publication.
HDR/F16/F32 decoding and the eventual single HDR/alpha restore are upstream
and downstream contracts respectively; this consumer receives the explicit
PRE-MOISTURE byte checkpoint, never ORIGINAL Regional in its place.
