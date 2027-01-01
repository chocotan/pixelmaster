# Streaming moisture consumer

[ConsumerPlan](plan.rs) reads the remaining stages from
`MoisturePlan::stage_metadata()`. The [pyramid](../moisture_pyramid/mod.rs)
computes the build, downsample and `linear_at` row carry stages. The consumer
retains the packed files and their `PyramidCandidate` through publication.
CPU code validates, gathers and serializes data. WGSL performs the image
operations with checked window addressing.

## Exact per-dispatch footprints

All coordinates are global. Clamps and `inside()` tests execute before
window addressing and use original full dimensions (`ab`, `cd`, `size`). Each
output core is at most `edge × edge`. `mapped()` clips rectangle ends only after
applying the native sample-coordinate expression.

| Stage | Sample function | Input support per core |
| --- | --- | --- |
| Mask `init` | `ca`, eight offsets | Binding 0 uses radius 3 |
| Mask `init` | `cb` | Binding 1 uses the same coordinates at level 4 and half coordinates at other levels |
| Mask `refine` | `mask` | Binding 0 uses radius 2, with radius 1 for chroma |
| Mask `clean` | `mask` ring | Binding 0 uses `max(7 - level, 3)` with maximum 6 |
| Filter `top` | `offset`, `chroma_pixel` | Binding 0 uses radius 5, with radius 1 for chroma |
| Filter `direction` | `offset` | Binding 0 uses radius 2 and binding 4 supplies the center mask |
| Filter `majority` | `label` | Binding 0 uses radius 2 and binding 4 supplies the center mask |
| Filter `directed` | `offset`, `chroma_pixel` | Binding 0 uses radius 5, binding 1 uses the half-resolution guide and bindings 2/4/5 use the center |
| `up` | `at`, `interpolate` | Bindings 0/1/4 use the center and bindings 2/3 use half coordinates plus one interpolation pixel |
| `finish` | `at`, `interpolate` | Binding 0 uses the center and bindings 1/2/3 use half coordinates plus one interpolation pixel |
| `finish` | `mask_at` | A GPU prepass selects four RGBA texels. The CPU gathers them and the GPU interpolates and mixes the bytes. |

The finish guide at `x >> 1, y >> 1` falls inside the interpolation footprint.
The compositor protects the face and the body in separate atlas planes.
Each mask tap retains the original neck coverage in A for face exclusion,
while B can be reduced at boundaries rejected by the body atlas.
The 224-byte uniform includes six storage buffer windows. The lookup tables
occupy 528 bytes.

[Shader assembly](shader.rs) returns four sources covering masks, filtering,
byte upsampling and finish, and mask coordinate gathering. Assembly checks
required hooks for source drift. The coordinate prepass reuses the production
`native_divide` and mask-position block.

## Ownership and budgets

Pass the same pool and `Arc<dyn CheckpointLedger>` to the pyramid and
consumer. [GPU execution](compute.rs) checks that resident allocations and
planned textures and buffers fit 384 MiB, even with a larger pool. An external
reservation covers buffers and uploads. Work drains before pooled resources
and charges drop.

Host and disk charges cover all consumer planes and the final working bytes.
The candidate retains the pyramid reservation separately. Replacing an
accepted candidate requires enough space for both versions while they overlap.
Plane and working readers borrow the candidate. They report `max_window_pixels()`
and reject requests larger than `edge²` before writing to the destination.

Publication verifies the retained planes, pyramid levels and input readers.
`ConsumerEpoch` binds the working image, both amounts, mask and field
descriptors, projection, output and device revisions, and upstream identities.
The caller rechecks them under its publication lock. Each candidate belongs
to the exact device that created it.

Standalone gamma-sRGB RGBA8 output uses zero alpha. In ordered S3 this lane
is a binary write marker. A changed RGB triplet sets it to 255. Unchanged RGB
preserves the prior marker. Readback verifies both conditions. The
[portrait stream](../portrait_stream/README.md) supplies the bytes immediately
before moisturizing and restores HDR and alpha at the end of S3.

## Checks

Run the existing pyramid and consumer checks from the workspace root with

```sh
cargo test --locked -p pm-gpu-engine --test moisture_pyramid --test moisture_consumer
```

Ignored GPU comparisons require local reference fixtures.
