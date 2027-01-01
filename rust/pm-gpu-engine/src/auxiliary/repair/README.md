# Remove and repair on the GPU

The [repair module](mod.rs) prepares operations, gathers source pixels and
encodes GPU work. The [engine](../../repair_engine.rs) reserves resources,
submits commands and publishes accepted patches through the sidecar store.

## Public API

Import `pm_gpu_engine::aux::repair`.

- `LinearSource::new` borrows original scene-linear RGBA32F pixels before
  geometry, denoise, tone or beauty. `LinearSource::from_reader` accepts a
  shared pixel reader, so S0 can supply its existing conversion without a
  full-source copy. Keep the source immutable for the job.
- `AcceptedRepairs::new` validates the atlas schema, bounds, source revision,
  manual flags and payload. Later rectangles win, including transparent
  pixels. Source alpha and repair coverage have separate meanings.
- `PreparedRepair::new` validates the operation and computes its resource
  plan. Tasks include `Patch`, `Scores`, `Preview`, `Dust` and `Visualize`.
- `gather` reads bounded source and atlas regions with bilinear sampling and
  sRGB decoding. `Visualize` requires post-tone encoded RGBA8 display input.
  `Dust` reads the repaired original source.
- Supply six distinct `RepairBuffers` in `ResourcePlan::buffers()` order.
  These hold gathered samples, points, scratch A/B/C and output. Inputs need
  COPY_DST. Readback needs COPY_SRC on the output. Match each planned size.
- `upload_inputs` uploads samples and points. `RepairPass::encode` records
  Gaussian healing, cloning, 40 × 40 pupil detection, red/pet-eye correction,
  candidate scoring, dust detection or visualization. Patches use packed
  source-coordinate RGBA8. Scores use 48 little-endian F32 values.

### S1 composition

Generate and accept patches in original source coordinates. The
[composition pass](composition.rs) runs after S1 geometry, lens and source
sampling and before S2. [Export preparation](../../export/product_renderer/prepare.rs)
uses the same ordering.

- `CompositionResources.scene` is RGBA32Float. `SourceGeometry` carries the
  epoch and RGBA32Float source fields. Convert normalized pixel centers with
  `source_index = xy * full_extent - 0.5`. Keep geometry at full precision.
- The caller supplies atlas, metadata, output and coverage resources.
  `upload_composition` uploads the validated atlas and metadata. The shader
  uses the nearest source pixel to select the last rectangle and checks its
  continuous bounds. It interpolates encoded patch bytes before sRGB decoding.
- Manual patches use strength 1. Automatic patches use `blemish/100`.
  Tool sampling reads accepted repairs at full strength.
- The RGBA32Float output preserves scene alpha. Patch alpha uses binary
  coverage while interpolated S1 coverage can be fractional. Keep coverage
  available for downstream portrait protection. A later RGBA16Float store
  uses the shared nearest-even policy.

## Allocation and resource plan

[ResourcePlan::validate_allowance](resources.rs) caps an individual repair
grant at 384 MiB. The engine charges planned work alongside existing sidecars
in the shared pool before allocation. If that reservation fails, it trims
cached resources and retries. The interactive pool's idle cache watermark
is a separate limit. Driver allocations fall outside this accounting.

`ResourcePlan::total_bytes` sums all six buffers, the tightly packed readback
and a 128-byte uniform. Source and atlas stay in borrowed host memory. The
diagnostic plan includes the second Gaussian detail halo. A 2048 × 2048
visualization requires a grant of 369,098,888 bytes. Split oversized previews
into valid bounded source rectangles before allocating.

`PreparedComposition::new` uses R32Float coverage at four bytes per pixel.
`with_rgba_coverage` uses RGBA32Float at sixteen bytes per pixel. The plan
includes three full-precision images for scene, geometry and output.

```text
atlas_bytes    = validated atlas byte length
metadata_bytes = max(patch_count, 1) * 32
image_bytes    = output_width * output_height * (16 + 16 + 16 + coverage_bytes_per_pixel)
total_bytes    = atlas_bytes + metadata_bytes + image_bytes + 48
```

Production passes the composed image directly to S2. Reserve any additional
padded readback separately. Account for the entire live set once, including
resources the caller already reserved. Adapter limits apply before dispatch.

## Epoch, GPU errors and acceptance responsibility

`RepairEpoch` includes source_id, source_revision and inpaint_revision. Undo and
clear must advance inpaint_revision, even for an empty atlas. Source replacement
must advance source_revision or source_id. A prepared job is valid only for that
exact epoch. Both `encode` and composition reject stale inputs. Composition also
checks the geometry epoch. Diagnostics never alter any epoch or accepted atlas.

The caller checks submission errors and the current epoch before publishing
an accepted result. If a reservation fails, the device reports an error or
the epoch changes, the accepted atlas must remain unchanged. The engine owns
rectangle subtraction, the 16-patch capacity and the manual/automatic flags.

## Checks

From the workspace root, run the existing [repair checks](../../../tests/repair.rs)
with

```sh
cargo test --locked -p pm-gpu-engine --test repair
```

The default cases cover source reads, overlap ordering, stale geometry and
budget refusal. The [GPU](../../../tests/repair/gpu.rs) and
[composition](../../../tests/repair/composition.rs) comparisons are ignored
by default and require a selected GPU and saved fixtures in `PM_REPAIR_QA`.

The saved comparisons require at most 1 LSB error and at least 54 dB PSNR
for SDR or 65 dB for neutral cases. They check coverage, diagnostic classes,
invalid score sentinels and candidate selection. Composition bounds the
absolute linear and coverage errors at `2e-6` and `1e-6` respectively. A
PSNR field of 999 represents zero measured MSE.
