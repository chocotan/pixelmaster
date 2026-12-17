# Independent native Remove / repair GPU component

This component does not publish source pixels, accept patches, mutate revisions,
or change the render graph. Product wiring remains with the integration owner;
this component alone is not complete Phase 3 or a backend-default gate.

## Public API

Import `pm_gpu_engine::aux::repair` (public registration is provided by the parent).
There is no copied production module in the tests.

- `LinearSource::new(epoch, width, height, rgba)` borrows the authoritative original
  scene-linear RGBA32 source, before denoise, geometry, tone or beauty. Caller must
  use native source-build sanitation/decoding; an edited preview or averaged mip
  is not an original source. No extra fp16 quantization is introduced here.
- `LinearSource::from_reader(epoch, width, height, &reader)` borrows a Send+Sync
  pixel reader instead of requiring a full RGBA32 host array. Gather requests only
  in-bounds original pixels and checks their finiteness. Product code can borrow
  S0's existing `SourcePyramid::pixel` conversion; no full-source f32 copy or second
  gamma implementation is needed. The caller keeps the source immutable for the job.
- `AcceptedRepairs::new(epoch, descriptor, bytes)` borrows the accepted raw atlas.
  Existing `pm_render_contract::validate_inpaint_bundle` validates its schema,
  bounds, source revision, manual flags and exact payload. Later rectangles win,
  including transparent pixels. Original source alpha is not repair coverage.
- `PreparedRepair::new(epoch, source_extent, RepairTask)` validates the existing
  `RemoveOperation` / `RemoveDiagnostic`, computes native sampling geometry and
  returns an exact `resource_plan()` without allocating large GPU resources.
  Tasks are `Patch`, `Scores`, `Preview`, `Dust`, `Visualize`.
- `gather` performs exact bounded original-source/atlas reads. Native bilinear
  sampling, alpha and sRGB decoding are retained. `Visualize` requires separate
  post-tone encoded RGBA8 display input; `Dust` reads the repaired original source.
- `RepairBuffers` are six caller-owned storage buffers, in
  `ResourcePlan::buffers()` order: gather, points, scratch A/B/C, output. Inputs
  also need COPY_DST. Output needs COPY_SRC only if the caller reads it back.
  Buffer sizes must match the plan exactly and bindings must not alias.
- `upload_inputs` uploads gathered samples and validated points; `RepairPass::encode`
  records the actual Gaussian heal, clone, 40x40 pupil detection, red/pet-eye,
  48-candidate source scores, dust or visualization kernels. No submission,
  acceptance or state change is performed. Patch output is tightly packed
  source-coordinate RGBA8; scores are exactly 48 little-endian f32 values.

### Native S1 composition

Generate and accept patches in original source coordinates. Compose accepted
patches **after native S1 geometry/lens/source sampling and before S2**; do not bake
repairs into the original mip before lens effects, or into a post-tone image.
This is `tone_color.cpp::u6_source_sampled -> u6_sampled -> denoised`.

`PreparedComposition::new(accepted, output_extent, blemish_0_to_100)` plus
`RepairCompositionPass` provides the independent composition boundary:

- `CompositionResources.scene` is authoritative S1 `source_sampled`, RGBA32Float.
- `SourceGeometry { epoch, texture }` is RGBA32Float, normalized source pixel
  centers in `.xy`, matching S1 `source_fields`: `source_index = xy * full_extent - .5`.
  Geometry must stay FLOAT32; no fp16 coordinate images or half conversion.
- Raw atlas/metadata buffers and output/coverage textures are caller-owned.
  `upload_composition` uploads the validated raw atlas and its metadata.
- Native lookup uses the nearest source pixel to select the last rectangle,
  then checks the continuous source coordinate against that rectangle. Encoded
  patch bytes are bilinearly interpolated **before** sRGB decoding.
- Manual patches use strength 1; automatic/AI patches use `blemish/100`. Tool
  sampling intentionally reads accepted repairs at full strength, as native does.
- Output is RGBA32Float, preserving scene alpha; coverage is R32Float. Core patch
  alpha is binary publication coverage, whereas interpolated S1 coverage may be
  fractional. Keep coverage available for downstream portrait protection.
- This plugin introduces no fp16 image writes. If the integration stores the
  composed image in RGBA16Float, use the existing shared explicit-RNE storage
  boundary. Do not round geometry or feed a previously half-rounded S1 scene to
  an acceptance test that claims the native unrounded composition boundary.

## Allocation and resource plan

All large allocations are caller-owned and must be reserved against the shared
384MiB `TexturePool` envelope **before** allocation/upload. Passing 384MiB as a
local grant without reserving it globally does not authorize that allocation.
Retained graph images/sidecars, concurrent jobs and readback must share the same
budget. Driver allocations are outside tracked resource accounting.

`ResourcePlan` includes exact gather, points, three scratch buffers, output,
uniform and tightly packed buffer readback bytes. Its `total_bytes` is the sum of
all six buffers, readback and the 128B uniform. Source/atlas remain borrowed host
memory, not hidden full-source GPU images. Native diagnostic intermediate fields
include the complete second-Gaussian detail halo. Maximum 2048x2048 visualization
plan is 369,098,888B and is rejected if the caller cannot grant that whole amount.
A large native source-preview rectangle can also be refused before allocation;
the product owner should split it into native-valid bounded ROIs.

`CompositionPlan` is exact:

```
atlas_bytes    = validated atlas byte length
metadata_bytes = max(patch_count, 1) * 32
image_bytes    = output_width * output_height * (16 + 16 + 16 + 4)
total_bytes    = atlas_bytes + metadata_bytes + image_bytes + 48
```

Images are scene, FLOAT32 geometry, linear output and scalar coverage. Readback is
not included for composition because production passes the image directly to S2;
reserve any padded test readback separately. When inputs are already counted by
the shared owner, reserve only missing allocations without counting them twice,
but provide a grant covering the complete referenced live set. Unsupported
adapter binding sizes are rejected before recording compute commands.

## Epoch, GPU errors and acceptance responsibility

`RepairEpoch` includes source_id, source_revision and inpaint_revision. Undo and
clear must advance inpaint_revision, even for an empty atlas. Source replacement
must advance source_revision or source_id. A prepared job is valid only for that
exact epoch. `encode` rejects a changed epoch; composition also checks geometry's
epoch. Diagnostics never alter any epoch or accepted atlas.

The caller must submit, check GPU/device errors using the shared context/error
scope, then compare the epoch again under the source/repair transaction before
publishing output. Failed upload, budget refusal, GPU failure or stale completion
must leave the accepted cache unchanged. The caller owns undo snapshots, disjoint
ROI splitting, the existing 16-patch capacity and manual/AI flags. Reuse the native
bridge's rectangle subtraction/publication geometry rather than adding another
schema or acceptance mechanism here.

## Verification

Run from the project root:

```sh
PM_GPU_INDEX=0 bash ml/tools/verify_wgpu_repair.sh
```

GPU tests are explicitly ignored during default tests and run single-threaded by
this script. It links the six existing CPU Remove AOT libraries; it compiles only
a small JIT probe of the real production `composition.h` helpers. No full AOT
rebuild, model training or download is involved. Fixtures retain original sources,
raw atlas, points, original controls, exact GPU uniform bytes, FLOAT32 geometry,
native/GPU bytes, reports and source/shader/binary hashes under
`ml/qa/wgpu-phase3/repair`.

Acceptance retains Max <= 1 LSB / PSNR >= 54dB, neutral >= 65dB, exact core alpha
and diagnostic classification, native-invalid score sentinels, stable selected
source candidates and bounded score error. Composition additionally checks scene
alpha, unclipped linear error <= 2e-6 and coverage error <= 1e-6; these do not
replace or weaken the SDR image gates. `999` in JSON denotes zero measured MSE
(infinite PSNR), not a finite measured 999dB.

The tested fixtures are deterministic analytical images and exact native CPU
references. Product SDK integration, real-photo corpus coverage, physical driver
VRAM and other GPU vendors remain integration-level acceptance work.
