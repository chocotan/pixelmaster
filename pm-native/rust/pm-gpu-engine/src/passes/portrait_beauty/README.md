# S3 portrait operator plugins

The legacy surface/moisture plugins translate the existing Halide `portrait.h`
mathematics. HLF instead implements the independently recovered PixCake prepared
RGB8 numeric contract; the old Halide beauty builder is not its reference.
The graph/pool owns every temporary texture and immutable asset buffer.

## Implemented strategies and order

| Production position | Plugin | Parameters | Dispatches | Actual physical scratch |
|---|---|---|---:|---:|
| Early surface/reference chain | `SurfacePass` / `SurfaceNode` | `SurfaceParams`: skin_smooth, keep_texture, neutral-gray, deoil | 8, or 12 with dilated large-image references | six RGBA8Uint images, **24 B/pixel**, plus explicit 64 KiB high-frequency LUT |
| Post-deoil signed texture | `texture::TexturePass` / `TextureNode` | signed skin_texture | 3 | three RGBA8Uint images, **12 B/pixel** |
| Post-texture frequency separation | `FrequencyPass` / `BeautyNode` and composition | face/body HL amount/high/low | data-dependent resize DAG, global mean restoration and one mask mix | lifetime-planned RGBA8Uint/RGBA32Uint images, exact resize coefficient buffers and a **16 MiB** spline LOW8 LUT |
| After HLFreq, before late detail | `moisture::MoisturePass` / `MoistureNode` | independent face/body moisturizing | 29–30 | lifetime-reused packed integer buffers; exact bytes from `MoisturePlan::temporary_bytes()` |
| Late detail after moisturizing | `clarity::ClarityPass` / `ClarityNode` | signed skin_clarity | 2 | two RGBA8Uint images, **8 B/pixel** |

The remaining production stages must be inserted at their exact positions; this
table is not a claim that the complete S3 compositor exists. Each adapter uses
`NodeId::PortraitBeauty`. A single S3 graph factory must compose the strategies
internally; registering multiple conflicting S3 cache entries is not intended.
`BeautyParams::unsupported()` currently belongs to the frequency-only strategy;
its rejection of early controls prevents accidental identity output. Surface's
`TryFrom<&BeautyParams>` similarly rejects controls owned by other strategies.

The `glow::GlowPass` / `GlowNode` group now has 256 native comparisons across
normal, small, HDR and flipped inputs. It includes the early surface/reference
and deoil sequence; a full factory must not run SurfacePass and then repeat that
group blindly. Together with the earlier operators the checked-in ledger records
368 image comparisons and 12 bit-identical host-statistics cases. These remain
independent component gates, not a complete S3 graph.

`face_bright` is intentionally absent: the production S3 `bright_deg` is fixed
to zero. Actual face brightness and color LUTs remain S4 responsibilities. Teeth,
eyes, lips and makeup belong to S6.

## Boundaries and resources

HLF accepts linear sRGB RGBA32Float or explicitly typed RGBA16Float boundaries,
preserving F32 when provided. Source values
are quantized into gamma-sRGB byte attachments at the project byte boundary.
HDR excess `max(original - 1, 0)` and the original alpha are restored at output.
Every final fp16 store composes the shared
`passes::precision::nearest_even_fp16` implementation; integer attachments and
RGBA32 source-coordinate fields are not passed through this policy.

`BeautyInputs.face_mask` is source-space RGBA8Unorm: face/protection/body/pouch.
The supplied view must already reflect active-face selection; the producer must
include that selection in `mask_revision` when it changes the effective view.
`source_fields` is full-canvas RGBA32Float, RG = S1 normalized source centers.
Mask resampling and feature protection precede byte quantization. The producer's
trusted `MaskCoverage::Empty` summary and default parameters produce **zero
scratch allocations and zero dispatches**. Missing active masks/fields fail.

Plans expose dimensions, format, physical slots, lifetimes and dependency halo.
HLF computes separate face/body prepared results from one unchanged source,
then blends project overlap coverage exactly once. Its resize stages include the
9M work-area cap and even+2 decomposition dimensions, integer triangular axes,
per-channel square-window histograms and full-frame integer skin means. Exact
binary64 spline results are CPU-generated into a packed byte LUT, rather than
approximated with F32 spline arithmetic. All scratch and resize coefficients are
charged by the resource plan. HLF's global dependency cannot use a local halo.
The bounded portrait-stream executor follows the same DAG using separate original,
work and processing domains. Histogram windows retain global coordinates; exact
integer row records are accumulated through bounded spool reads and reduced once
by the production `mean_finish` kernel. See [HLF contract](hlf.md).
Other surface references reuse expired horizontal buffers. Callers must allocate
`allocation_keys()` through the shared pool and construct logical views with
`allocation_slot()`. `SurfacePlan::asset_bytes()` additionally charges its 64 KiB
packed-u8 operator LUT; upload `surface_lut::high_frequency_codes()` once and
supply its nonzero revision. Passes allocate only bounded uniform/binding objects,
never full-frame images. Scratch is disposable after encode in stream order and
must not be cached as another permanent graph node.

No node allocates its own full-frame storage. Moisture's caller must additionally
reserve the plan's packed-buffer total in the shared budget before creating any
buffers; a one-byte shortfall is tested to fail without allocation. Its source
precision is a typed `LinearRgba16` / `LinearRgba32` input contract. Padding is to
multiples of 64, constructor parameters are exactly `[0,0,0,20,3]`, and each stored
triplet preserves signed 16-bit wrapping inside two packed u32 words. Internal
activity and direction codes are packed bytes. The final native `/256` mix is
intentionally retained. The algorithm is GPU integer compute, not a CPU filter
or a floating-point bilateral approximation.

The ROI contract is explicit (`canvas`, `tile_origin`, and planned halo), but the
current implementations reject incomplete tiles. Phase 3 must schedule real
expanded halos and preserve byte intermediates before 100 MP tiled export can
be claimed. Whole-image allocation failures remain visible through the shared
384 MiB budget; no fallback silently bypasses it.

## Native parity

The following legacy comparisons exclude HLF. Their reference is the actual
production `portrait::build_native_beauty` compiled
with the existing Halide SDK, using runtime dimensions and all unrelated
controls zero. Comparison providers and saved inputs are supplied explicitly
through `PM_REFERENCE_FIXTURE_MAP`; private preparation tools are not included in
the release tree. See `docs/wgpu-rust-migration-plan.md` for the TSV contract.

With the existing local fixtures and selected GPU configured, the comparison is:

```sh
PM_GPU_INDEX=1 cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine \
  --test portrait_surface --test portrait_clarity \
  --test portrait_texture --test portrait_moisture -- --ignored --nocapture --test-threads=1
```

Inputs, parameters, native/GPU/difference images, shader hashes and reference
provenance live under `ml/qa/wgpu-phase2/portrait/`, with `surface/`, `clarity/`
and `texture/` subdirectories. Gates remain **max delta <=1 LSB, PSNR >=52 dB**,
plus bit-identical f16 alpha, bypass, physical reuse and budget refusal checks.
These are operator gates, not full-image Product facade or performance gates.
For moisturizing, an explicitly configured local provider calls the actual production
`runtime::portraiture_water::apply_in_place` directly. Its 127x67, 37x19 and HDR
fixtures cover early-return thresholds, separate/combined face/body controls,
source-coordinate mask flips, both typed input formats, alpha preservation,
packed-buffer reuse and budget rejection. HDR restoration is separately checked
against the byte reference plus the original source residual (within one f16 ULP),
rather than silently clipping it in the display comparison. Flip cases supply
an output-projected raw mask to the CPU helper and the original mask plus S1
normalized fields to the GPU; the GPU does not substitute output UVs. This is
an operator integration contract, not acceptance of legacy Product crop+moisture
mask behavior.

Native image fixtures currently use 127x67 and 37x19. Larger-stride/area paths have typed
resource/halo checks but still need native pixel and performance validation at
large preview/export sizes; the small-fixture results must not be extrapolated.

The `smooth-oil` regression at (102,5,R) was caused by actual Halide LLVM folding
`(1/255)*(1-0.30)` before multiplication by the integer attachment. Preserving
that F32 constant/order resolves the half-integer quantization without epsilon,
pixel-specific treatment, relaxed thresholds or deletion of the case. The
probe saves lowered IR/LLVM as evidence. Strict byte high-frequency encoding is
a finite 256x256 operator LUT, not a CPU reference substitute.

## Remaining and AI boundary

Still unsupported in the complete product graph: Hessian/spotless blemish removal,
pouch/dark-circle lifting, face/body color unification, ordered mixed-control S3
composition and expanded-tile execution. Correction and unification have separate
implementation tasks; their public module registration alone is not acceptance.
Moisture's local filter radius reaches191, but its native next-level guide uses
`(x & ~1, y >> 1)` and can read distant original-pyramid columns. Therefore191 is
not a locality proof for the whole operator. The current full-canvas restriction
remains intentional; a correct export needs global pyramid coordinates/pad and
independent guide windows/checkpoints, not local per-tile padding or just a larger
halo. See `ml/qa/wgpu-phase3/export/native-integration-contract.md`.
The production runtime uses a different grouped Gaussian/rounding
path when clarity follows moisture; that coupling still needs a dedicated byte-
domain route. Likewise, the S3 factory must retain byte intermediates and restore
the original HDR residual once, rather than chaining linear/HDR restorations
between every subplugin. These combinations are not yet declared supported.
Body unification
must use the real host robust-median CIELAB transfer statistics/person weights;
the host producer is independently verified, but the GPU consumer is still pending.
Missing inputs must not be replaced by fabricated zero statistics.

The SDK has a separate AI retouch runtime (`pm-sdk/src/retouch/registry.rs` and
`render.rs`) with L1/L2/L3 ordering and cached deltas. It must remain in that
orchestration order during the backend migration; these mathematical plugins
must neither repeat inference nor treat absent model output as identity.
Already prepared automatic repair patches are uploaded by
`pm-sdk/src/pipeline.rs::upload_analysis_to_engine`, then composed with source
RGB before the old tone pipeline's denoise/portrait stages. S3 input therefore
has to be the correct upstream repaired/S2 result. This does **not** imply every
SDK retouch feature is a pre-S3 patch: later L2/L3 deltas still require their
explicit SDK composition. No AI endpoint or trained model was changed here.
