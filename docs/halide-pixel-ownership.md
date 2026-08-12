# Halide Pixel Ownership

U3 ownership inventory for the deterministic source and ONNX-bound pixel pipeline. This document is normative for migration and deletion tracking. `source-cache-v1` means `halide/generator/source_cache.cpp`; `ai-host-v1` means `halide/generator/ai_host.cpp`. An assigned owner identifies the checked-in expression. Runtime-cutover proof additionally requires the worker transaction to call that expression through `runtime/ai_bridge.cpp`, a real sealed worker-to-pm-ai-to-worker bundle round trip, and a focused contract test. A deletion unit names the unit in which the listed Rust reference owner is removed; it does not move decode, inference, geometry, orchestration, or JPEG work into Halide.

## Source-Domain Pixel Work

| ID | Live/reference owner | Deterministic pixel work | Owner and entry point | Revision key | Contract test | Deletion unit |
|---|---|---|---|---|---|---|
| S01 | `engine/src/decode.rs` transfer helpers (render use) | gamma-sRGB decode and final sRGB encode | `source-cache-v1`: `pm_u3_source_build`, `pm_u3_source_preview` | source + AOT | `source_aot_distinguishes_encoding_and_does_not_apply_as_shot_metadata` | U3-source-render; decode-boundary scalar reference is preserved |
| S02 | `engine/src/lib.rs` source texture mip creation | linear RGBA mip pyramid | `source-cache-v1`: `pm_u3_source_mip` | source | feature-on worker frame/cache-counter test | U7-wgpu-removal |
| S03 | `engine/src/lib.rs::estimate_ambient` | bounded source analysis sampling | `source-cache-v1`: `pm_u3_source_analysis` bounded linear proxy | source-analysis | cache counters in `worker_smoke` | U7-wgpu-removal |
| S04 | `engine/src/decode.rs::thumbnail` pixel loop | source resize and display conversion before JPEG | `source-cache-v1`: source mip + preview | source | source color-domain integration | U7-library-preview cutover; JPEG remains Rust |
| S05 | `commands/mod.rs::analysis_proxy` | bounded full-source analysis proxy and color conversion | `source-cache-v1`: analysis + preview expressions | source-analysis | command proxy ramp/non-square tests; U3 generator contract | U3-AI-boundary cutover |
| S06 | `engine/src/lib.rs::read_source_roi_rgb8` | source ROI linear-to-display conversion | `source-cache-v1`: `pm_u3_source_preview_affine` against retained full-resolution linear cache | source + transform | feature-on affine landmark/face/LaMa preparation | U7-wgpu-removal |
| S07 | `engine/src/lib.rs::set_inpaint_patches` atlas write loops | legacy wgpu patch upload/packing | `inpaint-v1`: `pm_render_contract::build_inpaint_bundle` canonical RGBA8 bundle; worker `pm_u6_inpaint_lookup` retained cache | exact source + Inpaint revision | Rust bundle/negative contracts; native/process composition and replay contracts | U7-wgpu-removal |
| S08 | `engine/src/lib.rs::set_body_mask` RGBA expansion | scalar mask to packed channels | `ai-host-v1`: semantic/mask output | AI | semantic/mask generator contract | U7-wgpu-removal |

## ONNX Input Preparation

| ID | Live/reference owner | Deterministic pixel work | Owner and entry point | Revision key | Contract test | Deletion unit |
|---|---|---|---|---|---|---|
| A01 | `pm-ai/src/scrfd.rs::detect` | resize, RGB NCHW, `(x-127.5)/128`, zero padding | `ai-host-v1`: `pm_u3_ai_prepare`, model 0 | source-analysis + AI model | generator preparation and tensor-bundle NCHW tests | U3-pm-ai tensor cutover |
| A02 | `pm-ai/src/landmark.rs::sample_bilinear/infer` | affine bilinear crop and RGB NCHW normalization | `source-cache-v1`: `pm_u3_source_preview_affine`; `ai-host-v1`: `pm_u3_ai_prepare`, model 1 | AI + geometry | affine source generator plus prepared executor implementation | U7-wgpu-reference deletion; development path uses AOT |
| A03 | `pm-ai/src/pose.rs::prepare_input` | aspect resize, 114 padding, RGB `[0,1]` NCHW | `ai-host-v1`: `pm_u3_ai_prepare`, model 2 | source-analysis + AI model | generator preparation and non-square padding test | U3-pm-ai tensor cutover |
| A04 | `pm-ai/src/parser.rs::parse` input | face crop resize and ImageNet normalization | `ai-host-v1`: `pm_u3_ai_prepare`, model 3 | AI + geometry | generator NCHW/range contract | U3-pm-ai tensor cutover; bbox geometry remains Rust |
| A05 | `pm-ai/src/body_parser.rs::parse` input | full proxy resize and ImageNet normalization | `ai-host-v1`: `pm_u3_ai_prepare`, model 4 | source-analysis + AI model | generator NCHW/range contract | U3-pm-ai tensor cutover |
| A06 | `pm-ai/src/inpaint.rs::prepare_model_inputs/build_inputs` | edge-repeat letterbox, zero mask padding, RGB `[0,1]`, binary mask | `ai-host-v1`: `pm_u3_ai_prepare`, model 5 + `pm_u3_lama_mask_prepare` | AI + geometry | feature-on exact LaMa image/mask slots and thin-mask generator contract | U7-wgpu-reference deletion; development path uses AOT |

## ONNX Output and Mask Work

| ID | Live/reference owner | Deterministic pixel work | Owner and entry point | Revision key | Contract test | Deletion unit |
|---|---|---|---|---|---|---|
| O01 | `pm-ai/src/parser.rs` class loop | per-pixel face-parser argmax | `ai-host-v1`: `pm_u3_ai_argmax` | AI | deterministic lowest-index tie test | U3-pm-ai tensor cutover |
| O02 | `pm-ai/src/body_parser.rs` class loop | per-pixel SCHP argmax | `ai-host-v1`: `pm_u3_ai_argmax` | AI | deterministic lowest-index tie test | U3-pm-ai tensor cutover |
| O03 | `pm-ai/src/body_parser.rs` face chroma loops | face-class chroma gate inputs | `ai-host-v1`: `pm_u3_skin_chroma_reference` bounded class-11 reduction with normalized-contract fallback | AI | adaptive/fallback chroma generator contract | U3-pm-ai tensor cutover |
| O04 | `pm-ai/src/body_parser.rs` dilation/BFS | bounded skin growth; BFS parity intentionally retired | `ai-host-v1`: `pm_u3_skin_morphology` bounded radius-14 dilation + chroma gate | AI | empty/extreme morphology generator contract | U3-pm-ai tensor cutover |
| O05 | `pm-ai/src/body_parser.rs` final mask loop | mask resample and skin gating | `ai-host-v1`: `pm_u3_mask_resample` + skin morphology | AI | thin/non-square mask contract | U3-pm-ai tensor cutover |
| O06 | `pm-ai/src/body_parser.rs::split_body_mask` occupied-grid loop | union-mask occupancy reduction | `ai-host-v1`: mask resample/morphology expressions | AI + geometry | existing split-mask tests | U4-sidecar cutover; owner map scoring remains Rust point geometry |
| O07 | `pm-ai/src/body_parser.rs::split_body_mask` RGBA loop | per-slot reliability-weighted channel write | `ai-host-v1`: semantic/mask channel output | AI + geometry | existing identity split tests | U4-sidecar cutover |
| O08 | `commands/mod.rs::build_mask` | face classes to semantic RGBA | `ai-host-v1`: `pm_u3_semantic_mask` | AI | generator semantic-mask contract | U3-AI-boundary cutover |
| O09 | `commands/mod.rs::estimate_skin_tone` | mask-bounded skin pixel statistics | `ai-host-v1`: skin-gate/reduction expression owner | AI | existing trimmed-skin bounds tests | U3-AI-boundary cutover |
| O10 | `pm-ai/src/inpaint.rs::output_to_rgb` | planar NCHW float to clamped RGB | `ai-host-v1`: `pm_u3_lama_restore_compose` | AI | process-level sealed LaMa output/artifact test | U7-wgpu-reference deletion; development path uses AOT |
| O11 | `pm-ai/src/inpaint.rs::restore_prediction` | crop and ROI resample | `ai-host-v1`: `pm_u3_lama_restore_compose` centered transform sampling | AI + geometry | feature-on non-square LaMa transaction | U7-wgpu-reference deletion; development path uses AOT |
| O12 | `pm-ai/src/inpaint.rs::compose_patch` | inward feather and patch composition | `ai-host-v1`: `pm_u3_lama_restore_compose` | AI + geometry | empty/outside-mask immutability and process-level artifact test | U7-wgpu-reference deletion; development path uses AOT |
| O13 | `commands/mod.rs::rasterize_inpaint_mask` | ordered add/erase stroke rasterization | `ai-host-v1`: `pm_u3_stroke_raster` | geometry | generator add/erase test; existing Rust reference test | U4-sidecar cutover |

## U5 Tone and Color Work

`tone-color-v2` means `halide/generator/tone_color.cpp::pm_u5_render`, AOT-specialized as `pm_u5_render_preview` and `pm_u5_render_export`. Both variants realize the same sampling, white-balance/calibration, global/local tone, display/curve, HSL, color-editor, grading, and final-output `Func` graph with schedule-specific tile shapes. The stages are lowering boundaries inside one output tile. CUDA and OpenCL execute one parameter-dependent GPU launch; CPU executes the same graph through its guarded parallel/vector schedule.

| ID | Live/reference owner | Deterministic pixel work | Owner and entry point | Revision key | Contract test | Deletion unit |
|---|---|---|---|---|---|---|
| T01 | `engine/src/shader.rs` source sampling and pre-tone color path | global-coordinate warp sampling, exposure, WB/tint, calibration | `tone-color-v2`: `u5_sampled`, `u5_calibrated` | source + geometry + parameters + AOT | source + as-shot WB and neutral calibration matrix contracts; feature-on adjusted-frame IPC test | U7-wgpu-removal |
| T02 | `engine/src/shader.rs` global and local tone blocks | monotone four-zone tone, brightness/contrast, bounded highlight shoulder, subject/background local composition | `tone-color-v2`: `u5_global_tone`, `u5_local_tone`, `u5_display_rgb` | parameters + local-tone sidecar | extreme-zone monotonicity, over-white separation, exact local revision tests | U7-wgpu-removal |
| T03 | `engine/src/shader.rs` levels and curve functions | master/RGB levels and sampled master/RGB curves | `tone-color-v2`: `u5_curved` | parameters + curve sidecar | Rust packing plus native sampled monotonic-curve tests | U7-wgpu-removal |
| T04 | `engine/src/shader.rs` HSL and color-editor loops | HSL sectors, degree/percent color selection, softness, uniformity, and mask union | `tone-color-v2`: `u5_hsl_rgb`, `u5_editor_rgb` | parameters + color-editor sidecar | public-scale packing, native selection mask, Sony contact-sheet review | U7-wgpu-removal |
| T05 | `engine/src/shader.rs` color grading, saturation, vibrance, packing | blend-aware shadow/midtone/highlight grading, final chroma controls, finite RGBA8 | `tone-color-v2`: `u5_graded_rgb`, `u5_final_rgb`, one of `pm_u5_render_{preview,export}` | parameters | grading blend/neutral/alpha tests; per-variant PTX and one-launch inspection | U7-wgpu-removal |

The development worker consumes this graph through `RenderAdjusted` and `pm_u5_source_cache_render_region`, selecting the preview or export schedule from `RenderPurpose`. `tonecheck` uses the same path when `PM_HALIDE_WORKER` is set, including revisioned curve and local-mask sidecars. U7 product preview/export/source/sidecars now route through `ProductHalideEngine` and the sealed Halide worker, including curve/face/local/inpaint/geometry sidecars and host-retained ROI readback for LaMa. Full-source product export uses bounded `RenderRegion::export_tile` cores (default edge 4096) under the preview envelope, stitches host RGBA8 only from tile mappings, and keeps one shared `params_revision` with advancing generation per tile so grain/vignette remain full-canvas. Product Tauri commands no longer dual-write legacy wgpu textures. U7 deletes the retired wgpu/WGSL `Engine`, `shader.rs`, pollster, and wgpu-only bins (`selftest`/`spike`/`hslprobe`); product and tonecheck are Halide-only.

## U6 Detail, Dehaze, and Denoise Work

`detail-v1` extends the same `pm_u5_render_{preview,export}` AOT variants without adding a parameter-dependent runtime boundary. `pm_u6_detail_guide` runs only while a source cache is created: it consumes the first source mip bounded to 512 by 512, emits a two-channel dark/luma guide, and is owned by the exact source revision. Preview and export then read that retained guide inside their one fused render launch. U6 final composition raises the render parameter wire schema and AOT revision to 7; the fixed block remains 256 floats, with indices 143 through 153 assigned to global/local detail controls, indices 154 through 163 assigned to mask-confined portrait controls, and indices 164 through 167 assigned to grain amount/size and vignette amount/midpoint.

| ID | Live/reference owner | Deterministic pixel work | Owner and entry point | Revision key | Contract test | Deletion unit |
|---|---|---|---|---|---|---|
| D01 | `engine/src/lib.rs` mip textures and `shader.rs` dehaze texture | parameter-independent bounded dark/luma guide | `source-cache-v1`: `pm_u6_detail_guide`; retained `SourceCache::detail_guide` | exact source + AOT | native finite/normalized guide contract; source-owned static contract | U7-wgpu-removal |
| D02 | `engine/src/shader.rs` luminance and color noise reduction | edge-gated luminance smoothing and radius-1 chroma-reference denoise | `graph/detail.h::denoised_channel`; `u6_denoised` | parameters + source + AOT | native variance and neutral-axis contracts; Rust parameter packing | U7-wgpu-removal |
| D03 | `engine/src/shader.rs` texture, clarity, and sharpen | radius-1/radius-2 luminance detail, threshold gate, midtone weight, anti-halo damping | `graph/detail.h::structure_delta`; fused into `u5_display_rgb` input | global/local parameters + source + AOT | native edge contrast, schedule equality, local-scope, and neutral-axis contracts | U7-wgpu-removal |
| D04 | `engine/src/shader.rs` dehaze dark-map path | range-aware bilinear guide upsampling with source-luma edge rejection, bounded transmission recovery/addition, and chroma linkage | `graph/detail.h::dehazed_channel`; `u6_dehazed` | global/local parameters + source guide + AOT | native contrast direction, local-scope, preview/export equality | U7-wgpu-removal |

The v21 `unsharp` adaptation retains only the luminance blur/high-pass idea after conversion to bounded cross supports and PixelMaster's manual fused schedule. The v21 `bilateral_grid` adaptation retains parameter-independent guide ownership, normalized interpolation, and range-aware weighting after conversion to a compact dark/luma cache. Neither app driver, root-stage schedule, trace support, runtime parameter interface, nor generic fallback was imported. `local_laplacian` remains reference-only in this unit.

## U6 Portrait Work

`portrait-v1` consumes the canonical source-relative `FaceMask` sidecar as a retained interleaved U8 RGBA buffer. The worker validates the exact source identity, sidecar revision, dimensions, channels, sealed mapping, and capacity before the native byte cache copies it once. Preview and export bilinearly sample channel R (skin/nose union) in full-source coordinates inside the existing fused launch. Parameter changes reuse the retained mask and do not rebuild analysis or add a render launch.

| ID | Legacy owner to remove in U7 | Final responsibility | Halide owner | Inputs | Owning proof | Deletion gate |
|---|---|---|---|---|---|---|
| P01 | `engine/src/shader.rs` portrait texture path | bounded radius-1 skin smoothing, blemish attenuation, texture retention/addition, de-oil and glow | `graph/portrait.h::adjusted_skin_channel`; `u6_portrait_adjusted` | parameters + exact source-relative FaceMask + fused source neighborhoods | Rust schema/slot contract; native neutral, variance, finite, strict-mask and tile-equality contracts | U7-wgpu-removal |
| P02 | `engine/src/shader.rs` portrait color path | face brightness, bounded whitening/ruddy bias, local source-relative chroma uniformity | `graph/portrait.h::adjusted_skin_channel`; `u6_portrait_adjusted` | parameters + FaceMask + source chroma reference | native combined-effect, excluded-pixel and preview/export contracts | U7-wgpu-removal |

This slice deliberately does not claim `active_face`, AI skin-reference selection, body-instance uniformity, eyes, teeth, dark-circle, or red-eye behavior: the canonical FaceMask/BodyMask descriptors do not encode enough stable instance or feature identity to implement those contracts without guessing. Face reshaping remains solely in the U4 geometry/warp sidecar. Missing or empty FaceMask is strict identity, and all unsupported controls remain outside the Halide parameter block until an owning sidecar contract exists.

## U6 LaMa and Inpaint Composition

`inpaint-v1` preserves `AiMask` as an ephemeral LaMa transaction auxiliary. Halide host AOT still restores the ONNX prediction and creates a feathered RGBA8 ROI patch; `pm_render_contract::build_inpaint_bundle` then packs the ordered patch set into one self-describing sealed RGBA8 atlas. Its fixed header records the exact source extent, exact nonzero source revision, and up to 16 exact source/atlas rectangles. The mapping revision is the canonical persistent `Inpaint` render revision; `LoadSidecar.source_revision`, the bundle header, the active worker source, and the native transactional loader must all agree on the exact source revision during load and replay.

| ID | Legacy owner to remove in U7 | Final responsibility | Halide owner | Inputs | Owning proof | Deletion gate |
|---|---|---|---|---|---|---|
| I01 | `engine/src/lib.rs::set_inpaint_patches` shelf atlas and metadata buffer | bounded ordered RGBA8 patch bundle with exact integer source rectangles | `pm_render_contract::build_inpaint_bundle`; `SourceCache::inpaint` | LaMa RGBA8 artifacts + exact source extent + Inpaint revision | bundle round-trip, hostile header/rect/capacity negatives, transactional malformed-update process test | U7-wgpu-removal |
| I02 | `engine/src/shader.rs::apply_inpaint` 16-patch loop | source-relative selected-patch lookup built once per Inpaint revision | `pm_u6_inpaint_lookup`; retained full-source U8 lookup | exact source + ordered patch metadata | native later-overlap-wins, source-revision rejection, bounded AOT identity | U7-wgpu-removal |
| I03 | WGSL inpaint sample before portrait/tone | inverse-warp patch sampling, display-sRGB-to-linear conversion, alpha confinement and detail suppression in the existing fused render | `graph/composition.h::sample_inpaint_patch`; `u6_sampled` / `u6_repair_coverage` | retained atlas + lookup + metadata + warp | native transparent/outside byte identity, warp following, whole/tile equality; feature-on process render and restart/replay | U7-wgpu-removal |

Missing or empty Inpaint is strict identity. Invalid magic, version, header length, source extent, source revision, patch count, source rectangle, atlas rectangle, overlap, unused metadata, or mapping layout fails before publication and leaves the prior retained cache usable. Later overlapping patches win. Normal rendering adds no host readback or cache rebuild and still selects exactly one preview/export realization. `AiMask` does not enter render equality and cannot credential a nonzero `ai_revision`; only the canonical Inpaint sidecar or another live AI artifact can do so.

## U6 Grain, Vignette, and Final Composition

`final-composition-v1` executes after color grading, portrait, detail, and Inpaint but before packed RGBA8 conversion in the same `pm_u5_render_{preview,export}` realization. Grain uses a fixed 32-bit seed and integer hash in exact full-canvas output coordinates. Sizes at or below one are independent per pixel; larger sizes use smooth value-noise interpolation without a cache, host transfer, or runtime buffer. Vignette uses squared elliptical full-canvas distance, with negative amount darkening and positive amount lightening corners; midpoint controls the protected center extent. Both effects preserve source alpha, sanitize invalid native parameters through the existing finite-value boundary, and clamp only at final display output.

| ID | Legacy owner to remove in U7 | Final responsibility | Halide owner | Inputs | Owning proof | Deletion gate |
|---|---|---|---|---|---|---|
| F01 | `engine/src/shader.rs::hash12/value_noise` and film-grain block | deterministic achromatic grain with size-dependent correlation in full-canvas coordinates | `graph/composition.h::grain_hash/grain_value_noise/grain_offset`; `u6_finish_controls` | parameters + global output coordinate + post-vignette luma | schema-v7 Rust owner; native repeatability, mean, correlation, neutral and whole/tile byte-equality contracts | U7-wgpu-removal |
| F02 | `engine/src/shader.rs` vignette block | center-protected signed vignette over the exact full canvas | `graph/composition.h::vignette_gain`; `u6_finish_controls` | amount, midpoint, canvas extent, global output coordinate | native center/corner/sign/midpoint, finite and whole/tile contracts | U7-wgpu-removal |
| F03 | WGSL final clamp/RGBA write | finite combined finish and packed RGBA8 with source alpha | `u6_composed_rgb`; `graph/composition.h::pack_rgba8` | all fused U6 stages | native combined composition; active `u6-final-combined` 25MP qualification; one-entry/one-launch/PTX gates | U7-wgpu-removal |

The fixed seed is part of the compile-time graph identity rather than a caller-controlled revision. `tile_origin_x/y` is added before grain and vignette evaluation, so an export tile computes the same bytes as its region in a whole-frame export. Preview and export differ only in compile-time schedule, not finish math.

## Reference Adoption Policy

- `photo-manufactura` commit `73ad62137133dce613476c6640c5c20bf2ef5bd8` is architecture study material only. Its in-process JIT, OpenCV/Qt operation stack, CPU fallback, unpinned backend selection, full-frame planar conversions, boolean cache, and untiled export are not valid PixelMaster owners. Its GPL-3.0 source is not copied while PixelMaster has no finalized root project license.
- Only sources present at the fixed official Halide v21 commit `b629c80de18f1534ec71fddd8b567aa7027a0876` may be adapted into the product pipeline. A post-v21 local app example may inform structure only when the required APIs are independently verified in the stock v21 archive.
- Each adapted upstream implementation must record source repository, exact commit, path, source SHA-256, license, transformation summary, target PixelMaster owner, and owning contract tests in `halide/upstream-sources.toml`. Original copyright and license notices stay with substantial copied code.
- App schedules are not authoritative. PixelMaster keeps manual preview/export schedules, pinned per-backend AOT targets, revisioned caches, the resource budget, worker isolation, sealed mappings, and no-JIT packaging. The release contains independent CUDA (`host-cuda-cuda_capability_86`), OpenCL (`host-opencl-cl_half`), and CPU (`host`) workers and selects them in that order only after a real representative render, product source-cache preview, and fused adjusted product render probe. RunGen, autoschedulers, ImageIO drivers, trace tags, runtime JIT, and in-process backend switching are not product dependencies.
- U6 may use v21 `unsharp`, `bilateral_grid`, `local_laplacian`, and `compositing` math as bounded algorithm references. Parameter-independent work belongs in revisioned cache AOT; parameter-dependent operations remain compile-time graph modules under the one top-level render realization. U7 may adapt v21 `resize` coordinate/kernel rules for tiled export without importing its app driver or generic runtime layout dispatch.
- The U6 foundation modules `graph/{common,detail,portrait,composition}.h` are stateless compile-time lowering boundaries. `tone_color.cpp` remains the sole generator registration and preview/export schedule owner. `scripts/verify-halide-upstream-sources.py` rejects graph-local generator/runtime schedules, validates the exact ledger schema against `aot-manifest.toml`, and optionally hashes the pinned v21 Git blobs and MIT notice through `git show`. The `unsharp` and `bilateral-grid` entries are now `adapted = true` with the checked-in `engine/tests/halide_detail_contract.rs` owner; `local-laplacian`, `compositing`, and `resize` remain reference-only with pending owning tests.

## Preserved Rust Boundaries

| Boundary | Current owner | Preservation reason |
|---|---|---|
| RAW decode, metadata, scene-linear conversion, crop, RGBA-f16 source encoding | LibRaw plus `engine/src/raw.rs` / `decode.rs` | R2; decode output is the source boundary |
| Raster decode and RGBA-f16 source encoding | `image` plus `engine/src/decode.rs` | R2; Halide receives explicit `GammaSrgb` |
| As-shot metadata extraction | LibRaw / `engine/src/raw.rs` | R2; metadata is transported but not applied at ingest |
| ONNX execution and tensor output interpretation | `pm-ai` / ONNX Runtime | R3 |
| SCRFD and pose NMS, box/keypoint decoding | `pm-ai/src/scrfd.rs`, `pose.rs` | R3/KTD4 non-pixel detection geometry |
| Similarity, bbox, landmark, pose, identity, owner-map scoring | `landmark.rs`, `pose.rs`, `body_parser.rs`, command proxy transforms | R3/KTD4 point geometry and identity |
| Cache/model/session/revision orchestration | worker, engine client, commands | KTD4 state orchestration |
| JPEG compression | engine and command encoding paths | KTD4 |

## Protocol and Deletion Gate

- Source mappings are contiguous sealed RGBA-f16 and carry one `SourceEncoding` plus bounded optional as-shot metadata. Every `LoadSidecar` also carries the exact active source revision; same-source-ID data from an older source revision is rejected before mapping retention or native cache execution.
- Frames are contiguous sealed unpremultiplied RGBA8 sRGB.
- ONNX tensors use `TensorBundleDescriptor`; HWC `MappingDescriptor` and `halide_buffer_t` are not tensor wire formats.
- Tensor bundles identify model, direction, request, slot, rank, shape, offset, length, source, source revision, and tensor revision. Slots are aligned, non-overlapping, sealed, exact-sized, and not included in restart replay.
- The development transaction is `PrepareAiInput` -> one sealed input tensor bundle -> pm-ai `PreparedModelExecutor` (ONNX only) -> one sealed output tensor bundle in `PostprocessAiOutput` -> one typed sealed `AiArtifact`. All six existing sessions implement the executor trait.
- Tensor AI artifacts (SCRFD, landmark, pose) retain a sealed `TensorBundleDescriptor`; pixel artifacts (face/body masks and LaMa patches) carry a tagged sealed `MappingDescriptor`. One artifact FD is sent in either case.
- Request/model/source/source-analysis/tensor/transform/auxiliary identities are exact-matched against a bounded eight-entry worker table. A successfully prepared newer AI revision atomically supersedes lower-revision work while same-revision model transactions remain independent. Cancelled, superseded, source-replaced, and restarted transactions are discarded; tensor transactions are never included in `HalideClient` restart replay.
- `AiMask` is a LaMa prepare-input auxiliary whose mapping revision is checked only through `AiTransaction.auxiliary_revision`. The canonical persistent render-sidecar set is `Geometry`, `FaceMask`, `SubjectMask`, `BodyMask`, `LocalTone`, `Curve`, `ColorEditor`, and `Inpaint`; adjusted-render parameter/cache equality uses exactly that set. `AiMask` remains representable in the wire revision structure but cannot block or alter U5 composition when it is not consumed. A live AI artifact or a canonical AI-domain render sidecar with the same mapping revision may prove a nonzero render `ai_revision`; this preserves exact render identity across durable sidecar replay without treating auxiliary state as a render credential.
- Consumed mapping identities are never evicted or relabeled within a worker. The fail-closed history is bounded at 65,536 entries in production and has small-capacity unit coverage.
- `runtime/ai_bridge.cpp` is the only native AI adapter. Tauri and pm-ai do not link Halide. `tensor_boundary::execute_halide_ai` owns ONNX orchestration; product Tauri preview/export use `ProductHalideEngine` and the sealed Halide worker. Host-retained source bytes remain only for explicit non-pixel ROI/orchestration boundaries.
- The old product wgpu renderer, WGSL shaders, and wgpu/pollster dependencies were deleted at U7. There is no product pixel fallback outside the selected Halide worker.
- Development-callability proof is the official generator contract, feature-on detection/parser/LaMa/body-artifact service transactions, restart-discard test, pm-ai prepared-executor boundary test, and the process-level `HalideEngine` -> pm-ai fake executor -> worker artifact test. Product-cutover proof is owned separately by product preview/export smoke, long-session recovery, UI lifecycle, and Debian package qualification.
- Inventory status: **0 unresolved product pixel-ownership entries** for the completed U1-U8 scope. Any new deterministic pixel loop must add an owner/revision/test row and must not introduce a second product pixel engine.
