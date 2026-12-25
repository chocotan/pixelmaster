# S6 portrait display plugin

`MakeupPass` implements the native display order: teeth whitening/brightness → bright eyes (per-eye catchlight bank and sharpening) → sclera bloodshot removal → silkworm → anatomical highlight/shadow → brows/eyelids → lips. `MakeupPass::new` retains linear RGBA16Float/RGBA32Float input and RGBA16Float output: gamma conversion happens once on entry/exit, alpha is preserved, and original HDR excess is restored once on exit. `MakeupPass::new_native_display_srgb_f32` explicitly selects bounded native display-sRGB RGBA32Float input **and output**, with no encode/decode or F16 image rounding. No S3 early beauty or AI inference is duplicated.

## Native display-sRGB F32 contract

- Select `MakeupBoundary::NativeDisplaySrgbF32` explicitly. An RGBA32Float texture alone never changes the domain. This boundary connects the native S5 HDR **display-sRGB** producer to native S7 HDR input. RGB is already bounded 0..1; carry headroom in its independent R32F sidecar. S6 neither restores headroom nor uses alpha to carry it. Straight input alpha is copied bit-for-bit, including fully transparent pixels.
- Construct the pass with `MakeupPass::new_native_display_srgb_f32(context) -> Result<NativeDisplaySrgbF32Pass<'_>>`. This typed factory retains a context borrow, so the context cannot move while it is live; prepare/encode must use that exact context and `&context.device` (not a separately cloned Device object). Device identity is checked before touching wgpu resources: wgpu 24 local IDs can collide across separate instances. The existing `prepare`/`MakeupNode` borrow and submit APIs apply through the factory's shared pass reference. Native encode rejects F16 inputs/outputs, mismatched extents, geometry/image aliases and graph/scratch aliases. `MakeupPass::new` still accepts either linear F16 or F32 and always writes F16.
- Build `MakeupResourcePlan::for_boundary(width, height, params, has_coverage, boundary)`. `output` is the exact pool key: native F32 costs **16B/pixel**, legacy output **8B/pixel**. `required_texture_bytes()` includes output plus scratch/assets for active work and returns zero for identity/verified empty coverage. Input, geometry, source masks, staging and registry residency are additional reservations owned by the caller. `temporary_bytes()` retains its previous scratch/assets-only meaning. Keep the shared registry limit at 8MiB; the all-active bank remains 7,864,320 bytes.
- `MakeupNode::cache_key(boundary, [width,height])` checks the selected domain and returns typed boundary/extent/producer revision. Combine it with `RenderPassNode::parameters()` (controls/poses and explicit domain flag), and source/window/geometry/semantic/active-face producer revisions in `MakeupInputs::revision_hash`. Boundary distinguishes legacy F16 input, legacy F32 input and native display F32 even when storage or controls match. Never reuse a headroom/source producer revision across different upstream domains.
- Encode → queue submit → drop node → next registry mutation. The node borrows the single bank through submission; no LUT handle clone or second bank was added. Identity aliases its original input, so do not allocate the plan's output or scratch for zero dispatches.
- Parent shader registration: retain `SHADER_COMPONENTS` + `shader_source()` for the complete raw legacy composition. Additionally validate `production_shader_source(MakeupBoundary::LegacyLinearF16)` and `production_shader_source(MakeupBoundary::NativeDisplaySrgbF32)`; these are the exact sources wgpu compiles for all three entries (`main`, `probe_before_red`, `probe_after_red`). Legacy F32 input uses the identical legacy production source. There are no additional hidden WGSL fragments. Only the true F16 output source contains `store_fp16_rne`.

Run `bash ml/tools/verify_s6_native_f32.sh`. Focused native display cases directly JIT the byte-for-byte original S6 block with no injected GPU/reference boundary and record actual F32 absolute/ULP errors; source, executable and Halide provider hashes, two long comparison sheets and the original 56-case regression are stored in `ml/qa/wgpu-phase3/s6-native-f32`. This accepts the standalone factory only; Core HDR, full 100MP export, SDK and Electron integration remain separate.

## Public integration

1. Construct `MakeupParams` in SDK percent units. Provide `MakeupInputs` with source-space RGBA8 face weights, the interleaved 4×17 U8 semantic bank, and the S1 RGBA32F normalized full-source coordinate texture. Face masks must already reflect `active_face`. Anatomy stereo/contour requires a valid `FacePose`; eye makeup otherwise uses the native semantic fallback. No source statistics are consumed.
2. If controls are zero or a producer explicitly reports `has_coverage=false`, alias input: `MakeupNode::is_identity()` performs no dispatch/allocation. Missing active data otherwise returns an error. Teeth never falls back to a full-image mask.
3. For active work, use `MakeupResourcePlan::new` and acquire each `keys[i]` with `layers[i]` from the shared `TexturePool`. Fill `MakeupResources`; call `upload_assets` once per new asset allocation. The caller retains/recycles all leases. Curve/Gaussian-product/contour assets cost 8,192 + 131,072 bytes. The former catchlight raw/horizontal scratch images are always two 1×1 placeholders: per-eye masks come from `MakeupInputs::eye_highlight` (`pm_render_contract::eye_highlight::EyeHighlightBank`, up to eight `200×200` `RGBA8` per-eye planes plus source-normalized ROI rectangles, uploaded as a storage buffer at binding 9), so the pass always runs exactly one dispatch and tiled export needs no detection/feather halo.
4. Call `prepare(context, pool, registry, params, inputs, resources)`, encode into the caller's encoder, submit, then drop the node. All LUT data remains immutably borrowed through submission. There is no internal submission or destruction of caller commands in node encoding.
5. When S4 and S6 share a registry, finish/submit S4 and drop its borrowed node **before** preparing S6. The registry can then evict S4 cubes/curves. Submit/drop S6 before preparing later assets or another S4 frame. If a scheduler wants a single submission, it must retain the union within the same fixed 8 MiB budget; the all-active S4+S6 set does not fit, so use the explicit submission boundary.

## Exact LUT residency

`LutRegistry::load_rgb_bank` owns one immutable, LRU-managed RGB byte bank. All active atlases are collected/deduplicated first and copied unchanged; the shader performs native trilinear lookup from the original RGB atlas layout. Ten distinct 64³ LUTs occupy **7,864,320 bytes (7.5 MiB)**; native gamma values above one (possible after silkworm) retain their original atlas tile crossing/global clamp rather than being clamped to a cube. The Gaussian byte products use a second row in the caller-budgeted curve texture to prevent driver FMA contraction from changing the native U8 feathering result. No dummy alpha, resampling, hidden reservation, additional intermediate image, cloned handle, or budget increase is used. The packed bank, S4 cubes, S4 curve buffer and their evictions all share the original registry budget and `TexturePool::reserve_assets` accounting.

## Verification and error bounds

Run from the project root:

```sh
bash ml/tools/verify_wgpu_makeup.sh
cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test shaders --test luts
python3 ml/tools/summarize_wgpu_makeup.py
```

The native reference extracts the actual S6 block from `tone_color.cpp` and uses the production helpers and asset files in CPU Halide StrictFloat JIT. The only instrumentation is a named reference and optional external input at `eye_red_tuple`, before silkworm. This permits independent verification of upstream and downstream math without copying formulas into a CPU oracle.

The checks are:

- Final frame: MaxΔ ≤ 1 display LSB and RGB PSNR ≥ 52 dB; alpha exact.
- Before eye-red: unquantized gamma RGB max error ≤ 5e-5.
- At eye-red: ≤ 1/255 gamma difference and its derived decoded linear bound. The sRGB decode D is increasing and convex, so the largest adjacent byte gap is `D(1)−D(254/255) = 0.008897902886…`; the derivative also gives the global bound `max D′ / 255 = (2.4/1.055)/255`. Only this actual native U8 checkpoint receives that allowance.
- Downstream: inject the measured GPU post-eye-red RGB into the unchanged native silkworm/contour/cosmetics chain, and require linear error ≤ 2/1024 against the f16 GPU frame. This independently constrains cosmetics and HDR restoration instead of allowing the byte error to hide later errors.
- Frames without eye-red additionally retain the original final linear bound ≤ 2/1024.

Fixtures preserve the original 31 cases, add all-ten-LUT execution and 24 source/mask variations (including strict non-eye-red twins, near black, highlights, red sclera, catchlights, HDR, person-bank selection and fractional source coordinates). Errors/budget tests cover missing masks/poses, empty producer output, selection mismatch, shared S4/S6 LRU behavior, duplicate/invalid LUTs and pool pressure. Results, raw masks/coordinates, complete controls, native/checkpoint/GPU floats, PPM strips and source/binary/asset hashes are under `ml/qa/wgpu-phase2/makeup`.

Scope: this module requires full-canvas spatial inputs. Tiled scheduling must supply genuine source halos rather than repeating a tile edge. Product Core/SDK wiring is owned by the integration task; this plugin does not alter it.
