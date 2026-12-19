# S4 skin tone node

`SkinTonePass` is a `RenderPassNode` factory for the current Halide production S4 chain. It remains independent of CorePipeline and SidecarStore. The default production backend is unchanged.

## Layers and public API

- `mod.rs`: facade, typed source-mask inputs and node contract.
- `gpu.rs`: preparation transaction and dispatch through one shared binding path.
- `pipeline.rs`: cached output-format variants, with validation/OOM error scopes.
- `bindings.rs`: required LUT selection, upload of the complete set, then immutable borrowing.
- `curve_asset.rs` / `curves.rs`: immutable sampling assets and generated numerical data.
- `statistics.rs`: source-domain skin mean producer, separate from rendered pixels.
- `uniforms/skin.rs`: typed controls and compact GPU upload layout.

```rust,ignore
let pass = SkinTonePass::new(&context)?;
let node = pass.prepare(&context, &mut pool, &mut registry, &params, inputs)?;
// Default: RGBA16Float with the shared nearest_even_fp16 storage policy.
node.encode(&context.device, &mut encoder, &input, &output)?;
context.queue.submit(Some(encoder.finish()));
drop(node); // Only now may the registry evict this node's LUT/curve assets.

let hdr = pass.prepare_for_format(
    &context, &mut pool, &mut registry, &params, inputs,
    wgpu::TextureFormat::Rgba32Float,
)?;
```

Inputs may independently be linear `Rgba16Float` or `Rgba32Float`. Outputs must match the selected format; other formats return an error. `RenderPassNode::output_format()` exposes it. The factory caches full-LUT and curves-only pipelines for both formats. F32 uses the original math with an F32 storage declaration and **no** fp16 rounding; F16 composes the shared `passes/precision.rs` nearest-even boundary. Coordinate images remain RGBA32Float throughout.

`SkinToneUniform` is **224B**: seven parameter vectors plus eight preset HSL vectors. `curve_rows` contains brightness/contrast row indices, an output-precision discriminator, and cold/green LUT direction bits, so graph parameter/cache fingerprints cannot alias F16/F32 or equal-strength opposite-direction results. The node owns no per-photo cache. Identity nodes allocate/upload nothing and dispatch nothing; callers follow the graph's input-alias identity convention rather than expecting a format-conversion draw.

## Supported operation order and domains

The node implements the actual `tone_color.cpp` chain in order:

1. `skinWhiten`, `skinRuddy`, signed `skinTemperature` (cold/warm), signed `skinTint` (green/magenta).
2. Adaptive `skinTranslucency`: reference-aligned degree/HSV-V mean bins (`S=0` for `deg<=90`, `C` trunc-toward-zero, `L*mL` `+0.5` rounding), measured brightness/contrast curves and uniform ProPhoto eight-sector HSL.
3. `skinTonePreset` 1..8 and `skinTonePresetAmount`: the reference's quantized 33³ LUT, then its Red/Orange/Yellow ProPhoto HSL adjustments. Presets 1..4 retain semantic teeth exclusion.
4. Signed `faceBright` (`-100..+100`): analytic Oklab perceptual skin lightness with soft highlight ceiling (`<=251.7/255`), exact black/white endpoint anchoring, and equal-hue chroma-protected gamut rolloff (no 3D LUT required).
5. `SKIN_GREY` monochrome protection: when the `<=512` source mip passes the 32×32 `max-min <= 10` grey detector, preserve source HSL `(H, S)` and replace only `L`.
6. Convert back to scene-linear once, restore `max(original-1,0)` once, keep original alpha and the reference's finite/nonnegative cleanup.

Color cubes operate in normalized **gamma sRGB**, using non-sRGB `Rgba8Unorm` hardware trilinear sampling at `(rgb*(N-1)+.5)/N`. ProPhoto uses the S4 matrix coefficients and the checked-in ei/ek tables; it is not the different S7 matrix. No generic filter approximation is used.

S3 owns spatial/AI skin processing, body/face uniformity, deoil, dark circles, texture, etc. The product `faceBright` field is also consumed inside S3; this node implements only its late S4 LUT contribution. Teeth/eye/lip/brow makeup and contour composition belong to S6. Those are not advertised as complete product support here.

## Inputs, geometry and statistics

`SkinMasks.face` is the original-source interleaved U8 RGBA bank `[skin, feature protection, body, under-eye]`, already prepared for `activeFace`. The factory checks its selection identity against `SkinToneParams.active_face`. Optional `semantics` is the source-space 4-person ×17 U8 bank; explicit absence means the native zero semantic fallback.

`SkinToneInputs.geometry` is a core-sized RGBA32Float field produced by **S1**. RG equals `(frame_warp.full_xy+.5)/full_source_size` **after crop, lens, long-legs and flow geometry**. Native `sampled_warp` is an IR-split copy of the same warp. These values are not output UVs. S4 samples source masks bilinearly at `uv*mask_size-.5`, repeating edge texels. Tests include affine/shear/exterior coordinates, a nonlinear mirrored/displaced field, texel centers/boundaries and an explicit output-UV counterexample.

Render coverage is `max(skin, body) * (1 - protection)`, symmetric with source statistics so `BodySkin` never penetrates `FACE_PROTECTION` (eyes/lips/brows/teeth). `has_skin=false` must come from a producer-verified empty bank; missing masks and verified empty coverage are identities. Source/mask/selection/geometry/statistics generations must all participate in `revision_hash`.

`SkinToneStats` is mandatory for active translucency and also provides monochrome `is_grey` detection for all S4 passes. Its mean is **gamma sRGB HSV Value `max(R, G, B)`** in byte units. `measure_skin_mean(SkinMeanSource, Option<SkinMeanMask>)` produces it independently:

- Supply the original/denoise-blended **source-domain mip**, the first with both extents ≤512, before S1 or S3. The API accepts authoritative scene-linear F32 pixels or tagged little-endian RGBA f16. Gamma f16 is decoded before statistics; gamma-averaged substitute mips are invalid inputs to this contract.
- Supply the already active-face-selected portrait mask. Mask sampling is **nearest** at source-mip pixel centers, independent of S1 output geometry.
- Select `max(skin*(1-protection), body*(1-protection)) > .5`.
- Convert clipped linear RGB to gamma, compute F32 `max(R, G, B)` in byte units, accumulate in F64 and return an F32 mean; also box-average the source mip onto a `<=32x32` grid to set `is_grey` iff all cells have `max - min <= 10.0`.
- Fewer than16 eligible pixels explicitly reports the native fallback160, with `used_legacy_fallback=true`. A singleton mask is not a native statistical mask. A missing mask returns `None`, leaving the caller's no-mask identity intact; it never invents a zero mean.

The producer returns `SkinMeanMeasurement` with typed statistics, selected face, sample count and fallback status. No Core/SidecarStore plumbing is performed here.

## Asset ownership and budgets

The Registry owns both 3D LUTs and a **21,512B** immutable readonly curve storage buffer. Binding13 is `array<f32>` with layout `ei[257], ek[257], 19×256 original U8 samples represented exactly as F32`. Large samples are not embedded in parameter uniforms.

The Registry uses a single `reserve_assets(total)` reservation and one 8 MiB LRU for both asset kinds; masks keep their separate sidecar owner. `resident_bytes()` includes curves; `resident_count()` counts 3D LUTs only. `load_skin_curve_atlas` / `skin_curve_atlas` provide the owned readonly asset. `trim` / `clear` release both kinds. Every LUT upload is submitted inside its error scope before publication, preventing later eviction of deferred `write_texture` work.

An all-active S4 set requires **5,408,140B**. Curves-only translucency uploads no 3D texture. The complete active set is verified resident before any bindings are borrowed. Budget failures never construct a partially valid bind group. Retain the node through submission to prevent later registry mutation while an encoder still references its assets.

## Native operation-order repair

The enhanced test exposed35 adaptive-bin mismatches. Halide21 first folds ramp coordinates, then LLVM reassociates each weighted F32 lerp to an affine segment; rounding the original source expression in a different order moves the final floor by one.

For degree>50, native lowering computes `F32(F32(degree*0.6f)+F32(-5.000001907348633))` before adding.5 and flooring. Mean interpolation similarly evaluates `F32(intercept ± F32(mean*abs(slope)))`, then multiplies by integer lightness and floors. Exact IEEE coefficients and their LLVM SHA are extracted by `ml/tools/explain_skin_tone_lowering.py` into `ml/qa/wgpu-phase2/skin-tone/lowering-affine.json`. They are compiled affine coefficients, not fitted values, epsilon adjustments or a reference-result lookup table.

Examples: degree75/mean140 yields41; degree57.5/mean160 yields29; degree19/mean180 yields8. All60,835 exhaustive/boundary/random native checks now agree.

## Validation and artifacts

```sh
cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test skin_tone --test luts
PM_GPU_INDEX=0 cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test skin_tone --test luts -- --ignored --test-threads=1 --nocapture
```

RTX5090/Vulkan results with shared F16-RNE: **52/52 native CPU Halide image cases pass**, maximum1 display LSB, minimum PSNR65.523dB. The original52dB gate remains unchanged; an additional **unclipped** scene-linear maximum bound2/1024 remains active. Maximum linear error is0.00050228834 and maximum HDR-pixel error0.0004979372. The original50 cases remain; two geometry stress cases were added.

The public F32 factory measures the same all-active shader before half storage: math maximum0.00026369095, F16 storage contribution0.00048398972. The old0.00670 residual was caused by incorrect adaptive binning and is gone. All alpha tests, F32 input/output tests, format rejection, precision cache distinction and budget/LRU/failure tests pass. Source mean matches the actual complete `portrait_host_stats.h` producer **bit-for-bit in12 cases**, covering linearF32, tagged linear/gammaF16, face/body/protected masks and singleton fallback.

Artifacts under `ml/qa/wgpu-phase2/skin-tone/`: `report.json`, `reference-build.json`, exact native LLVM/statement, native bin results, host-mean results, per-case float outputs/PPM strips, and `case-47.comparison.png` with an unclipped128× linear-error heatmap. Provenance records actual source/asset hashes, native reference and host-mean binary hashes, current GPU-test executable hash, and the distinct F16-RNE/F32 shader policies.

Cross-platform/device parity, decoded full-source/mip producer equivalence, real-photo masks and complete S3→S4→S5→S6 product integration remain the parent migration's gates. This component does not switch production defaults or certify all of Phase2.
