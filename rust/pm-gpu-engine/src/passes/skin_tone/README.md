# S4 skin tone node

`SkinTonePass` builds the S4 skin-color node shared by wgpu preview and export.

## Layers and public API

- `mod.rs`: facade, typed source-mask inputs and node contract.
- `gpu.rs`: preparation transaction and dispatch through one shared binding path.
- `pipeline.rs`: cached output-format variants, with validation/OOM error scopes.
- `bindings.rs`: required LUT selection, upload of the complete set, then immutable borrowing.
- `curve_asset.rs` / `curves.rs`: immutable sampling assets and generated numerical data.
- `statistics.rs`: source-domain skin mean producer, separate from rendered pixels.
- `uniforms/skin.rs`: typed controls and compact graph parameters.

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

`SkinToneUniform` retains the 224-byte graph parameters, including the eight signed sector controls. The cache key distinguishes warm/cold, magenta/green, monochrome, lightness direction, the presence of an active preset palette and F16/F32 output. On a cache miss, `gpu.rs` expands the controls to a 2,448-byte shader uniform. It contains five control vectors and two 74-entry HSL palettes. Each palette covers a full turn at 5° intervals plus two wrap samples. Identity nodes allocate and dispatch nothing.

## Supported operation order and domains

1. Adaptive `skinTranslucency` applies the brightness and contrast curves and its own ProPhoto palette.
2. `skinWhiten`, `skinRuddy`, signed `skinTemperature`, signed `skinTint` and `skinTonePreset` (IDs 1–8) use five sequential 64³ color lookups in normalized gamma sRGB. Each enabled stage reads the preceding result. Every 512² atlas keeps its original lattice. The older 33³ preset sizes in the migration manifest describe the retired packing step.
3. The monochrome guard restores source hue and saturation with adjusted lightness. The preset palette blends against the original skin coverage separately from the LUT-specific teeth protection. Below a normalized degree of 0.9999 the palette scales and truncates H/S/L to integers, with negative L clamped to zero. Full strength preserves the signed controls. An all-zero palette skips the color round trip.
4. Signed `faceBright` (−100 through +100) adjusts Oklab lightness with a soft highlight ceiling and a chroma-preserving gamut rolloff. Monochrome protection runs again when needed.
5. S4 converts to linear RGB, restores highlights above 1 and preserves the source alpha.

The GPU samples `Rgba8Unorm` trilinearly at `(rgb*63+.5)/64`. If the preset palette is active, S4 interpolates the eight texels in F32 to avoid accumulating sub-texel rounding before the palette. Other controls retain hardware filtering. The palette uses D50-adapted matrices and a nearest-filtered 4,096-step transfer grid. The sRGB decode grid samples `i/4096`. The encode and measured ei/ek grids sample `i/4095`. The 257-point project curves approximate the two contrast functions.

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

The registry uses a single external reservation and one 8 MiB LRU for both asset kinds. Masks keep their separate sidecar owner. `resident_bytes()` includes curves; `resident_count()` counts 3D LUTs only. `load_skin_curve_atlas` / `skin_curve_atlas` provide the owned readonly asset. `trim` / `clear` release both kinds. Every LUT upload is submitted inside its error scope before publication, preventing later eviction of deferred `write_texture` work.

Five active 64³ RGBA8 cubes and the curve buffer require **5,264,392 bytes**. Curves-only translucency uploads no 3D texture. The complete active set is verified resident before any bindings are borrowed. Budget failures never construct a partially valid bind group. Retain the node through submission to prevent later registry mutation while an encoder still references its assets.

## Historical Halide migration results

The figures below apply to the original migration snapshot, before the 64³ preset and palette changes.

### Native operation-order repair

The enhanced test exposed35 adaptive-bin mismatches. Halide21 first folds ramp coordinates, then LLVM reassociates each weighted F32 lerp to an affine segment; rounding the original source expression in a different order moves the final floor by one.

For degree>50, native lowering computes `F32(F32(degree*0.6f)+F32(-5.000001907348633))` before adding.5 and flooring. Mean interpolation similarly evaluates `F32(intercept ± F32(mean*abs(slope)))`, then multiplies by integer lightness and floors. Exact IEEE coefficients and their LLVM SHA are extracted by `ml/tools/explain_skin_tone_lowering.py` into `ml/qa/wgpu-phase2/skin-tone/lowering-affine.json`. They are compiled affine coefficients, not fitted values, epsilon adjustments or a reference-result lookup table.

Examples: degree75/mean140 yields41; degree57.5/mean160 yields29; degree19/mean180 yields8. All60,835 exhaustive/boundary/random native checks now agree.

### Validation and artifacts

```sh
cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test skin_tone --test luts
PM_GPU_INDEX=0 cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test skin_tone --test luts -- --ignored --test-threads=1 --nocapture
```

RTX5090/Vulkan results with shared F16-RNE: **52/52 native CPU Halide image cases pass**, maximum1 display LSB, minimum PSNR65.523dB. The original52dB gate remains unchanged; an additional **unclipped** scene-linear maximum bound2/1024 remains active. Maximum linear error is0.00050228834 and maximum HDR-pixel error0.0004979372. The original50 cases remain; two geometry stress cases were added.

The public F32 factory measures the same all-active shader before half storage: math maximum0.00026369095, F16 storage contribution0.00048398972. The old0.00670 residual was caused by incorrect adaptive binning and is gone. All alpha tests, F32 input/output tests, format rejection, precision cache distinction and budget/LRU/failure tests pass. Source mean matches the actual complete `portrait_host_stats.h` producer **bit-for-bit in12 cases**, covering linearF32, tagged linear/gammaF16, face/body/protected masks and singleton fallback.

Artifacts under `ml/qa/wgpu-phase2/skin-tone/`: `report.json`, `reference-build.json`, exact native LLVM/statement, native bin results, host-mean results, per-case float outputs/PPM strips, and `case-47.comparison.png` with an unclipped128× linear-error heatmap. Provenance records actual source/asset hashes, native reference and host-mean binary hashes, current GPU-test executable hash, and the distinct F16-RNE/F32 shader policies.

Cross-platform/device parity, decoded full-source/mip producer equivalence, real-photo masks and complete S3→S4→S5→S6 product integration remain the parent migration's gates. This component does not switch production defaults or certify all of Phase2.
