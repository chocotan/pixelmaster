# S4 skin tone node

`SkinTonePass` builds the S4 skin-color node shared by wgpu preview and export.

## Layers and public API

[SkinToneNode](mod.rs) holds typed masks and the prepared pass.
[GPU preparation](gpu.rs) selects a [pipeline](pipeline.rs), uploads the
required [LUT set](bindings.rs) and [curve data](curve_asset.rs), then
borrows the complete set through submission. [Source statistics](statistics.rs)
and [controls](../../uniforms/skin.rs) are independent of rendered pixels.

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

Inputs may independently be linear `Rgba16Float` or `Rgba32Float`. Outputs must match the selected format. Other formats return an error. `RenderPassNode::output_format()` exposes it. The factory caches full-LUT and curves-only pipelines for both formats. F32 uses the original math with an F32 storage declaration and **no** fp16 rounding. F16 composes the shared `passes/precision.rs` nearest-even boundary. Coordinate images remain RGBA32Float throughout.

`SkinToneUniform` retains the 224-byte graph parameters, including the eight signed sector controls. The preview cache includes the global and per-owner means. On a cache miss, `gpu.rs` expands the controls to a 2,656-byte shader uniform. It contains five control vectors, two 74-entry HSL palettes and thirteen vectors of owner lightness values. Each palette covers a full turn at 5° intervals plus two wrap samples. The buffer budget uses `SkinTonePass::SHADER_UNIFORM_BYTES`. Identity nodes allocate and dispatch nothing.

## Supported operation order and domains

1. Adaptive `skinTranslucency` applies the brightness and contrast curves and its own ProPhoto palette.
2. `skinWhiten`, `skinRuddy`, signed `skinTemperature`, signed `skinTint` and `skinTonePreset` (IDs 1–8) use five sequential 64³ color lookups in normalized gamma sRGB. Each enabled stage reads the preceding result. Every 512² atlas keeps its original lattice. The older 33³ preset sizes in the migration manifest describe the retired packing step.
3. The monochrome guard restores source hue and saturation with adjusted lightness. The preset palette blends against the original skin coverage separately from the LUT-specific teeth protection. Below a normalized degree of 0.9999 the palette scales and truncates H/S/L to integers, with negative L clamped to zero. Full strength preserves the signed controls. An all-zero palette skips the color round trip.
4. Signed `faceBright` (−100 through +100) adjusts Oklab lightness with a soft highlight ceiling and a chroma-preserving gamut rolloff. Monochrome protection runs again when needed.
5. S4 converts to linear RGB, restores highlights above 1 and preserves the source alpha.

The GPU samples `Rgba8Unorm` trilinearly at `(rgb*63+.5)/64`. If the preset palette is active, S4 interpolates the eight texels in F32 to avoid accumulating sub-texel rounding before the palette. Other controls retain hardware filtering. The palette uses D50-adapted matrices and a nearest-filtered 4,096-step transfer grid. The sRGB decode grid samples `i/4096`. The encode and measured ei/ek grids sample `i/4095`. The 257-point project curves approximate the two contrast functions.

## Inputs, geometry and statistics

`SkinMasks.face` is the original-source interleaved U8 RGBA bank `[skin, feature protection, body, under-eye]`, already prepared for `activeFace`. The factory checks its selection identity against `SkinToneParams.active_face`. Optional `semantics` is the source-space dense 4 × 17 U8 bank or sparse ROI1 bank with up to 50 owners. Missing semantics use the prepared RGBA mask alone.

`SkinToneInputs.geometry` is a core-sized RGBA32Float field produced by **S1**. RG equals `(frame_warp.full_xy+.5)/full_source_size` **after crop, lens, long-legs and flow geometry**. Use these source coordinates even when the display has been cropped or warped. S4 samples source masks bilinearly at `uv*mask_size-.5`, repeating edge texels. This projection keeps mask sampling aligned under affine and nonlinear displacements.

Render coverage is `max(skin, body) * (1 - protection)`, symmetric with source statistics so `BodySkin` never penetrates `FACE_PROTECTION` (eyes/lips/brows/teeth). `has_skin=false` must come from a producer-verified empty bank. Missing masks and verified empty coverage are identities. Source/mask/selection/geometry/statistics generations must all participate in `revision_hash`.

`SkinToneStats` is mandatory for active translucency and also provides monochrome `is_grey` detection for all S4 passes. Its mean is **gamma sRGB HSV Value `max(R, G, B)`** in byte units. `measure_skin_mean(SkinMeanSource, Option<SkinMeanMask>)` produces it independently.

- Supply the original/denoise-blended **source-domain mip**, the first with both extents ≤512, before S1 or S3. The API accepts authoritative scene-linear F32 pixels or tagged little-endian RGBA f16. Gamma f16 is decoded before statistics. Gamma-averaged substitute mips are invalid inputs to this contract.
- Supply the already active-face-selected portrait mask. Mask sampling is **nearest** at source-mip pixel centers, independent of S1 output geometry.
- Select `max(skin*(1-protection), body*(1-protection)) > .5`.
- Convert clipped linear RGB to gamma, compute F32 `max(R, G, B)` in byte units, accumulate in F64 and return an F32 mean. Box-average the source mip onto a `<=32x32` grid to set `is_grey` iff all cells have `max - min <= 10.0`.
- Fewer than 16 eligible pixels produce the fallback mean of 160 and set `used_legacy_fallback=true`. A singleton mask supplies no samples. A missing mask returns `None` so the caller can skip S4.

The standalone producer returns `SkinMeanMeasurement` with typed statistics, selected face, sample count and fallback status. Preview, HDR and tiled export share `measure_portrait_statistics` for the whole source. No tile computes its own means.

With all people selected, the translucency palette's L value can vary by semantic owner. The semantic bank and protected RGBA mask must share a source grid. A sample belongs to an owner when exactly one slot has face, neck or body skin above half coverage. Each of at least two slots must have 16 eligible face samples. The slot mean includes its eligible neck and body samples. Other slots, overlapping claims and weak coverage fall back to the original global L. The shader fades the adjustment toward that fallback at soft boundaries. An individually selected face retains its selected-mask mean. The brightness and contrast curves, hue, saturation, preset palette and final skin coverage stay shared.

## Asset ownership and budgets

The registry owns 3D LUTs and a 21,512-byte read-only curve storage buffer. Binding 13 is `array<f32>` with layout `ei[257], ek[257], 19×256 original U8 samples represented exactly as F32`. Large samples are not embedded in parameter uniforms.

The registry shares one external reservation and an 8 MiB LRU cache across both S4 asset kinds and the S6 RGB bank. Masks keep their separate sidecar owner. `resident_bytes()` includes curves. `resident_count()` counts 3D LUTs only. `load_skin_curve_atlas` / `skin_curve_atlas` provide the owned readonly asset. `trim` / `clear` release both kinds. Every LUT upload is submitted inside its error scope before publication, preventing later eviction of deferred `write_texture` work.

Five active 64³ RGBA8 cubes and the curve buffer require **5,264,392 bytes**. Curves-only translucency uploads no 3D texture. The complete active set is verified resident before any bindings are borrowed. Budget failures never construct a partially valid bind group. Retain the node through submission to prevent later registry mutation while an encoder still references its assets.

## Adaptive lightness rounding

The [translucency calculation](../../uniforms/skin.rs) computes the lightness
base and scene-mean interpolation in F64. A zero or negative degree bypasses
the adjustment. For positive degrees through 50 the base uses `degree * 0.5`.
Above 50 through 90 it uses `degree * 0.6 - 5`. Above 90 it uses 55. The
calculation rounds with `floor(value + 0.5)` before applying the interpolated
mean multiplier, rounds again, then clamps to 0–100.

The [current control checks](../../../tests/skin_tone.rs) pin these examples.

| Degree | Source mean | Effective lightness |
|---:|---:|---:|
| 75 | 140 | 42 |
| 57.5 | 160 | 30 |
| 19 | 180 | 9 |
| 49 | 188 | 23 |

## Checks

Run the existing controls, statistics, shader and [LUT](../../../assets/luts/README.md)
checks from the workspace root with

```sh
cargo test --locked -p pm-gpu-engine --test skin_tone --test luts --test shaders
```

The precision, residency and failure cases marked as ignored need a device.
Historical CPU comparisons used a maximum display error of 1 LSB, minimum
PSNR of 52 dB and an unclipped scene-linear bound of `2/1024`. Those
measurements predate the current 64³ presets and owner-specific palettes.
