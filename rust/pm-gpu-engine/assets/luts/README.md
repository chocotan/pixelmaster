# Portrait lookup tables

The [catalog](../../src/lut_registry/catalog.rs) embeds 32 RGB atlases,
three 256-byte curves and one eight-channel contour atlas. These 36 assets
total 25,297,664 source bytes. The [inventory](manifest.json) records
hashes and source references. Git references pin an existing repository
version of the asset. The aggregate size counts all 32 cubes expanded as
RGBA8. Actual residency is limited by the shared budget.

## Cube mapping

Each RGB atlas holds 512 × 512 interleaved U8 pixels in normalized gamma sRGB.
The [decoder](../../src/lut_registry/decode.rs) checks the supplied bytes against
the embedded asset and preserves all 64³ RGB samples, including the eight
skin tone presets. A cube uses `Rgba8Unorm` with opaque alpha. The consuming
pass handles color conversion.

```text
atlas_x = (blue_index % 8) * 64 + red_index
atlas_y = (blue_index / 8) * 64 + green_index
source_byte = ((atlas_y * 512 + atlas_x) * 3 + channel)
cube_byte = (((blue_index * 64 + green_index) * 64 + red_index) * 4 + channel)
alpha = 255
```

The upload uses R/G/B as X/Y/Z with X changing fastest. Each 3D texture costs
1,048,576 bytes. Sampling uses linear filtering, clamped edges and half-texel
coordinates `(rgb * (N - 1) + 0.5) / N`. The host helper `lut_coordinates`
requires finite, normalized RGB.

## Typed mapping

| `LutId` | Asset | Runtime edge |
|---|---|---:|
| `EyeLumaNeg` | `eye-luma-neg.rgb` | 64 |
| `EyeLumaPos` | `eye-luma-pos.rgb` | 64 |
| `EyePupilSat` | `eye-pupil-sat.rgb` | 64 |
| `EyeSatNeg` | `eye-sat-neg.rgb` | 64 |
| `EyeSatPos` | `eye-sat-pos.rgb` | 64 |
| `EyebrowLut` | `eyebrow-lut.rgb` | 64 |
| `EyeshadowLut` | `eyeshadow-lut.rgb` | 64 |
| `LipLumaNeg` | `lip-luma-neg.rgb` | 64 |
| `LipLumaPos` | `lip-luma-pos.rgb` | 64 |
| `LipSatNeg` | `lip-sat-neg.rgb` | 64 |
| `LipSatPos` | `lip-sat-pos.rgb` | 64 |
| `SkinCold` | `skin-cold.rgb` | 64 |
| `SkinLightness` | `skin-lightness.rgb` | 64 |
| `SkinRuddy` | `skin-ruddy.rgb` | 64 |
| `SkinTintGreen` | `skin-tint-green.rgb` | 64 |
| `SkinTintMagenta` | `skin-tint-magenta.rgb` | 64 |
| `SkinWarm` | `skin-warm.rgb` | 64 |
| `SkinWhiten` | `skin-whiten.rgb` | 64 |
| `TeethBright` | `teeth-bright.rgb` | 64 |
| `TeethWhiten` | `teeth-whiten.rgb` | 64 |
| `SkinTonePreset1`…`SkinTonePreset8` | `skin-tone-preset-1.rgb`…`skin-tone-preset-8.rgb` | 64 |
| `EyebrowDodge` | `eyebrow-dodge.rgb` | 64 |
| `EyeshadowDodge` | `eyeshadow-dodge.rgb` | 64 |
| `LipMaster` | `lip-master.rgb` | 64 |
| `LipDodge` | `lip-dodge.rgb` | 64 |

## Curves and contour maps

`CurveId::{EyeWhiteArea, EyePupilOther, EyePupilHighlight}` identify three 1D
tables. `Curve256::sample` interpolates normalized bytes at
`clamp(value * 256 - 0.5, 0, 255)` and rejects nonfinite inputs.

`portrait-contour-maps.bin` contains 128 × 128 × 8 interleaved U8 values in
row-major order. `ContourAtlas::sample` uses bilinear coordinates
`(u * 127, v * 127)` and an explicit exterior value outside the unit square.

| Channel | Meaning |
|---:|---|
| 0 | Face highlight SoftLight luma, neutral 128 |
| 1 | Face shadow SoftLight luma, neutral 128 |
| 2 / 3 | Left / right eye makeup mask |
| 4 / 5 | Left eye stereo SoftLight luma / alpha |
| 6 / 7 | Right eye stereo SoftLight luma / alpha |

## GPU residency

The [registry](../../src/lut_registry.rs) starts empty. Its default 8 MiB cap
can be reduced with `LutRegistry::new(bytes)`. Three kinds of immutable assets
share the same least-recently-used eviction policy and one external reservation
in the caller's `TexturePool`.

- `load` uploads individual 3D textures and refreshes their age on reuse.
  `resident` borrows an already loaded cube.
- The [S4 curve buffer](../../src/lut_registry/curve_buffer.rs) stores 514
  transfer samples plus 19 × 256 curve samples as F32, totaling 21,512 bytes.
- The [packed RGB bank](../../src/lut_registry/packed_bank.rs) holds one to
  ten distinct 64³ makeup and teeth atlases in their original layout. Ten consume 7,864,320
  bytes. Submit work that borrows the old bank before replacing it.

`resident_bytes()` includes all three kinds. `resident_count()` counts only
3D textures. `trim` evicts assets under pressure. Call `clear` before dropping
the registry if its pool stays alive. An upload failure can evict earlier
entries and restores the charge to the remaining assets. Keep photo-specific
masks and revisions outside this registry.

## Checks

Run the [asset and sampling contracts](../../tests/luts.rs) from the workspace
root with

```sh
cargo test --locked -p pm-gpu-engine --test luts
```

The default run checks source hashes, all decoded cube bytes, curve and
contour sampling, and WGSL validation. The [GPU cases](../../tests/luts/gpu.rs)
for hardware interpolation and residency are ignored by default.
