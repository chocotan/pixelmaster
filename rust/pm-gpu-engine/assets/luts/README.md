# Portrait LUT migration snapshot

This is Phase 2 preparation. It does not switch production rendering or establish full portrait-pipeline parity. Legacy assets remain in `pm-halide-worker/halide/assets` for the reference through Phase 5. No model weights or training materials are copied.

The exact inventory is **32 files**: **28 RGB atlases, 3 byte curves, 1 eight-channel contour atlas**. Total source payload is **22,151,936 bytes**. All 28 `.rgb` files actually contain 512×512×3 interleaved U8 bytes, including the eight portrait presets. There are no 33³ source files in this inventory.

The format and source SHA-256 of every file are in [`manifest.json`](manifest.json), together with hashes of the three audited legacy headers. Source colors are normalized gamma sRGB; GPU texture format is `Rgba8Unorm`, **not** `Rgba8UnormSrgb`. Color conversion belongs to the consuming pass. Atlas rows retain source order; no Y flip or BGR swap occurs.

## Verified cube mapping

Legacy `skin_whiten.h::load_lut` and `detail::lookup` establish:

```text
atlas_x = (blue_index % 8) * 64 + red_index
atlas_y = (blue_index / 8) * 64 + green_index
source_byte = ((atlas_y * 512 + atlas_x) * 3 + channel)
cube_byte = (((blue_index * N + green_index) * N + red_index) * 4 + channel)
alpha = 255
```

The cube X/Y/Z axes are **R/G/B**, with X fastest in the upload buffer. Each ordinary 64³ cube costs **1,048,576 GPU bytes**. Ordinary cubes only permute original bytes and append opaque alpha.

`skin_whiten.h::load_packed_skin_tone_presets` resamples the eight 64³ source atlases to **33³**, performing F32 trilinear interpolation followed by `lround` to U8. `decode_lut` deliberately preserves this existing reference quantization; treating those sources directly as 64³ would change current product results. Each resulting 33³ RGBA cube costs **143,748 GPU bytes**. Every output byte is compared to an independent C++ implementation.

## Typed mapping

All entries use the same normalized-sRGB input/output domain and cube R/G/B axes.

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
| `SkinTonePreset1`…`SkinTonePreset8` | `skin-tone-preset-1.rgb`…`skin-tone-preset-8.rgb` | 33 |

## Separate data formats

`CurveId::{EyeWhiteArea, EyePupilOther, EyePupilHighlight}` identify three **256-byte 1D tables**, not 3D color cubes. `portrait.h::curve_lut_row_norm` uses `clamp(value*256-0.5, 0, 255)` and interpolates normalized bytes. `Curve256::{parse, load, sample}` retain that coordinate convention. Values outside [0,1] clamp; nonfinite values return an error.

`portrait-contour-maps.bin` is **128×128×8 interleaved U8**, row-major. `ContourAtlas::{parse, load, sample}` retain `u*127,v*127` bilinear coordinates and the caller's explicit exterior value outside the unit square. `ContourChannel` preserves the source slots:

| Channel | Meaning |
|---:|---|
| 0 | Face highlight SoftLight luma; neutral 128 |
| 1 | Face shadow SoftLight luma; neutral 128 |
| 2 / 3 | Left / right eye makeup mask |
| 4 / 5 | Left eye stereo SoftLight luma / alpha |
| 6 / 7 | Right eye stereo SoftLight luma / alpha |

These curves and contour values remain CPU parsers in this preparation; their eventual 1D/2D GPU bindings belong to the consuming passes. They are never uploaded as 3D color cubes.

## Registry public API and ownership

- `LutRegistry::default()` creates an empty registry with no GPU allocation or sampler. `new(bytes)` accepts a smaller positive cap, never more than **8 MiB**.
- `load(&GpuContext, &mut TexturePool, LutId) -> Result<&GpuLut>` decodes/uploads on the first request and touches LRU on repeated requests. `resident(id)` provides immutable lookup after loading a set. `LutId::{source, metadata}` expose the pinned snapshot and its hash/size/runtime edge.
- `GpuLut::{view, texture, bytes}` and `LutRegistry::sampler()` supply bindings. The registry owns each D3 texture for its entire residency; no 2D pool key is reused. Usages are exactly `TEXTURE_BINDING | COPY_DST`.
- The sampler is Linear min/mag, ClampToEdge in all three axes, no mip chain. WGSL coordinates must use `(rgb*(N-1)+0.5)/N`; `lut_coordinates` is the checked CPU equivalent. Callers must supply finite normalized RGB.
- `resident_bytes/count`, `contains`, `trim(pool, target_bytes)`, and `clear(pool)` expose actual residency and explicit release. Use one registry per renderer/pool. Do not retain cloned GPU handles across eviction. Call `clear` before dropping the registry if its pool will remain alive.
- Every allocation reserves the projected total with **`TexturePool::reserve_assets`**, separate from masks' `reserve_sidecars` and readback's `reserve_staging`. Local and global pressure evict the least recently used entries. Upload errors restore the reservation to surviving assets; a failed request may have evicted old assets but never publishes a partial new entry. Device loss and invalid data return errors.
- No photo identity or mutable per-source state enters the registry. Source switches can reuse immutable color cubes without carrying masks or any source-dependent state.

Uploading all cubes would cost **22,121,504 bytes**; the default registry never does so. At most 8 MiB is charged for currently resident cubes and readonly numeric curve assets. The S4 numeric atlas adds21,512B only when loaded, through `load_skin_curve_atlas`; `skin_curve_atlas` borrows its immutable STORAGE buffer. `resident_bytes` includes that buffer, while `resident_count` counts 3D cubes. It shares the same LRU, `reserve_assets`, trim and clear lifecycle; mask sidecar reservations are never overwritten. The source snapshots are embedded CPU read-only bytes. Arbitrary bytes supplied to `decode_lut` must exactly match the corresponding pinned snapshot; length alone is insufficient. SHA identities are independently verified by the migration/check script and CPU contract.

## Reproduction and evidence

Run from the project root:

```sh
python3 ml/tools/migrate_wgpu_portrait_luts.py --check
cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test luts
PM_GPU_INDEX=0 cargo test --manifest-path rust/Cargo.toml -p pm-gpu-engine --test luts -- --ignored --test-threads=1 --nocapture
```

The migration command without `--check` copies only the 32 original asset files and regenerates the metadata/catalog. The C++ source oracle is `ml/tools/verify_wgpu_lut_reference.cpp`; tests compile it under `ml/qa/wgpu-luts/` with contraction disabled. It samples the legacy atlas and reproduces the old preset packing independently of the Rust decoder.

RTX 5090 / Vulkan results: **9 CPU contracts + 2 explicitly ignored GPU contracts passed**. Each cube is checked at **2,450 points** (all corners, every 33/64-grid center, near boundaries, and 2,048 deterministic random RGB values). Across **68,600 sampled colors**, maximum rounded U8 difference is **1 LSB**; maximum normalized F32 difference is **0.0004107952**. Hardware interpolation is therefore qualified by the requested byte gate, not universal F32 ≤1e-4. The complete sampling shader is also parsed and validated by naga. Full report: `ml/qa/wgpu-luts/report.json`.

This does not qualify S3/S4/S6 composition, image masks, HDR transfer, production source switching, other GPUs, or Windows/macOS. Those remain the parent migration's integration and stage gates.
