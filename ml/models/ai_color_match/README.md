# `ai_color_match` Model Contract & Compliance

- **Artifact Path**: `models/custom/ai_color_match.onnx`
- **Task**: Offline Spatial AI Color Matching (`17³` residual 3D LUT + `8×16×16×12` bilateral spatial-luma affine grid)
- **Inputs**:
  - `source`: FP32 `[1, 3, 256, 256]` upright display sRGB `[0, 1]`
  - `reference`: FP32 `[1, 3, 256, 256]` upright display sRGB `[0, 1]`
- **Outputs**:
  - `delta_lut`: FP32 `[1, 17, 17, 17, 3]` (R-fastest `[b, g, r, 3]`)
  - `bilateral_grid`: FP32 `[1, 8, 16, 16, 12]` (`[d_luma, y, x, 12]`)
- **Post-Processing Contract (`s7_color_finish.wgsl` / `color_match.rs`)**:
  - Evaluate `lut = clamp(identity_17 + delta_lut, 0, 1)` via 6-tetrahedra 3D interpolation, then slice `bilateral_grid` trilinearly at `(u, v, luma(srgb_in))` and apply `(I + ΔW) * c_lut + b`, blended in CIE Lab with independent `Strength` (`0..100%`), `Tone` (`0..200%`), `Color` (`0..200%`), and AI `SkinProtect` (`0..100%`).
- **Training Data**: Non-commercial open-source training pool (`ToneStyle/TST100K`, `JiacongFang/PETAL` distillation, and local `ml/data/catalog.sqlite` datasets obeying `blocked_shas` isolation).
