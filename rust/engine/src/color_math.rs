use crate::AdjustParams;

// Row-major color transforms. Retain each path's native precision and the
// left-to-right sum of three products, including in per-pixel evaluation.
#[inline]
pub(crate) fn mat3_mul_vec_f32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn mat3_mul_vec_f64(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn mat3_mul_f32(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c])
    })
}

pub(crate) fn mat3_mul_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c])
    })
}

/// LR Calibration：三原色色度调整 → 线性 sRGB 3×3 变换矩阵。
/// 原色 xy 绕 D65 白点旋转（色相）/ 沿径向缩放（饱和），重解列缩放保持白点不动。
/// 返回 (行主序矩阵, 启用标志)。
pub(crate) fn calibration_matrix(p: &AdjustParams) -> ([[f32; 3]; 3], f32) {
    const PRIM: [[f32; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]; // sRGB R/G/B xy
    const W: [f32; 2] = [0.31271, 0.32902]; // D65
    const XYZ2SRGB: [[f32; 3]; 3] = [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.969266, 1.8760108, 0.041556],
        [0.0556434, -0.2040259, 1.0572252],
    ];
    let hs = [p.calib_rh, p.calib_gh, p.calib_bh];
    // Primary saturations (calib_rs/gs/bs) are applied by the GPU via
    // exact native ETEffect_11_1_0_LrCalibration pass 2 (HSV primary weighting);
    // keep the linear-RGB chromaticity matrix focused on primary hue rotations.
    if hs.iter().all(|v| v.abs() < 1e-4) {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    }
    // 修改后的原色 xy → XYZ（Y=1），作为矩阵列
    let mut cols = [[0.0f32; 3]; 3]; // [primary][xyz]
    for i in 0..3 {
        let dx = PRIM[i][0] - W[0];
        let dy = PRIM[i][1] - W[1];
        let ang = hs[i] / 100.0 * 30.0f32.to_radians();
        let (sin, cos) = ang.sin_cos();
        let x = W[0] + (dx * cos - dy * sin);
        let y = (W[1] + (dx * sin + dy * cos)).max(0.001);
        cols[i] = [x / y, 1.0, (1.0 - x - y) / y];
    }
    // P（列为原色 XYZ）
    let pmat = [
        [cols[0][0], cols[1][0], cols[2][0]],
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
    ];
    // 白点 XYZ
    let wxyz = [W[0] / W[1], 1.0, (1.0 - W[0] - W[1]) / W[1]];
    // 3x3 逆（伴随矩阵，带奇异矩阵安全保护）
    let inv = |m: [[f32; 3]; 3]| -> Option<[[f32; 3]; 3]> {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if !det.is_finite() || det.abs() <= 1e-8 {
            return None;
        }
        let id = 1.0 / det;
        Some([
            [
                (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
                (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
            ],
            [
                (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
                (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
            ],
            [
                (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
                (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
            ],
        ])
    };
    let Some(pinv) = inv(pmat) else {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    };
    let s = mat3_mul_vec_f32(&pinv, wxyz);
    let scaled = [
        [pmat[0][0] * s[0], pmat[0][1] * s[1], pmat[0][2] * s[2]],
        [pmat[1][0] * s[0], pmat[1][1] * s[1], pmat[1][2] * s[2]],
        [pmat[2][0] * s[0], pmat[2][1] * s[1], pmat[2][2] * s[2]],
    ];
    // `scaled` already maps RGB coefficients through the adjusted primaries into XYZ.
    // Mapping it back to sRGB is sufficient; multiplying SRGB2XYZ again would apply the
    // source color-space transform twice and move the neutral axis.
    (mat3_mul_f32(XYZ2SRGB, scaled), 1.0)
}

/// Wave 2 Linear Primaries Calibration (`calibration_matrix_v2`, AltRaw/CalibRaw Ohno-Hardis).
/// Rotates sRGB/Rec.709 primaries about D65 (`[27°, 36°, 27°]`) with `limited_rotations`
/// singularity guard and scales saturation distance (`[0.3, 0.5, 0.5]`), returning a single
/// 3×3 linear-sRGB transform `M_orig^-1 * M_adj` preserving neutral white `(1,1,1) -> (1,1,1)`.
#[cfg(any(feature = "wgpu-backend", test))]
pub(crate) fn calibration_matrix_v2(p: &AdjustParams) -> ([[f32; 3]; 3], f32) {
    const PRIM: [[f32; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
    const W: [f32; 2] = [0.31271, 0.32902];
    const MAX_ROT_DEG: [f64; 3] = [27.0, 36.0, 27.0];
    const MAX_SAT_SCALE: [f64; 3] = [0.3, 0.5, 0.5];
    let hs = [p.calib_rh, p.calib_gh, p.calib_bh];
    let ss = [p.calib_rs, p.calib_gs, p.calib_bs];
    if hs.iter().chain(ss.iter()).all(|v| v.abs() < 1e-4) {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    }

    let frac = |v: f32| if v.is_finite() { f64::from(v.clamp(-100.0, 100.0)) / 100.0 } else { 0.0 };
    let mut rots = [
        frac(hs[0]) * MAX_ROT_DEG[0],
        frac(hs[1]) * MAX_ROT_DEG[1],
        frac(hs[2]) * MAX_ROT_DEG[2],
    ];
    let mut scale = 1.0_f64;
    for i in 0..3 {
        let next = (i + 1) % 3;
        let opening = rots[next] - rots[i];
        let limit = MAX_ROT_DEG[i].max(MAX_ROT_DEG[next]);
        if opening > limit {
            scale = scale.min(limit / opening);
        }
    }
    for r in &mut rots {
        *r *= scale;
    }

    let adjusted: [[f64; 2]; 3] = std::array::from_fn(|i| {
        let ox = f64::from(PRIM[i][0] - W[0]);
        let oy = f64::from(PRIM[i][1] - W[1]);
        let ang = oy.atan2(ox) + rots[i].to_radians();
        let dist = ox.hypot(oy) * (1.0 + frac(ss[i]) * MAX_SAT_SCALE[i]);
        [f64::from(W[0]) + dist * ang.cos(), f64::from(W[1]) + dist * ang.sin()]
    });

    fn inv3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if !det.is_finite() || det.abs() <= 1e-10 {
            return None;
        }
        let id = 1.0 / det;
        Some([
            [
                (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
                (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
            ],
            [
                (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
                (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
            ],
            [
                (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
                (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
            ],
        ])
    }
    fn rgb_to_xyz(prims: [[f64; 2]; 3]) -> Option<[[f64; 3]; 3]> {
        let cols = prims.map(|[x, y]| [x, y, 1.0 - x - y]);
        let chrom = [
            [cols[0][0], cols[1][0], cols[2][0]],
            [cols[0][1], cols[1][1], cols[2][1]],
            [cols[0][2], cols[1][2], cols[2][2]],
        ];
        let inv = inv3(chrom)?;
        let w = [f64::from(W[0]), f64::from(W[1]), 1.0 - f64::from(W[0]) - f64::from(W[1])];
        let weights = mat3_mul_vec_f64(inv, w);
        Some(std::array::from_fn(|r| {
            std::array::from_fn(|c| chrom[r][c] * weights[c])
        }))
    }

    let orig_f64 = PRIM.map(|[x, y]| [f64::from(x), f64::from(y)]);
    let (Some(m_orig), Some(m_adj)) = (rgb_to_xyz(orig_f64), rgb_to_xyz(adjusted)) else {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    };
    let Some(m_orig_inv) = inv3(m_orig) else {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    };
    let combined = mat3_mul_f64(m_orig_inv, m_adj);
    let out = combined.map(|row| row.map(|v| v as f32));
    (out, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_v2_preserves_neutral_white_and_guards_singularity() {
        let mut p = AdjustParams::default();
        p.calib_rh = 40.0;
        p.calib_rs = 50.0;
        p.calib_gh = -80.0;
        p.calib_bs = -40.0;
        let (m, en) = calibration_matrix_v2(&p);
        assert_eq!(en, 1.0);
        for r in 0..3 {
            let row_sum = m[r][0] + m[r][1] + m[r][2];
            assert!((row_sum - 1.0).abs() < 1e-5, "white row {r} drifted: {row_sum}");
        }
    }
}

/// Luminance-preserving linear-RGB white-balance gains calibrated to match
/// Native / Lightroom / Reference temperature (-100..100) and tint (-100..100) strength
/// without negative-channel clipping at extreme corners.
pub fn wb_linear_gains(temperature: f32, tint: f32) -> [f32; 3] {
    let t = (temperature / 100.0).clamp(-1.0, 1.0);
    let g = (tint / 100.0).clamp(-1.0, 1.0);
    let rr = (0.62 * t + 0.30 * g).exp();
    let gr = (0.04 * t - 0.34 * g).exp();
    let br = (-0.88 * t + 0.28 * g).exp();
    let norm = 1.0 / (0.2126 * rr + 0.7152 * gr + 0.0722 * br);
    [rr * norm, gr * norm, br * norm]
}

// LightCraft wheel() (MIT, b70ae174): resolve HSV -> OkLCh hue once per render,
// using the same sRGB matrices as the GPU color stage.
pub fn grading_wheel([hue, sat, lum]: [f32; 3]) -> [f32; 3] {
    let h = hue.rem_euclid(360.0) / 60.0;
    let x = 1.0 - (h.rem_euclid(2.0) - 1.0).abs();
    let rgb = match h as u32 {
        0 => [1.0, x, 0.0],
        1 => [x, 1.0, 0.0],
        2 => [0.0, 1.0, x],
        3 => [0.0, x, 1.0],
        4 => [x, 0.0, 1.0],
        _ => [1.0, 0.0, x],
    }
    .map(pm_render_contract::color::srgb_to_linear_unbounded);
    let [_, a, b] = pm_render_contract::color::linear_to_oklab(rgb);
    let angle = b.atan2(a);
    let strength = sat.clamp(0.0, 100.0) / 100.0 * 0.09;
    [
        strength * angle.cos(),
        strength * angle.sin(),
        lum.clamp(-100.0, 100.0) / 100.0 * 0.12,
    ]
}
