use crate::AdjustParams;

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
    // Primary saturations (calib_rs/gs/bs) are executed directly in Halide via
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
    let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        let mut r = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        r
    };
    let Some(pinv) = inv(pmat) else {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    };
    let s = [
        pinv[0][0] * wxyz[0] + pinv[0][1] * wxyz[1] + pinv[0][2] * wxyz[2],
        pinv[1][0] * wxyz[0] + pinv[1][1] * wxyz[1] + pinv[1][2] * wxyz[2],
        pinv[2][0] * wxyz[0] + pinv[2][1] * wxyz[1] + pinv[2][2] * wxyz[2],
    ];
    let scaled = [
        [pmat[0][0] * s[0], pmat[0][1] * s[1], pmat[0][2] * s[2]],
        [pmat[1][0] * s[0], pmat[1][1] * s[1], pmat[1][2] * s[2]],
        [pmat[2][0] * s[0], pmat[2][1] * s[1], pmat[2][2] * s[2]],
    ];
    // `scaled` already maps RGB coefficients through the adjusted primaries into XYZ.
    // Mapping it back to sRGB is sufficient; multiplying SRGB2XYZ again would apply the
    // source color-space transform twice and move the neutral axis.
    (mul(XYZ2SRGB, scaled), 1.0)
}
