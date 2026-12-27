use super::*;

pub(super) fn illuminant_kelvin(code: u16) -> f64 {
    match code {
        1 => 5500.0,  // Daylight
        2 => 4200.0,  // Fluorescent
        3 => 2856.0,  // Tungsten
        4 => 5500.0,  // Flash
        9 => 5500.0,  // Fine weather
        10 => 6500.0, // Cloudy
        11 => 7500.0, // Shade
        12 => 6500.0, // Daylight fluorescent
        13 => 5000.0, // Day white fluorescent
        14 => 4200.0, // Cool white fluorescent
        15 => 3450.0, // White fluorescent
        17 => 2856.0, // Standard light A
        18 => 4874.0, // Standard light B
        19 => 6774.0, // Standard light C
        20 => 5503.0, // D55
        21 => 6504.0, // D65
        22 => 7504.0, // D75
        23 => 5003.0, // D50
        24 => 3200.0, // ISO studio tungsten
        _ => 6504.0,
    }
}

pub(super) fn mat3_det(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub(super) fn mat3_inv(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = mat3_det(m);
    if det.abs() <= 1e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

pub(super) fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

pub(super) fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(super) fn mat3_lerp(a: [[f64; 3]; 3], b: [[f64; 3]; 3], g: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = g * a[r][c] + (1.0 - g) * b[r][c];
        }
    }
    out
}

pub(super) fn mat3_blend3(
    mats: [Option<[[f64; 3]; 3]>; 3],
    weights: [f64; 3],
) -> Option<[[f64; 3]; 3]> {
    let mut sum_w = 0.0;
    for i in 0..3 {
        if mats[i].is_some() {
            sum_w += weights[i].max(0.0);
        }
    }
    if sum_w <= 1e-12 {
        return mats[0].or(mats[1]).or(mats[2]);
    }
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        if let Some(m) = mats[i] {
            let w = weights[i].max(0.0) / sum_w;
            for r in 0..3 {
                for c in 0..3 {
                    out[r][c] += w * m[r][c];
                }
            }
        }
    }
    Some(out)
}

pub(super) fn to_f32_mat(m: [[f64; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

#[inline]
pub(super) fn mul_mat3_f32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

impl HsvTable {
    pub fn blend(a: &HsvTable, b: &HsvTable, g: f64) -> Option<HsvTable> {
        if (a.hue_divisions, a.sat_divisions, a.val_divisions)
            != (b.hue_divisions, b.sat_divisions, b.val_divisions)
        {
            return None;
        }
        let g = g.clamp(0.0, 1.0) as f32;
        let data = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| [g * x[0] + (1.0 - g) * y[0], g * x[1] + (1.0 - g) * y[1], g * x[2] + (1.0 - g) * y[2]])
            .collect();
        Some(HsvTable {
            hue_divisions: a.hue_divisions,
            sat_divisions: a.sat_divisions,
            val_divisions: a.val_divisions,
            srgb_value: a.srgb_value,
            data,
        })
    }

    /// Blend up to 3 illuminant HSV tables (`ProfileHueSatMapData1/2/3`) using normalized weights.
    pub fn blend3(tables: [Option<&HsvTable>; 3], weights: [f64; 3]) -> Option<HsvTable> {
        let first = tables[0].or(tables[1]).or(tables[2])?;
        let dims = (first.hue_divisions, first.sat_divisions, first.val_divisions);
        let mut active: Vec<(&HsvTable, f64)> = Vec::with_capacity(3);
        let mut sum_w = 0.0;
        for i in 0..3 {
            if let Some(t) = tables[i] {
                if (t.hue_divisions, t.sat_divisions, t.val_divisions) == dims {
                    let w = weights[i].max(0.0);
                    active.push((t, w));
                    sum_w += w;
                }
            }
        }
        if active.len() == 1 || sum_w <= 1e-12 {
            return Some(active[0].0.clone());
        }
        let n = first.data.len();
        let mut data = vec![[0.0_f32; 3]; n];
        for (table, w_raw) in &active {
            let w = (*w_raw / sum_w) as f32;
            if w <= 0.0 {
                continue;
            }
            for (dst, src) in data.iter_mut().zip(&table.data) {
                dst[0] += w * src[0];
                dst[1] += w * src[1];
                dst[2] += w * src[2];
            }
        }
        Some(HsvTable {
            hue_divisions: first.hue_divisions,
            sat_divisions: first.sat_divisions,
            val_divisions: first.val_divisions,
            srgb_value: first.srgb_value,
            data,
        })
    }

    #[inline]
    fn entry(&self, v: usize, h: usize, s: usize) -> [f32; 3] {
        self.data
            .get((v * self.hue_divisions + h) * self.sat_divisions + s)
            .copied()
            .unwrap_or([0.0, 1.0, 1.0])
    }

    #[inline]
    fn lookup(&self, h_deg: f32, s: f32, v: f32) -> [f32; 3] {
        let mut hw = h_deg % 360.0;
        if hw < 0.0 {
            hw += 360.0;
        }
        let hf = (hw / 360.0 * self.hue_divisions as f32).clamp(0.0, self.hue_divisions as f32);
        let h0 = (hf as usize).min(self.hue_divisions - 1);
        let h1 = (h0 + 1) % self.hue_divisions;
        let th = (hf - h0 as f32).clamp(0.0, 1.0);

        let axis = |x: f32, n: usize| {
            if n <= 1 {
                return (0, 0, 0.0f32);
            }
            let f = x.clamp(0.0, 1.0) * (n - 1) as f32;
            let i0 = (f as usize).min(n - 2);
            let i1 = i0 + 1;
            (i0, i1, (f - i0 as f32).clamp(0.0, 1.0))
        };
        let (s0, s1, ts) = axis(s, self.sat_divisions);
        let (v0, v1, tv) = axis(v, self.val_divisions);

        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        let plane = |vi: usize| {
            let lo = lerp3(self.entry(vi, h0, s0), self.entry(vi, h0, s1), ts);
            let hi = lerp3(self.entry(vi, h1, s0), self.entry(vi, h1, s1), ts);
            lerp3(lo, hi, th)
        };
        if v0 == v1 {
            plane(v0)
        } else {
            lerp3(plane(v0), plane(v1), tv)
        }
    }

    #[inline]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        if !max_c.is_finite() || max_c <= 0.0 {
            return rgb;
        }
        let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
        let d = max_c - min_c;
        let hue = if d <= 0.0 {
            0.0
        } else if max_c == rgb[0] {
            let mut r = (rgb[1] - rgb[2]) / d;
            if r < 0.0 {
                r += 6.0;
            }
            r * 60.0
        } else if max_c == rgb[1] {
            ((rgb[2] - rgb[0]) / d + 2.0) * 60.0
        } else {
            ((rgb[0] - rgb[1]) / d + 4.0) * 60.0
        };
        let sat = d / max_c;
        let v_idx = if self.srgb_value {
            linear_to_srgb(max_c.min(1.0))
        } else {
            max_c
        };
        let [shift, ss, vs] = self.lookup(hue, sat, v_idx);
        let limited = |x: f32, scale: f32| -> f32 {
            if x <= 1.0 {
                (x * scale).min(1.0)
            } else {
                x * scale.min(1.0)
            }
        };
        let s2 = limited(sat, ss).clamp(0.0, 1.0);
        let v2 = if self.srgb_value && max_c <= 1.0 {
            if (vs - 1.0).abs() < 1e-6 {
                max_c
            } else {
                srgb_to_linear((v_idx * vs).min(1.0))
            }
        } else if self.srgb_value {
            max_c * srgb_to_linear(vs.min(1.0)).min(1.0)
        } else {
            limited(max_c, vs)
        };
        hsv_to_rgb(hue + shift, s2, v2)
    }
}

#[inline]
pub(super) fn hsv_to_rgb(hue_deg: f32, s: f32, v: f32) -> [f32; 3] {
    let mut h = hue_deg % 360.0;
    if h < 0.0 {
        h += 360.0;
    }
    let hp = h / 60.0;
    let sector = (hp.floor() as i32).clamp(0, 5);
    let f = hp - sector as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Pre-baked 4096-entry monotone cubic spline LUT for DNG `ProfileToneCurve`.
pub(super) struct ToneCurveLut {
    pub(super) lut: Vec<f32>,
}

impl ToneCurveLut {
    const N: usize = 4096;

    pub(super) fn from_points(pts: &[[f32; 2]]) -> Self {
        let n = pts.len();
        if n < 2 {
            return Self {
                lut: (0..Self::N).map(|i| i as f32 / (Self::N - 1) as f32).collect(),
            };
        }
        // Fritsch-Carlson monotone cubic Hermite tangents
        let mut h = vec![0.0f64; n - 1];
        let mut d = vec![0.0f64; n - 1];
        for i in 0..n - 1 {
            h[i] = (pts[i + 1][0] - pts[i][0]) as f64;
            d[i] = if h[i] > 1e-9 {
                (pts[i + 1][1] - pts[i][1]) as f64 / h[i]
            } else {
                0.0
            };
        }
        let mut m = vec![0.0f64; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            if d[i - 1] * d[i] <= 0.0 {
                m[i] = 0.0;
            } else {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
            }
        }
        for i in 0..n - 1 {
            if d[i].abs() < 1e-12 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
            } else {
                let a = m[i] / d[i];
                let b = m[i + 1] / d[i];
                let r = a * a + b * b;
                if r > 9.0 {
                    let t = 3.0 / r.sqrt();
                    m[i] = t * a * d[i];
                    m[i + 1] = t * b * d[i];
                }
            }
        }

        let eval = |x: f64| -> f32 {
            if x <= pts[0][0] as f64 {
                return pts[0][1];
            }
            if x >= pts[n - 1][0] as f64 {
                return pts[n - 1][1];
            }
            let mut lo = 0;
            let mut hi = n - 1;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if (pts[mid][0] as f64) <= x {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let dx = h[lo];
            if dx <= 1e-9 {
                return pts[lo][1];
            }
            let t = (x - pts[lo][0] as f64) / dx;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            let y = h00 * pts[lo][1] as f64
                + h10 * dx * m[lo]
                + h01 * pts[lo + 1][1] as f64
                + h11 * dx * m[lo + 1];
            (y as f32).clamp(0.0, 1.0)
        };

        let mut lut = Vec::with_capacity(Self::N);
        for i in 0..Self::N {
            lut.push(eval(i as f64 / (Self::N - 1) as f64));
        }
        Self { lut }
    }

    #[inline]
    fn sample(&self, x: f32) -> f32 {
        if x <= 0.0 {
            return self.lut[0];
        }
        if x >= 1.0 {
            // Preserve highlight headroom linearly above 1.0
            return self.lut[Self::N - 1] + (x - 1.0);
        }
        let f = x * (Self::N - 1) as f32;
        let i0 = (f as usize).min(Self::N - 2);
        let t = f - i0 as f32;
        self.lut[i0] + (self.lut[i0 + 1] - self.lut[i0]) * t
    }

    /// Adobe/DNG hue-preserving RGB tone curve (maps min & max through curve,
    /// interpolates middle channel linearly to avoid hue shift).
    #[inline]
    pub(super) fn apply_hue_preserving(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut idx = [0usize, 1, 2];
        if rgb[idx[0]] > rgb[idx[1]] {
            idx.swap(0, 1);
        }
        if rgb[idx[1]] > rgb[idx[2]] {
            idx.swap(1, 2);
        }
        if rgb[idx[0]] > rgb[idx[1]] {
            idx.swap(0, 1);
        }
        let lo = rgb[idx[0]];
        let mid = rgb[idx[1]];
        let hi = rgb[idx[2]];
        let lo2 = self.sample(lo);
        let hi2 = self.sample(hi);
        let mid2 = if hi > lo + 1e-7 {
            lo2 + (hi2 - lo2) * ((mid - lo) / (hi - lo))
        } else {
            lo2
        };
        let mut out = [0.0f32; 3];
        out[idx[0]] = lo2;
        out[idx[1]] = mid2;
        out[idx[2]] = hi2;
        out
    }
}

impl DcpProfile {
    /// True when the profile has 2 or 3 illuminants (requiring WB-dependent interpolation).
    pub fn is_multi_illuminant(&self) -> bool {
        self.has_triple_illuminant()
            || self.color_matrix[1].is_some()
            || self.forward_matrix[1].is_some()
            || self.hue_sat_map[1].is_some()
    }

    /// True when the profile carries DNG 1.6 third-illuminant calibration data.
    pub fn has_triple_illuminant(&self) -> bool {
        self.color_matrix_3.is_some()
            || self.forward_matrix_3.is_some()
            || self.hue_sat_map_3.is_some()
    }

    fn illuminant_kelvin_tint(&self, idx: usize) -> (f64, f64) {
        if let Some([x, y]) = self.illuminant_xy[idx] {
            if let Some(wb) = crate::raw::solve_kelvin_tint([x as f32, y as f32]) {
                return (wb.kelvin as f64, wb.tint as f64);
            }
        }
        let code = match idx {
            0 => self.illuminant[0],
            1 => self.illuminant[1],
            _ => self.illuminant_3,
        };
        (illuminant_kelvin(code), 0.0)
    }

    /// Compute dual-illuminant interpolation weight `g` in `[0, 1]` (`g = 1` -> illuminant 1).
    pub fn illuminant_weight(&self, kelvin: f64) -> f64 {
        let has_two = self.color_matrix[1].is_some()
            || self.forward_matrix[1].is_some()
            || self.hue_sat_map[1].is_some();
        if !has_two || (self.illuminant[1] == 0 && self.illuminant_xy[1].is_none()) {
            return 1.0;
        }
        let (t1, _) = self.illuminant_kelvin_tint(0);
        let (t2, _) = self.illuminant_kelvin_tint(1);
        if (t1 - t2).abs() < 1.0 {
            return 1.0;
        }
        let inv_t = 1.0 / kelvin.clamp(1500.0, 25000.0);
        let inv_1 = 1.0 / t1;
        let inv_2 = 1.0 / t2;
        ((inv_t - inv_2) / (inv_1 - inv_2)).clamp(0.0, 1.0)
    }

    /// Compute normalized 3-illuminant interpolation weights `[w1, w2, w3]` (`w1 + w2 + w3 = 1`).
    ///
    /// For single- and dual-illuminant profiles this reduces bit-identically to `[g, 1 - g, 0]`.
    /// For DNG 1.6 triple-illuminant profiles this implements DNG 1.6 inverse-squared-distance
    /// weighting in `(min(1500 / T, 1), 0.005 * tint)` space with cubic smoothstep normalization.
    pub fn illuminant_weights(&self, kelvin: f64, tint: f64) -> [f64; 3] {
        if !self.has_triple_illuminant() {
            let g = self.illuminant_weight(kelvin);
            return [g, 1.0 - g, 0.0];
        }
        let coord = |t: f64, tn: f64| -> (f64, f64) {
            (
                (1500.0 / t.clamp(1500.0, 25000.0)).min(1.0),
                0.005 * tn.clamp(-150.0, 150.0),
            )
        };
        let p = coord(kelvin, tint);
        let mut d2 = [0.0_f64; 3];
        for i in 0..3 {
            let (ti, tni) = self.illuminant_kelvin_tint(i);
            let pi = coord(ti, tni);
            let dx = p.0 - pi.0;
            let dy = p.1 - pi.1;
            d2[i] = dx * dx + dy * dy;
            if d2[i] < 1e-12 {
                let mut exact = [0.0_f64; 3];
                exact[i] = 1.0;
                return exact;
            }
        }
        let inv = [1.0 / d2[0], 1.0 / d2[1], 1.0 / d2[2]];
        let inv_sum = inv[0] + inv[1] + inv[2];
        let smooth = inv.map(|v| {
            let u = (v / inv_sum).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        });
        let s_sum = smooth[0] + smooth[1] + smooth[2];
        if s_sum <= 1e-12 {
            [inv[0] / inv_sum, inv[1] / inv_sum, inv[2] / inv_sum]
        } else {
            [smooth[0] / s_sum, smooth[1] / s_sum, smooth[2] / s_sum]
        }
    }

    /// Resolve the interpolated `ProfileHueSatMap` for normalized illuminant weights `[w1, w2, w3]`.
    pub(super) fn resolved_hue_sat_map(&self, weights: [f64; 3]) -> Option<HsvTable> {
        if !self.has_triple_illuminant() {
            return match (&self.hue_sat_map[0], &self.hue_sat_map[1]) {
                (Some(a), Some(b)) => HsvTable::blend(a, b, weights[0]).or_else(|| Some(a.clone())),
                (Some(a), None) => Some(a.clone()),
                (None, Some(b)) => Some(b.clone()),
                (None, None) => None,
            };
        }
        HsvTable::blend3(
            [
                self.hue_sat_map[0].as_ref(),
                self.hue_sat_map[1].as_ref(),
                self.hue_sat_map_3.as_ref(),
            ],
            weights,
        )
    }

    /// Build the 3×3 matrix from LibRaw's linear sRGB (D65) to DNG Linear ProPhoto RGB (D50)
    /// for single- or dual-illuminant profiles (`g = 1` -> illuminant 1).
    #[cfg(test)]
    pub(super) fn srgb_to_prophoto_matrix(&self, raw_meta: Option<&RawColorMeta>, g: f64) -> [[f32; 3]; 3] {
        self.srgb_to_prophoto_matrix_weighted(raw_meta, [g, 1.0 - g, 0.0])
    }

    /// Build the 3×3 matrix from LibRaw's linear sRGB (D65) to DNG Linear ProPhoto RGB (D50)
    /// using normalized single-, dual-, or DNG 1.6 triple-illuminant weights.
    pub(super) fn srgb_to_prophoto_matrix_weighted(
        &self,
        raw_meta: Option<&RawColorMeta>,
        weights: [f64; 3],
    ) -> [[f32; 3]; 3] {
        let fallback_in = mat3_mul(
            XYZ_D50_TO_PROPHOTO,
            mat3_mul(BRADFORD_D65_TO_D50, SRGB_TO_XYZ_D65),
        );
        let Some(meta) = raw_meta else {
            return to_f32_mat(fallback_in);
        };
        // Row-normalize LibRaw's rgb_cam so daylight-neutral camera RGB [1,1,1] -> sRGB [1,1,1]
        let mut rgb_cam = [[0.0f64; 3]; 3];
        for r in 0..3 {
            let row_sum =
                meta.rgb_cam[r][0] as f64 + meta.rgb_cam[r][1] as f64 + meta.rgb_cam[r][2] as f64;
            if row_sum.abs() < 1e-6 {
                return to_f32_mat(fallback_in);
            }
            for c in 0..3 {
                rgb_cam[r][c] = meta.rgb_cam[r][c] as f64 / row_sum;
            }
        }
        let Some(cam_from_srgb) = mat3_inv(rgb_cam) else {
            return to_f32_mat(fallback_in);
        };

        // Camera WB-neutral RGB -> XYZ D50 via ForwardMatrix (preferred) or ColorMatrix
        let cam_to_xyz_d50 = if let Some(fm1) = self.forward_matrix[0] {
            let fm = if self.has_triple_illuminant() {
                mat3_blend3([Some(fm1), self.forward_matrix[1], self.forward_matrix_3], weights)
                    .unwrap_or(fm1)
            } else {
                match self.forward_matrix[1] {
                    Some(fm2) => mat3_lerp(fm1, fm2, weights[0]),
                    None => fm1,
                }
            };
            // Ensure exact D50 white-point neutrality for [1, 1, 1]
            let w = mat3_mul_vec(fm, [1.0, 1.0, 1.0]);
            if w[0] > 1e-6 && w[1] > 1e-6 && w[2] > 1e-6 {
                let mut norm_fm = fm;
                for r in 0..3 {
                    let s = D50_XYZ[r] / w[r];
                    for c in 0..3 {
                        norm_fm[r][c] *= s;
                    }
                }
                norm_fm
            } else {
                fm
            }
        } else if let Some(cm1) = self.color_matrix[0] {
            let cm = if self.has_triple_illuminant() {
                mat3_blend3([Some(cm1), self.color_matrix[1], self.color_matrix_3], weights)
                    .unwrap_or(cm1)
            } else {
                match self.color_matrix[1] {
                    Some(cm2) => mat3_lerp(cm1, cm2, weights[0]),
                    None => cm1,
                }
            };
            let Some(inv_cm) = mat3_inv(cm) else {
                return to_f32_mat(fallback_in);
            };
            // Scale columns by cam_neutral = CM * D50_XYZ so [1,1,1] maps to D50_XYZ
            let cam_neutral = mat3_mul_vec(cm, D50_XYZ);
            let mut m = inv_cm;
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] *= cam_neutral[c];
                }
            }
            m
        } else {
            return to_f32_mat(fallback_in);
        };

        let m_srgb_to_pp = mat3_mul(
            XYZ_D50_TO_PROPHOTO,
            mat3_mul(cam_to_xyz_d50, cam_from_srgb),
        );
        to_f32_mat(m_srgb_to_pp)
    }

    /// True when the profile embeds a non-identity `ProfileToneCurve` (e.g. ACR default S-curve).
    pub fn has_non_identity_tone_curve(&self) -> bool {
        self.tone_curve.as_ref().is_some_and(|pts| {
            pts.len() >= 2 && pts.iter().any(|p| (p[1] - p[0]).abs() > 1e-3)
        })
    }

    /// Apply this `.dcp` profile to `base` in parallel across CPU threads, returning a new
    /// `DecodedImage` ready for `RenderBackend::load_source`.
    /// `amount` is `0..200` (`100` = 100% profile strength).
    pub fn apply_to_decoded(
        &self,
        base: &DecodedImage,
        raw_meta: Option<&RawColorMeta>,
        amount: f32,
    ) -> DecodedImage {
        self.apply_to_decoded_with_kelvin(base, raw_meta, amount, None)
    }

    /// Apply this `.dcp` profile using an explicit active white-balance `kelvin_override`
    /// (falling back to `base.as_shot_wb` when `None` or `<= 0`) for dual-/triple-illuminant interpolation.
    pub fn apply_to_decoded_with_kelvin(
        &self,
        base: &DecodedImage,
        raw_meta: Option<&RawColorMeta>,
        amount: f32,
        kelvin_override: Option<f32>,
    ) -> DecodedImage {
        self.apply_to_decoded_with_wb(base, raw_meta, amount, kelvin_override, None)
    }

    /// Apply this `.dcp` profile using explicit active white-balance `(kelvin_override, tint_override)`
    /// (falling back to `base.as_shot_wb` when omitted) for DNG 1.4 dual- and DNG 1.6 triple-illuminant interpolation.
    pub fn apply_to_decoded_with_wb(
        &self,
        base: &DecodedImage,
        raw_meta: Option<&RawColorMeta>,
        amount: f32,
        kelvin_override: Option<f32>,
        tint_override: Option<f32>,
    ) -> DecodedImage {
        let blend_k = (amount / 100.0).clamp(0.0, 2.0);
        if blend_k <= 1e-5 {
            return DecodedImage {
                width: base.width,
                height: base.height,
                pixels_f16: base.pixels_f16.clone(),
                encoding: base.encoding,
                as_shot_wb: base.as_shot_wb,
                format: base.format.clone(),
                exif: base.exif.clone(),
                optical: base.optical.clone(),
            };
        }

        let kelvin = kelvin_override
            .filter(|k| k.is_finite() && *k > 0.0)
            .map(|k| k as f64)
            .or_else(|| {
                base.as_shot_wb
                    .map(|wb| wb.kelvin as f64)
                    .filter(|k| k.is_finite() && *k > 0.0)
            })
            .unwrap_or(5500.0);
        let tint = tint_override
            .filter(|t| t.is_finite())
            .map(|t| t as f64)
            .unwrap_or_else(|| {
                if kelvin_override.is_some_and(|k| k.is_finite() && k > 0.0) {
                    0.0
                } else {
                    base.as_shot_wb
                        .map(|wb| wb.tint as f64)
                        .filter(|t| t.is_finite())
                        .unwrap_or(0.0)
                }
            });
        let weights = self.illuminant_weights(kelvin, tint);
        let m_in = self.srgb_to_prophoto_matrix_weighted(
            if base.is_linear() { raw_meta } else { None },
            weights,
        );
        let m_out = to_f32_mat(mat3_mul(
            XYZ_D65_TO_SRGB,
            mat3_mul(BRADFORD_D50_TO_D65, PROPHOTO_TO_XYZ_D50),
        ));

        let hue_sat = self.resolved_hue_sat_map(weights);
        let look = self.look_table.as_ref();
        let curve = self.tone_curve.as_deref().map(ToneCurveLut::from_points);
        let exp_scale = 2.0f32.powf(self.baseline_exposure_offset as f32);
        let is_linear_src = base.is_linear();

        let src = &base.pixels_f16;
        let mut dst = vec![0u8; src.len()];
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16);
        let total_pixels = src.len() / 8;
        let chunk_pixels = total_pixels.div_ceil(threads).max(1);
        let chunk_bytes = chunk_pixels * 8;

        std::thread::scope(|scope| {
            for (src_chunk, dst_chunk) in src.chunks(chunk_bytes).zip(dst.chunks_mut(chunk_bytes)) {
                let hue_sat_ref = hue_sat.as_ref();
                let curve_ref = curve.as_ref();
                scope.spawn(move || {
                    for (sp, dp) in src_chunk.chunks_exact(8).zip(dst_chunk.chunks_exact_mut(8)) {
                        let r0 = half::f16::from_le_bytes([sp[0], sp[1]]).to_f32();
                        let g0 = half::f16::from_le_bytes([sp[2], sp[3]]).to_f32();
                        let b0 = half::f16::from_le_bytes([sp[4], sp[5]]).to_f32();

                        let orig_lin = if is_linear_src {
                            [r0, g0, b0]
                        } else {
                            [srgb_to_linear(r0), srgb_to_linear(g0), srgb_to_linear(b0)]
                        };

                        let mut pp = mul_mat3_f32(&m_in, orig_lin);
                        if let Some(hs) = hue_sat_ref {
                            pp = hs.apply(pp);
                        }
                        if (exp_scale - 1.0).abs() > 1e-6 {
                            pp = [pp[0] * exp_scale, pp[1] * exp_scale, pp[2] * exp_scale];
                        }
                        if let Some(lt) = look {
                            pp = lt.apply(pp);
                        }
                        if let Some(tc) = curve_ref {
                            pp = tc.apply_hue_preserving(pp);
                        }
                        let dcp_lin = mul_mat3_f32(&m_out, pp);

                        let blended_lin = [
                            (orig_lin[0] + (dcp_lin[0] - orig_lin[0]) * blend_k).max(0.0),
                            (orig_lin[1] + (dcp_lin[1] - orig_lin[1]) * blend_k).max(0.0),
                            (orig_lin[2] + (dcp_lin[2] - orig_lin[2]) * blend_k).max(0.0),
                        ];
                        let out = if is_linear_src {
                            blended_lin
                        } else {
                            [
                                linear_to_srgb(blended_lin[0]).clamp(0.0, 1.0),
                                linear_to_srgb(blended_lin[1]).clamp(0.0, 1.0),
                                linear_to_srgb(blended_lin[2]).clamp(0.0, 1.0),
                            ]
                        };

                        dp[0..2].copy_from_slice(&half::f16::from_f32(out[0]).to_le_bytes());
                        dp[2..4].copy_from_slice(&half::f16::from_f32(out[1]).to_le_bytes());
                        dp[4..6].copy_from_slice(&half::f16::from_f32(out[2]).to_le_bytes());
                        dp[6..8].copy_from_slice(&sp[6..8]);
                    }
                });
            }
        });

        DecodedImage {
            width: base.width,
            height: base.height,
            pixels_f16: dst,
            encoding: base.encoding,
            as_shot_wb: base.as_shot_wb,
            format: base.format.clone(),
            exif: base.exif.clone(),
            optical: base.optical.clone(),
        }
    }
}

