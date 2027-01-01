//! Native upright lip-wrinkle removal (`lip_wrinkles.onnx`).
//!
//! LiplineV0 crop and residual with SDK semantic protection.
//! 1. Fits 194-point Umeyama similarity transform to the pinned `1152x1536` LiplineV0 template.
//! 2. Builds upright mouth crop (`H x 512`, `H = 384` if `mh * scale <= 384` else `512`) with
//!    a zero border, enforcing visibility (`<= 9` occluded among 12 mouth landmarks) and
//!    mouth-parse overlap (`>= 0.10`) gates.
//! 3. Runs `lip_wrinkles.onnx` (`t6 [1,3,H,512] -> t33 [1,4,H,512]`), decodes `rep = (ch0..2 + 1) * 127.5`
//!    and `m = (ch3 + 1) * 127.5`, gates by `min(m, fp_lip_dil4)` with strict `hair >= 0.25` and
//!    `3x3`-dilated `teeth >= 0.25` zeroing, applies `0.75` small-ROI attenuation when
//!    `max(rw, rh) < 300`, and inverse-warps the residual cleanly to the native mouth ROI.

use super::*;
use crate::masks::hlf::fill_polygon_u8;
use anyhow::ensure;
use pm_ai::cw_v6::{self, CW_V6_H_SHORT, CW_V6_H_TALL, CW_V6_W};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use sha2::{Digest, Sha256};

const TEMPLATE_SHA: &str = "a70b1f67f9e89d48190644fe0b711c786e89fef56aa443caaba9b6ee371e978e";
const VIS_IDX: [usize; 12] = [73, 75, 77, 78, 79, 81, 83, 85, 87, 89, 91, 93];

type Points194 = [[f32; 2]; 194];

fn digest_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_template(dir: &Path) -> Result<Points194> {
    let path = cw_v6::template_path(dir).context("missing CW v6 LM194 template")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest_hex(&raw) == TEMPLATE_SHA,
        "CW v6 requires pinned LiplineV0 194 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "CW v6 non-finite template"
    );
    Ok(pts)
}

#[derive(Clone, Copy)]
struct Affine2x3 {
    m: [[f64; 3]; 2],
}

impl Affine2x3 {
    #[inline]
    fn apply(&self, x: f64, y: f64) -> [f64; 2] {
        [
            self.m[0][0] * x + self.m[0][1] * y + self.m[0][2],
            self.m[1][0] * x + self.m[1][1] * y + self.m[1][2],
        ]
    }

    fn coefficients(self) -> affine::Affine {
        let [[a, b, tx], [c, d, ty]] = self.m;
        [a, b, tx, c, d, ty]
    }

    fn compose(&self, rhs: &Self) -> Self {
        let a = &self.m;
        let b = &rhs.m;
        Self {
            m: [
                [
                    a[0][0] * b[0][0] + a[0][1] * b[1][0],
                    a[0][0] * b[0][1] + a[0][1] * b[1][1],
                    a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2],
                ],
                [
                    a[1][0] * b[0][0] + a[1][1] * b[1][0],
                    a[1][0] * b[0][1] + a[1][1] * b[1][1],
                    a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2],
                ],
            ],
        }
    }

    fn invert(&self) -> Option<Self> {
        let a = self.m[0][0];
        let b = self.m[0][1];
        let tx = self.m[0][2];
        let c = self.m[1][0];
        let d = self.m[1][1];
        let ty = self.m[1][2];
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let ia = d * inv;
        let ib = -b * inv;
        let ic = -c * inv;
        let id = a * inv;
        Some(Self {
            m: [
                [ia, ib, -(ia * tx + ib * ty)],
                [ic, id, -(ic * tx + id * ty)],
            ],
        })
    }

    fn fit_similarity(src: &Points194, dst: &Points194, mirrored: bool) -> Result<Self> {
        // LM194 indices retain their source-side identity. Undo the reflection
        // for the fit and fold it into the affine used for both image warps.
        let sign = if mirrored { -1.0 } else { 1.0 };
        let mean = |p: &Points194, c: usize| {
            p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.0
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (sign * (f64::from(s[0]) - sx), f64::from(s[1]) - sy);
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        let var = xx + yy;
        ensure!(var > 1e-8, "CW v6 degenerate 194 landmarks");
        let (a, b) = (dot / var, cross / var);
        let det = a * a + b * b;
        ensure!(det.is_finite() && det > 1e-12, "CW v6 singular similarity");
        let tx = dx - sign * a * sx + b * sy;
        let ty = dy - sign * b * sx - a * sy;
        Ok(Self {
            m: [[sign * a, -b, tx], [sign * b, a, ty]],
        })
    }
}

/// Grayscale `k x k` square dilation (`cv2.dilate(src, ones((k, k)))`).
fn dilate_box_u8(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            for x in 0..w {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(w - 1);
                let mut m = 0u8;
                for &v in &s[lo..=hi] {
                    if v > m {
                        m = v;
                    }
                }
                d[x] = m;
            }
        });
    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        for py in lo..=hi {
            let s = &tmp[py * w..(py + 1) * w];
            for x in 0..w {
                if s[x] > row[x] {
                    row[x] = s[x];
                }
            }
        }
    });
    out
}

/// Grayscale `k x k` square erosion (`cv2.erode(src, ones((k, k)))`).
fn erode_box_u8(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    let mut tmp = vec![255u8; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            for x in 0..w {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(w - 1);
                let mut m = 255u8;
                for &v in &s[lo..=hi] {
                    if v < m {
                        m = v;
                    }
                }
                d[x] = m;
            }
        });
    let mut out = vec![255u8; w * h];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        for py in lo..=hi {
            let s = &tmp[py * w..(py + 1) * w];
            for x in 0..w {
                if s[x] < row[x] {
                    row[x] = s[x];
                }
            }
        }
    });
    out
}

fn morph_close_5x5_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let d = dilate_box_u8(src, w, h, 2);
    erode_box_u8(&d, w, h, 2)
}

struct FaceCwV6 {
    rect: [u32; 4],
    role_scale: f32,
    roi_src: Vec<u8>,
    /// Native ROI full-strength (`degree=100`) float delta in u8 units (`3 * rw * rh`).
    delta_roi: Vec<f32>,
    out_roi: Vec<u8>,
}

pub(in crate::retouch) struct CwV6 {
    faces: Vec<FaceCwV6>,
    full: [u32; 2],
    source_mip_axes: Option<[bool; 2]>,
    applied_degree: Option<u32>,
}

// S0 halves the source, repeating odd edges at each level. S1 then samples
// that mip bilinearly. Keep the grid anchored at the source edge, including
// when the crop reverses one of the axes. Outside the ROI the delta is zero.
fn mip_taps(
    source: u32,
    target: u32,
    mip: u32,
    reverse: bool,
    [lo, hi]: [u32; 2],
) -> Vec<(usize, Vec<(usize, f32)>)> {
    let step = 1 << mip;
    let size = source.div_ceil(step);
    let mut axis = Vec::new();
    for i in 0..target {
        let u = if reverse { target - 1 - i } else { i };
        let p = ((u as f64 + 0.5) * size as f64 / target as f64 - 0.5)
            .clamp(0.0, (size - 1) as f64);
        let j = p.floor() as u32;
        let t = (p - p.floor()) as f32;
        let mut taps = Vec::new();
        for (k, weight) in [(j, 1.0 - t), ((j + 1).min(size - 1), t)] {
            let start = k * step;
            let end = (start + step).min(source);
            let (l, r) = if reverse { (source - end, source - start) } else { (start, end) };
            if weight == 0.0 || l >= hi || r <= lo {
                continue;
            }
            for offset in 0..step {
                let mut x = start + offset;
                if x >= source {
                    x = k;
                    for level in (0..mip).rev() {
                        x = (x * 2 + ((offset >> level) & 1)).min(source.div_ceil(1 << level) - 1);
                    }
                }
                if reverse {
                    x = source - 1 - x;
                }
                if (lo..hi).contains(&x) {
                    taps.push(((x - lo) as usize, weight / step as f32));
                }
            }
        }
        if !taps.is_empty() {
            axis.push((i as usize, taps));
        }
    }
    axis
}

fn project_source_mip(face: &FaceCwV6, full: [u32; 2], frame: &mut Frame, reversed: [bool; 2]) {
    let [l, t, r, b] = face.rect;
    let cols = mip_taps(full[0], frame.width, frame.mip, reversed[0], [l, r]);
    let rows = mip_taps(full[1], frame.height, frame.mip, reversed[1], [t, b]);
    let lin: [f32; 256] = std::array::from_fn(|i| pm_engine::srgb_to_linear(i as f32 / 255.0));
    for (y, ys) in rows {
        for (x, xs) in &cols {
            let mut delta = [0.0; 3];
            for &(iy, wy) in &ys {
                for &(ix, wx) in xs {
                    let i = (iy * (r - l) as usize + ix) * 3;
                    for (c, channel) in delta.iter_mut().enumerate() {
                        let src = lin[face.roi_src[i + c] as usize];
                        let dst = lin[face.out_roi[i + c] as usize];
                        *channel += (dst - src) * (wx * wy);
                    }
                }
            }
            for (c, d) in delta.into_iter().enumerate() {
                if d != 0.0 {
                    let value = &mut frame.rgba[(y * frame.width as usize + x) * 4 + c];
                    *value = (pm_engine::linear_to_srgb(lin[*value as usize] + d) * 255.0).round() as u8;
                }
            }
        }
    }
}

impl CwV6 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(cw_v6::is_installed)
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        self.full
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| (f.roi_src.len() + f.out_roi.len() + f.delta_roi.len() * 4) as u64)
            .sum()
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            for d in f.delta_roi.chunks_exact(3) {
                let u = d[0].abs().max(d[1].abs()).max(d[2].abs()).round().min(255.0) as u8;
                if u >= 1 {
                    active_px += 1;
                    if u > max_u8 {
                        max_u8 = u;
                    }
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    pub(in crate::retouch) fn detect<F>(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        cancel.check()?;
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "CW v6 requires nonempty native and semantic canvases"
        );
        let tpl = load_template(dir)?;
        let orientation = ctx.orientation();
        // A reversed pixel centre maps to N-1-x, but a half-open ROI boundary
        // maps to N-x. Carry that one-pixel offset before clipping the bounds.
        let [edge_x, edge_y] = orientation.reversed_axes().map(i64::from);
        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let sem_sx = ctx.canvas.0 as f64 / full.0 as f64;
        let sem_sy = ctx.canvas.1 as f64 / full.1 as f64;

        let mut faces = Vec::new();
        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::LipWrinkles);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() == 194) else {
                continue;
            };
            // Visibility gate (`cw_v6_pipeline.py:133-134`).
            if let Some(vis) = face.visibility_142.as_deref().filter(|v| v.len() >= 142) {
                let low_vis = VIS_IDX.iter().filter(|&&i| vis[i] < 0.9).count();
                if low_vis > 9 {
                    continue;
                }
            }
            let Some(slot) = ctx
                .slot_faces
                .iter()
                .take(ctx.slot_count())
                .position(|&idx| idx >= 0 && idx as usize == fi)
            else {
                continue;
            };

            let mut pts: Points194 = [[0.0_f32; 2]; 194];
            if ctx.geometry.is_identity() {
                for i in 0..194 {
                    pts[i] = [lm194[i][0] * sx, lm194[i][1] * sy];
                }
            } else {
                let mut ok = true;
                for i in 0..194 {
                    if let Ok((u, v)) =
                        ctx.geometry.source_to_output_norm(lm194[i][0] + 0.5, lm194[i][1] + 0.5)
                    {
                        pts[i] = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
            }
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }

            let Ok(m_align) = Affine2x3::fit_similarity(&pts, &tpl, orientation.mirrored()) else {
                continue;
            };
            let Some(m_inv) = m_align.invert() else {
                continue;
            };

            // Canonical mouth bounding box (`cw_v6_pipeline.py:115-130`).
            let (mut x0, mut y0, mut x1, mut y1) =
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut mouth_canon = [[0.0_f64; 2]; 22];
            for (k, &pt) in pts[73..95].iter().enumerate() {
                let p = m_align.apply(f64::from(pt[0]), f64::from(pt[1]));
                mouth_canon[k] = p;
                x0 = x0.min(p[0]);
                y0 = y0.min(p[1]);
                x1 = x1.max(p[0]);
                y1 = y1.max(p[1]);
            }
            let rw0 = (x1 - x0).max(1.0);
            let rh0 = (y1 - y0).max(1.0);
            x0 = (x0 - 0.1 * rw0).max(0.0);
            x1 = (x1 + 0.1 * rw0).min(1152.0);
            y0 = (y0 - 0.1 * rh0).max(0.0);
            y1 = (y1 + 0.1 * rh0).min(1536.0);
            let mw = (x1 - x0).max(1.0);
            let mh = (y1 - y0).max(1.0);
            let cx = x0 + 0.5 * mw;
            let cy = y0 + 0.5 * mh;
            let scale = 435.2 / mw.max(mh);
            let half = 256.0 / scale;

            let (mut s_x0, mut s_y0, mut s_x1, mut s_y1) =
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for (ccx, ccy) in [
                (cx - half, cy - half),
                (cx + half, cy - half),
                (cx + half, cy + half),
                (cx - half, cy + half),
            ] {
                let p = m_inv.apply(ccx, ccy);
                s_x0 = s_x0.min(p[0]);
                s_y0 = s_y0.min(p[1]);
                s_x1 = s_x1.max(p[0]);
                s_y1 = s_y1.max(p[1]);
            }
            let rx0 = (s_x0.floor() as i64 + edge_x).clamp(0, full.0 as i64) as u32;
            let ry0 = (s_y0.floor() as i64 + edge_y).clamp(0, full.1 as i64) as u32;
            let rx1 = (s_x1.ceil() as i64 + edge_x).clamp(0, full.0 as i64) as u32;
            let ry1 = (s_y1.ceil() as i64 + edge_y).clamp(0, full.1 as i64) as u32;
            if rx1.saturating_sub(rx0) < 8 || ry1.saturating_sub(ry0) < 8 {
                continue;
            }
            let rect = [rx0, ry0, rx1, ry1];
            let (rw, rh) = ((rx1 - rx0) as usize, (ry1 - ry0) as usize);

            let use_384 = (mh * scale) <= 384.0;
            let h = if use_384 { CW_V6_H_SHORT } else { CW_V6_H_TALL };
            let shift = if use_384 { -64.0 } else { 0.0 };
            let t_src = Affine2x3 {
                m: [[1.0, 0.0, rx0 as f64], [0.0, 1.0, ry0 as f64]],
            };
            let t_pat = Affine2x3 {
                m: [
                    [scale, 0.0, 256.0 - cx * scale],
                    [0.0, scale, 256.0 + shift - cy * scale],
                ],
            };
            let m_crop = t_pat.compose(&m_align.compose(&t_src));
            let Some(m_crop_inv) = m_crop.invert() else {
                continue;
            };

            // Sample lip/oral/teeth/hair semantics directly in the upright crop space.
            let n_crop = h * CW_V6_W;
            let mut env_raw = vec![0u8; n_crop];
            let mut hair_block = vec![0u8; n_crop];
            let mut teeth_bin = vec![0u8; n_crop];
            let mut oral_only_block = vec![0u8; n_crop];
            env_raw
                .par_chunks_exact_mut(CW_V6_W)
                .zip(hair_block.par_chunks_exact_mut(CW_V6_W))
                .zip(teeth_bin.par_chunks_exact_mut(CW_V6_W))
                .zip(oral_only_block.par_chunks_exact_mut(CW_V6_W))
                .enumerate()
                .for_each(|(y, (((e_row, h_row), t_row), o_row))| {
                    let yf = y as f64;
                    for x in 0..CW_V6_W {
                        let [rx, ry] = m_crop_inv.apply(x as f64, yf);
                        let fx = rx0 as f64 + rx;
                        let fy = ry0 as f64 + ry;
                        if fx < 0.0 || fy < 0.0 || fx >= full.0 as f64 || fy >= full.1 as f64 {
                            continue;
                        }
                        let pt = ctx.semantic_point((fx + 0.5) * sem_sx - 0.5, (fy + 0.5) * sem_sy - 0.5);
                        let lip = pt.mask(slot, Sem::Lips.as_usize());
                        let oral = pt.mask(slot, Sem::OralCavity.as_usize());
                        let teeth = pt.mask(slot, Sem::Teeth.as_usize());
                        let mouth = pt.mask(slot, Sem::Mouth.as_usize());
                        let hair = pt.mask(slot, Sem::Hair.as_usize());
                        let env = (lip + oral + teeth).max(mouth).clamp(0.0, 1.0);
                        e_row[x] = (env * 255.0).round() as u8;
                        h_row[x] = u8::from(hair >= 0.25);
                        t_row[x] = u8::from(teeth >= 0.25);
                        o_row[x] = u8::from(oral >= 0.50 && lip < 0.20);
                    }
                });

            // `judgeProcess` mouth polygon overlap check (`cw_v6_pipeline.py:171-179`).
            let judge_env = morph_close_5x5_u8(&env_raw, CW_V6_W, h);
            let mut mouth_poly = vec![0u8; n_crop];
            let poly_pts: Vec<[f32; 2]> = mouth_canon
                .iter()
                .map(|p| {
                    [
                        ((p[0] - cx) * scale + 256.0) as f32,
                        ((p[1] - cy) * scale + 256.0 + shift) as f32,
                    ]
                })
                .collect();
            fill_polygon_u8(&mut mouth_poly, CW_V6_W, h, &poly_pts, 1);
            let mut poly_sum = 0usize;
            let mut hit_sum = 0usize;
            for i in 0..n_crop {
                if mouth_poly[i] != 0 {
                    poly_sum += 1;
                    if judge_env[i] > 120 {
                        hit_sum += 1;
                    }
                }
            }
            if (hit_sum as f64 / poly_sum.max(1) as f64) < 0.10 {
                continue;
            }

            let twice = morph_close_5x5_u8(&judge_env, CW_V6_W, h);
            let mut fp_dil4 = twice;
            for _ in 0..4 {
                fp_dil4 = dilate_box_u8(&fp_dil4, CW_V6_W, h, 2);
            }
            let teeth_dil = dilate_box_u8(&teeth_bin, CW_V6_W, h, 1);

            let roi_src = fetch(rect)?;
            ensure!(roi_src.len() == rw * rh * 3, "CW v6 ROI RGB mismatch");
            // The affine is ROI-local. Use the same zero border and 1/32-pixel
            // interpolation grid for the RGB crop and residual reconstruction.
            let crop = affine::warp_rgb(
                &roi_src,
                [0, 0, rw as u32, rh as u32],
                m_crop_inv.coefficients(),
                CW_V6_W,
                h,
            );

            cancel.check()?;
            let mut t6 = vec![0.0_f32; 3 * n_crop];
            let inv127 = 1.0_f32 / 127.5_f32;
            for i in 0..n_crop {
                t6[i] = (f32::from(crop[i * 3]) - 127.5) * inv127;
                t6[n_crop + i] = (f32::from(crop[i * 3 + 1]) - 127.5) * inv127;
                t6[2 * n_crop + i] = (f32::from(crop[i * 3 + 2]) - 127.5) * inv127;
            }
            let t33 = cw_v6::infer_in(dir, h, &t6)?;

            // Decode `rep` and `m`, apply compact bbox & strict lip/teeth/hair protection.
            let mut mask_u8 = vec![0u8; n_crop];
            let (mut bx0, mut by0, mut bx1, mut by1) = (CW_V6_W, h, 0usize, 0usize);
            for y in 0..h {
                let row = y * CW_V6_W;
                for x in 0..CW_V6_W {
                    let i = row + x;
                    let mm = ((t33[3 * n_crop + i] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    if mm > 1 {
                        bx0 = bx0.min(x);
                        by0 = by0.min(y);
                        bx1 = bx1.max(x + 1);
                        by1 = by1.max(y + 1);
                    }
                    mask_u8[i] = mm;
                }
            }
            let use_bbox = if bx1 > bx0 && by1 > by0 {
                let l = bx0.saturating_sub(4);
                let t = by0.saturating_sub(4);
                let r = (bx1 + 4).min(CW_V6_W);
                let b = (by1 + 4).min(h);
                if (r - l) * (b - t) < (n_crop * 9) / 10 {
                    Some((l, t, r, b))
                } else {
                    None
                }
            } else {
                Some((0, 0, 0, 0))
            };

            let atten = if rw.max(rh) < 300 { 0.75_f32 } else { 1.0_f32 };
            let mut delta_crop = vec![0.0_f32; n_crop * 3];
            for y in 0..h {
                let row = y * CW_V6_W;
                for x in 0..CW_V6_W {
                    if let Some((l, t, r, b)) = use_bbox {
                        if x < l || x >= r || y < t || y >= b {
                            continue;
                        }
                    }
                    let i = row + x;
                    if hair_block[i] != 0 || teeth_dil[i] != 0 || oral_only_block[i] != 0 {
                        continue;
                    }
                    let alpha = mask_u8[i].min(fp_dil4[i]);
                    if alpha == 0 {
                        continue;
                    }
                    let wt = (f32::from(alpha) / 255.0) * atten;
                    let k = i * 3;
                    for c in 0..3 {
                        let rep = ((t33[c * n_crop + i] + 1.0) * 127.5).round().clamp(0.0, 255.0);
                        let src_v = f32::from(crop[k + c]);
                        delta_crop[k + c] = (rep - src_v) * wt;
                    }
                }
            }

            // Inverse warp crop residual -> native ROI (`dst -> src` is `m_crop`).
            let to_crop = m_crop.coefficients();
            let mut delta_roi = vec![0.0; rw * rh * 3];
            delta_roi.par_chunks_exact_mut(rw * 3).enumerate().for_each(|(y, row)| {
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    rgb.copy_from_slice(&affine::sample_delta(
                        &delta_crop, CW_V6_W, h, to_crop, x as f64, y as f64,
                    ));
                }
            });
            let out_roi = roi_src.clone();
            faces.push(FaceCwV6 {
                rect,
                role_scale,
                roi_src,
                delta_roi,
                out_roi,
            });
        }

        let (w, h) = (ctx.analysis.source_width, ctx.analysis.source_height);
        let oriented_size = orientation.axes(w, h);
        Ok(Self {
            faces,
            full: [full.0, full.1],
            source_mip_axes: (full == oriented_size).then_some(orientation.reversed_axes()),
            applied_degree: None,
        })
    }

    pub(in crate::retouch) fn apply(&mut self, degree: f32, cancel: &CancellationToken) -> Result<()> {
        let strength = (degree / 100.0).clamp(0.0, 1.0);
        let key = strength.to_bits();
        if self.applied_degree == Some(key) {
            return Ok(());
        }
        // A cancellation between faces leaves mixed output until all faces
        // have been recomputed, even if the next request restores the old value.
        self.applied_degree = None;
        for f in &mut self.faces {
            cancel.check()?;
            let f_strength = strength * f.role_scale;
            if f_strength <= 0.005 {
                f.out_roi.copy_from_slice(&f.roi_src);
                continue;
            }
            f.out_roi
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| {
                    let v = f32::from(f.roi_src[i]) + f.delta_roi[i] * f_strength;
                    *dst = v.round_ties_even().clamp(0.0, 255.0) as u8;
                });
        }
        self.applied_degree = Some(key);
        Ok(())
    }

    pub(in crate::retouch) fn has_active_faces(&self) -> bool {
        !self.faces.is_empty()
    }

    #[cfg(test)]
    pub(in crate::retouch) fn synthetic_for_test(
        full: [u32; 2],
        rect: [u32; 4],
        roi_src: Vec<u8>,
        delta_roi: Vec<f32>,
    ) -> Self {
        let out_roi: Vec<u8> = roi_src
            .iter()
            .zip(&delta_roi)
            .map(|(&s, &d)| (f32::from(s) + d).round_ties_even().clamp(0.0, 255.0) as u8)
            .collect();
        Self {
            faces: vec![FaceCwV6 {
                rect,
                role_scale: 1.0,
                roi_src,
                delta_roi,
                out_roi,
            }],
            full,
            source_mip_axes: None,
            applied_degree: Some(1.0_f32.to_bits()),
        }
    }

    /// Build exact native-ROI signed deltas (in u8 units, matching [`Self::apply`] rounding)
    /// for HD high-pass restoration under L3 grading or mixed-stage compositing.
    pub(in crate::retouch) fn hd_face_deltas(&self, degree_01: f32) -> Vec<([u32; 4], Arc<[f32]>)> {
        let strength = degree_01.clamp(0.0, 1.0);
        let mut out = Vec::new();
        for f in &self.faces {
            let f_strength = strength * f.role_scale;
            if f_strength <= 0.005 {
                continue;
            }
            let mut any_nonzero = false;
            let mut delta_u8 = vec![0.0_f32; f.roi_src.len()];
            for (i, dst) in delta_u8.iter_mut().enumerate() {
                let s = i32::from(f.roi_src[i]);
                let out_u8 = (s as f32 + f.delta_roi[i] * f_strength)
                    .round_ties_even()
                    .clamp(0.0, 255.0) as i32;
                let d = (out_u8 - s) as f32;
                if d != 0.0 {
                    any_nonzero = true;
                    *dst = d;
                }
            }
            if any_nonzero {
                out.push((f.rect, Arc::from(delta_u8)));
            }
        }
        out
    }

    /// Sample a native-ROI signed delta buffer (`rw * rh * 3`, u8 units) at global canvas pixel
    /// `(gx, gy)` on `canvas`, using exact fractional area integration when downsampling
    /// (`sx > 1.001 || sy > 1.001`) and bilinear interpolation at 1:1 or upsampling.
    pub(in crate::retouch) fn sample_rect_delta_f32(
        delta_u8: &[f32],
        rect: [u32; 4],
        full: [u32; 2],
        canvas: [u32; 2],
        gx: u32,
        gy: u32,
    ) -> [f32; 3] {
        let [l, t, r, b] = rect;
        let rw = r.saturating_sub(l) as usize;
        let rh = b.saturating_sub(t) as usize;
        if rw == 0 || rh == 0 || canvas[0] == 0 || canvas[1] == 0 {
            return [0.0; 3];
        }
        let sx = full[0] as f64 / canvas[0] as f64;
        let sy = full[1] as f64 / canvas[1] as f64;
        if sx > 1.001 || sy > 1.001 {
            let x_src0 = gx as f64 * sx - l as f64;
            let x_src1 = x_src0 + sx;
            let y_src0 = gy as f64 * sy - t as f64;
            let y_src1 = y_src0 + sy;
            if x_src1 <= 0.0 || x_src0 >= rw as f64 || y_src1 <= 0.0 || y_src0 >= rh as f64 {
                return [0.0; 3];
            }
            let ix0 = x_src0.max(0.0).floor() as usize;
            let ix1 = (x_src1.min(rw as f64).ceil() as usize).min(rw);
            let iy0 = y_src0.max(0.0).floor() as usize;
            let iy1 = (y_src1.min(rh as f64).ceil() as usize).min(rh);
            let mut sum = [0.0_f64; 3];
            for py in iy0..iy1 {
                let wy = (y_src1.min(py as f64 + 1.0) - y_src0.max(py as f64)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                let row = py * rw;
                for px in ix0..ix1 {
                    let wx = (x_src1.min(px as f64 + 1.0) - x_src0.max(px as f64)).max(0.0);
                    if wx <= 0.0 {
                        continue;
                    }
                    let w = wy * wx;
                    let k = (row + px) * 3;
                    sum[0] += w * f64::from(delta_u8[k]);
                    sum[1] += w * f64::from(delta_u8[k + 1]);
                    sum[2] += w * f64::from(delta_u8[k + 2]);
                }
            }
            let inv_area = 1.0 / (sx * sy);
            [
                (sum[0] * inv_area) as f32,
                (sum[1] * inv_area) as f32,
                (sum[2] * inv_area) as f32,
            ]
        } else {
            let px = (gx as f64 + 0.5) * sx - 0.5 - l as f64;
            let py = (gy as f64 + 0.5) * sy - 0.5 - t as f64;
            sample_delta_bilinear(rw, rh, px, py, |ix, iy, c| {
                f64::from(delta_u8[(iy * rw + ix) * 3 + c])
            })
            .map(|v| v as f32)
        }
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(canvas[0] > 0 && canvas[1] > 0, "empty CW v6 canvas");
        let (fw, fh) = (frame.width as usize, frame.height as usize);
        let sx = self.full[0] as f64 / canvas[0] as f64;
        let sy = self.full[1] as f64 / canvas[1] as f64;
        let downsample = sx > 1.001 || sy > 1.001;
        let inv_area = 1.0 / (sx * sy);
        for f in &self.faces {
            cancel.check()?;
            // A native-frame area average has the wrong phase when composited
            // over the preview pyramid. Keep ROI/export and cropped paths intact.
            if downsample && canvas == [frame.width, frame.height] && origin == [0, 0] {
                if let Some(axes) = self.source_mip_axes {
                    project_source_mip(f, self.full, frame, axes);
                    continue;
                }
            }
            let [l, t, r, b] = f.rect;
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            if rw == 0 || rh == 0 {
                continue;
            }
            let (x0, x1, y0, y1) = if downsample {
                (
                    ((l as f64 / sx).floor() as isize - origin[0] as isize).clamp(0, fw as isize) as usize,
                    ((r as f64 / sx).ceil() as isize - origin[0] as isize).clamp(0, fw as isize) as usize,
                    ((t as f64 / sy).floor() as isize - origin[1] as isize).clamp(0, fh as isize) as usize,
                    ((b as f64 / sy).ceil() as isize - origin[1] as isize).clamp(0, fh as isize) as usize,
                )
            } else {
                (
                    (((l as f64 - 0.5) / sx - 0.5).floor() as isize - origin[0] as isize).clamp(0, fw as isize) as usize,
                    (((r as f64 + 0.5) / sx + 0.5).ceil() as isize - origin[0] as isize).clamp(0, fw as isize) as usize,
                    (((t as f64 - 0.5) / sy - 0.5).floor() as isize - origin[1] as isize).clamp(0, fh as isize) as usize,
                    (((b as f64 + 0.5) / sy + 0.5).ceil() as isize - origin[1] as isize).clamp(0, fh as isize) as usize,
                )
            };
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            if downsample {
                let x_cols: Vec<(usize, usize, usize, Vec<f64>)> = (x0..x1)
                    .filter_map(|x| {
                        let x_src0 = (origin[0] as f64 + x as f64) * sx - l as f64;
                        let x_src1 = x_src0 + sx;
                        if x_src1 <= 0.0 || x_src0 >= rw as f64 {
                            return None;
                        }
                        let ix0 = x_src0.max(0.0).floor() as usize;
                        let ix1 = (x_src1.min(rw as f64).ceil() as usize).min(rw);
                        let wxs = (ix0..ix1)
                            .map(|px| (x_src1.min(px as f64 + 1.0) - x_src0.max(px as f64)).max(0.0))
                            .collect();
                        Some((x, ix0, ix1, wxs))
                    })
                    .collect();
                for y in y0..y1 {
                    let y_src0 = (origin[1] as f64 + y as f64) * sy - t as f64;
                    let y_src1 = y_src0 + sy;
                    if y_src1 <= 0.0 || y_src0 >= rh as f64 {
                        continue;
                    }
                    let iy0 = y_src0.max(0.0).floor() as usize;
                    let iy1 = (y_src1.min(rh as f64).ceil() as usize).min(rh);
                    let wys: Vec<f64> = (iy0..iy1)
                        .map(|py| (y_src1.min(py as f64 + 1.0) - y_src0.max(py as f64)).max(0.0))
                        .collect();
                    let row_out = y * fw;
                    for (x, ix0, ix1, wxs) in &x_cols {
                        let mut sum = [0.0_f64; 3];
                        for (yi, py) in (iy0..iy1).enumerate() {
                            let wy = wys[yi];
                            let src_row = py * rw;
                            for (xi, px) in (*ix0..*ix1).enumerate() {
                                let w = wy * wxs[xi];
                                let src_k = (src_row + px) * 3;
                                for c in 0..3 {
                                    let d = f64::from(f.out_roi[src_k + c]) - f64::from(f.roi_src[src_k + c]);
                                    sum[c] += w * d;
                                }
                            }
                        }
                        let dst_k = (row_out + *x) * 4;
                        for c in 0..3 {
                            let d = sum[c] * inv_area;
                            if d != 0.0 {
                                frame.rgba[dst_k + c] =
                                    (f64::from(frame.rgba[dst_k + c]) + d).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            } else {
                for y in y0..y1 {
                    let py = (origin[1] as f64 + y as f64 + 0.5) * sy - 0.5 - t as f64;
                    if py <= -1.0 || py >= rh as f64 {
                        continue;
                    }
                    let row_out = y * fw;
                    for x in x0..x1 {
                        let px = (origin[0] as f64 + x as f64 + 0.5) * sx - 0.5 - l as f64;
                        if px <= -1.0 || px >= rw as f64 {
                            continue;
                        }
                        let d = sample_delta_bilinear(rw, rh, px, py, |ix, iy, c| {
                            let k = (iy * rw + ix) * 3 + c;
                            f64::from(f.out_roi[k]) - f64::from(f.roi_src[k])
                        });
                        let dst_k = (row_out + x) * 4;
                        for c in 0..3 {
                            if d[c] != 0.0 {
                                frame.rgba[dst_k + c] =
                                    (f64::from(frame.rgba[dst_k + c]) + d[c]).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_start: usize,
        rows: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(canvas[0] > 0 && canvas[1] > 0, "empty CW v6 canvas");
        let sx = self.full[0] as f64 / canvas[0] as f64;
        let sy = self.full[1] as f64 / canvas[1] as f64;
        let downsample = sx > 1.001 || sy > 1.001;
        let inv_area = 1.0 / (sx * sy);
        let inv255 = 1.0_f32 / 255.0_f32;
        for f in &self.faces {
            let [l, t, r, b] = f.rect;
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            if rw == 0 || rh == 0 {
                continue;
            }
            let (x0, x1) = if downsample {
                (
                    ((l as f64 / sx).floor() as isize - origin[0] as isize).clamp(0, width as isize) as usize,
                    ((r as f64 / sx).ceil() as isize - origin[0] as isize).clamp(0, width as isize) as usize,
                )
            } else {
                (
                    (((l as f64 - 0.5) / sx - 0.5).floor() as isize - origin[0] as isize).clamp(0, width as isize) as usize,
                    (((r as f64 + 0.5) / sx + 0.5).ceil() as isize - origin[0] as isize).clamp(0, width as isize) as usize,
                )
            };
            if x1 <= x0 {
                continue;
            }
            if downsample {
                let x_cols: Vec<(usize, usize, usize, Vec<f64>)> = (x0..x1)
                    .filter_map(|x| {
                        let x_src0 = (origin[0] as f64 + x as f64) * sx - l as f64;
                        let x_src1 = x_src0 + sx;
                        if x_src1 <= 0.0 || x_src0 >= rw as f64 {
                            return None;
                        }
                        let ix0 = x_src0.max(0.0).floor() as usize;
                        let ix1 = (x_src1.min(rw as f64).ceil() as usize).min(rw);
                        let wxs = (ix0..ix1)
                            .map(|px| (x_src1.min(px as f64 + 1.0) - x_src0.max(px as f64)).max(0.0))
                            .collect();
                        Some((x, ix0, ix1, wxs))
                    })
                    .collect();
                for dy in 0..rows {
                    let y = y_start + dy;
                    let y_src0 = (origin[1] as f64 + y as f64) * sy - t as f64;
                    let y_src1 = y_src0 + sy;
                    if y_src1 <= 0.0 || y_src0 >= rh as f64 {
                        continue;
                    }
                    let iy0 = y_src0.max(0.0).floor() as usize;
                    let iy1 = (y_src1.min(rh as f64).ceil() as usize).min(rh);
                    let wys: Vec<f64> = (iy0..iy1)
                        .map(|py| (y_src1.min(py as f64 + 1.0) - y_src0.max(py as f64)).max(0.0))
                        .collect();
                    let row_out = dy * width;
                    for (x, ix0, ix1, wxs) in &x_cols {
                        let mut sum = [0.0_f64; 3];
                        for (yi, py) in (iy0..iy1).enumerate() {
                            let wy = wys[yi];
                            let src_row = py * rw;
                            for (xi, px) in (*ix0..*ix1).enumerate() {
                                let w = wy * wxs[xi];
                                let src_k = (src_row + px) * 3;
                                for c in 0..3 {
                                    let d = f64::from(f.out_roi[src_k + c]) - f64::from(f.roi_src[src_k + c]);
                                    sum[c] += w * d;
                                }
                            }
                        }
                        let dst_k = (row_out + *x) * 3;
                        for c in 0..3 {
                            let d = (sum[c] * inv_area) as f32;
                            if d != 0.0 {
                                rgb[dst_k + c] = (rgb[dst_k + c] + d * inv255).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            } else {
                for dy in 0..rows {
                    let y = y_start + dy;
                    let py = (origin[1] as f64 + y as f64 + 0.5) * sy - 0.5 - t as f64;
                    if py <= -1.0 || py >= rh as f64 {
                        continue;
                    }
                    let row_out = dy * width;
                    for x in x0..x1 {
                        let px = (origin[0] as f64 + x as f64 + 0.5) * sx - 0.5 - l as f64;
                        if px <= -1.0 || px >= rw as f64 {
                            continue;
                        }
                        let d = sample_delta_bilinear(rw, rh, px, py, |ix, iy, c| {
                            let k = (iy * rw + ix) * 3 + c;
                            f64::from(f.out_roi[k]) - f64::from(f.roi_src[k])
                        });
                        let dst_k = (row_out + x) * 3;
                        for c in 0..3 {
                            let dc = d[c] as f32;
                            if dc != 0.0 {
                                rgb[dst_k + c] = (rgb[dst_k + c] + dc * inv255).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn sample_delta_bilinear(
    rw: usize,
    rh: usize,
    px: f64,
    py: f64,
    get: impl Fn(usize, usize, usize) -> f64,
) -> [f64; 3] {
    if px <= -1.0 || px >= rw as f64 || py <= -1.0 || py >= rh as f64 {
        return [0.0; 3];
    }
    let x0 = px.floor() as isize;
    let y0 = py.floor() as isize;
    let fx = px - x0 as f64;
    let fy = py - y0 as f64;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let rw_i = rw as isize;
    let rh_i = rh as isize;
    let tap = |ix: isize, iy: isize, c: usize| -> f64 {
        if ix >= 0 && ix < rw_i && iy >= 0 && iy < rh_i {
            get(ix as usize, iy as usize, c)
        } else {
            0.0
        }
    };
    let mut out = [0.0; 3];
    for c in 0..3 {
        let mut acc = 0.0;
        if w00 > 0.0 {
            acc += w00 * tap(x0, y0, c);
        }
        if w10 > 0.0 {
            acc += w10 * tap(x0 + 1, y0, c);
        }
        if w01 > 0.0 {
            acc += w01 * tap(x0, y0 + 1, c);
        }
        if w11 > 0.0 {
            acc += w11 * tap(x0 + 1, y0 + 1, c);
        }
        out[c] = acc;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_cw_v6(full: [u32; 2], rect: [u32; 4], stripe_xs: &[usize], delta_val: i32) -> CwV6 {
        let rw = (rect[2] - rect[0]) as usize;
        let rh = (rect[3] - rect[1]) as usize;
        let roi_src = vec![100u8; rw * rh * 3];
        let mut out_roi = roi_src.clone();
        let mut delta_roi = vec![0.0_f32; rw * rh * 3];
        for y in 0..rh {
            for &x in stripe_xs {
                let k = (y * rw + x) * 3;
                for c in 0..3 {
                    delta_roi[k + c] = delta_val as f32;
                    out_roi[k + c] = (100 + delta_val).clamp(0, 255) as u8;
                }
            }
        }
        CwV6 {
            faces: vec![FaceCwV6 {
                rect,
                role_scale: 1.0,
                roi_src,
                delta_roi,
                out_roi,
            }],
            full,
            source_mip_axes: None,
            applied_degree: Some(1.0_f32.to_bits()),
        }
    }

    #[test]
    fn down_projection_conserves_energy_on_thin_vertical_stripe() -> Result<()> {
        // 1px vertical stripe (+64 u8) at x = 1 inside a 16x16 native ROI downsampled 4x -> 4x4.
        // Nearest-neighbor at pixel centers (1.5, 5.5, ...) would sample x=2 and drop the stripe to 0!
        let cw = synthetic_cw_v6([16, 16], [0, 0, 16, 16], &[1], 64);
        let expected_native_energy = 16.0 * 64.0;

        let mut frame = Frame {
            width: 4,
            height: 4,
            rgba: vec![100u8; 4 * 4 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        cw.project(&mut frame, [4, 4], [0, 0], &CancellationToken::default())?;
        // Each row's x=0 pixel averages 1 stripe column (+64) + 3 zero columns -> +16 u8.
        let mut u8_energy = 0.0_f64;
        for y in 0..4usize {
            assert_eq!(frame.rgba[(y * 4) * 4], 116);
            assert_eq!(frame.rgba[(y * 4 + 1) * 4], 100);
            for x in 0..4usize {
                u8_energy += f64::from(frame.rgba[(y * 4 + x) * 4] as i32 - 100) * 16.0;
            }
        }
        assert!((u8_energy - expected_native_energy).abs() < 1e-6);

        // Also test non-integer scale (16x16 -> 7x7) on a 2px vertical stripe in project_rgb_f32.
        let cw2 = synthetic_cw_v6([16, 16], [0, 0, 16, 16], &[3, 4], 40);
        let mut rgb = vec![100.0_f32 / 255.0; 7 * 7 * 3];
        cw2.project_rgb_f32(&mut rgb, 7, 0, 7, [7, 7], [0, 0])?;
        let sx = 16.0 / 7.0;
        let sy = 16.0 / 7.0;
        let f32_energy: f64 = rgb
            .chunks_exact(3)
            .map(|p| (f64::from(p[0]) * 255.0 - 100.0) * sx * sy)
            .sum();
        let expected_2px = 2.0 * 16.0 * 40.0;
        assert!(
            (f32_energy - expected_2px).abs() < 1e-2,
            "area down-projection must conserve stripe energy: got {f32_energy}, expected {expected_2px}"
        );
        Ok(())
    }

    #[test]
    fn one_to_one_bilinear_projection_is_exact_including_region_origin() -> Result<()> {
        let cw = synthetic_cw_v6([20, 16], [4, 3, 14, 11], &[0, 5, 9], 32);
        let mut frame = Frame {
            width: 12,
            height: 10,
            rgba: vec![100u8; 12 * 10 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        cw.project(&mut frame, [20, 16], [3, 2], &CancellationToken::default())?;
        for y in 0..10usize {
            let gy = 2 + y;
            for x in 0..12usize {
                let gx = 3 + x;
                let inside = (4..14).contains(&gx) && (3..11).contains(&gy);
                let on_stripe = inside && [0, 5, 9].contains(&(gx - 4));
                let expected = if on_stripe { 132 } else { 100 };
                assert_eq!(frame.rgba[(y * 12 + x) * 4], expected, "mismatch at ({gx},{gy})");
            }
        }

        let mut rgb = vec![100.0_f32 / 255.0; 12 * 10 * 3];
        cw.project_rgb_f32(&mut rgb, 12, 0, 10, [20, 16], [3, 2])?;
        for y in 0..10usize {
            let gy = 2 + y;
            for x in 0..12usize {
                let gx = 3 + x;
                let inside = (4..14).contains(&gx) && (3..11).contains(&gy);
                let on_stripe = inside && [0, 5, 9].contains(&(gx - 4));
                let expected = if on_stripe { 132.0 / 255.0 } else { 100.0 / 255.0 };
                assert!(
                    (rgb[(y * 12 + x) * 3] - expected).abs() < 1e-6,
                    "f32 mismatch at ({gx},{gy})"
                );
            }
        }
        Ok(())
    }
}
