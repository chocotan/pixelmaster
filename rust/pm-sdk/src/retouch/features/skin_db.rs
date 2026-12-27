//! Native SkinDB V2 (`flat_768` for 2.1 `skin_smooth` & `stereo_768` for 2.2 `neutral_gray_stereoscopic`).
//! Opted in when `retouch/skin_db.template.bin` and the corresponding ONNX model are installed.
use super::*;
use crate::masks::hlf::fill_polygon_u8;
use anyhow::ensure;
use pm_ai::skin_db::{self, Role, SKIN_DB_PIXELS, SKIN_DB_SIDE};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use sha2::{Digest, Sha256};

const TEMPLATE_SHA: &str = "c539587dc1aa28aae0441fa42db065b1a3885b1a41fae591242998e28bc339ce";
type Points194 = [[f32; 2]; 194];

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn load_template(dir: &Path) -> Result<Points194> {
    let path = skin_db::template_path(dir).context("missing SkinDB V2 template.bin")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest(&raw) == TEMPLATE_SHA,
        "SkinDB V2 requires the pinned 194-pt 768 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "SkinDB V2 non-finite template"
    );
    Ok(pts)
}

#[derive(Clone, Copy)]
struct Fit194 {
    a: f64,
    b: f64,
    tx: f64,
    ty: f64,
}

impl Fit194 {
    fn new(src: &Points194, dst: &Points194) -> Result<Self> {
        let mean = |p: &Points194, c: usize| {
            p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.0
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (f64::from(s[0]) - sx, f64::from(s[1]) - sy);
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(xx * yy - xy * xy > 1e-8, "SkinDB V2 degenerate 194 landmarks");
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        let det = a * a + b * b;
        ensure!(det.is_finite() && det > 1e-12, "SkinDB V2 singular similarity");
        Ok(Self {
            a,
            b,
            tx: dx - a * sx + b * sy,
            ty: dy - b * sx - a * sy,
        })
    }

    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.b / det);
        Self {
            a,
            b,
            tx: -a * self.tx + b * self.ty,
            ty: -b * self.tx - a * self.ty,
        }
    }

    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        [
            (self.a * f64::from(x) - self.b * f64::from(y) + self.tx) as f32,
            (self.b * f64::from(x) + self.a * f64::from(y) + self.ty) as f32,
        ]
    }

    fn roi(self, full: (u32, u32)) -> Result<[u32; 4]> {
        let inv = self.inverse();
        let s = SKIN_DB_SIDE as f64;
        let (mut x0, mut y0, mut x1, mut y1) = (full.0 as i64 - 1, full.1 as i64 - 1, 0_i64, 0_i64);
        for (cx, cy) in [(0.0, 0.0), (s, 0.0), (0.0, s), (s, s)] {
            let px = (inv.a * cx - inv.b * cy + inv.tx).floor() as i64;
            let py = (inv.b * cx + inv.a * cy + inv.ty).floor() as i64;
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px + 1);
            y1 = y1.max(py + 1);
        }
        let l = x0.clamp(0, full.0 as i64 - 1) as u32;
        let t = y0.clamp(0, full.1 as i64 - 1) as u32;
        let r = x1.clamp(0, full.0 as i64 - 1) as u32;
        let b = y1.clamp(0, full.1 as i64 - 1) as u32;
        ensure!(r.saturating_sub(l) >= 10 && b.saturating_sub(t) >= 10, "SkinDB V2 tiny ROI");
        Ok([l, t, r, b])
    }

    fn warp_u8(
        self,
        src: &[u8],
        sw: usize,
        sh: usize,
        dw: usize,
        dh: usize,
        ch: usize,
        border: u8,
    ) -> Vec<u8> {
        let inv = self.inverse();
        let fixed = |v: f64| (v * 1024.0).round_ties_even() as i64;
        let mut out = vec![border; dw * dh * ch];
        out.par_chunks_exact_mut(dw * ch)
            .enumerate()
            .for_each(|(y, row)| {
                let ox = fixed(inv.tx - inv.b * y as f64) + 16;
                let oy = fixed(inv.ty + inv.a * y as f64) + 16;
                for x in 0..dw {
                    let fx = (ox + fixed(inv.a * x as f64)) >> 5;
                    let fy = (oy + fixed(inv.b * x as f64)) >> 5;
                    let (i, j) = (fx >> 5, fy >> 5);
                    let (u, v) = ((fx & 31) as u32, (fy & 31) as u32);
                    let dst = &mut row[x * ch..(x + 1) * ch];
                    let mut acc = [512u32; 3];
                    for (px, py, w) in [
                        (i, j, (32 - u) * (32 - v)),
                        (i + 1, j, u * (32 - v)),
                        (i, j + 1, (32 - u) * v),
                        (i + 1, j + 1, u * v),
                    ] {
                        if px >= 0 && (px as usize) < sw && py >= 0 && (py as usize) < sh {
                            let s = (py as usize * sw + px as usize) * ch;
                            for c in 0..ch {
                                acc[c] += u32::from(src[s + c]) * w;
                            }
                        } else {
                            for c in 0..ch {
                                acc[c] += u32::from(border) * w;
                            }
                        }
                    }
                    for c in 0..ch {
                        dst[c] = (acc[c] >> 10).min(255) as u8;
                    }
                }
            });
        out
    }
}

fn erode_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, trow)| {
            let row = &src[y * w..(y + 1) * w];
            for (x, out) in trow.iter_mut().enumerate() {
                let x0 = (x as isize - r).max(0) as usize;
                let x1 = (x as isize + r).min(w as isize - 1) as usize;
                let mut m = 255u8;
                for &v in &row[x0..=x1] {
                    if v < m {
                        m = v;
                    }
                }
                *out = m;
            }
        });
    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, orow)| {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r).min(h as isize - 1) as usize;
            for (x, dst) in orow.iter_mut().enumerate() {
                let mut m = 255u8;
                for sy in y0..=y1 {
                    let v = tmp[sy * w + x];
                    if v < m {
                        m = v;
                    }
                }
                *dst = m;
            }
        });
    out
}

fn box_blur_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let k = (2 * radius + 1) as f32;
    let inv_k = 1.0 / k;
    let r = radius as isize;
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, trow)| {
            let row = &src[y * w..(y + 1) * w];
            let mut acc = 0u32;
            for d in -r..=r {
                let sx = d.clamp(0, w as isize - 1) as usize;
                acc += u32::from(row[sx]);
            }
            trow[0] = acc as f32 * inv_k;
            for x in 1..w {
                let rem = (x as isize - r - 1).clamp(0, w as isize - 1) as usize;
                let add = (x as isize + r).clamp(0, w as isize - 1) as usize;
                acc = acc + u32::from(row[add]) - u32::from(row[rem]);
                trow[x] = acc as f32 * inv_k;
            }
        });
    let mut out = vec![0u8; w * h];
    // Transpose-free parallel vertical sliding sum by column stripes.
    let mut out_t = vec![0u8; w * h];
    out_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| {
            let mut acc = 0.0_f32;
            for d in -r..=r {
                let sy = d.clamp(0, h as isize - 1) as usize;
                acc += tmp[sy * w + x];
            }
            col[0] = (acc * inv_k).round().clamp(0.0, 255.0) as u8;
            for y in 1..h {
                let rem = (y as isize - r - 1).clamp(0, h as isize - 1) as usize;
                let add = (y as isize + r).clamp(0, h as isize - 1) as usize;
                acc += tmp[add * w + x] - tmp[rem * w + x];
                col[y] = (acc * inv_k).round().clamp(0.0, 255.0) as u8;
            }
        });
    for y in 0..h {
        let row = &mut out[y * w..(y + 1) * w];
        for (x, dst) in row.iter_mut().enumerate() {
            *dst = out_t[x * h + y];
        }
    }
    out
}

/// Luminance-preserving neutral-gray chroma guard: decomposes a signed RGB delta into a
/// proportional skin-chromaticity component (exact BT.601 luminance) plus a zero-luminance chroma
/// residual, suppressing cool/cyan skew (`dR < dG/dB` relative to skin chromaticity) while
/// preserving full luminance dodge/burn amplitude and gentle warm-blotch balancing.
#[inline]
fn guard_neutral_gray_chroma(src_rgb: [u8; 3], d: [f32; 3]) -> [f32; 3] {
    let d_luma = 0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2];
    let sr = f32::from(src_rgb[0]);
    let sg = f32::from(src_rgb[1]);
    let sb = f32::from(src_rgb[2]);
    let y = (0.299 * sr + 0.587 * sg + 0.114 * sb).max(8.0);
    let mut ratio = [
        (sr / y).clamp(0.75, 1.30),
        (sg / y).clamp(0.75, 1.30),
        (sb / y).clamp(0.75, 1.30),
    ];
    let norm = (0.299 * ratio[0] + 0.587 * ratio[1] + 0.114 * ratio[2]).max(1e-6);
    for r in &mut ratio {
        *r /= norm;
    }
    let d_prop = [d_luma * ratio[0], d_luma * ratio[1], d_luma * ratio[2]];
    let c_res = [d[0] - d_prop[0], d[1] - d_prop[1], d[2] - d_prop[2]];
    let cool_red_drop = (-c_res[0]).max(0.0);
    let cool_gb_lead = (c_res[1] - c_res[0]).max(c_res[2] - c_res[0]).max(0.0);
    let max_cool = cool_red_drop.max(cool_gb_lead * 0.5);
    let mut scale = if max_cool > 0.20 { 0.20 / max_cool } else { 1.0 };
    let max_chroma = c_res[0].abs().max(c_res[1].abs()).max(c_res[2].abs());
    let cap = 0.8 + 0.15 * d_luma.abs();
    if max_chroma * scale > cap {
        scale = cap / max_chroma;
    }
    [
        d_prop[0] + c_res[0] * scale,
        d_prop[1] + c_res[1] * scale,
        d_prop[2] + c_res[2] * scale,
    ]
}

/// Luminance-proportional Dodge & Burn chroma guard for `Stereo768` so 3D sculpting preserves
/// natural skin hue & saturation (`da, db ≈ 0`) without introducing warm/red or cool/cyan cast.
#[inline]
fn guard_stereo_chroma(src_rgb: [u8; 3], d: [f32; 3]) -> [f32; 3] {
    let d_luma = 0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2];
    let sr = f32::from(src_rgb[0]);
    let sg = f32::from(src_rgb[1]);
    let sb = f32::from(src_rgb[2]);
    let y = (0.299 * sr + 0.587 * sg + 0.114 * sb).max(8.0);
    let mut ratio = [
        (sr / y).clamp(0.78, 1.26),
        (sg / y).clamp(0.78, 1.26),
        (sb / y).clamp(0.78, 1.26),
    ];
    let norm = (0.299 * ratio[0] + 0.587 * ratio[1] + 0.114 * ratio[2]).max(1e-6);
    for r in &mut ratio {
        *r /= norm;
    }
    let d_prop = [d_luma * ratio[0], d_luma * ratio[1], d_luma * ratio[2]];
    let c_res = [d[0] - d_prop[0], d[1] - d_prop[1], d[2] - d_prop[2]];
    let max_c = c_res[0].abs().max(c_res[1].abs()).max(c_res[2].abs());
    let keep = if max_c > 0.15 {
        (0.15 / max_c).min(0.15)
    } else {
        0.15
    };
    [
        d_prop[0] + c_res[0] * keep,
        d_prop[1] + c_res[1] * keep,
        d_prop[2] + c_res[2] * keep,
    ]
}

/// Mild zero-mean DC neutralizer on a 768x768 Stereo control delta map so overall face luminance
/// stays centered around 0 while preserving 3D nose-bridge highlight vs cheek/jawline shadow.
fn neutralize_stereo_dc(delta: &mut [f32], face_768: &[u8], g_768: &[u8]) {
    let mut sum_w = 0.0_f64;
    let mut sum_dy = 0.0_f64;
    for i in 0..SKIN_DB_PIXELS {
        if g_768[i] < 180 {
            continue;
        }
        let w = f64::from(g_768[i]) * (1.0 / 255.0);
        let b = i * 3;
        let dy = 0.299 * f64::from(delta[b])
            + 0.587 * f64::from(delta[b + 1])
            + 0.114 * f64::from(delta[b + 2]);
        sum_w += w;
        sum_dy += w * dy;
    }
    if sum_w < 64.0 {
        return;
    }
    let mean_dy = (sum_dy / sum_w) as f32;
    if mean_dy.abs() <= 0.10 {
        return;
    }
    let dc = (mean_dy * 0.92).clamp(-4.5, 4.5);
    for i in 0..SKIN_DB_PIXELS {
        let g = g_768[i];
        if g == 0 {
            continue;
        }
        let gf = f32::from(g) * (1.0 / 255.0);
        let b = i * 3;
        let sr = f32::from(face_768[b]);
        let sg = f32::from(face_768[b + 1]);
        let sb = f32::from(face_768[b + 2]);
        let y = (0.299 * sr + 0.587 * sg + 0.114 * sb).max(8.0);
        let ratio = [
            (sr / y).clamp(0.75, 1.30),
            (sg / y).clamp(0.75, 1.30),
            (sb / y).clamp(0.75, 1.30),
        ];
        let norm = (0.299 * ratio[0] + 0.587 * ratio[1] + 0.114 * ratio[2]).max(1e-6);
        let shift = dc * gf / norm;
        for c in 0..3 {
            delta[b + c] -= shift * ratio[c];
        }
    }
}

fn encode_control_768(delta: &[f32]) -> Vec<u8> {
    let mut ctrl = vec![127u8; SKIN_DB_PIXELS * 3];
    for (dst, &d) in ctrl.iter_mut().zip(delta) {
        *dst = (127.0 + d).round().clamp(0.0, 255.0) as u8;
    }
    ctrl
}

fn build_skin_mask(
    ctx: &Context,
    slot: usize,
    rect: [u32; 4],
    full: (u32, u32),
    src_rgb_u8: &[u8],
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let [l, t, r, b] = rect;
    let (w, h) = ((r - l) as usize, (b - t) as usize);
    let mut raw_mask = vec![0u8; w * h];
    let scale_x = ctx.canvas.0 as f64 / full.0 as f64;
    let scale_y = ctx.canvas.1 as f64 / full.1 as f64;
    raw_mask
        .par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            if y & 63 == 0 {
                cancel.check()?;
            }
            let cy = (t as f64 + y as f64 + 0.5) * scale_y - 0.5;
            for (x, out) in row.iter_mut().enumerate() {
                let cx = (l as f64 + x as f64 + 0.5) * scale_x - 0.5;
                let point = ctx.semantic_point(cx, cy);
                let skin = point.mask(slot, Sem::FaceSkin.as_usize());
                if skin <= 0.05 {
                    continue;
                }
                let mut veto = 0.0_f32;
                for owner in 0..ctx.slot_count() {
                    for sem in [
                        Sem::Eyes,
                        Sem::Brows,
                        Sem::Hair,
                        Sem::Clothes,
                        Sem::Background,
                        Sem::Mouth,
                        Sem::Teeth,
                        Sem::Lips,
                        Sem::NeckSkin,
                    ] {
                        veto = veto.max(point.mask(owner, sem.as_usize()));
                    }
                    for fine in [
                        FineSemantic::LeftHand,
                        FineSemantic::RightHand,
                        FineSemantic::LeftLowArm,
                        FineSemantic::RightLowArm,
                        FineSemantic::EyeGlasses,
                    ] {
                        veto = veto.max(point.fine_mask(owner, fine));
                    }
                }
                let allow = (skin * (1.0 - veto)).clamp(0.0, 1.0);
                if allow > 0.02 {
                    *out = (allow * 255.0).round() as u8;
                }
            }
            Ok(())
        })?;
    if !raw_mask.iter().any(|&v| v > 0) {
        return Ok(raw_mask);
    }
    // Face-scale-proportional inward feathering (~4px blur at 768 scale) clamped by raw_mask
    // so eye/brow/lip/hair/jawline transitions are seamless with zero boundary bleed.
    let roi_side = w.max(h) as f32;
    let (erode_r, blur_r) = if roi_side >= 80.0 {
        (
            ((roi_side / 768.0) * 1.5).round().clamp(1.0, 6.0) as usize,
            ((roi_side / 768.0) * 4.0).round().clamp(2.0, 14.0) as usize,
        )
    } else {
        (0, 1)
    };
    let eroded = erode_u8(&raw_mask, w, h, erode_r);
    let blurred1 = box_blur_u8(&eroded, w, h, blur_r);
    let blurred2 = box_blur_u8(&blurred1, w, h, blur_r);
    let mut mask: Vec<u8> = blurred2
        .into_iter()
        .zip(&raw_mask)
        .map(|(b, &r)| b.min(r))
        .collect();
    crate::retouch::refiners::face_skin_guard::attenuate_rgb_u8_mask_u8_for_paint(
        src_rgb_u8, w, h, &mut mask,
    );
    Ok(mask)
}

struct FaceControl {
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    mask: Vec<u8>,
    /// Primary control image on ROI grid encoded around neutral `127` (`delta = control - 127`).
    /// For `Stereo768`, holds facial-feature (`wg`) sculpting; `control_b` holds contour (`lk`).
    control: Vec<u8>,
    control_b: Option<Vec<u8>>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct SkinDbStage {
    role: Role,
    faces: Vec<FaceControl>,
    full: (u32, u32),
    applied: Option<(f32, f32)>,
}

impl SkinDbStage {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>, role: Role) -> bool {
        dir.is_some_and(|d| skin_db::is_installed(d, role))
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.mask.len()
                    + f.control.len()
                    + f.control_b.as_ref().map_or(0, Vec::len)
                    + f.delta.len() * std::mem::size_of::<i16>()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            for (p, &m) in f.mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let base = p * 3;
                let mut m_px = 0u8;
                for c in 0..3 {
                    let da = i16::from(f.control[base + c]) - 127;
                    let db = f
                        .control_b
                        .as_deref()
                        .map_or(0, |cb| i16::from(cb[base + c]) - 127);
                    let d = da
                        .unsigned_abs()
                        .max(db.unsigned_abs())
                        .max((da + db).unsigned_abs())
                        .min(255) as u8;
                    if d > m_px {
                        m_px = d;
                    }
                }
                if m_px >= 1 {
                    active_px += 1;
                }
                if m_px > max_u8 {
                    max_u8 = m_px;
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    pub(in crate::retouch) fn detect<F>(
        role: Role,
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        let tpl = load_template(dir)?;
        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let stage_id = match role {
            Role::Flat768 => StageId::FaceNeutralGrayFlat,
            Role::Stereo768 => StageId::FaceNeutralGrayStereo,
        };
        let mut faces = Vec::new();
        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, stage_id);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() == 194) else {
                continue;
            };
            let Some(slot) = ctx
                .analysis
                .slot_faces()
                .iter()
                .position(|&idx| idx >= 0 && idx as usize == fi)
            else {
                continue;
            };
            let pts: Points194 = std::array::from_fn(|i| [lm194[i][0] * sx, lm194[i][1] * sy]);
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let Ok(fit_full) = Fit194::new(&pts, &tpl) else {
                continue;
            };
            let Ok(rect) = fit_full.roi(full) else {
                continue;
            };
            let (rw, rh) = ((rect[2] - rect[0]) as usize, (rect[3] - rect[1]) as usize);
            let src = fetch(rect)?;
            ensure!(src.len() == rw * rh * 3, "SkinDB V2 ROI RGB size mismatch");
            let mask = build_skin_mask(ctx, slot, rect, full, &src, cancel)?;
            if !mask.iter().any(|&v| v > 0) {
                continue;
            }
            let local_pts: Points194 =
                std::array::from_fn(|i| [pts[i][0] - rect[0] as f32, pts[i][1] - rect[1] as f32]);
            let fit_local = Fit194::new(&local_pts, &tpl)?;
            let face_768 = fit_local.warp_u8(&src, rw, rh, SKIN_DB_SIDE, SKIN_DB_SIDE, 3, 0);
            let out = skin_db::infer_in(dir, role, &face_768)?;

            let (control_768, control_b_768) = match role {
                Role::Flat768 => {
                    let mut ctrl = vec![127u8; SKIN_DB_PIXELS * 3];
                    for i in 0..SKIN_DB_PIXELS {
                        let a = (out.weight_a[i] * 255.0).round_ties_even().clamp(0.0, 255.0)
                            * (1.0 / 255.0);
                        let base = i * 3;
                        let src_px = [face_768[base], face_768[base + 1], face_768[base + 2]];
                        let mut d = [0.0_f32; 3];
                        for c in 0..3 {
                            let b = ((out.rgb[base + c] + 1.0) * 127.5)
                                .round_ties_even()
                                .clamp(0.0, 255.0);
                            let sc = f32::from(src_px[c]);
                            let after = (sc + (b - 127.0) * a).clamp(0.0, 255.0);
                            d[c] = after - sc;
                        }
                        let d_luma = 0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2];
                        if d_luma > 0.0 {
                            // Soft low-amplitude brightening toe suppresses faint +1/+2 whole-face
                            // brightening wash while keeping >= +3 dark-pore/blotch lifting at 100%.
                            let t = (d_luma / 3.0).clamp(0.0, 1.0);
                            let toe = t * t * (3.0 - 2.0 * t);
                            let roll = if d_luma >= 6.0 {
                                (1.0 - (d_luma - 5.0) / 50.0).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            let gain = toe * roll;
                            for c in 0..3 {
                                d[c] *= gain;
                            }
                        }
                        let guarded = guard_neutral_gray_chroma(src_px, d);
                        for c in 0..3 {
                            ctrl[base + c] = (127.0 + guarded[c]).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                    (ctrl, None)
                }
                Role::Stereo768 => {
                    let dl = (pts[54][0] - pts[109][0]).hypot(pts[54][1] - pts[109][1]);
                    let dr = (pts[54][0] - pts[141][0]).hypot(pts[54][1] - pts[141][1]);
                    let side = dl.min(dr) <= 0.0 || {
                        let yaw = (100.0 * dl / dr + 0.5).floor() / 100.0;
                        yaw < 0.1 || yaw > 10.0
                    };
                    let mut nose_raw = vec![0u8; SKIN_DB_PIXELS];
                    const NOSE_IDS: [usize; 11] = [59, 60, 61, 62, 63, 64, 71, 70, 69, 68, 67];
                    let nose_poly: Vec<[f32; 2]> = NOSE_IDS
                        .iter()
                        .map(|&idx| fit_local.project(local_pts[idx]))
                        .collect();
                    fill_polygon_u8(&mut nose_raw, SKIN_DB_SIDE, SKIN_DB_SIDE, &nose_poly, 255);
                    let nose_blur = box_blur_u8(&nose_raw, SKIN_DB_SIDE, SKIN_DB_SIDE, 7);
                    let g_768 =
                        fit_local.warp_u8(&mask, rw, rh, SKIN_DB_SIDE, SKIN_DB_SIDE, 1, 0);
                    let weight_b = out.weight_b.as_deref().unwrap_or(&out.weight_a);
                    let mut delta_a = vec![0.0_f32; SKIN_DB_PIXELS * 3];
                    let mut delta_b = vec![0.0_f32; SKIN_DB_PIXELS * 3];
                    for i in 0..SKIN_DB_PIXELS {
                        let base = i * 3;
                        let src_px = [face_768[base], face_768[base + 1], face_768[base + 2]];
                        let mut s = [0.0_f32; 3];
                        let mut min_abs = f32::INFINITY;
                        for c in 0..3 {
                            let mut code = ((f64::from(out.rgb[base + c]) + 1.0) * 127.5 + 0.5)
                                .clamp(0.0, 255.0) as u8;
                            if (126..=129).contains(&code) {
                                code = 127;
                            }
                            let diff = f32::from(code) - 127.0;
                            s[c] = diff;
                            min_abs = min_abs.min(diff.abs());
                        }
                        let q_w = |raw: f32| -> f32 {
                            let u = (raw * 255.0).clamp(0.0, 255.0) as u8;
                            let w = f32::from(u) * (1.0 / 255.0) * 0.4_f32;
                            (w * 100.0 + 0.5).floor() / 100.0
                        };
                        let mut a = q_w(out.weight_a[i]);
                        let mut b = q_w(weight_b[i]);
                        let s_luma = 0.299 * s[0] + 0.587 * s[1] + 0.114 * s[2];
                        let bright = s_luma * a > 0.0;
                        let g_f = f32::from(g_768[i]) * (1.0 / 255.0);
                        let nose_f = f32::from(nose_blur[i]) * (1.0 / 255.0);
                        a *= if bright {
                            g_f
                        } else if side {
                            1.0
                        } else {
                            1.0 - 0.3 * nose_f
                        };
                        let gain = if bright {
                            if side { 1.0 } else { 1.2 }
                        } else if side {
                            2.0
                        } else {
                            1.0
                        };
                        if min_abs < 2.0 {
                            b = 0.0;
                        }
                        let contour = if side && s_luma * b < 0.0 { 2.0 } else { 1.0 };
                        let raw_a = [
                            s[0] * a * gain,
                            s[1] * a * gain,
                            s[2] * a * gain,
                        ];
                        let raw_b = [
                            s[0] * b * contour,
                            s[1] * b * contour,
                            s[2] * b * contour,
                        ];
                        let ga = guard_stereo_chroma(src_px, raw_a);
                        let gb = guard_stereo_chroma(src_px, raw_b);
                        for c in 0..3 {
                            delta_a[base + c] = ga[c];
                            delta_b[base + c] = gb[c];
                        }
                    }
                    neutralize_stereo_dc(&mut delta_a, &face_768, &g_768);
                    neutralize_stereo_dc(&mut delta_b, &face_768, &g_768);
                    (
                        encode_control_768(&delta_a),
                        Some(encode_control_768(&delta_b)),
                    )
                }
            };
            let inv_fit = fit_local.inverse();
            let control = inv_fit.warp_u8(
                &control_768,
                SKIN_DB_SIDE,
                SKIN_DB_SIDE,
                rw,
                rh,
                3,
                127,
            );
            let control_b = control_b_768.map(|cb| {
                inv_fit.warp_u8(&cb, SKIN_DB_SIDE, SKIN_DB_SIDE, rw, rh, 3, 127)
            });
            faces.push(FaceControl {
                rect,
                role_scale,
                src,
                mask,
                control,
                control_b,
                delta: Vec::new(),
            });
        }
        Ok(Self {
            role,
            faces,
            full,
            applied: None,
        })
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        sub: SparseSubParams,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let strength = (degree / 100.0).clamp(0.0, 1.0);
        let gains = match self.role {
            Role::Flat768 => (strength, 0.0),
            Role::Stereo768 => {
                let wg = sub.stereo_wg.clamp(0.0, 1.0);
                let lk = sub.stereo_lk.clamp(0.0, 1.0);
                if wg > 0.0 || lk > 0.0 {
                    (wg, lk)
                } else {
                    (strength, strength)
                }
            }
        };
        if self.applied == Some(gains) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            cancel.check()?;
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let w_a = gains.0 * f.role_scale;
            let w_b = gains.1 * f.role_scale;
            if w_a <= 0.0 && w_b <= 0.0 {
                continue;
            }
            let cb = f.control_b.as_deref();
            for (p, &m) in f.mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let alpha = f32::from(m) * (1.0 / 255.0);
                let fa = w_a * alpha;
                let fb = w_b * alpha;
                let base = p * 3;
                for c in 0..3 {
                    let s = i16::from(f.src[base + c]);
                    let mut d = f32::from(i16::from(f.control[base + c]) - 127) * fa;
                    if let Some(ctrl_b) = cb {
                        if fb > 0.0 {
                            d += f32::from(i16::from(ctrl_b[base + c]) - 127) * fb;
                        }
                    }
                    let q = (f32::from(s) + d).round_ties_even().clamp(0.0, 255.0) as i16;
                    f.delta[base + c] = q - s;
                }
            }
        }
        self.applied = Some(gains);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(
            self.applied.is_some(),
            "missing native SkinDB V2 {:?} material",
            self.role
        );
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(
            self.applied.is_some(),
            "missing native SkinDB V2 {:?} material",
            self.role
        );
        super::project_native_rgb_f32(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}
