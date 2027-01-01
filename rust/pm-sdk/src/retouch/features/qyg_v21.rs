//! Native QYG V2.1 (`rgb_skin [1,4,640,512] -> signed_residual [1,3,640,512]`) 142-pt aligned de-oil.
//! Requires the matching `face_deoil.onnx` and `face_deoil.template.bin` pair.
use super::*;
use anyhow::ensure;
use pm_ai::qyg_v21::{self, QYG_V21_HEIGHT, QYG_V21_PIXELS, QYG_V21_WIDTH};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use sha2::{Digest, Sha256};

const TEMPLATE_SHA: &str = "91425d08e72dcac1f6ca3e6f5436e88869583d920826358723ae9f98060dc5e9";
pub(super) const HAND_CUTOFF: u8 = 64;
pub(super) const GLASSES_CUTOFF: u8 = 25; // First included byte is 26 (> 0.10).
const SKIN_FLOOR: u8 = 16;
type Points142 = [[f32; 2]; 142];

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn load_template(dir: &Path) -> Result<Points142> {
    let path = qyg_v21::template_path(dir).context("missing QYG V2.1 template.bin")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 142 * 8 && digest(&raw) == TEMPLATE_SHA,
        "QYG V2.1 requires the pinned 142-pt template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 142];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "QYG V2.1 non-finite template"
    );
    Ok(pts)
}

#[derive(Clone, Copy)]
struct Fit142 {
    a: f64,
    b: f64,
    y_sign: f64,
    tx: f64,
    ty: f64,
}

impl Fit142 {
    fn new(src: &Points142, dst: &Points142, y_sign: f64) -> Result<Self> {
        let mean = |p: &Points142, c: usize| p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 142.0;
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (f64::from(s[0]) - sx, y_sign * (f64::from(s[1]) - sy));
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(
            xx * yy - xy * xy > 1e-8,
            "QYG V2.1 degenerate 142 landmarks"
        );
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        let det = a * a + b * b;
        ensure!(
            det.is_finite() && det > 1e-12,
            "QYG V2.1 singular similarity"
        );
        Ok(Self {
            a,
            b,
            y_sign,
            tx: dx - a * sx + b * y_sign * sy,
            ty: dy - b * sx - a * y_sign * sy,
        })
    }

    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.y_sign * self.b / det);
        Self {
            a,
            b,
            y_sign: self.y_sign,
            tx: -a * self.tx + b * self.y_sign * self.ty,
            ty: -b * self.tx - a * self.y_sign * self.ty,
        }
    }

    fn roi(self, full: (u32, u32)) -> Result<[u32; 4]> {
        let inv = self.inverse();
        let (mut x0, mut y0, mut x1, mut y1) = (full.0 as i64 - 1, full.1 as i64 - 1, 0_i64, 0_i64);
        for (cx, cy) in [(0.0, 0.0), (0.0, 1280.0), (1024.0, 0.0), (1024.0, 1280.0)] {
            let px = (inv.a * cx - inv.b * inv.y_sign * cy + inv.tx).floor() as i64;
            let py = (inv.b * cx + inv.a * inv.y_sign * cy + inv.ty).floor() as i64;
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px + 1);
            y1 = y1.max(py + 1);
        }
        let l = x0.clamp(0, full.0 as i64 - 1) as u32;
        let t = y0.clamp(0, full.1 as i64 - 1) as u32;
        let r = x1.clamp(0, full.0 as i64 - 1) as u32;
        let b = y1.clamp(0, full.1 as i64 - 1) as u32;
        ensure!(r > l && b > t, "QYG V2.1 empty projected ROI");
        Ok([l, t, r, b])
    }

    /// Warp `src` (u8, `ch` channels) with forward transform `self` onto `(dw, dh)` (zero border).
    fn warp_u8(self, src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, ch: usize) -> Vec<u8> {
        let inv = self.inverse();
        let fixed = |v: f64| (v * 1024.0).round_ties_even() as i64;
        let mut out = vec![0u8; dw * dh * ch];
        out.par_chunks_exact_mut(dw * ch)
            .enumerate()
            .for_each(|(y, row)| {
                let ox = fixed(inv.tx - inv.b * inv.y_sign * y as f64) + 16;
                let oy = fixed(inv.ty + inv.a * inv.y_sign * y as f64) + 16;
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
                        }
                    }
                    for c in 0..ch {
                        dst[c] = (acc[c] >> 10).min(255) as u8;
                    }
                }
            });
        out
    }

    /// Warp `src` (f32, 3 channels) with forward transform `self` onto `(dw, dh)` (zero border).
    fn warp_f32_rgb(self, src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
        let inv = self.inverse();
        let mut out = vec![0.0_f32; dw * dh * 3];
        out.par_chunks_exact_mut(dw * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let yf = inv.y_sign * y as f64;
                for x in 0..dw {
                    let xf = x as f64;
                    let sx = inv.a * xf - inv.b * yf + inv.tx;
                    let sy = inv.b * xf + inv.a * yf + inv.ty;
                    let i = sx.floor() as isize;
                    let j = sy.floor() as isize;
                    let u = (sx - i as f64) as f32;
                    let v = (sy - j as f64) as f32;
                    let mut acc = [0.0_f32; 3];
                    for (px, py, w) in [
                        (i, j, (1.0 - u) * (1.0 - v)),
                        (i + 1, j, u * (1.0 - v)),
                        (i, j + 1, (1.0 - u) * v),
                        (i + 1, j + 1, u * v),
                    ] {
                        if px >= 0 && (px as usize) < sw && py >= 0 && (py as usize) < sh {
                            let s = (py as usize * sw + px as usize) * 3;
                            acc[0] += src[s] * w;
                            acc[1] += src[s + 1] * w;
                            acc[2] += src[s + 2] * w;
                        }
                    }
                    let d = x * 3;
                    row[d] = acc[0];
                    row[d + 1] = acc[1];
                    row[d + 2] = acc[2];
                }
            });
        out
    }
}

fn downsample_2x_u8(src: &[u8], w: usize, h: usize, ch: usize) -> Vec<u8> {
    let (dw, dh) = (w / 2, h / 2);
    let mut out = vec![0u8; dw * dh * ch];
    out.par_chunks_exact_mut(dw * ch)
        .enumerate()
        .for_each(|(y, row)| {
            let r0 = (2 * y) * w * ch;
            let r1 = (2 * y + 1) * w * ch;
            for x in 0..dw {
                let x0 = (2 * x) * ch;
                let x1 = (2 * x + 1) * ch;
                let d = x * ch;
                for c in 0..ch {
                    let s00 = u32::from(src[r0 + x0 + c]);
                    let s10 = u32::from(src[r0 + x1 + c]);
                    let s01 = u32::from(src[r1 + x0 + c]);
                    let s11 = u32::from(src[r1 + x1 + c]);
                    row[d + c] = ((s00 + s10 + s01 + s11 + 2) >> 2) as u8;
                }
            }
        });
    out
}

fn upsample_2x_f32_rgb(src: &[f32], sw: usize, sh: usize) -> Vec<f32> {
    let (dw, dh) = (sw * 2, sh * 2);
    let mut out = vec![0.0_f32; dw * dh * 3];
    out.par_chunks_exact_mut(dw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = sy - y0 as f32;
            for x in 0..dw {
                let sx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let tx = sx - x0 as f32;
                let i00 = (y0 * sw + x0) * 3;
                let i10 = (y0 * sw + x1) * 3;
                let i01 = (y1 * sw + x0) * 3;
                let i11 = (y1 * sw + x1) * 3;
                let w00 = (1.0 - tx) * (1.0 - ty);
                let w10 = tx * (1.0 - ty);
                let w01 = (1.0 - tx) * ty;
                let w11 = tx * ty;
                for c in 0..3 {
                    row[x * 3 + c] = src[i00 + c] * w00
                        + src[i10 + c] * w10
                        + src[i01 + c] * w01
                        + src[i11 + c] * w11;
                }
            }
        });
    out
}

/// Project occluders from all owners onto the face's proxy rectangle. Protect
/// the margin in parser cells so preview and export use the same boundary.
fn face_part_guard(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
    parts: &[FineSemantic],
    cutoff: u8,
    margin: usize,
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    let [l, t, r, b] = ctx.raw_bounds[slot][1];
    let pw = ctx.analysis.proxy_width as usize;
    let ph = ctx.analysis.proxy_height as usize;
    if l >= r || t >= b {
        return Ok(None);
    }
    let radius = (margin * pw.max(ph)).div_ceil(512);
    let (l, t) = (l.saturating_sub(radius), t.saturating_sub(radius));
    let (r, b) = ((r + radius).min(pw), (b + radius).min(ph));
    let (w, h) = (r - l, b - t);
    let mut plane = vec![0u8; w * h];
    for fine in ctx.analysis.fine_masks.iter().flatten() {
        let [x0, y0, x1, y1] = fine.rect.map(|v| v as usize);
        for y in t.max(y0)..b.min(y1) {
            if y & 63 == 0 {
                checkpoint()?;
            }
            for x in l.max(x0)..r.min(x1) {
                let p = &mut plane[(y - t) * w + x - l];
                for &part in parts {
                    *p = p.saturating_add(fine.sample(x as u32, y as u32, part));
                }
            }
        }
    }
    if !plane.iter().any(|&v| v > cutoff) {
        return Ok(None);
    }
    let expanded = pm_ai::matting::dilate_max(&plane, w, h, radius);
    Ok(Some(move |p: usize| {
        let (x, y) = (p % pw, p / pw);
        if x < l || x >= r || y < t || y >= b {
            return 0.0;
        }
        f32::from(expanded[(y - t) * w + x - l]) / 255.0
    }))
}

pub(super) fn hand_guard(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    hand_guard_with_margin(ctx, slot, checkpoint, 0)
}

pub(super) fn hand_guard_with_margin(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
    extra_cells: usize,
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    // A fingertip can extend two parser cells beyond its high-confidence core.
    face_part_guard(ctx, slot, checkpoint, &[FineSemantic::LeftHand, FineSemantic::RightHand], HAND_CUTOFF, 2 + extra_cells)
}

pub(super) fn glasses_guard(
    ctx: &Context,
    slot: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Option<impl Fn(usize) -> f32 + Sync>> {
    // Cover the interpolation footprint of thin rims and bridges.
    face_part_guard(ctx, slot, checkpoint, &[FineSemantic::EyeGlasses], GLASSES_CUTOFF, 1)
}

fn build_skin_support(
    ctx: &Context,
    slot: usize,
    rect: [u32; 4],
    full: (u32, u32),
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let [l, t, r, b] = rect;
    let (w, h) = ((r - l) as usize, (b - t) as usize);
    let mut mask = vec![0u8; w * h];
    let hands = hand_guard(ctx, slot, &|| cancel.check())?;
    let scale_x = ctx.canvas.0 as f64 / full.0 as f64;
    let scale_y = ctx.canvas.1 as f64 / full.1 as f64;
    mask.par_chunks_exact_mut(w)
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
                if skin <= f32::from(SKIN_FLOOR) / 255.0 {
                    continue;
                }
                if let Some(coverage) = &hands {
                    let hand = point.face_occlusion(coverage, [0.0; 2]);
                    if (hand * 255.0).round() as u8 > HAND_CUTOFF {
                        continue;
                    }
                }
                let mut veto = 0.0_f32;
                for owner in 0..ctx.slot_count() {
                    // Match the glasses stage's own support threshold at thin rims.
                    let glasses = point.fine_mask(owner, FineSemantic::EyeGlasses);
                    if glasses > 0.1 {
                        veto = 1.0;
                        break;
                    }
                    veto = veto.max(glasses);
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
                    ] {
                        veto = veto.max(point.fine_mask(owner, fine));
                    }
                }
                // Apply the cutoff to coverage, never to signed highlight intensity.
                let allow = (skin * (1.0 - veto) * 255.0).round() as u8;
                if allow > SKIN_FLOOR {
                    *out = allow;
                }
            }
            Ok(())
        })?;
    Ok(mask)
}

struct FaceEntry {
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    mask: Vec<u8>,
    residual: Vec<f32>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct QygV21 {
    faces: Vec<FaceEntry>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl QygV21 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(qyg_v21::is_installed)
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.mask.len()
                    + f.residual.len() * std::mem::size_of::<f32>()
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
                let a = f32::from(m) * (1.0 / 255.0);
                let base = p * 3;
                let mut m_px = 0.0_f32;
                for c in 0..3 {
                    m_px = m_px.max((f.residual[base + c] * a).abs() * 255.0);
                }
                if m_px >= 1.0 {
                    active_px += 1;
                }
                let q = m_px.round().clamp(0.0, 255.0) as u8;
                if q > max_u8 {
                    max_u8 = q;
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
        target: &mut pm_ai::session::standalone::StandaloneTarget,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        let tpl = load_template(dir)?;
        // The pixels and support already live in output space. Keep the model's
        // anatomical order even if a single crop flip reverses the canvas.
        let [[x, y], [u, v], [p, q]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| ctx.geometry.output_to_source_boundary(uv));
        let y_sign = if (u - x) * (q - y) < (p - x) * (v - y) {
            -1.0
        } else {
            1.0
        };
        let mut faces = Vec::new();
        for fi in 0..ctx.analysis.context.faces.len() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::FaceDeoil);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(points) = ctx.strip_landmarks(fi as i32, full)? else {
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
            let pts: Points142 = points
                .try_into()
                .map_err(|_| anyhow!("QYG V2.1 requires 142 projected landmarks"))?;
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let Ok(fit_full) = Fit142::new(&pts, &tpl, y_sign) else {
                continue;
            };
            let Ok(rect) = fit_full.roi(full) else {
                continue;
            };
            let (rw, rh) = ((rect[2] - rect[0]) as usize, (rect[3] - rect[1]) as usize);
            let src = fetch(rect)?;
            ensure!(src.len() == rw * rh * 3, "QYG V2.1 ROI RGB size mismatch");
            let mask = build_skin_support(ctx, slot, rect, full, cancel)?;
            if !mask.iter().any(|&v| v > 0) {
                continue;
            }
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
            );
            for &[x, y] in &pts {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            let big = (max_x - min_x).max(max_y - min_y) > 512.0;
            let local_pts: Points142 =
                std::array::from_fn(|i| [pts[i][0] - rect[0] as f32, pts[i][1] - rect[1] as f32]);
            let local_tpl: Points142 = if big {
                tpl
            } else {
                std::array::from_fn(|i| [tpl[i][0] * 0.5, tpl[i][1] * 0.5])
            };
            let fit_local = Fit142::new(&local_pts, &local_tpl, y_sign)?;
            let (gw, gh) = if big {
                (QYG_V21_WIDTH * 2, QYG_V21_HEIGHT * 2)
            } else {
                (QYG_V21_WIDTH, QYG_V21_HEIGHT)
            };
            let warped_rgb = fit_local.warp_u8(&src, rw, rh, gw, gh, 3);
            let warped_mask = fit_local.warp_u8(&mask, rw, rh, gw, gh, 1);
            let (rgb_640, mask_640) = if big {
                (
                    downsample_2x_u8(&warped_rgb, gw, gh, 3),
                    downsample_2x_u8(&warped_mask, gw, gh, 1),
                )
            } else {
                (warped_rgb, warped_mask)
            };
            let mut nchw = vec![0.0_f32; 4 * QYG_V21_PIXELS];
            for i in 0..QYG_V21_PIXELS {
                nchw[i] = f32::from(rgb_640[i * 3]) * (1.0 / 255.0);
                nchw[QYG_V21_PIXELS + i] = f32::from(rgb_640[i * 3 + 1]) * (1.0 / 255.0);
                nchw[2 * QYG_V21_PIXELS + i] = f32::from(rgb_640[i * 3 + 2]) * (1.0 / 255.0);
                // A partial interpolation footprint can reintroduce sub-floor support.
                if mask_640[i] >= SKIN_FLOOR {
                    nchw[3 * QYG_V21_PIXELS + i] = f32::from(mask_640[i]) * (1.0 / 255.0);
                }
            }
            let res_640 = qyg_v21::infer_on(dir, &nchw, target)?;
            let res_grid = if big {
                upsample_2x_f32_rgb(&res_640, QYG_V21_WIDTH, QYG_V21_HEIGHT)
            } else {
                res_640
            };
            let mut residual = fit_local.inverse().warp_f32_rgb(&res_grid, gw, gh, rw, rh);
            crate::retouch::refiners::face_skin_guard::attenuate_qyg_v21_paint_gap_residual(
                &src,
                &mask,
                rw,
                rh,
                &mut residual,
            );
            faces.push(FaceEntry {
                rect,
                role_scale,
                src,
                mask,
                residual,
                delta: Vec::new(),
            });
        }
        Ok(Self {
            faces,
            full,
            applied: None,
        })
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let strength = (degree / 100.0).clamp(0.0, 1.0);
        if self.applied == Some(strength) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            cancel.check()?;
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let f_strength = strength * f.role_scale;
            if f_strength <= 0.0 {
                continue;
            }
            for (p, &m) in f.mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let alpha = f32::from(m) * (1.0 / 255.0);
                let w = f_strength * alpha;
                let base = p * 3;
                for c in 0..3 {
                    let s = f32::from(f.src[base + c]) * (1.0 / 255.0);
                    let out = (s - w * f.residual[base + c]).clamp(0.0, 1.0);
                    let q = (out * 255.0 + 0.5).floor().clamp(0.0, 255.0) as i16;
                    f.delta[base + c] = q - i16::from(f.src[base + c]);
                }
            }
        }
        self.applied = Some(strength);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native QYG V2.1 material");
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
        ensure!(self.applied.is_some(), "missing native QYG V2.1 material");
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
