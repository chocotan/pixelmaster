//! Native SXB v2 decoupled 384x576 double-chin stages (`Role::Fold` before `JawlineEnhance`,
//! `Role::Shadow` after `JawlineEnhance`). Opted in when `double_chin_{fold,shadow}.onnx`
//! and the pinned 1536 LM194 template are installed.
use super::*;
use crate::masks::hlf::fill_polygon_u8;
use anyhow::ensure;
use pm_ai::sxb_v2::{self, Role, SXB_V2_H, SXB_V2_PIXELS, SXB_V2_W};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use sha2::{Digest, Sha256};

const TEMPLATE_SHA: &str = "47dac2f50869a85a6ecea8431af81a3fe616bd4b32249f699b3a089d828ec2cc";
const CANON_SIDE: f64 = 1536.0;
type Points194 = [[f32; 2]; 194];

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_template(dir: &Path) -> Result<Points194> {
    let path = sxb_v2::template_path(dir).context("missing SXB v2 1536 LM194 template")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest(&raw) == TEMPLATE_SHA,
        "SXB v2 requires the pinned 1536 LM194 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "SXB v2 non-finite template"
    );
    Ok(pts)
}

#[derive(Clone, Copy)]
struct Sim2D {
    a: f64,
    b: f64,
    // The crop can reverse the canvas while LM194 indices stay anatomical.
    // Matrix rows are [a, -b * sign, tx] and [b, a * sign, ty].
    sign: f64,
    tx: f64,
    ty: f64,
}

impl Sim2D {
    fn fit(src: &Points194, dst: &Points194, sign: f64) -> Result<Self> {
        let mean = |p: &Points194, c: usize| {
            p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.0
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (f64::from(s[0]) - sx, sign * (f64::from(s[1]) - sy));
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(xx * yy - xy * xy > 1e-8, "SXB v2 degenerate 194 landmarks");
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        let det = a * a + b * b;
        ensure!(det.is_finite() && det > 1e-12, "SXB v2 singular similarity");
        Ok(Self {
            a,
            b,
            sign,
            tx: dx - a * sx + b * sign * sy,
            ty: dy - b * sx - a * sign * sy,
        })
    }

    #[inline]
    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.sign * self.b / det);
        Self {
            a,
            b,
            sign: self.sign,
            tx: -a * self.tx + b * self.sign * self.ty,
            ty: -b * self.tx - a * self.sign * self.ty,
        }
    }

    #[inline]
    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        [
            (self.a * f64::from(x) - self.b * self.sign * f64::from(y) + self.tx) as f32,
            (self.b * f64::from(x) + self.a * self.sign * f64::from(y) + self.ty) as f32,
        ]
    }

    #[inline]
    fn as_rows(self) -> [[f64; 3]; 2] {
        [[self.a, -self.b * self.sign, self.tx], [self.b, self.a * self.sign, self.ty]]
    }

    /// Exact match to `chinkd_align.matrices(meta, shape, hw=(384, 576))`.
    fn to_sxb_grid(self, ear_l: usize, ear_r: usize) -> ([[f64; 3]; 2], [[f64; 3]; 2]) {
        let gh = SXB_V2_H as f64;
        let gw = SXB_V2_W as f64;
        let scale = (gw / ((ear_r - ear_l + 16) as f64)).min(gh / 784.0);
        let tx1 = self.tx - 0.5 * (ear_l + ear_r) as f64;
        let ty1 = self.ty - 1152.0;
        let grid = Self {
            a: self.a * scale,
            b: self.b * scale,
            sign: self.sign,
            tx: tx1 * scale + gw * 0.5 + (scale - 1.0) * 0.5,
            ty: ty1 * scale + gh * 0.5 + (scale - 1.0) * 0.5,
        };
        (grid.as_rows(), grid.inverse().as_rows())
    }

    fn roi(self, full: (u32, u32)) -> Result<Option<[u32; 4]>> {
        let inv = self.inverse();
        let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for (cx, cy) in [
            (0.0, 0.0),
            (CANON_SIDE, 0.0),
            (0.0, CANON_SIDE),
            (CANON_SIDE, CANON_SIDE),
        ] {
            let px = (inv.a * cx - inv.b * inv.sign * cy + inv.tx).floor() as i64;
            let py = (inv.b * cx + inv.a * inv.sign * cy + inv.ty).floor() as i64;
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px + 1);
            y1 = y1.max(py + 1);
        }
        let l = x0.clamp(0, full.0 as i64 - 1) as u32;
        let t = y0.clamp(0, full.1 as i64 - 1) as u32;
        let r = x1.clamp(0, full.0 as i64 - 1) as u32;
        let b = y1.clamp(0, full.1 as i64 - 1) as u32;
        if r.saturating_sub(l) < 16 || b.saturating_sub(t) < 16 {
            return Ok(None);
        }
        Ok(Some([l, t, r, b]))
    }
}

/// OpenCV 5 INTER_LINEAR and the online teacher keep the affine in f64.
/// Interpolate columns first, preserving subpixel precision at the border.
#[inline]
fn sample_cv(
    src: &impl Fn(usize) -> f32,
    w: usize,
    h: usize,
    m: &[[f64; 3]; 2],
    x: usize,
    y: usize,
    border: f32,
) -> f32 {
    let coord = |row: [f64; 3]| row[0] * x as f64 + (row[1] * y as f64 + row[2]);
    let (u, v) = (coord(m[0]), coord(m[1]));
    let (i, j) = ((u as f32).floor() as isize, (v as f32).floor() as isize);
    let (a, b) = if i < 0 || j < 0 || i + 1 >= w as isize || j + 1 >= h as isize {
        ((u - i as f64) as f32, (v - j as f64) as f32)
    } else {
        (u as f32 - i as f32, v as f32 - j as f32)
    };
    let get = |px: isize, py: isize| -> f32 {
        if px < 0 || py < 0 || px >= w as isize || py >= h as isize {
            border
        } else {
            src(py as usize * w + px as usize)
        }
    };
    let left = (get(i, j + 1) - get(i, j)).mul_add(b, get(i, j));
    let right = (get(i + 1, j + 1) - get(i + 1, j)).mul_add(b, get(i + 1, j));
    (right - left).mul_add(a, left)
}

/// O(W*H) separable square box-max dilation matching `cv2.dilate(mask, ones((2r+1, 2r+1))) != 0`.
fn dilate_binary_box(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let srow = &src[y * w..(y + 1) * w];
        let mut count = 0usize;
        let init_hi = radius.min(w - 1);
        for &v in &srow[..=init_hi] {
            count += usize::from(v != 0);
        }
        for x in 0..w {
            row[x] = u8::from(count > 0);
            if x >= radius {
                count -= usize::from(srow[x - radius] != 0);
            }
            let next_hi = x + radius + 1;
            if next_hi < w {
                count += usize::from(srow[next_hi] != 0);
            }
        }
    });
    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let lo = y.saturating_sub(radius);
            let hi = (y + radius).min(h - 1);
            for py in lo..=hi {
                let trow = &tmp[py * w..(py + 1) * w];
                for x in 0..w {
                    row[x] |= trow[x];
                }
            }
        });
    out
}

/// Match chinkd_align.forward's DIST_L2, maskSize=5 distance plane. The model
/// was trained with this chamfer metric, including the (1, 2) neighbours.
fn distance_to_core(core: &[u8], w: usize, h: usize) -> Vec<f32> {
    let stride = w + 4;
    let mut d = vec![f32::INFINITY; (h + 4) * stride];
    for (y, row) in core.chunks_exact(w).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                d[(y + 2) * stride + x + 2] = 0.0;
            }
        }
    }
    // Reverse the padded raster between scans to reuse the same causal stencil.
    for _ in 0..2 {
        for y in 2..h + 2 {
            for x in 2..w + 2 {
                let i = y * stride + x;
                if d[i] == 0.0 {
                    continue;
                }
                let prev = i - stride;
                let above = prev - stride;
                let axis = d[i - 1].min(d[prev]) + 1.0;
                let diag = d[prev - 1].min(d[prev + 1]) + 1.4;
                let knight = d[prev - 2]
                    .min(d[prev + 2])
                    .min(d[above - 1])
                    .min(d[above + 1])
                    + 2.1969;
                d[i] = d[i].min(axis).min(diag).min(knight);
            }
        }
        d.reverse();
    }
    for y in 0..h {
        let start = (y + 2) * stride + 2;
        d.copy_within(start..start + w, y * w);
    }
    d.truncate(w * h);
    d
}

/// Build native-ROI `chin` (canonical unedited chin zone) and `deny` (dilated protection mask)
/// matching `prepare_sxb_v2_gpu.py::compute_masks` and `precompute_sxb_fast.py::protection`.
fn build_chin_and_deny(
    ctx: &Context,
    slot: usize,
    rect: [u32; 4],
    full: (u32, u32),
    local_pts: &Points194,
    fit_local: Sim2D,
    aligned_pts: &Points194,
    face_box_side: f32,
    cancel: &CancellationToken,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let [l, t, r, b] = rect;
    let (rw, rh) = ((r - l) as usize, (b - t) as usize);

    // Canonical jawline curve c[109..142] sorted by x, plus mouth floor max(c[73..93].y).
    let mut jaw: Vec<[f32; 2]> = aligned_pts[109..142].to_vec();
    jaw.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let jaw_min_x = jaw[0][0];
    let jaw_max_x = jaw[jaw.len() - 1][0];
    let jaw_width = (jaw_max_x - jaw_min_x).max(1.0);
    let mouth_max_y = aligned_pts[73..93]
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);

    let interp_jaw_y = |ux: f32| -> f32 {
        if ux <= jaw[0][0] {
            return jaw[0][1];
        }
        let last = jaw.len() - 1;
        if ux >= jaw[last][0] {
            return jaw[last][1];
        }
        let idx = jaw.partition_point(|p| p[0] < ux).clamp(1, last);
        let p0 = jaw[idx - 1];
        let p1 = jaw[idx];
        let span = p1[0] - p0[0];
        if span <= 1e-6 {
            p0[1]
        } else {
            p0[1] + (p1[1] - p0[1]) * ((ux - p0[0]) / span)
        }
    };

    // Mouth polygons in ROI coordinates (`lm[73..95]` + lower-lip seal).
    let mut mouth_poly_mask = vec![0u8; rw * rh];
    fill_polygon_u8(&mut mouth_poly_mask, rw, rh, &local_pts[73..95], 1);
    let inner_mouth = [
        local_pts[63],
        local_pts[73],
        local_pts[106],
        local_pts[104],
        local_pts[102],
        local_pts[83],
        local_pts[70],
    ];
    fill_polygon_u8(&mut mouth_poly_mask, rw, rh, &inner_mouth, 1);

    let mut chin = vec![0u8; rw * rh];
    let mut block = vec![1u8; rw * rh];
    let scale_x = ctx.canvas.0 as f64 / full.0 as f64;
    let scale_y = ctx.canvas.1 as f64 / full.1 as f64;

    chin.par_chunks_exact_mut(rw)
        .zip(block.par_chunks_exact_mut(rw))
        .enumerate()
        .try_for_each(|(y, (chin_row, block_row))| -> Result<()> {
            if y & 63 == 0 {
                cancel.check()?;
            }
            let cy = (t as f64 + y as f64 + 0.5) * scale_y - 0.5;
            let row_off = y * rw;
            for x in 0..rw {
                let idx = row_off + x;
                let [ux, uy] = fit_local.project([x as f32, y as f32]);
                let is_chin = ux >= jaw_min_x
                    && ux <= jaw_max_x
                    && uy > mouth_max_y
                    && (uy - interp_jaw_y(ux)) < -0.015 * jaw_width;
                if is_chin {
                    chin_row[x] = 1;
                    block_row[x] = 1;
                    continue;
                }
                if mouth_poly_mask[idx] != 0 {
                    block_row[x] = 1;
                    continue;
                }
                let cx = (l as f64 + x as f64 + 0.5) * scale_x - 0.5;
                let point = ctx.semantic_point(cx, cy);
                let face_skin = point.mask(slot, Sem::FaceSkin.as_usize());
                let neck_skin = point.mask(slot, Sem::NeckSkin.as_usize());
                let skin = (face_skin + neck_skin).min(1.0);
                if skin < 0.35 {
                    block_row[x] = 1;
                    continue;
                }
                let mut veto = false;
                for owner in 0..ctx.slot_count() {
                    for sem in [
                        Sem::Clothes,
                        Sem::Hair,
                        Sem::Background,
                        Sem::Mouth,
                        Sem::Lips,
                        Sem::Teeth,
                        Sem::Eyes,
                        Sem::Brows,
                    ] {
                        if point.mask(owner, sem.as_usize()) >= 0.40 {
                            veto = true;
                            break;
                        }
                    }
                    if veto {
                        break;
                    }
                    for fine in [
                        FineSemantic::LeftHand,
                        FineSemantic::RightHand,
                        FineSemantic::LeftLowArm,
                        FineSemantic::RightLowArm,
                        FineSemantic::EyeGlasses,
                    ] {
                        if point.fine_mask(owner, fine) >= 0.30 {
                            veto = true;
                            break;
                        }
                    }
                    if veto {
                        break;
                    }
                    if owner != slot && point.mask(owner, Sem::WholePerson.as_usize()) >= 0.35 {
                        let competing = point
                            .mask(owner, Sem::AllSkin.as_usize())
                            .max(point.mask(owner, Sem::Clothes.as_usize()))
                            .max(point.mask(owner, Sem::Hair.as_usize()));
                        if competing >= 0.30 {
                            veto = true;
                            break;
                        }
                    }
                }
                block_row[x] = u8::from(veto);
            }
            Ok(())
        })?;

    let radius = ((face_box_side * 1.6 / 384.0).round() as usize).clamp(1, 6);
    let deny = dilate_binary_box(&block, rw, rh, radius);
    Ok((chin, deny))
}

struct FaceSxbV2 {
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    deny: Vec<u8>,
    /// Unscaled signed residual on ROI grid in `(-1, 1)` units (`rw * rh * 3`), zeroed on `deny`.
    raw_delta: Vec<f32>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct SxbV2 {
    role: Role,
    faces: Vec<FaceSxbV2>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl SxbV2 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(sxb_v2::is_installed)
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.deny.len()
                    + f.raw_delta.len() * std::mem::size_of::<f32>()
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
            for (p, &denied) in f.deny.iter().enumerate() {
                if denied != 0 {
                    continue;
                }
                let base = p * 3;
                let mut m_px = 0u8;
                for c in 0..3 {
                    let d = (f.raw_delta[base + c].abs() * 255.0).round().min(255.0) as u8;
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
        jawline: f32,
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
            "SXB v2 requires nonempty native and semantic canvases"
        );
        let tpl = load_template(dir)?;
        let (turns, horizontal, vertical) = ctx.crop_orientation;
        let sign = if horizontal ^ vertical { -1.0 } else { 1.0 };
        // The face box and the yaw estimate are in source coordinates. Its
        // axes swap on an odd quarter turn, including for the dilation radius.
        let (w, h) = if turns % 2 == 0 { full } else { (full.1, full.0) };
        let sx = w as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = h as f32 / ctx.analysis.source_height.max(1) as f32;
        let mut faces = Vec::new();

        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let mut role_scale = ctx.face_stage_scale(fi as i32, StageId::DoubleChin);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() == 194) else {
                continue;
            };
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
            // Yaw gate matching `eval_sxb_v2.py` & `sdk01/native.rs` (`q in [0.33, 3.0]`).
            let d1 = (pts[54][0] - pts[109][0]).hypot(pts[54][1] - pts[109][1]);
            let d2 = (pts[54][0] - pts[141][0]).hypot(pts[54][1] - pts[141][1]);
            let q = if d2 > 1e-6 { d1 / d2 } else { 0.0 };
            if !(0.33..=3.0).contains(&q) {
                continue;
            }
            // The frontal pass attenuates the combined B+C residual when
            // jawline enhancement is strong. Measure yaw before canvas edits.
            if role == Role::Shadow
                && jawline * ctx.face_stage_scale(fi as i32, StageId::JawlineEnhance) > 30.0
            {
                let (left, right) = (lm194[18][0], lm194[36][0]);
                let span = right - left;
                let yaw = if span != 0.0 {
                    (lm194[57][0] - 0.5 * (left + right)) / span
                } else {
                    0.0
                };
                if yaw.abs() <= 0.22 {
                    role_scale *= 0.6;
                }
            }
            let Ok(fit_full) = Sim2D::fit(&pts, &tpl, sign) else {
                continue;
            };
            let Some(rect) = fit_full.roi(full)? else {
                continue;
            };
            let (rw, rh) = ((rect[2] - rect[0]) as usize, (rect[3] - rect[1]) as usize);
            let local_pts: Points194 =
                std::array::from_fn(|i| [pts[i][0] - rect[0] as f32, pts[i][1] - rect[1] as f32]);
            let Ok(fit_local) = Sim2D::fit(&local_pts, &tpl, sign) else {
                continue;
            };
            let aligned_pts: Points194 = std::array::from_fn(|i| fit_local.project(local_pts[i]));
            if !aligned_pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let ear_l = (aligned_pts[165][0].clamp(0.0, 192.0)) as usize;
            let ear_r = (aligned_pts[189][0].clamp(1344.0, 1536.0)) as usize;
            if ear_r <= ear_l {
                continue;
            }
            let face_side = ((face.bbox[2] - face.bbox[0]) * sx)
                .max((face.bbox[3] - face.bbox[1]) * sy)
                .max(64.0);
            let (chin, deny) = build_chin_and_deny(
                ctx,
                slot,
                rect,
                full,
                &local_pts,
                fit_local,
                &aligned_pts,
                face_side,
                cancel,
            )?;
            if !chin.iter().any(|&v| v != 0) || !deny.iter().any(|&v| v == 0) {
                continue;
            }

            let (to_grid, from_grid) = fit_local.to_sxb_grid(ear_l, ear_r);
            let mut core_grid = vec![0u8; SXB_V2_PIXELS];
            let mut valid_grid = vec![0.0_f32; SXB_V2_PIXELS];
            for y in 0..SXB_V2_H {
                for x in 0..SXB_V2_W {
                    let i = y * SXB_V2_W + x;
                    // warpAffine(deny_f32, border=1) == 0 requires every
                    // contributing pixel to be allowed. Keep f64 coordinates
                    // here so a tiny nonzero contribution never rounds away.
                    let [u, v] = from_grid.map(|r| {
                        r[0] * x as f64 + (r[1] * y as f64 + r[2])
                    });
                    if u >= 0.0 && u <= (rw - 1) as f64 && v >= 0.0 && v <= (rh - 1) as f64 {
                        let (x0, x1) = (u as usize, u.ceil() as usize);
                        let (y0, y1) = (v as usize * rw, v.ceil() as usize * rw);
                        let blocked = deny[y0 + x0] | deny[y0 + x1]
                            | deny[y1 + x0] | deny[y1 + x1];
                        valid_grid[i] = f32::from(blocked == 0);
                    }
                    let c_val = sample_cv(
                        &|k| f32::from(chin[k]),
                        rw,
                        rh,
                        &from_grid,
                        x,
                        y,
                        0.0,
                    );
                    core_grid[i] = u8::from(c_val > 0.5);
                }
            }
            if !valid_grid.iter().any(|&v| v > 0.0) || !core_grid.iter().any(|&v| v != 0) {
                continue;
            }

            let src = fetch(rect)?;
            ensure!(src.len() == rw * rh * 3, "SXB v2 ROI RGB size mismatch");

            let dist = distance_to_core(&core_grid, SXB_V2_W, SXB_V2_H);
            let mut input_5ch = vec![0.0_f32; 5 * SXB_V2_PIXELS];
            for c in 0..3 {
                let plane = &mut input_5ch[c * SXB_V2_PIXELS..(c + 1) * SXB_V2_PIXELS];
                plane
                    .par_chunks_exact_mut(SXB_V2_W)
                    .enumerate()
                    .for_each(|(y, row)| {
                        for x in 0..SXB_V2_W {
                            let p = sample_cv(
                                &|k| f32::from(src[k * 3 + c]),
                                rw,
                                rh,
                                &from_grid,
                                x,
                                y,
                                0.0,
                            );
                            row[x] = p.round_ties_even().clamp(0.0, 255.0) * (1.0 / 255.0);
                        }
                    });
            }
            let region_plane = &mut input_5ch[3 * SXB_V2_PIXELS..4 * SXB_V2_PIXELS];
            let inv_h = 1.0_f32 / (SXB_V2_H as f32);
            for i in 0..SXB_V2_PIXELS {
                region_plane[i] = (1.0 - dist[i] * inv_h).clamp(1.0 / 255.0, 1.0);
            }
            input_5ch[4 * SXB_V2_PIXELS..].copy_from_slice(&valid_grid);

            cancel.check()?;
            let mut raw_grid = sxb_v2::infer_in(dir, role, &input_5ch)?;
            for c in 0..3 {
                let plane = &mut raw_grid[c * SXB_V2_PIXELS..(c + 1) * SXB_V2_PIXELS];
                for i in 0..SXB_V2_PIXELS {
                    plane[i] *= valid_grid[i];
                }
            }

            let mut raw_delta = vec![0.0_f32; rw * rh * 3];
            raw_delta
                .par_chunks_exact_mut(rw * 3)
                .enumerate()
                .for_each(|(y, row)| {
                    let deny_row = &deny[y * rw..(y + 1) * rw];
                    for x in 0..rw {
                        if deny_row[x] != 0 {
                            continue;
                        }
                        // The model grid includes interpolation padding. It is
                        // context only, outside the lower-face write rectangle.
                        let [u, v] = fit_local.project([x as f32, y as f32]);
                        if !(ear_l as f32..ear_r as f32).contains(&u)
                            || !(768.0..CANON_SIDE as f32).contains(&v)
                        {
                            continue;
                        }
                        for c in 0..3 {
                            let plane = &raw_grid[c * SXB_V2_PIXELS..(c + 1) * SXB_V2_PIXELS];
                            row[x * 3 + c] =
                                sample_cv(&|k| plane[k], SXB_V2_W, SXB_V2_H, &to_grid, x, y, 0.0);
                        }
                    }
                });

            faces.push(FaceSxbV2 {
                rect,
                role_scale,
                src,
                deny,
                raw_delta,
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
        cancel: &CancellationToken,
    ) -> Result<()> {
        let weight = (degree / 100.0).clamp(0.0, 1.0);
        if self.applied == Some(weight) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            cancel.check()?;
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let f_weight = weight * f.role_scale;
            if f_weight <= 0.0 {
                continue;
            }
            for (p, &denied) in f.deny.iter().enumerate() {
                if denied != 0 {
                    continue;
                }
                let base = p * 3;
                for c in 0..3 {
                    let s = i16::from(f.src[base + c]);
                    let after = (f32::from(s) + 255.0 * f.raw_delta[base + c] * f_weight + 0.5)
                        .floor()
                        .clamp(0.0, 255.0) as i16;
                    f.delta[base + c] = after - s;
                }
            }
        }
        self.applied = Some(weight);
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
            "missing native SXB v2 {:?} material",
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
            "missing native SXB v2 {:?} material",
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
