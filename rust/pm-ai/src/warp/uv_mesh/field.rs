//! Pre-rasterized canonical UV-mesh backward displacement field (`UvMeshField`).

use super::atlas::{
    sample_canvas_bilinear, AtlasSlot, FaceUvAtlas, PartMode, CANVAS_N, NUM_VERTS,
};
use super::proximity::{multi_face_proximity_factor, Points194};
use super::spline::{dist2, sub2};
use super::topology_526::{
    expand_194_to_526, preprocess_194, resolve_194_points, LM194_NOSE_ROOT, LM194_TEMPLE_L,
    LM194_TEMPLE_R,
};
use crate::warp::dense::SemanticWarpGuard;
use crate::warp::{FaceFrame, LiquifyParams};
use crate::Face;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

type SlotList = Vec<(AtlasSlot, f32, PartMode)>;

#[derive(Clone, Copy)]
enum GuardMode {
    /// Contour-only (`v_face`, `chin_tuck`): lock organs + lock collar/earrings/bg.
    Contour,
    /// Face slimming: face and cheek-hugging hair deform together; only pure foreground-less
    /// background, real hands and organs are damped (no hair gate).
    FaceSlim,
    /// Face proportions (`short_face`, `philtrum`, `mid_face`, `lower_face`): move face+organs together, lock bg/collar.
    WholeFace,
    /// Mouth contour (`mouth_m`): keep within face + attenuate teeth distortion.
    Mouth,
}

struct UvTri {
    p: [[f32; 2]; 3],
    uv: [[f32; 2]; 3],
    s: [[f32; 2]; 3],
    inv_det: f32,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
}

#[inline]
fn push_signed_slot(slots: &mut SlotList, val: f32, pos: AtlasSlot, neg: AtlasSlot) {
    if val > 1e-4 {
        slots.push((pos, val, PartMode::Full));
    } else if val < -1e-4 {
        slots.push((neg, -val, PartMode::Full));
    }
}

/// Combined `face_slim` strength per cheek in `[-1, 1]`. The main slider drives both sides and
/// the per-side left/right sliders add to it, saturating at full unipolar strength `1.0`.
/// Negative sums stay honoured as the legacy widening direction so saved recipes keep their
/// meaning, while the unipolar UI slider spans `0..100`.
pub(crate) fn face_slim_strengths(p: &LiquifyParams) -> (f32, f32) {
    (
        ((p.face_slim + p.face_slim_left) / 100.0).clamp(-1.0, 1.0),
        ((p.face_slim + p.face_slim_right) / 100.0).clamp(-1.0, 1.0),
    )
}

#[derive(Default)]
struct ActiveSlots {
    contour: SlotList,
    face_slim: SlotList,
    whole: SlotList,
    mouth: SlotList,
}

impl ActiveSlots {
    fn is_empty(&self) -> bool {
        self.contour.is_empty()
            && self.face_slim.is_empty()
            && self.whole.is_empty()
            && self.mouth.is_empty()
    }
}

fn collect_active_slots(p: &LiquifyParams) -> ActiveSlots {
    let v_l = ((p.v_face + p.v_face_left) / 100.0).clamp(-1.0, 1.25);
    let v_r = ((p.v_face + p.v_face_right) / 100.0).clamp(-1.0, 1.25);
    let (slim_l, slim_r) = face_slim_strengths(p);
    let ct = (p.chin_tuck / 100.0).clamp(-1.0, 1.0);
    let sf = (p.short_face / 100.0).clamp(-1.0, 1.0);
    let ph = (p.philtrum / 100.0).clamp(-1.0, 1.0);
    let mf = (p.mid_face / 100.0).clamp(-1.0, 1.0);
    let lf = (p.lower_face / 100.0).clamp(-1.0, 1.0);
    let mm = (p.mouth_m / 100.0).clamp(0.0, 1.0);

    let mut slots = ActiveSlots::default();
    push_signed_slot(&mut slots.contour, v_l, AtlasSlot::VFaceLeftPos, AtlasSlot::VFaceLeftNeg);
    push_signed_slot(&mut slots.contour, v_r, AtlasSlot::VFaceRightPos, AtlasSlot::VFaceRightNeg);
    if slim_l.abs() > 1e-4 {
        slots.face_slim.push((AtlasSlot::FaceLift, slim_l, PartMode::LeftHalf));
    }
    if slim_r.abs() > 1e-4 {
        slots.face_slim.push((AtlasSlot::FaceLift, slim_r, PartMode::RightHalf));
    }
    push_signed_slot(&mut slots.contour, ct * 0.68, AtlasSlot::ChinTuckPos, AtlasSlot::ChinTuckNeg);

    push_signed_slot(&mut slots.whole, sf * 0.62, AtlasSlot::ShortFacePos, AtlasSlot::ShortFaceNeg);
    // Polarity verified against UI & legacy face.rs:
    //   +philtrum shortens philtrum; +mid_face/+lower_face lengthen mid/lower thirds.
    push_signed_slot(&mut slots.whole, ph, AtlasSlot::PhiltrumPos, AtlasSlot::PhiltrumNeg);
    push_signed_slot(&mut slots.whole, mf * 0.78, AtlasSlot::MidFaceNeg, AtlasSlot::MidFacePos);
    push_signed_slot(&mut slots.whole, lf * 0.68, AtlasSlot::LowerFaceNeg, AtlasSlot::LowerFacePos);

    // V16: composite_slots applies slot 14's 0.7 gain. F40 lives in face/mouth.rs.
    if mm > 0.0 {
        slots.mouth.push((AtlasSlot::MouthMPos, mm, PartMode::Full));
    }
    slots
}

fn collect_active_tris(
    atlas: &FaceUvAtlas,
    live_field: &[[f32; 2]; NUM_VERTS],
    v_scales: &[[f32; 2]; NUM_VERTS],
    [u_min, v_min, u_max, v_max]: [f32; 4],
    fw: usize,
    fh: usize,
) -> Vec<UvTri> {
    let mut active_tris = Vec::with_capacity(atlas.tris.len());
    for &[i0u, i1u, i2u] in &atlas.tris {
        let (i0, i1, i2) = (i0u as usize, i1u as usize, i2u as usize);
        let (uv0, uv1, uv2) = (atlas.canon_uv[i0], atlas.canon_uv[i1], atlas.canon_uv[i2]);
        if uv0[0].max(uv1[0]).max(uv2[0]) < u_min
            || uv0[0].min(uv1[0]).min(uv2[0]) > u_max
            || uv0[1].max(uv1[1]).max(uv2[1]) < v_min
            || uv0[1].min(uv1[1]).min(uv2[1]) > v_max
        {
            continue;
        }
        let (p0, p1, p2) = (live_field[i0], live_field[i1], live_field[i2]);
        let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if det.abs() < 1e-6 {
            continue;
        }
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let max_x = (p0[0].max(p1[0]).max(p2[0]).ceil() as usize).min(fw.saturating_sub(1));
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let max_y = (p0[1].max(p1[1]).max(p2[1]).ceil() as usize).min(fh.saturating_sub(1));
        if min_x > max_x || min_y > max_y {
            continue;
        }
        active_tris.push(UvTri {
            p: [p0, p1, p2], uv: [uv0, uv1, uv2],
            s: [v_scales[i0], v_scales[i1], v_scales[i2]],
            inv_det: 1.0 / det, min_x, max_x, min_y, max_y,
        });
    }
    active_tris
}

/// Face-level foreground confidence in `[0, 1]` over inner and outer landmarks (`0..165`) so
/// background posters or unsegmented non-foreground detections stay unaffected by face slimming.
fn face_foreground_gain(
    pts194: &Points194,
    guard: Option<&SemanticWarpGuard>,
    fscale_x: f32,
    fscale_y: f32,
) -> f32 {
    let Some(g) = guard else {
        return 1.0;
    };
    const N_FG_PTS: usize = 165;
    let mut sum = 0.0f32;
    for pt in &pts194[..N_FG_PTS] {
        let fx = (pt[0] + 0.5) * fscale_x - 0.5;
        let fy = (pt[1] + 0.5) * fscale_y - 0.5;
        sum += g.face_fg_at(fx, fy);
    }
    let mean_fg = sum / N_FG_PTS as f32;
    let t = ((mean_fg - 0.20) / (0.32 - 0.20)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Pre-rasterized canonical UV-mesh backward displacement layer for one face at field resolution.
pub(crate) struct UvMeshField {
    fw: usize,
    fh: usize,
    ox: usize,
    oy: usize,
    rw: usize,
    rh: usize,
    /// Conservative source-pixel bounding box `[x0, y0, x1, y1]`.
    bounds: [f32; 4],
    /// Backward displacement `(dx, dy)` in full source pixels, tight sub-rect length `rw * rh * 2`.
    xy: Vec<f32>,
    /// True when `AtlasSlot::FaceLift` handled `face_slim` in this field.
    pub(crate) has_face_lift: bool,
}

impl UvMeshField {
    /// Build and rasterize active canonical UV-atlas displacements for one face.
    /// Returns `None` when none of the UV-atlas sliders are active.
    pub(crate) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        neighbors: &[Points194],
        sw: f32,
        sh: f32,
        fw: usize,
        fh: usize,
    ) -> Option<Self> {
        let pts194_raw = resolve_194_points(face, Some(frame))?;
        let slots = collect_active_slots(p);
        if slots.is_empty() {
            return None;
        }
        let has_face_lift = !slots.face_slim.is_empty();

        let atlas = FaceUvAtlas::global();
        let pts194_pp = preprocess_194(&pts194_raw);

        // Prefer Stage-1 predicted 3D yaw when available; otherwise estimate from bilateral cheek ratio.
        let d_l = dist2(pts194_raw[LM194_NOSE_ROOT], pts194_raw[LM194_TEMPLE_L]);
        let d_r = dist2(pts194_raw[LM194_NOSE_ROOT], pts194_raw[LM194_TEMPLE_R]);
        let yaw_deg = face
            .pose_euler
            .map(|e| e[1])
            .filter(|y| y.is_finite())
            .unwrap_or_else(|| {
                let yaw_ratio = ((d_l - d_r) / (d_l + d_r).max(1.0)).clamp(-0.9, 0.9);
                yaw_ratio * 65.0
            });
        // Combine profile yaw damping with multi-face proximity attenuation.
        let yaw_damp = (0.5 + 0.5 * (d_l.min(d_r) / d_l.max(d_r).max(1e-6)))
            * multi_face_proximity_factor(&pts194_raw, neighbors);

        let live_526 = expand_194_to_526(&pts194_pp, false, 0.1, yaw_deg, &atlas.ring_consts);
        let scale_526 = expand_194_to_526(&pts194_raw, true, 0.1, yaw_deg, &atlas.ring_consts);
        let v_scales = atlas.compute_vertex_scales(&scale_526);

        let dv = sub2(pts194_raw[LM194_TEMPLE_R], pts194_raw[LM194_TEMPLE_L]);
        let (sin_t, cos_t) = dv[1].atan2(dv[0]).sin_cos();
        let (fscale_x, fscale_y) = (fw as f32 / sw.max(1.0), fh as f32 / sh.max(1.0));
        let slim_fg_gain = face_foreground_gain(&pts194_raw, guard, fscale_x, fscale_y);

        let mut live_field = [[0.0f32; 2]; NUM_VERTS];
        let (mut bx0, mut by0, mut bx1, mut by1) =
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut fx_min, mut fy_min, mut fx_max, mut fy_max) =
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for i in 0..NUM_VERTS {
            let (sx, sy) = (live_526[i][0], live_526[i][1]);
            (bx0, by0, bx1, by1) = (bx0.min(sx), by0.min(sy), bx1.max(sx), by1.max(sy));
            let (lfx, lfy) = (sx * fscale_x, sy * fscale_y);
            (fx_min, fy_min, fx_max, fy_max) =
                (fx_min.min(lfx), fy_min.min(lfy), fx_max.max(lfx), fy_max.max(lfy));
            live_field[i] = [lfx, lfy];
        }
        let gx0 = (fx_min.floor().max(0.0) as usize).min(fw.saturating_sub(1));
        let gy0 = (fy_min.floor().max(0.0) as usize).min(fh.saturating_sub(1));
        let gx1 = (fx_max.ceil().max(0.0) as usize).min(fw.saturating_sub(1));
        let gy1 = (fy_max.ceil().max(0.0) as usize).min(fh.saturating_sub(1));
        if gx0 > gx1 || gy0 > gy1 {
            return None;
        }
        let (ox, oy) = (gx0.saturating_sub(1), gy0.saturating_sub(1));
        let (ex, ey) = ((gx1 + 1).min(fw - 1), (gy1 + 1).min(fh - 1));
        let (rw, rh) = (ex - ox + 1, ey - oy + 1);

        let mut field = Self {
            fw, fh, ox, oy, rw, rh,
            bounds: [bx0 - 8.0, by0 - 8.0, bx1 + 8.0, by1 + 8.0],
            xy: vec![0.0f32; rw * rh * 2],
            has_face_lift,
        };
        for (slots, mode, group_damp) in [
            (&slots.contour[..], GuardMode::Contour, yaw_damp),
            (&slots.face_slim[..], GuardMode::FaceSlim, yaw_damp * slim_fg_gain),
            (&slots.whole[..], GuardMode::WholeFace, yaw_damp),
            (&slots.mouth[..], GuardMode::Mouth, yaw_damp),
        ] {
            if group_damp <= 1e-4 {
                continue;
            }
            field.raster_group(
                atlas, &live_field, &v_scales, slots, mode,
                guard, group_damp, (sin_t, cos_t), (fscale_x, fscale_y),
            );
        }
        Some(field)
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_group(
        &mut self,
        atlas: &FaceUvAtlas,
        live_field: &[[f32; 2]; NUM_VERTS],
        v_scales: &[[f32; 2]; NUM_VERTS],
        slots: &[(AtlasSlot, f32, PartMode)],
        mode: GuardMode,
        guard: Option<&SemanticWarpGuard>,
        yaw_damp: f32,
        (sin_t, cos_t): (f32, f32),
        (fscale_x, fscale_y): (f32, f32),
    ) {
        if slots.is_empty() {
            return;
        }
        let (canvas, uv_bounds) = atlas.composite_slots(slots, yaw_damp);
        let canvas_ref: &[[f32; 2]; CANVAS_N * CANVAS_N] = canvas.as_slice().try_into().unwrap();
        let active_tris = collect_active_tris(atlas, live_field, v_scales, uv_bounds, self.fw, self.fh);

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let (ox, oy, rw, rh) = (self.ox, self.oy, self.rw, self.rh);
        let ex = ox + rw - 1;
        let rows_per_chunk = rh.div_ceil(n_threads).max(1);
        let tris_ref = &active_tris;

        self.xy
            .par_chunks_mut(rows_per_chunk * rw * 2)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let y_start = oy + chunk_idx * rows_per_chunk;
                let y_end = y_start + chunk.len() / (rw * 2);
                for tri in tris_ref {
                    if tri.max_y < y_start || tri.min_y >= y_end {
                        continue;
                    }
                    let (ry0, ry1) = (tri.min_y.max(y_start), tri.max_y.min(y_end - 1));
                    let (rx0, rx1) = (tri.min_x.max(ox), tri.max_x.min(ex));
                    if rx0 > rx1 {
                        continue;
                    }
                    let ([p0, p1, p2], [uv0, uv1, uv2], [s0, s1, s2]) = (tri.p, tri.uv, tri.s);
                    let inv_det = tri.inv_det;

                    for py_i in ry0..=ry1 {
                        let py = py_i as f32 + 0.5;
                        let row_off = (py_i - y_start) * rw * 2;
                        for px_i in rx0..=rx1 {
                            let px = px_i as f32 + 0.5;
                            let w0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) * inv_det;
                            if w0 < -1e-5 {
                                continue;
                            }
                            let w1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) * inv_det;
                            if w1 < -1e-5 {
                                continue;
                            }
                            let w2 = 1.0 - w0 - w1;
                            if w2 < -1e-5 {
                                continue;
                            }
                            let ou = w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0];
                            let ov = w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1];
                            let raw = sample_canvas_bilinear(canvas_ref, ou, ov);
                            if raw[0].abs() < 1e-7 && raw[1].abs() < 1e-7 {
                                continue;
                            }
                            let scx = w0 * s0[0] + w1 * s1[0] + w2 * s2[0];
                            let scy = w0 * s0[1] + w1 * s1[1] + w2 * s2[1];
                            let (ox_val, oy_val) = (raw[0] * scx, raw[1] * scy);
                            let mut dx = cos_t * 1000.0 * ox_val - sin_t * 1500.0 * oy_val;
                            let mut dy = sin_t * 1000.0 * ox_val + cos_t * 1500.0 * oy_val;
                            if let Some(g) = guard {
                                let (fx, fy) = (px_i as f32, py_i as f32);
                                let allow = match mode {
                                    GuardMode::Contour => {
                                        let k0 = g.contour_at(fx, fy)
                                            * (1.0 - g.organ_lock_at(fx, fy))
                                            * (1.0 - g.solid_occ_at(fx, fy));
                                        let (sfx, sfy) = (fx + dx * k0 * fscale_x, fy + dy * k0 * fscale_y);
                                        k0 * (1.0 - g.organ_lock_at(sfx, sfy))
                                            * (1.0 - g.solid_occ_at(sfx, sfy))
                                    }
                                    GuardMode::FaceSlim => g.face_slim_at(fx, fy),
                                    GuardMode::WholeFace => g.small_face_at(fx, fy),
                                    GuardMode::Mouth => {
                                        g.small_face_at(fx, fy)
                                            * (1.0 - 0.65 * g.teeth_lock_at(fx, fy))
                                    }
                                };
                                dx *= allow;
                                dy *= allow;
                            }
                            let dst = row_off + (px_i - ox) * 2;
                            chunk[dst] += dx;
                            chunk[dst + 1] += dy;
                        }
                    }
                }
            });
    }

    #[inline]
    pub(crate) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    #[inline]
    fn sample_grid(&self, x: usize, y: usize) -> (f32, f32) {
        if x < self.ox || y < self.oy {
            return (0.0, 0.0);
        }
        let (lx, ly) = (x - self.ox, y - self.oy);
        if lx >= self.rw || ly >= self.rh {
            return (0.0, 0.0);
        }
        let i = (ly * self.rw + lx) * 2;
        (self.xy[i], self.xy[i + 1])
    }

    #[inline]
    pub(crate) fn eval(&self, sx: f32, sy: f32, fscale_x: f32, fscale_y: f32) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let fx = ((sx + 0.5) * fscale_x - 0.5).clamp(0.0, (self.fw - 1) as f32);
        let fy = ((sy + 0.5) * fscale_y - 0.5).clamp(0.0, (self.fh - 1) as f32);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.fw - 1), (y0 + 1).min(self.fh - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let (dx00, dy00) = self.sample_grid(x0, y0);
        let (dx10, dy10) = self.sample_grid(x1, y0);
        let (dx01, dy01) = self.sample_grid(x0, y1);
        let (dx11, dy11) = self.sample_grid(x1, y1);
        let dx_t = dx00 + (dx10 - dx00) * tx;
        let dx_b = dx01 + (dx11 - dx01) * tx;
        let dy_t = dy00 + (dy10 - dy00) * tx;
        let dy_b = dy01 + (dy11 - dy01) * tx;
        (dx_t + (dx_b - dx_t) * ty, dy_t + (dy_b - dy_t) * ty)
    }
}
