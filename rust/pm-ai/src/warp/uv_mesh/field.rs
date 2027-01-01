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
use crate::anatomy::lm194;
use crate::warp::dense::{FaceProtection, SemanticWarpGuard};
use crate::warp::{split_strength_pair, FaceFrame, LiquifyParams};
use crate::Face;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

mod lift;

type Slot = (AtlasSlot, f32, PartMode);
type SlotList = Vec<Slot>;

// Displacement conversion used by the PMUV vertex scales, independent of
// the 280 × 280 texture size. Preserve the rotation's FP32 product order.
const UV_DISPLACEMENT_SCALE_XY: [f32; 2] = [1000., 1500.];

#[derive(Clone, Copy)]
enum GuardMode {
    /// Slots 0..=13 share one UV field with teeth, glasses and hand protection.
    FaceShape,
    /// Mouth contour (`mouth_m`): keep within face + attenuate teeth distortion.
    Mouth,
}

/// FaceLift projects the accumulated jaw field before applying protection.
/// Other slots protect the last covering triangle at rasterization time.
#[derive(Clone, Copy)]
enum RasterPass<'a> {
    RawLift,
    Projected(GuardMode, Option<&'a SemanticWarpGuard>),
}

#[derive(Clone, Copy)]
struct UvRaster<'a> {
    atlas: &'a FaceUvAtlas,
    live_field: &'a [[f32; 2]; NUM_VERTS],
    vertex_scales: &'a [[f32; 2]; NUM_VERTS],
    rotation: (f32, f32),
    grid_scale: (f32, f32),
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

impl UvTri {
    #[inline]
    fn weights(&self, px: f32, py: f32) -> Option<[f32; 3]> {
        let [p0, p1, p2] = self.p;
        let w0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) * self.inv_det;
        if w0 < -1e-5 {
            return None;
        }
        let w1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) * self.inv_det;
        let w2 = 1.0 - w0 - w1;
        (w1 >= -1e-5 && w2 >= -1e-5).then_some([w0, w1, w2])
    }

    #[inline]
    fn sample(
        &self,
        canvas: &[[f32; 2]; CANVAS_N * CANVAS_N],
        [a, b, c]: [f32; 3],
        (sin, cos): (f32, f32),
        include_zero: bool,
    ) -> Option<[f32; 2]> {
        let interp = |p: &[[f32; 2]; 3], i: usize| a * p[0][i] + b * p[1][i] + c * p[2][i];
        let q = sample_canvas_bilinear(canvas, interp(&self.uv, 0), interp(&self.uv, 1));
        if !include_zero && q[0].abs() < 1e-7 && q[1].abs() < 1e-7 {
            return None;
        }
        let (x, y) = (q[0] * interp(&self.s, 0), q[1] * interp(&self.s, 1));
        let [sx, sy] = UV_DISPLACEMENT_SCALE_XY;
        Some([cos * sx * x - sin * sy * y, sin * sx * x + cos * sy * y])
    }
}

struct CheekContact {
    center: [f32; 2],
    shift: [f32; 2],
    strength: f32,
}

// An object in front of the neck can be labelled as neck again below its top
// edge. Track only confirmed jaw contacts, in the same frame as the shape field.
// The measurement band spans the central 23% of face width on either side.
fn chin_contacts(
    guard: &SemanticWarpGuard,
    [cx, cy]: [f32; 2],
    width: f32,
    (sin, cos): (f32, f32),
) -> Vec<[f32; 2]> {
    let mut rim = Vec::new();
    for column in -9..=9 {
        let x = column as f32 * 0.025;
        for row in -2..=9 {
            let y = row as f32 * 0.025;
            let u = cx + (cos * x - sin * y) * width;
            let v = cy + (sin * x + cos * y) * width;
            if guard.jaw_keep_at(u, v) == 0.0 && guard.pure_bg_at(u, v) > 0.25 {
                rim.push([x, y]);
                break;
            }
        }
    }
    rim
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
    shape: SlotList,
    face_slim: SlotList,
    mouth: SlotList,
}

impl ActiveSlots {
    fn is_empty(&self) -> bool {
        self.shape.is_empty() && self.face_slim.is_empty() && self.mouth.is_empty()
    }
}

fn collect_active_slots(p: &LiquifyParams) -> ActiveSlots {
    let (v_l, v_r) = split_strength_pair(p.v_face, p.v_face_left, p.v_face_right);
    let (slim_l, slim_r) = face_slim_strengths(p);
    let ct = (p.chin_tuck / 100.0).clamp(-1.0, 1.0);
    let sf = (p.short_face / 100.0).clamp(-1.0, 1.0);
    let ph = (p.philtrum / 100.0).clamp(-1.0, 1.0);
    let mf = (p.mid_face / 100.0).clamp(-1.0, 1.0);
    let lf = (p.lower_face / 100.0).clamp(-1.0, 1.0);
    let mm = (p.mouth_m / 100.0).clamp(0.0, 1.0);

    let mut slots = ActiveSlots::default();
    push_signed_slot(&mut slots.shape, v_l, AtlasSlot::VFaceLeftPos, AtlasSlot::VFaceLeftNeg);
    push_signed_slot(&mut slots.shape, v_r, AtlasSlot::VFaceRightPos, AtlasSlot::VFaceRightNeg);
    // Sliders 234..=237 select the negative grid for positive input (downward motion).
    push_signed_slot(&mut slots.shape, ph, AtlasSlot::PhiltrumNeg, AtlasSlot::PhiltrumPos);
    push_signed_slot(&mut slots.shape, mf, AtlasSlot::MidFaceNeg, AtlasSlot::MidFacePos);
    push_signed_slot(&mut slots.shape, lf, AtlasSlot::LowerFaceNeg, AtlasSlot::LowerFacePos);
    push_signed_slot(&mut slots.shape, ct, AtlasSlot::ChinTuckNeg, AtlasSlot::ChinTuckPos);
    push_signed_slot(&mut slots.shape, sf, AtlasSlot::ShortFacePos, AtlasSlot::ShortFaceNeg);

    if slim_l.abs() > 1e-4 {
        slots.face_slim.push((AtlasSlot::FaceLift, slim_l, PartMode::LeftHalf));
    }
    if slim_r.abs() > 1e-4 {
        slots.face_slim.push((AtlasSlot::FaceLift, slim_r, PartMode::RightHalf));
    }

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

/// A weak detection on another subject's hair can have high person coverage but no facial features.
fn face_foreground_gain(
    pts194: &Points194,
    score: f32,
    guard: Option<&SemanticWarpGuard>,
    fscale_x: f32,
    fscale_y: f32,
) -> f32 {
    let Some(g) = guard else {
        return 1.0;
    };
    let mut sum = 0.0;
    let mut organs = 0.0;
    for (i, pt) in pts194[..lm194::OUTER_CONTOUR.end].iter().enumerate() {
        let fx = (pt[0] + 0.5) * fscale_x - 0.5;
        let fy = (pt[1] + 0.5) * fscale_y - 0.5;
        sum += g.face_fg_at(fx, fy);
        if score < 0.65 && (i < lm194::NOSE.start || lm194::MOUTH.contains(&i)) {
            organs += g.organ_lock_at(fx, fy);
        }
    }
    let mean_fg = sum / lm194::OUTER_CONTOUR.end as f32;
    let support = organs / (lm194::NOSE.start + lm194::MOUTH.len()) as f32;
    let confidence = ((score - 0.55) / 0.10).max((support - 0.025) / 0.075);
    let t = ((mean_fg - 0.20) / (0.32 - 0.20)).min(confidence).clamp(0.0, 1.0);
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
    pub(in crate::warp) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        protection: Option<FaceProtection<'_>>,
        neighbors: &[Points194],
        sw: f32,
        sh: f32,
        fw: usize,
        fh: usize,
    ) -> Option<Self> {
        let guard = protection.map(|view| view.semantic);
        let pts194_raw = resolve_194_points(face, Some(frame))?;
        let mut slots = collect_active_slots(p);
        if slots.is_empty() {
            return None;
        }
        let has_face_lift = !slots.face_slim.is_empty();

        let atlas = FaceUvAtlas::global();
        let pts194_pp = preprocess_194(&pts194_raw);

        // Prefer Stage-1 predicted 3D yaw when available; otherwise estimate from bilateral cheek ratio.
        let d_l = dist2(pts194_raw[LM194_NOSE_ROOT], pts194_raw[LM194_TEMPLE_L]);
        let d_r = dist2(pts194_raw[LM194_NOSE_ROOT], pts194_raw[LM194_TEMPLE_R]);
        let d_max = d_l.max(d_r).max(1e-6);
        let yaw_deg = face
            .pose_euler
            .map(|e| e[1])
            .filter(|y| y.is_finite())
            .unwrap_or_else(|| {
                let yaw_ratio = ((d_l - d_r) / (d_l + d_r).max(1.0)).clamp(-0.9, 0.9);
                yaw_ratio * 65.0
            });
        // Combine profile yaw damping with multi-face proximity attenuation.
        let yaw_damp = (0.5 + 0.5 * (d_l.min(d_r) / d_max))
            * multi_face_proximity_factor(&pts194_raw, neighbors);

        let dv = sub2(pts194_raw[LM194_TEMPLE_R], pts194_raw[LM194_TEMPLE_L]);
        let (sin_t, cos_t) = dv[1].atan2(dv[0]).sin_cos();
        let (fscale_x, fscale_y) = (fw as f32 / sw.max(1.0), fh as f32 / sh.max(1.0));
        let slim_fg_gain = face_foreground_gain(&pts194_raw, face.score, guard, fscale_x, fscale_y);

        // Per-side 3/4-profile yaw coherence for jaw slimming: keeps unobstructed frontal / studio
        // 3/4 cheeks bilaterally balanced while smoothly easing strongly turned-away far cheeks.
        let side_profile_keep = |r: f32| {
            let t = ((r - 0.06) / (0.23 - 0.06)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let (left, right) = face_slim_strengths(p);
        // The far cheek remains visible at moderate yaw. Only reduce the
        // overall target when the face approaches a profile.
        let profile = ((yaw_deg.abs() - 29.) / 12.).clamp(0.,1.);
        let visible = 1. - 0.34 * profile * profile * (3. - 2. * profile);
        let requested_sweep = (left.abs() + right.abs()) * 0.5 * visible;
        // A cheek occupying about one percent of the photo has too few
        // independent samples to estimate lost strength. Retain the native
        // UV response there, independent of the requested preview size.
        let cheek_fraction = d_l.min(d_r) / sw.max(sh).max(1.);
        let side_keep_l = side_profile_keep(d_l / d_max);
        let side_keep_r = side_profile_keep(d_r / d_max);
        for (_, strength, part) in &mut slots.face_slim {
            match part {
                PartMode::LeftHalf => *strength *= side_keep_l,
                PartMode::RightHalf => *strength *= side_keep_r,
                PartMode::Full => {}
            }
        }

        let live_526 = expand_194_to_526(&pts194_pp, false, 0.1, yaw_deg, &atlas.ring_consts);
        let scale_526 = expand_194_to_526(&pts194_raw, true, 0.1, yaw_deg, &atlas.ring_consts);
        let v_scales = atlas.compute_vertex_scales(&scale_526);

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
        let raster = UvRaster {
            atlas,
            live_field: &live_field,
            vertex_scales: &v_scales,
            rotation: (sin_t, cos_t),
            grid_scale: (fscale_x, fscale_y),
        };
        // Project only the lift contribution. Other slots must not enter
        // jaw fitting or gain estimation, even if they share the atlas.
        if has_face_lift {
            field.prepare_lift(raster, &slots.face_slim, protection, lift::LiftInput {
                points: &pts194_raw,
                attenuation: yaw_damp * slim_fg_gain,
                requested_sweep,
                cheek_fraction,
            });
        }
        for (slots, mode) in [
            (&slots.shape[..], GuardMode::FaceShape),
            (&slots.mouth[..], GuardMode::Mouth),
        ] {
            field.raster_group(raster, slots, RasterPass::Projected(mode, guard), yaw_damp);
        }
        Some(field)
    }

    fn raster_group(
        &mut self,
        raster: UvRaster<'_>,
        slots: &[Slot],
        pass: RasterPass<'_>,
        yaw_damp: f32,
    ) {
        if yaw_damp <= 1e-4 || slots.is_empty() {
            return;
        }
        let UvRaster {
            atlas,
            live_field,
            vertex_scales: v_scales,
            rotation: (sin_t, cos_t),
            grid_scale: (fscale_x, fscale_y),
        } = raster;
        let (canvas, uv_bounds) = atlas.composite_slots(slots, yaw_damp);
        let canvas_ref: &[[f32; 2]; CANVAS_N * CANVAS_N] = canvas.as_slice().try_into().unwrap();
        let mut active_tris = collect_active_tris(atlas, live_field, v_scales, uv_bounds, self.fw, self.fh);
        // Offsets add on the atlas, not on overlapping projected triangles. Visit
        // the last triangle first so each covered pixel gets one sample per group,
        // including zero samples. FaceLift keeps its own contour projection.
        let single_sample = matches!(pass, RasterPass::Projected(..));
        let protection = match pass {
            RasterPass::RawLift => None,
            RasterPass::Projected(mode, guard) => {
                active_tris.reverse();
                guard.map(|g| (mode, g))
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let (ox, oy, rw, rh) = (self.ox, self.oy, self.rw, self.rh);
        let (fw, fh) = (self.fw as f32, self.fh as f32);
        let ex = ox + rw - 1;
        let rows_per_chunk = rh.div_ceil(n_threads).max(1);
        let tris_ref = &active_tris;
        let [cx, cy] = live_field[131];
        let width = dist2(live_field[115], live_field[147]).max(1.0);
        let contacts = match protection {
            Some((GuardMode::FaceShape, g)) => chin_contacts(g, [cx, cy], width, (sin_t, cos_t)),
            _ => Vec::new(),
        };
        // A resting fingertip should translate with the V contour. Sample the
        // current shape canvas at the contacting jaw vertices, independently
        // per cheek. Vertical-only edits keep the existing hard hand pins and
        // taper to zero before reaching them.
        let mut fingers = Vec::new();
        if let Some((GuardMode::FaceShape, g)) = protection {
            let follows = slots.iter().any(|&(slot, ..)| matches!(slot,
                AtlasSlot::VFaceLeftPos | AtlasSlot::VFaceLeftNeg |
                AtlasSlot::VFaceRightPos | AtlasSlot::VFaceRightNeg
            ));
            for side in [117..130, 133..146] {
                let (mut x, mut y, mut mass) = (0., 0., 0.);
                for i in side {
                    let [u, v] = live_field[i];
                    let weight = g.lift_contact_at(u - 0.5, v - 0.5);
                    if weight == 0. {
                        continue;
                    }
                    mass += weight;
                    x += u * weight;
                    y += v * weight;
                }
                if mass > 0.01 {
                    let center = [x / mass, y / mass];
                    let mut shift = [0., 0.];
                    if follows {
                        // Find where the contact will land in this backward
                        // field. Evaluating it at the old location alone
                        // underestimates travel on a steep jaw contour.
                        for _ in 0..6 {
                            let u = center[0] - shift[0] * fscale_x;
                            let v = center[1] - shift[1] * fscale_y;
                            let Some(d) = tris_ref.iter().find_map(|tri| {
                                tri.sample(canvas_ref, tri.weights(u, v)?, (sin_t, cos_t), true)
                            }) else {
                                break;
                            };
                            for i in 0..2 {
                                shift[i] += 0.62 * (d[i] - shift[i]);
                            }
                        }
                    }
                    fingers.push(CheekContact {
                        center,
                        shift,
                        strength: mass.min(1.),
                    });
                }
            }
        }

        self.xy
            .par_chunks_mut(rows_per_chunk * rw * 2)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let y_start = oy + chunk_idx * rows_per_chunk;
                let y_end = y_start + chunk.len() / (rw * 2);
                let mut covered = single_sample.then(|| vec![false; chunk.len() / 2]);
                for tri in tris_ref {
                    if tri.max_y < y_start || tri.min_y >= y_end {
                        continue;
                    }
                    let (ry0, ry1) = (tri.min_y.max(y_start), tri.max_y.min(y_end - 1));
                    let (rx0, rx1) = (tri.min_x.max(ox), tri.max_x.min(ex));
                    if rx0 > rx1 {
                        continue;
                    }
                    for py_i in ry0..=ry1 {
                        let py = py_i as f32 + 0.5;
                        let row_off = (py_i - y_start) * rw * 2;
                        for px_i in rx0..=rx1 {
                            let px = px_i as f32 + 0.5;
                            let Some(weights) = tri.weights(px, py) else {
                                continue;
                            };
                            let dst = row_off + (px_i - ox) * 2;
                            if let Some(seen) = &mut covered {
                                if std::mem::replace(&mut seen[dst / 2], true) {
                                    continue;
                                }
                            }
                            let Some([mut dx, mut dy]) = tri.sample(
                                canvas_ref, weights, (sin_t, cos_t), !fingers.is_empty(),
                            ) else {
                                continue;
                            };
                            for finger in &fingers {
                                let [x, y] = finger.center;
                                let r2 = ((x - px) / width).powi(2) + ((y - py) / width).powi(2);
                                if r2 < 0.25 * 0.25 {
                                    let t = ((0.25 - r2.sqrt()) / 0.14).clamp(0., 1.);
                                    let w = finger.strength * t * t * (3. - 2. * t);
                                    dx += (finger.shift[0] - dx) * w;
                                    dy += (finger.shift[1] - dy) * w;
                                }
                            }
                            // USE_EG_PRESERV: apply image-UV frame edge attenuation uniformly
                            // across all UV-atlas modes (FaceShape, FaceSlim, and Mouth).
                            let edge = (px / fw - 0.5).abs().max((py / fh - 0.5).abs());
                            let keep = (2.49 - 4.98 * edge).clamp(0.0, 1.0);
                            dx *= keep;
                            dy *= keep;
                            if let Some((mode, g)) = protection {
                                let (fx, fy) = (px_i as f32, py_i as f32);
                                let dst_allow = match mode {
                                    // Preserve cheek-hugging hair & bilateral cheek-contact continuity while
                                    // strictly protecting teeth and eyeglasses.
                                    GuardMode::FaceShape => {
                                        let mut keep = 1.0;
                                        if !contacts.is_empty() {
                                            let x = ((px - cx) * cos_t + (py - cy) * sin_t) / width;
                                            let y = ((py - cy) * cos_t - (px - cx) * sin_t) / width;
                                            // Continue each contact downwards. Feather towards
                                            // exposed skin, leaving the sampling footprint fixed.
                                            let mut d2 = f32::INFINITY;
                                            for &[u, v] in &contacts {
                                                d2 = d2.min((x - u).powi(2) + (v - y).max(0.).powi(2));
                                            }
                                            let t = ((d2.sqrt() - 0.035) / 0.17).clamp(0., 1.);
                                            keep = t * t * (3. - 2. * t);
                                        }
                                        keep * (1.0 - 0.90 * g.teeth_lock_at(fx, fy))
                                            * (1.0 - 0.95 * g.glasses_lock_val_at(fx, fy))
                                    }
                                    GuardMode::Mouth => {
                                        // Fade the atlas tail between the subnasale and philtrum
                                        // midpoint. A fully covered incisor retains no offset.
                                        let axis = sub2(live_field[111], live_field[59]);
                                        let d = sub2([px, py], live_field[59]);
                                        let gap2 = axis[0] * axis[0] + axis[1] * axis[1];
                                        let a = ((axis[0] * d[0] + axis[1] * d[1])
                                            / gap2.max(1e-6)).clamp(0.0, 1.0);
                                        g.small_face_at(fx, fy)
                                            * (a * a * (3.0 - 2.0 * a))
                                            * (1.0 - g.teeth_lock_at(fx, fy))
                                            * g.hand_occ_keep_at(fx, fy)
                                    }
                                };
                                let (tx, ty) = (dx * dst_allow, dy * dst_allow);
                                let src_allow = if tx != 0.0 || ty != 0.0 {
                                    let dfx = tx * fscale_x;
                                    let dfy = ty * fscale_y;
                                    let (mx, my) = (fx + 0.5 * dfx, fy + 0.5 * dfy);
                                    let (ex_s, ey_s) = (fx + dfx, fy + dfy);
                                    match mode {
                                        GuardMode::FaceShape => {
                                            let mut src_k = 1.0 - 0.95 * g.glasses_lock_val_at(ex_s, ey_s);
                                            let hand_dst = g.hand_mask_at(fx, fy);
                                            if hand_dst > 0.05 {
                                                let bg_src = g
                                                    .pure_bg_at(mx, my)
                                                    .max(g.pure_bg_at(ex_s, ey_s));
                                                let t = ((bg_src - 0.12) / (0.52 - 0.12)).clamp(0.0, 1.0);
                                                let bg_s = t * t * (3.0 - 2.0 * t);
                                                src_k *= (1.0 - hand_dst * bg_s).clamp(0.0, 1.0);
                                            }
                                            src_k
                                        }
                                        GuardMode::Mouth => {
                                            let oral = g.teeth_lock_at(mx, my)
                                                .max(g.teeth_lock_at(ex_s, ey_s));
                                            g.hand_occ_keep_at(mx, my)
                                                .min(g.hand_occ_keep_at(ex_s, ey_s)) * (1.0 - oral)
                                        }
                                    }
                                } else {
                                    1.0
                                };
                                dx = tx * src_allow;
                                dy = ty * src_allow;
                            }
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
