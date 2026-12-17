use pm_ai::body_parser::{LocalToneSemantic, LOCAL_TONE_PERSON_SLOTS};

use crate::retouch::dsp::smoothstep;
use crate::retouch::features::{Context, MaskMode, Roi};

impl Context {
    /// Training-aligned face ROI for dedicated facial wrinkle stages (`Flw/Ttw/Yzw/Mow/Czw/Bbw/Ljw/Zzw`).
    /// Keeps face-skin height near the ~0.77-0.80 training framing (`1.26x` base, `1.30x` when warped)
    /// instead of shrinking faces inside the wider `1.40x/1.55x` general head box.
    pub(super) fn wrinkle_head_rois(&self) -> &[Roi] {
        self.wrinkle_heads.get_or_init(|| {
            let exp = if self.warp_active { 1.30 } else { 1.26 };
            let mut rois = Vec::new();
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                if let Some(rect) = self.project_raw_bound(slot, 1, exp) {
                    rois.push(Roi {
                        rect,
                        slot,
                        semantic: LocalToneSemantic::FaceSkin as usize,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            }
            rois
        })
    }

    pub(super) fn sxb_rois(&self) -> &[Roi] {
        self.sxb_heads.get_or_init(|| {
            let mut rois = Vec::new();
            let sxb_exp = if self.warp_active { 1.52 } else { 1.42 };
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                let [l, t, r, b] = self.raw_bounds[slot][1];
                if r > l && b > t {
                    let a = &self.analysis;
                    let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
                    let sl = l as f64 * a.source_width as f64 / pw;
                    let st = t as f64 * a.source_height as f64 / ph;
                    let sr = r as f64 * a.source_width as f64 / pw;
                    let sb = b as f64 * a.source_height as f64 / ph;
                    let shift_y = (sb - st) * 0.12;
                    if let Some(rect) = self.project([sl, st + shift_y, sr, sb + shift_y], sxb_exp)
                    {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: LocalToneSemantic::AllSkin as usize,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
            rois
        })
    }

    pub(super) fn clavicle_rois(&self) -> &[Roi] {
        self.clavicles.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                let [l, t, r, b] = self.raw_bounds[slot][1];
                if r > l && b > t {
                    let a = &self.analysis;
                    let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
                    let sl = l as f64 * a.source_width as f64 / pw;
                    let st = t as f64 * a.source_height as f64 / ph;
                    let sr = r as f64 * a.source_width as f64 / pw;
                    let sb = b as f64 * a.source_height as f64 / ph;
                    let fw = (sr - sl).max(1.0);
                    let fh = (sb - st).max(1.0);
                    let cx = (sl + sr) * 0.5;
                    let side = fw.max(fh) * 2.2;
                    let cy0 = (sb - fh * 0.15).max(0.0);
                    if let Some(rect) =
                        self.project([cx - side * 0.5, cy0, cx + side * 0.5, cy0 + side], 1.0)
                    {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: LocalToneSemantic::BodySkin as usize,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
            rois
        })
    }

    /// Dedicated non-overlapping square single-eye ROIs for `StageId::Hyq` (`384x384` native).
    /// Splits left/right eyes strictly along the nose-bridge midline (`left.r <= right.l` for
    /// upright/tilted faces, or `top.b <= bottom.t` for sideways faces) so each eye receives ~3x
    /// higher resolution than a full-head 512px crop while staying strictly disjoint for the
    /// `Gpu512` fast path. Falls back to the slot's head box when 106 landmarks are absent.
    pub(super) fn undereye_rois(&self) -> &[Roi] {
        self.undereye_rois.get_or_init(|| {
            let mut rois = Vec::new();
            let cw = self.canvas.0 as f64;
            let ch = self.canvas.1 as f64;
            let w_i = self.canvas.0 as i64;
            let h_i = self.canvas.1 as i64;
            let head_exp = if self.warp_active { 1.55 } else { 1.4 };

            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                let mut added = false;
                if let Some(face) = usize::try_from(face_id)
                    .ok()
                    .and_then(|id| self.analysis.context.faces.get(id))
                    .filter(|f| f.landmarks.len() == 106)
                {
                    let proj = |idx: usize| -> Option<[f64; 2]> {
                        let [sx, sy] = face.landmarks[idx];
                        if !sx.is_finite() || !sy.is_finite() {
                            return None;
                        }
                        let uv = self.source_to_output([sx as f64, sy as f64])?;
                        Some([uv[0] * cw, uv[1] * ch])
                    };
                    if let (Some(p35), Some(p39), Some(p89), Some(p93), Some(p72), Some(p80)) =
                        (proj(35), proj(39), proj(89), proj(93), proj(72), proj(80))
                    {
                        let down_ref = proj(86).unwrap_or(p80);
                        let el_mid = [0.5 * (p35[0] + p39[0]), 0.5 * (p35[1] + p39[1])];
                        let er_mid = [0.5 * (p89[0] + p93[0]), 0.5 * (p89[1] + p93[1])];
                        let ew_l = (p39[0] - p35[0]).hypot(p39[1] - p35[1]);
                        let ew_r = (p93[0] - p89[0]).hypot(p93[1] - p89[1]);
                        let dx = er_mid[0] - el_mid[0];
                        let dy = er_mid[1] - el_mid[1];
                        let ie = dx.hypot(dy);
                        if ie.is_finite() && ie >= 10.0 && ew_l.min(ew_r) >= 3.0 {
                            let eye_ctr = [
                                0.5 * (el_mid[0] + er_mid[0]),
                                0.5 * (el_mid[1] + er_mid[1]),
                            ];
                            let mut dn = [-dy / ie, dx / ie];
                            if dn[0] * (down_ref[0] - eye_ctr[0])
                                + dn[1] * (down_ref[1] - eye_ctr[1])
                                < 0.0
                            {
                                dn = [-dn[0], -dn[1]];
                            }
                            let min_side: i64 = 16;
                            let base_side = (ie.max(2.20 * ew_l.max(ew_r)).round() as i64)
                                .clamp(min_side, w_i.min(h_i).max(min_side));
                            let mut push_rect = |l: i64, t: i64, r: i64, b: i64| {
                                if r > l && b > t && l >= 0 && t >= 0 && r <= w_i && b <= h_i {
                                    rois.push(Roi {
                                        rect: [l as u32, t as u32, r as u32, b as u32],
                                        slot,
                                        semantic: LocalToneSemantic::FaceSkin as usize,
                                        iris: false,
                                        mode: MaskMode::Standard,
                                    });
                                    added = true;
                                }
                            };
                            if dx.abs() >= dy.abs() {
                                let (p0, p1) = if el_mid[0] <= er_mid[0] {
                                    (el_mid, er_mid)
                                } else {
                                    (er_mid, el_mid)
                                };
                                let raw_mid = 0.5 * (p72[0] + p80[0]);
                                let lo_c = p0[0] + 0.15 * ie;
                                let hi_c = p1[0] - 0.15 * ie;
                                let mid_f = if hi_c > lo_c {
                                    raw_mid.clamp(lo_c, hi_c)
                                } else {
                                    0.5 * (p0[0] + p1[0])
                                };
                                if w_i >= min_side * 2 {
                                    let mid_x =
                                        (mid_f.floor() as i64).clamp(min_side, w_i - min_side);
                                    let side0 = base_side.min(mid_x).min(h_i);
                                    if side0 >= min_side {
                                        let c0y = p0[1] + 0.22 * ie * dn[1];
                                        let top0 = ((c0y - 0.5 * side0 as f64).round() as i64)
                                            .clamp(0, h_i - side0);
                                        push_rect(mid_x - side0, top0, mid_x, top0 + side0);
                                    }
                                    let side1 = base_side.min(w_i - mid_x).min(h_i);
                                    if side1 >= min_side {
                                        let c1y = p1[1] + 0.22 * ie * dn[1];
                                        let top1 = ((c1y - 0.5 * side1 as f64).round() as i64)
                                            .clamp(0, h_i - side1);
                                        push_rect(mid_x, top1, mid_x + side1, top1 + side1);
                                    }
                                }
                            } else {
                                let (p0, p1) = if el_mid[1] <= er_mid[1] {
                                    (el_mid, er_mid)
                                } else {
                                    (er_mid, el_mid)
                                };
                                let raw_mid = 0.5 * (p72[1] + p80[1]);
                                let lo_c = p0[1] + 0.15 * ie;
                                let hi_c = p1[1] - 0.15 * ie;
                                let mid_f = if hi_c > lo_c {
                                    raw_mid.clamp(lo_c, hi_c)
                                } else {
                                    0.5 * (p0[1] + p1[1])
                                };
                                if h_i >= min_side * 2 {
                                    let mid_y =
                                        (mid_f.floor() as i64).clamp(min_side, h_i - min_side);
                                    let side0 = base_side.min(mid_y).min(w_i);
                                    if side0 >= min_side {
                                        let c0x = p0[0] + 0.22 * ie * dn[0];
                                        let l0 = ((c0x - 0.5 * side0 as f64).round() as i64)
                                            .clamp(0, w_i - side0);
                                        push_rect(l0, mid_y - side0, l0 + side0, mid_y);
                                    }
                                    let side1 = base_side.min(h_i - mid_y).min(w_i);
                                    if side1 >= min_side {
                                        let c1x = p1[0] + 0.22 * ie * dn[0];
                                        let l1 = ((c1x - 0.5 * side1 as f64).round() as i64)
                                            .clamp(0, w_i - side1);
                                        push_rect(l1, mid_y, l1 + side1, mid_y + side1);
                                    }
                                }
                            }
                        }
                    }
                }
                if !added {
                    if let Some(rect) = self.project_raw_bound(slot, 1, head_exp) {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: LocalToneSemantic::FaceSkin as usize,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
            rois
        })
    }

    pub(super) fn eyelid_gen_rois(&self) -> &[Roi] {
        self.eyelid_eyes.get_or_init(|| {
            self.eyes
                .iter()
                .map(|r| Roi {
                    rect: r.rect,
                    slot: r.slot,
                    semantic: LocalToneSemantic::FaceSkin as usize,
                    iris: false,
                    mode: MaskMode::EyelidCrease,
                })
                .collect()
        })
    }

    /// True when a single-eye ROI corresponds to viewer-right eye (needs canonical horizontal flip
    /// into left-eye orientation for `eyelid_gen.onnx`, then unflip of predicted delta).
    pub(crate) fn is_viewer_right_eye(&self, roi: Roi) -> bool {
        let face_id = self.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
        let Some(regions) = usize::try_from(face_id)
            .ok()
            .and_then(|id| self.analysis.context.faces.get(id))
            .and_then(|f| f.regions)
        else {
            return false;
        };
        if regions.eye_l[2] <= 0.0 || regions.eye_r[2] <= 0.0 {
            return false;
        }
        let Some(el_uv) = self.source_to_output([regions.eye_l[0] as f64, regions.eye_l[1] as f64])
        else {
            return false;
        };
        let Some(er_uv) = self.source_to_output([regions.eye_r[0] as f64, regions.eye_r[1] as f64])
        else {
            return false;
        };
        let cw = self.canvas.0.max(1) as f64;
        let ch = self.canvas.1.max(1) as f64;
        let el = [el_uv[0] * cw, el_uv[1] * ch];
        let er = [er_uv[0] * cw, er_uv[1] * ch];
        let axis = self.eye_axis_in_output(roi.slot);
        let ex = [axis[0] as f64, axis[1] as f64];
        let mid = [0.5 * (el[0] + er[0]), 0.5 * (el[1] + er[1])];
        let rcx = 0.5 * (roi.rect[0] + roi.rect[2]) as f64;
        let rcy = 0.5 * (roi.rect[1] + roi.rect[3]) as f64;
        (rcx - mid[0]) * ex[0] + (rcy - mid[1]) * ex[1] > 0.0
    }

    /// Face eye-axis unit vector `(cos, sin)` in output canvas space oriented so that
    /// `ey = (-sin, cos)` always points anatomically downward (eyes -> nose/mouth/chin),
    /// even for 180-degree rotated or mirrored faces.
    pub(crate) fn eye_axis_in_output(&self, slot: usize) -> [f32; 2] {
        let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
        let Some(face) = usize::try_from(face_id)
            .ok()
            .and_then(|id| self.analysis.context.faces.get(id))
        else {
            return [1.0, 0.0];
        };
        let Some(regions) = face.regions else {
            return [1.0, 0.0];
        };
        if regions.eye_l[2] <= 0.0 || regions.eye_r[2] <= 0.0 {
            return [1.0, 0.0];
        }
        let (Some(el_uv), Some(er_uv)) = (
            self.source_to_output([regions.eye_l[0] as f64, regions.eye_l[1] as f64]),
            self.source_to_output([regions.eye_r[0] as f64, regions.eye_r[1] as f64]),
        ) else {
            return [1.0, 0.0];
        };
        let cw = self.canvas.0.max(1) as f64;
        let ch = self.canvas.1.max(1) as f64;
        let el = [el_uv[0] * cw, el_uv[1] * ch];
        let er = [er_uv[0] * cw, er_uv[1] * ch];
        let mut dx = er[0] - el[0];
        let mut dy = er[1] - el[1];
        let n = dx.hypot(dy);
        if n < 2.0 {
            return [1.0, 0.0];
        }
        dx /= n;
        dy /= n;
        // Determine anatomical downward vector using mouth (preferred) or nose keypoint (kps[2]).
        let mid = [0.5 * (el[0] + er[0]), 0.5 * (el[1] + er[1])];
        let lower_src = if regions.mouth[2] > 0.0 && regions.mouth[3] > 0.0 {
            Some([regions.mouth[0] as f64, regions.mouth[1] as f64])
        } else if face.kps[2][0].is_finite()
            && face.kps[2][1].is_finite()
            && (face.kps[2][0] != 0.0 || face.kps[2][1] != 0.0)
        {
            Some([face.kps[2][0] as f64, face.kps[2][1] as f64])
        } else {
            None
        };
        if let Some(lower_uv) = lower_src.and_then(|pt| self.source_to_output(pt)) {
            let down = [lower_uv[0] * cw - mid[0], lower_uv[1] * ch - mid[1]];
            let ey_cand = [-dy, dx];
            if ey_cand[0] * down[0] + ey_cand[1] * down[1] < 0.0 {
                dx = -dx;
                dy = -dy;
            }
        } else if dx < 0.0 {
            dx = -dx;
            dy = -dy;
        }
        [dx as f32, dy as f32]
    }

    /// Projected `[cx, cy, radius]` eye centers in output canvas pixel coordinates for `slot`,
    /// used to locate dark pupil/iris cores even when iris semantic probability is low.
    pub(crate) fn eye_centers_in_output(&self, slot: usize) -> Vec<[f64; 3]> {
        let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
        let Some(regions) = usize::try_from(face_id)
            .ok()
            .and_then(|id| self.analysis.context.faces.get(id))
            .and_then(|f| f.regions)
        else {
            return Vec::new();
        };
        let cw = self.canvas.0.max(1) as f64;
        let ch = self.canvas.1.max(1) as f64;
        let scale = (cw / self.analysis.source_width.max(1) as f64)
            .min(ch / self.analysis.source_height.max(1) as f64);
        let mut out = Vec::with_capacity(2);
        for [ex, ey, er] in [regions.eye_l, regions.eye_r] {
            if er > 0.5 {
                if let Some(uv) = self.source_to_output([ex as f64, ey as f64]) {
                    out.push([uv[0] * cw, uv[1] * ch, (er as f64 * scale).max(2.0)]);
                }
            }
        }
        out
    }

    pub(super) fn eye_hxs_rois(&self) -> &[Roi] {
        self.eye_hxs_rois.get_or_init(|| {
            let mut rois = Vec::new();
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let face_id = self.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
                if self.active_face.is_some_and(|id| id != face_id) {
                    continue;
                }
                if let Some(regions) = usize::try_from(face_id)
                    .ok()
                    .and_then(|id| self.analysis.context.faces.get(id))
                    .and_then(|f| f.regions)
                {
                    for [cx, cy, radius] in [regions.eye_l, regions.eye_r] {
                        if radius <= 0.0 {
                            continue;
                        }
                        let r_hxs = radius as f64 * 2.6;
                        if let Some(rect) = self.project(
                            [
                                cx as f64 + 0.5 - r_hxs,
                                cy as f64 + 0.5 - r_hxs,
                                cx as f64 + 0.5 + r_hxs,
                                cy as f64 + 0.5 + r_hxs,
                            ],
                            1.0,
                        ) {
                            rois.push(Roi {
                                rect,
                                slot,
                                semantic: LocalToneSemantic::EyeWhite as usize,
                                iris: true,
                                mode: MaskMode::EyeSclera,
                            });
                        }
                    }
                }
            }
            rois
        })
    }
}

/// Compute `(sclera_gate, iris_core_preserve)` for `StageId::EyeHxs` (`MaskMode::EyeSclera`):
/// - `iris_core_preserve`: `1.0` inside inner iris radius, sharp-but-smooth single transition
///   across the iris margin (`0.45..0.70`), and exact `0.0` on sclera outside the margin.
/// - `sclera_gate`: clean visible sclera coverage inside the eye fissure (`EyeWhite = 15`),
///   excluding lashes/eyelid skin/brows/background and `iris_core_preserve`.
#[inline]
pub(in crate::retouch::features) fn eye_sclera_and_iris_core(
    eye_w: f32,
    iris: f32,
    excl: f32,
) -> (f32, f32) {
    let iris_core = smoothstep(0.45, 0.70, iris);
    let sclera_boost = smoothstep(0.10, 0.42, eye_w);
    let non_lid_keep = 1.0 - smoothstep(0.45, 0.78, excl - eye_w * 0.35);
    let raw_gate = (sclera_boost * non_lid_keep * (1.0 - iris_core)).clamp(0.0, 1.0);
    let sclera_gate = if raw_gate < (1.0 / 255.0) { 0.0 } else { raw_gate };
    (sclera_gate, iris_core)
}
