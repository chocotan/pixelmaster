use pm_ai::anatomy::{lm106, lm194};
use pm_ai::body_parser::LocalToneSemantic;

use crate::retouch::dsp::{bilinear, smoothstep};
use crate::retouch::features::{Context, MaskMode, Roi};

/// Face width and projected shoulder span are measured in source pixels.
/// The nose distances select a short or full contour for the integer bounds.
fn clavicle_side_view(lm: &[[f32; 2]], shoulder_dx: f32) -> bool {
    if lm.len() < 190 {
        return false;
    }
    let dx = |a: usize, b: usize| (lm[a][0] - lm[b][0]).abs().trunc();
    let span = dx(57, 63).max(dx(57, 70));
    let count = if f64::from(dx(63, 70) / span) > 1.3 { 165 } else { 190 };
    let (left, right) = lm[..count].iter().fold(
        (f32::INFINITY, f32::NEG_INFINITY),
        |(lo, hi), p| (lo.min(p[0]), hi.max(p[0])),
    );
    shoulder_dx.abs().trunc() < right.floor() - left.floor() + 1.0
}

impl Context {
    /// Training-aligned face ROI for dedicated facial wrinkle stages (`Flw/Ttw/Yzw/Mow/Czw/Bbw/Ljw/Zzw`).
    /// Keeps face-skin height near the ~0.77-0.80 training framing (`1.26x` base, `1.30x` when warped)
    /// instead of shrinking faces inside the wider `1.40x/1.55x` general head box.
    pub(super) fn wrinkle_head_rois(&self) -> &[Roi] {
        self.wrinkle_heads.get_or_init(|| {
            let exp = if self.warp_active { 1.30 } else { 1.26 };
            let mut rois = Vec::new();
            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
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
            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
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

    /// Dedicated non-overlapping square single-eye ROIs for `StageId::EyeDarkCircles` (`384x384` native).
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

            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
                    continue;
                }
                let mut added = false;
                if let Some(face) = usize::try_from(face_id)
                    .ok()
                    .and_then(|id| self.analysis.context.faces.get(id))
                {
                    let anchors = if let Some(lm) = face
                        .landmarks_194
                        .as_deref()
                        .filter(|p| p.len() >= lm194::BASE_142)
                    {
                        Some((
                            lm[lm194::LEFT_EYE_OUTER],
                            lm[lm194::LEFT_EYE_INNER],
                            lm[lm194::RIGHT_EYE_INNER],
                            lm[lm194::RIGHT_EYE_OUTER],
                            lm[lm194::NOSE_BRIDGE_TOP],
                            lm[lm194::NOSE_SUBNASALE],
                            lm[lm194::NOSE_TIP],
                        ))
                    } else if face.landmarks.len() == lm106::COUNT {
                        let lm = &face.landmarks;
                        Some((
                            lm[lm106::LEFT_EYE_OUTER],
                            lm[lm106::LEFT_EYE_INNER],
                            lm[lm106::RIGHT_EYE_INNER],
                            lm[lm106::RIGHT_EYE_OUTER],
                            lm[lm106::NOSE_BRIDGE_TOP],
                            lm[lm106::NOSE_SUBNASALE],
                            lm[lm106::NOSE_TIP],
                        ))
                    } else {
                        None
                    };
                    let proj = |[sx, sy]: [f32; 2]| -> Option<[f64; 2]> {
                        if !sx.is_finite() || !sy.is_finite() {
                            return None;
                        }
                        let uv = self.source_to_output([sx as f64, sy as f64])?;
                        Some([uv[0] * cw, uv[1] * ch])
                    };
                    if let Some((a_lo, a_li, a_ri, a_ro, a_bt, a_sub, a_tip)) = anchors {
                        if let (Some(p35), Some(p39), Some(p89), Some(p93), Some(p72), Some(p80)) = (
                            proj(a_lo),
                            proj(a_li),
                            proj(a_ri),
                            proj(a_ro),
                            proj(a_bt),
                            proj(a_sub),
                        ) {
                            let down_ref = proj(a_tip).unwrap_or(p80);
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
        let face_id = self.slot_faces[roi.slot];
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
        let face_id = self.slot_faces[slot];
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
        let face_id = self.slot_faces[slot];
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
            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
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
                        let r_hxs = radius as f64 * 2.0;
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

    /// Tight square mouth/teeth ROI matching `gen_tooth_repair_hd10k.py`:
    /// scans `LocalToneSemantic::Teeth` inside each slot's face bbox with a closed-mouth guard
    /// (`>= 12` proxy px, `bw >= 3, bh >= 2`), then projects `side = max(bw*2.4, bh*3.8, face_span*0.28)`
    /// clamped strictly inside source bounds so teeth fill ~40% of the 512² input.
    pub(super) fn mouth_teeth_rois(&self) -> &[Roi] {
        self.mouth_teeth_rois.get_or_init(|| {
            let mut rois = Vec::new();
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
            if pw == 0 || ph == 0 {
                return rois;
            }
            let (sw, sh) = (a.source_width as f64, a.source_height as f64);
            let sx = sw / pw as f64;
            let sy = sh / ph as f64;
            let warp_scale = if self.warp_active { 1.08 } else { 1.0 };
            let teeth_ch = LocalToneSemantic::Teeth as usize;

            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
                    continue;
                }
                let [fl, ft, fr, fb] = self.raw_bounds[slot][1];
                if fr <= fl || fb <= ft {
                    continue;
                }
                let (x_lo, y_lo) = (fl.min(pw), ft.min(ph));
                let (x_hi, y_hi) = (fr.min(pw), fb.min(ph));
                let (mut tl, mut tt, mut tr, mut tb) = (pw, ph, 0usize, 0usize);
                let mut count = 0usize;
                for y in y_lo..y_hi {
                    for x in x_lo..x_hi {
                        if self.slot_pixel(y * pw + x, slot)[teeth_ch] > 100 {
                            count += 1;
                            if x < tl { tl = x; }
                            if y < tt { tt = y; }
                            if x + 1 > tr { tr = x + 1; }
                            if y + 1 > tb { tb = y + 1; }
                        }
                    }
                }
                if count < 12 || tr <= tl + 2 || tb <= tt + 1 {
                    continue;
                }
                let bw = (tr - tl) as f64 * sx;
                let bh = (tb - tt) as f64 * sy;
                let cx = 0.5 * (tl + tr) as f64 * sx;
                let cy = 0.5 * (tt + tb) as f64 * sy;
                let face_span = ((fr - fl) as f64 * sx).max((fb - ft) as f64 * sy);
                let side = (bw * 2.4).max(bh * 3.8).max(face_span * 0.28) * warp_scale;
                let sq = super::projection::clamp_square_to_source(cx, cy, side, sw, sh);
                if let Some(rect) = self.project(sq, 1.0) {
                    rois.push(Roi {
                        rect,
                        slot,
                        semantic: LocalToneSemantic::Teeth as usize,
                        iris: false,
                        mode: MaskMode::TeethDilated(5),
                    });
                }
            }
            rois
        })
    }

    fn face_source_bounds(&self, slot: usize, face_id: i32) -> Option<[f64; 4]> {
        let a = &self.analysis;
        let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
        let [fl, ft, fr, fb] = self.raw_bounds[slot][1];
        if fr > fl && fb > ft && pw > 0.0 && ph > 0.0 {
            let sx = a.source_width as f64 / pw;
            let sy = a.source_height as f64 / ph;
            return Some([
                fl as f64 * sx,
                ft as f64 * sy,
                fr as f64 * sx,
                fb as f64 * sy,
            ]);
        }
        usize::try_from(face_id)
            .ok()
            .and_then(|id| a.context.faces.get(id))
            .and_then(|f| {
                let [x0, y0, x1, y1] = f.bbox;
                (x1 > x0 && y1 > y0 && f.bbox.iter().all(|v| v.is_finite()))
                    .then_some([x0 as f64, y0 as f64, x1 as f64, y1 as f64])
            })
    }

    /// Tight square mouth/lips ROI for `StageId::LipWrinkles`, matching
    /// `ml/scripts/gen_qhq_cw_hd10k.py::build_cw_sample` 1:1:
    /// locates the lips bbox from `LocalToneSemantic::Lips` (channel 8, `> 115`) inside
    /// `raw_bounds[slot][1]` (falling back to native `lm194::MOUTH` `73..107`, legacy 106-landmark
    /// `lm106::MOUTH`, or `regions.mouth`), sizes `side = (2.15 * mw).max(160.0)` (`* 1.08` when
    /// `warp_active`), clamps via `clamp_square_to_source`, and emits `MaskMode::IncludeLips`.
    /// When neither lips mask nor landmarks/regions exist, falls back to the slot's `&self.heads`.
    pub(super) fn mouth_rois(&self) -> &[Roi] {
        self.lip_heads.get_or_init(|| {
            let mut rois = Vec::new();
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
            let (sw, sh) = (a.source_width as f64, a.source_height as f64);
            let sx = if pw > 0 { sw / pw as f64 } else { 0.0 };
            let sy = if ph > 0 { sh / ph as f64 } else { 0.0 };
            let warp_scale = if self.warp_active { 1.08 } else { 1.0 };
            let lips_ch = LocalToneSemantic::Lips as usize;

            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
                    continue;
                }
                if let Some(face) = usize::try_from(face_id).ok().and_then(|id| a.context.faces.get(id)) {
                    let mouth_pts: Option<&[[f32; 2]]> = if let Some(lm) = face
                        .landmarks_194
                        .as_deref()
                        .filter(|p| p.len() >= lm194::BASE_142)
                    {
                        Some(&lm[lm194::MOUTH])
                    } else if face.landmarks.len() == lm106::COUNT {
                        Some(&face.landmarks[lm106::MOUTH])
                    } else {
                        None
                    };
                    if let Some(pts) = mouth_pts {
                        if mouth_lips_hull_coverage(self, pw, ph, sw, sh, slot, pts)
                            .is_some_and(|cov| cov < MOUTH_OCCLUSION_MIN_LIPS_COVERAGE)
                        {
                            continue;
                        }
                    }
                }

                // Tier 1: scan `LocalToneSemantic::Lips` (> 115, matching `>= 0.45`) inside face bbox.
                let mut mouth_center_w: Option<(f64, f64, f64)> = None;
                {
                    let [fl, ft, fr, fb] = self.raw_bounds[slot][1];
                    if fr > fl && fb > ft && pw > 0 && ph > 0 {
                        let (x_lo, y_lo) = (fl.min(pw), ft.min(ph));
                        let (x_hi, y_hi) = (fr.min(pw), fb.min(ph));
                        let (mut ll, mut lt, mut lr, mut lb) = (pw, ph, 0usize, 0usize);
                        let mut count = 0usize;
                        for y in y_lo..y_hi {
                            for x in x_lo..x_hi {
                                if self.slot_pixel(y * pw + x, slot)[lips_ch] > 115 {
                                    count += 1;
                                    if x < ll { ll = x; }
                                    if y < lt { lt = y; }
                                    if x + 1 > lr { lr = x + 1; }
                                    if y + 1 > lb { lb = y + 1; }
                                }
                            }
                        }
                        if count >= 4 && lr > ll && lb > lt {
                            let lx0 = ll as f64 * sx;
                            let lx1 = lr as f64 * sx;
                            let ly0 = lt as f64 * sy;
                            let ly1 = lb as f64 * sy;
                            let mw = lx1 - lx0;
                            if mw >= 4.0 && (ly1 - ly0) >= 2.0 {
                                mouth_center_w = Some((0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1), mw));
                            }
                        }
                    }
                }

                // Tier 2 / Tier 3: native `lm194::MOUTH` (`73..107`), synthetic `lm106::MOUTH` fallback, then `regions.mouth`.
                if mouth_center_w.is_none() {
                    if let Some(face) = usize::try_from(face_id)
                        .ok()
                        .and_then(|id| a.context.faces.get(id))
                    {
                        let mouth_pts: Option<&[[f32; 2]]> = if let Some(lm) = face
                            .landmarks_194
                            .as_deref()
                            .filter(|p| p.len() >= lm194::BASE_142)
                        {
                            Some(&lm[lm194::MOUTH])
                        } else if face.landmarks.len() == lm106::COUNT {
                            Some(&face.landmarks[lm106::MOUTH])
                        } else {
                            None
                        };
                        if let Some(pts) = mouth_pts {
                            if pts.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
                                let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
                                let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                                for &[px, py] in pts {
                                    x0 = x0.min(px as f64);
                                    y0 = y0.min(py as f64);
                                    x1 = x1.max(px as f64);
                                    y1 = y1.max(py as f64);
                                }
                                let mw = x1 - x0;
                                if mw >= 4.0 && (y1 - y0) >= 2.0 {
                                    mouth_center_w = Some((0.5 * (x0 + x1), 0.5 * (y0 + y1), mw));
                                }
                            }
                        }
                        if mouth_center_w.is_none() {
                            if let Some(regions) = face.regions {
                                let [mcx, mcy, mrx, mry] = regions.mouth;
                                if regions.mouth.iter().all(|v| v.is_finite())
                                    && mrx > 0.0
                                    && mry > 0.0
                                {
                                    // `derive_regions` sets `rx = mor * 1.25` -> full width `2 * mor = 1.6 * rx`.
                                    mouth_center_w = Some((mcx as f64, mcy as f64, mrx as f64 * 1.6));
                                }
                            }
                        }
                    }
                }

                if let Some((cx, cy, mw)) = mouth_center_w {
                    if sw > 0.0 && sh > 0.0 {
                        let side = (2.15 * mw).max(160.0) * warp_scale;
                        let sq = super::projection::clamp_square_to_source(cx, cy, side, sw, sh);
                        if let Some(rect) = self.project(sq, 1.0) {
                            rois.push(Roi {
                                rect,
                                slot,
                                semantic: LocalToneSemantic::FaceSkin as usize,
                                iris: false,
                                mode: MaskMode::IncludeLips,
                            });
                        }
                    }
                } else if let Some(head) = self.heads.iter().find(|r| r.slot == slot) {
                    rois.push(Roi {
                        semantic: LocalToneSemantic::FaceSkin as usize,
                        mode: MaskMode::IncludeLips,
                        ..*head
                    });
                }
            }
            rois
        })
    }

    /// The 768px network uses the owned shoulder crop from
    /// `body_chest_online_lib::extract_task_crop`. Retain its face-anchored
    /// fallback for unreliable shoulder points and require 2% exposed torso.
    pub(super) fn clavicle_rois_v2(&self) -> &[Roi] {
        self.clavicles.get_or_init(|| {
            let mut rois = Vec::new();
            let a = &self.analysis;
            let (sw, sh) = (a.source_width as f64, a.source_height as f64);
            if sw <= 0.0 || sh <= 0.0 {
                return rois;
            }
            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
                    continue;
                }
                let Some(face) = a.context.faces.get(face_id as usize) else { continue };
                let Some(pose) = self.pose_for_slot(slot, face_id) else { continue };
                let [fl, ft, fr, fb] = face.bbox;
                let face_src = if fr > fl && fb > ft && face.bbox.iter().all(|x| x.is_finite()) {
                    Some(face.bbox.map(f64::from))
                } else {
                    self.face_source_bounds(slot, face_id)
                };
                let (left, right) = (pose.keypoints[5], pose.keypoints[6]);
                let shoulders = [left, right].iter().all(|p| {
                    p[2] >= 0.30 && p.iter().all(|c| c.is_finite())
                });
                let dx = left[0] - right[0];
                if shoulders && face.landmarks_194.as_deref().is_some_and(|lm| {
                    clavicle_side_view(lm, dx)
                }) {
                    continue;
                }
                let span = f64::from(dx).hypot(f64::from(left[1] - right[1]));
                let (cx, cy, side) = if shoulders && span >= 40.0 {
                    let face_max = face_src.map_or(0.0, |[l, t, r, b]| (r - l).max(b - t));
                    (
                        0.5 * (f64::from(left[0]) + f64::from(right[0])),
                        0.5 * (f64::from(left[1]) + f64::from(right[1])) + 0.08 * span,
                        (span * 1.15).max(face_max * 2.0),
                    )
                } else if let Some([l, t, r, b]) = face_src {
                    let side = (r - l).max(b - t).max(1.0) * 2.2;
                    (0.5 * (l + r), (b - (b - t) * 0.15).max(0.0) + side * 0.5, side)
                } else {
                    continue;
                };
                let sq = super::projection::clamp_square_to_source(cx, cy, side, sw, sh);
                if self.clavicle_exposure(slot, sq) < 0.02 {
                    continue;
                }
                if let Some(rect) = self.project(sq, 1.0) {
                    rois.push(Roi {
                        rect,
                        slot,
                        semantic: LocalToneSemantic::BodySkin as usize,
                        iris: false,
                        mode: MaskMode::ClavicleChest,
                    });
                }
            }
            rois
        })
    }

    /// Dedicated square neck-centered ROI for `StageId::NeckWrinkles`, matching
    /// `ml/scripts/gen_jw_hd10k.py::compute_neck_roi_rect` 1:1:
    /// scans `LocalToneSemantic::NeckSkin` (`> 12`) in `local_tone_bank` for `slot`;
    /// when valid (`nw >= 16` and `nh >= 16` in source px), centers on the neck bbox with
    /// `side = max(nw*1.55, nh*1.75, face_span*0.80)`; otherwise falls back to
    /// `(0.5*(fx0+fx1), fy1 + 0.28*fh, face_span)` clamped via `clamp_square_to_source`.
    /// When neither neck nor face bounds exist, falls back to the slot's `full_heads` entry.
    pub(super) fn neck_rois(&self) -> &[Roi] {
        self.neck_heads.get_or_init(|| {
            let mut rois = Vec::new();
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
            let (sw, sh) = (a.source_width as f64, a.source_height as f64);
            let sx = if pw > 0 { sw / pw as f64 } else { 0.0 };
            let sy = if ph > 0 { sh / ph as f64 } else { 0.0 };
            let neck_ch = LocalToneSemantic::NeckSkin as usize;

            for slot in 0..self.slot_count() {
                let face_id = self.slot_faces[slot];
                if !self.face_selected(face_id) {
                    continue;
                }
                let face_src = self.face_source_bounds(slot, face_id);
                let face_span = face_src
                    .map_or(0.0, |[fx0, fy0, fx1, fy1]| (fx1 - fx0).max(fy1 - fy0).max(1.0));

                let mut neck_bbox: Option<[f64; 4]> = None;
                {
                    let [l, t, r, b] = self.slots[slot].rect;
                    if r > l && b > t {
                        let (mut nl, mut nt, mut nr, mut nb) = (pw, ph, 0usize, 0usize);
                        for y in t..b {
                            for x in l..r {
                                if self.slot_pixel(y * pw + x, slot)[neck_ch] > 12 {
                                    if x < nl { nl = x; }
                                    if y < nt { nt = y; }
                                    if x + 1 > nr { nr = x + 1; }
                                    if y + 1 > nb { nb = y + 1; }
                                }
                            }
                        }
                        if nr > nl && nb > nt {
                            let nx0 = nl as f64 * sx;
                            let ny0 = nt as f64 * sy;
                            let nx1 = nr as f64 * sx;
                            let ny1 = nb as f64 * sy;
                            if (nx1 - nx0) >= 16.0 && (ny1 - ny0) >= 16.0 {
                                neck_bbox = Some([nx0, ny0, nx1, ny1]);
                            }
                        }
                    }
                }

                let sq_opt = if let Some([nx0, ny0, nx1, ny1]) = neck_bbox {
                    let nw = nx1 - nx0;
                    let nh = ny1 - ny0;
                    let cx = 0.5 * (nx0 + nx1);
                    let cy = 0.5 * (ny0 + ny1);
                    let side = (nw * 1.55).max(nh * 1.75).max(face_span * 0.80);
                    (sw > 0.0 && sh > 0.0)
                        .then(|| super::projection::clamp_square_to_source(cx, cy, side, sw, sh))
                } else if let Some([fx0, fy0, fx1, fy1]) = face_src {
                    let fh = (fy1 - fy0).max(1.0);
                    let cx = 0.5 * (fx0 + fx1);
                    let cy = fy1 + 0.28 * fh;
                    let side = face_span;
                    (sw > 0.0 && sh > 0.0)
                        .then(|| super::projection::clamp_square_to_source(cx, cy, side, sw, sh))
                } else {
                    None
                };

                if let Some(sq) = sq_opt {
                    if let Some(rect) = self.project(sq, 1.0) {
                        rois.push(Roi {
                            rect,
                            slot,
                            semantic: LocalToneSemantic::NeckSkin as usize,
                            iris: false,
                            mode: MaskMode::NeckSkinClean,
                        });
                    }
                } else if let Some(fh_roi) = self.full_heads.iter().find(|r| r.slot == slot) {
                    rois.push(Roi {
                        semantic: LocalToneSemantic::NeckSkin as usize,
                        mode: MaskMode::NeckSkinClean,
                        ..*fh_roi
                    });
                }
            }
            rois
        })
    }
}

/// Compute `(sclera_gate, iris_core_preserve)` for `StageId::EyeRedness` (`MaskMode::EyeSclera`):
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

const MOUTH_OCCLUSION_MIN_LIPS_COVERAGE: f32 = 0.10;

#[inline]
fn cross_2d(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

pub(in crate::retouch::features) fn convex_hull_2d(pts: &[[f32; 2]]) -> Option<Vec<[f64; 2]>> {
    if pts.len() < 3 || !pts.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return None;
    }
    let mut sorted: Vec<[f64; 2]> = pts.iter().map(|&[x, y]| [x as f64, y as f64]).collect();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    sorted.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if sorted.len() < 3 {
        return None;
    }
    let mut lower: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && cross_2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross_2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    (lower.len() >= 3).then_some(lower)
}

#[inline]
pub(in crate::retouch::features) fn point_in_convex_polygon(pt: [f64; 2], hull: &[[f64; 2]]) -> bool {
    let n = hull.len();
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        if cross_2d(a, b, pt) < -1e-6 {
            return false;
        }
    }
    true
}

/// Lightweight mouth occlusion gate: computes mean `Lips` semantic coverage inside the
/// mouth landmark convex hull in source coordinates. Returns `None` if geometry is degenerate.
fn mouth_lips_hull_coverage(
    context: &Context,
    pw: usize,
    ph: usize,
    sw: f64,
    sh: f64,
    slot: usize,
    mouth_pts: &[[f32; 2]],
) -> Option<f32> {
    if pw == 0 || ph == 0 || sw <= 0.0 || sh <= 0.0 {
        return None;
    }
    let hull = convex_hull_2d(mouth_pts)?;
    let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
    let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &[x, y] in &hull {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let x0 = x0.clamp(0.0, sw);
    let y0 = y0.clamp(0.0, sh);
    let x1 = x1.clamp(0.0, sw);
    let y1 = y1.clamp(0.0, sh);
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < 2.0 || bh < 1.0 {
        return None;
    }
    let gx = (bw.ceil() as usize).clamp(16, 48);
    let gy = (bh.ceil() as usize).clamp(16, 48);
    let pw_over_sw = pw as f64 / sw;
    let ph_over_sh = ph as f64 / sh;
    let mut inside = 0usize;
    let mut lips_sum = 0.0f64;
    for iy in 0..gy {
        let cy = y0 + (iy as f64 + 0.5) * bh / gy as f64;
        let my = cy * ph_over_sh - 0.5;
        for ix in 0..gx {
            let cx = x0 + (ix as f64 + 0.5) * bw / gx as f64;
            if !point_in_convex_polygon([cx, cy], &hull) {
                continue;
            }
            inside += 1;
            let mx = cx * pw_over_sw - 0.5;
            let v = bilinear(mx, my, pw, ph, |px, py| {
                context.slot_pixel(py * pw + px, slot)[LocalToneSemantic::Lips as usize] as f32 / 255.0
            });
            lips_sum += v as f64;
        }
    }
    (inside > 0).then(|| (lips_sum / inside as f64) as f32)
}
