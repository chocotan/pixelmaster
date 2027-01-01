use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::smoothstep;
use crate::retouch::guards::anatomy as lm_geom;
use crate::retouch::guards::{
    apply_semantic_diff_gate, face_landmarks_in_roi, HeadFrame, HeadRollBelt,
};
use pm_ai::anatomy::{lm106, lm194};
use pm_ai::body_parser::LocalToneSemantic;

/// Suppress hair strand overlap (`SEM_HAIR = 5`) inside facial wrinkle zones so
/// bangs/wisps over forehead, temples, or cheeks are never blurred by facial wrinkle removal.
fn suppress_hair_overlap(ctx: &RefineCtx<'_>, delta_512: &mut [f32]) {
    let [l, t, r, b] = ctx.rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let edge = ctx.edge;
    let inv_e = 1.0 / edge.max(1) as f64;
    let ox = (l + ctx.context.origin[0]) as f64;
    let oy = (t + ctx.context.origin[1]) as f64;
    for y in 0..edge {
        let cy = oy + (y as f64 + 0.5) * rh * inv_e;
        let row = y * edge;
        for x in 0..edge {
            let p = (row + x) * 3;
            if delta_512[p] == 0.0 && delta_512[p + 1] == 0.0 && delta_512[p + 2] == 0.0 {
                continue;
            }
            let cx = ox + (x as f64 + 0.5) * rw * inv_e;
            let hair = ctx.context.mask(cx, cy, ctx.roi.slot, 5);
            if hair > 0.08 {
                let keep = (1.0 - smoothstep(0.08, 0.55, hair)).clamp(0.0, 1.0);
                delta_512[p] *= keep;
                delta_512[p + 1] *= keep;
                delta_512[p + 2] *= keep;
            }
        }
    }
}

/// Build a smooth viewer-left (`0.0`) to viewer-right (`1.0`) side mask in ROI space
/// split along the head-roll-aware facial midline (`u = 0`, feathered over `±0.08 * inter_eye`).
fn build_head_side_mask(frame: &HeadFrame, edge: usize) -> Vec<f32> {
    let half = (frame.inter_eye * 0.08).max(4.0);
    let mut side = vec![0.5f32; edge * edge];
    for y in 0..edge {
        let py = y as f32 + 0.5;
        let row = y * edge;
        for x in 0..edge {
            let px = x as f32 + 0.5;
            let u = (px - frame.origin[0]) * frame.ex[0] + (py - frame.origin[1]) * frame.ex[1];
            side[row + x] = smoothstep(-half, half, u);
        }
    }
    side
}

/// Smooth curved anatomical protection shield for the nose bridge,
/// nose tip, columella/subnasale, bilateral nostril openings, and central philtrum.
///
/// Stays strictly inward of the outer alar wings with a wide
/// `>= 0.14 * inter_eye` cubic feather so the upper nasolabial crease origin directly
/// outside the alar groove is preserved at `>= 0.85..1.0` without sharp vertical walls.
struct NasolabialNoseShield {
    ie: f32,
    u_rad: f32,
    v_rad: f32,
    u_lo: f32,
    v_lo: f32,
    u_tip: f32,
    v_tip: f32,
    u_sub: f32,
    v_sub: f32,
    v_sub_bot: f32,
    u_wl: f32,
    u_wr: f32,
    nl: NostrilShield,
    nr: NostrilShield,
    u_ul: f32,
    v_ph_bot: f32,
    u_ml: f32,
    u_mr: f32,
}

struct NostrilShield {
    uc: f32,
    vc: f32,
    out_rx: f32,
    in_rx: f32,
    ry: f32,
    is_left: bool,
}

impl NostrilShield {
    #[inline]
    fn new(
        u_outer: f32,
        v_outer: f32,
        u_inner: f32,
        v_inner: f32,
        u_wing: f32,
        ie: f32,
        is_left: bool,
    ) -> Self {
        let uc = 0.35 * u_outer + 0.65 * u_inner;
        let vc = 0.45 * v_outer + 0.55 * v_inner;
        let dist_wing = if is_left { uc - u_wing } else { u_wing - uc };
        Self {
            uc,
            vc,
            out_rx: (dist_wing * 0.98).max(ie * 0.14).max(1.0),
            in_rx: (ie * 0.16).max(1.0),
            ry: (ie * 0.165).max(1.0),
            is_left,
        }
    }

    #[inline]
    fn protection_at(&self, u: f32, v: f32, ie: f32) -> f32 {
        let du = u - self.uc;
        let dv = v - self.vc;
        let is_outward = if self.is_left { du < 0.0 } else { du > 0.0 };
        let rx = if is_outward { self.out_rx } else { self.in_rx };
        let r = (du / rx).hypot(dv / self.ry);
        if r >= 1.0 {
            return 0.0;
        }
        let inner = (1.0 - (ie * 0.14) / rx).clamp(0.04, 0.14);
        1.0 - smoothstep(inner, 1.0, r)
    }
}

impl NasolabialNoseShield {
    fn from_landmarks(frame: &HeadFrame, lm: &[[f32; 2]], mouth_v: f32, edge: usize) -> Option<Self> {
        let ie = frame.inter_eye;
        let bridge_top = lm_geom::nose_bridge_top(lm);
        let bridge_lo = lm_geom::nose_bridge_lower(lm);
        let tip = lm_geom::nose_tip(lm);
        let sub = lm_geom::nose_subnasale(lm);
        let u_rad = frame.proj_u(bridge_top);
        let v_rad = frame.proj_v(bridge_top);
        let u_lo = frame.proj_u(bridge_lo);
        let v_lo = frame.proj_v(bridge_lo);
        let u_tip = frame.proj_u(tip);
        let v_tip = frame.proj_v(tip);
        let u_sub = frame.proj_u(sub);
        let v_sub = frame.proj_v(sub);
        let u_wl = frame.proj_u(lm_geom::nose_left_wing(lm));
        let u_wr = frame.proj_u(lm_geom::nose_right_wing(lm));

        // Extreme-profile guard: on strict side profiles (collapsed inter-eye distance or
        // nose projected far off-axis), bypass the bilateral central nose cut so the visible
        // upper cheek / nasolabial fold is never sheared into a narrow strip.
        let wing_mid_u = 0.5 * (u_wl + u_wr);
        let wing_span = u_wr - u_wl;
        let min_ie = 36.0 * (edge as f32 / 512.0);
        if ie < min_ie
            || u_sub.abs() > ie * 0.85
            || u_tip.abs() > ie * 0.85
            || (u_tip - wing_mid_u).abs() > ie * 0.35
            || (u_sub - wing_mid_u).abs() > ie * 0.35
            || wing_span < ie * 0.18
        {
            return None;
        }

        let (nl_out, nl_in) = lm_geom::nose_left_nostril_pair(lm);
        let nl = NostrilShield::new(
            frame.proj_u(nl_out),
            frame.proj_v(nl_out),
            frame.proj_u(nl_in),
            frame.proj_v(nl_in),
            u_wl,
            ie,
            true,
        );
        let (nr_out, nr_in) = lm_geom::nose_right_nostril_pair(lm);
        let nr = NostrilShield::new(
            frame.proj_u(nr_out),
            frame.proj_v(nr_out),
            frame.proj_u(nr_in),
            frame.proj_v(nr_in),
            u_wr,
            ie,
            false,
        );
        let u_ml = frame.proj_u(lm_geom::mouth_left_corner(lm));
        let u_mr = frame.proj_u(lm_geom::mouth_right_corner(lm));
        let mouth_ul = lm_geom::mouth_upper_center(lm);
        let u_ul = frame.proj_u(mouth_ul);
        let v_ul = frame.proj_v(mouth_ul);

        Some(Self {
            ie,
            u_rad,
            v_rad,
            u_lo,
            v_lo,
            u_tip,
            v_tip,
            u_sub,
            v_sub,
            v_sub_bot: v_sub.max(v_tip + ie * 0.05),
            u_wl,
            u_wr,
            nl,
            nr,
            u_ul,
            v_ph_bot: v_ul.min(mouth_v).max(v_sub),
            u_ml,
            u_mr,
        })
    }

    #[inline]
    fn spine_protection(&self, u: f32, v: f32) -> f32 {
        let ie = self.ie;
        let v_c = v.clamp(self.v_rad, self.v_sub_bot);
        let u_c = if v_c <= self.v_lo {
            let t = ((v_c - self.v_rad) / (self.v_lo - self.v_rad).max(1.0)).clamp(0.0, 1.0);
            self.u_rad + (self.u_lo - self.u_rad) * t
        } else if v_c <= self.v_tip {
            let t = ((v_c - self.v_lo) / (self.v_tip - self.v_lo).max(1.0)).clamp(0.0, 1.0);
            self.u_lo + (self.u_tip - self.u_lo) * t
        } else {
            let t = ((v_c - self.v_tip) / (self.v_sub_bot - self.v_tip).max(1.0)).clamp(0.0, 1.0);
            self.u_tip + (self.u_sub - self.u_tip) * t
        };

        let du = u - u_c;
        let dv = v - v_c;
        let t_down = ((v_c - self.v_rad) / (self.v_tip - self.v_rad).max(1.0)).clamp(0.0, 1.0);
        let side_span = if du < 0.0 {
            (u_c - self.u_wl).max(ie * 0.16)
        } else {
            (self.u_wr - u_c).max(ie * 0.16)
        };
        let top_rx = (ie * 0.19).min(side_span * 0.92);
        let bot_rx = side_span * 0.94;
        let rx = (top_rx + (bot_rx - top_rx) * t_down).max(ie * 0.16).max(1.0);
        let ry = (ie * 0.20).max(1.0);
        let r = (du / rx).hypot(dv / ry);
        if r >= 1.0 {
            return 0.0;
        }
        let inner = (1.0 - (ie * 0.16) / rx).clamp(0.12, 0.28);
        1.0 - smoothstep(inner, 1.0, r)
    }

    #[inline]
    fn philtrum_protection(&self, u: f32, v: f32) -> f32 {
        let ie = self.ie;
        let v_c = v.clamp(self.v_sub, self.v_ph_bot);
        let t = ((v_c - self.v_sub) / (self.v_ph_bot - self.v_sub).max(1.0)).clamp(0.0, 1.0);
        let u_c = self.u_sub + (self.u_ul - self.u_sub) * t;
        let du = u - u_c;
        let dv = v - v_c;
        let margin = if du < 0.0 {
            (u_c - self.u_ml) * 0.65
        } else {
            (self.u_mr - u_c) * 0.65
        };
        let rx = margin.clamp(ie * 0.17, ie * 0.24).max(1.0);
        let ry = (ie * 0.18).max(1.0);
        let r = (du / rx).hypot(dv / ry);
        if r >= 1.0 {
            return 0.0;
        }
        let inner = (1.0 - (ie * 0.15) / rx).clamp(0.12, 0.22);
        1.0 - smoothstep(inner, 1.0, r)
    }

    #[inline]
    fn keep_at(&self, u: f32, v: f32) -> f32 {
        let prot = self
            .spine_protection(u, v)
            .max(self.nl.protection_at(u, v, self.ie))
            .max(self.nr.protection_at(u, v, self.ie))
            .max(self.philtrum_protection(u, v))
            .clamp(0.0, 1.0);
        1.0 - prot
    }
}

/// Smooth anatomical zone gate for nasolabial folds (`Flw`):
/// focuses strictly on the nose-alar to mouth-corner fold corridor while preventing
/// cross-zone bleed onto nose dorsum/tip/nostril openings, central philtrum, forehead, or chin.
/// Returns a smooth L/R side mask (`0.0 = viewer-left`, `1.0 = viewer-right`) for independent left/right control.
pub(super) struct NasolabialZoneRefiner;

impl DeltaRefiner for NasolabialZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm_geom::nose_subnasale(&lm))?;
        let ie = frame.inter_eye;
        let ml = lm_geom::mouth_left_corner(&lm);
        let mr = lm_geom::mouth_right_corner(&lm);
        let mouth_v = frame.proj_v([(ml[0] + mr[0]) * 0.5, (ml[1] + mr[1]) * 0.5]);
        HeadRollBelt::KeepBox {
            u_full: ie * 0.88,
            u_zero: ie * 1.15,
            v_top_zero: ie * 0.14,
            v_top_full: ie * 0.34,
            v_bot_full: mouth_v - ie * 0.04,
            v_bot_zero: mouth_v + ie * 0.06,
        }
        .apply(&frame, ctx.edge, delta_512);

        if let Some(shield) = NasolabialNoseShield::from_landmarks(&frame, &lm, mouth_v, ctx.edge) {
            let edge = ctx.edge;
            for y in 0..edge {
                let py = y as f32 + 0.5;
                let row = y * edge;
                for x in 0..edge {
                    let p = (row + x) * 3;
                    if delta_512[p] == 0.0 && delta_512[p + 1] == 0.0 && delta_512[p + 2] == 0.0 {
                        continue;
                    }
                    let pt = [x as f32 + 0.5, py];
                    let keep = shield.keep_at(frame.proj_u(pt), frame.proj_v(pt));
                    if keep < 1.0 {
                        delta_512[p] *= keep;
                        delta_512[p + 1] *= keep;
                        delta_512[p + 2] *= keep;
                    }
                }
            }
        }
        suppress_hair_overlap(ctx, delta_512);
        Some(build_head_side_mask(&frame, ctx.edge))
    }
}

/// Lower-face support for stubble and beard shadow. The face-skin channel
/// includes ears, so restrict both endpoints to the jaw and protect the
/// nostril and lip contours even where the parser assigns them to skin.
/// Also returns a dense-beard core protection mask (`0..1`) used when `retouch_beard_protect`
/// is enabled to preserve intentional mustache/goatee shapes while clearing stray stubble.
pub(super) struct BeardBelowNoseRefiner;

impl DeltaRefiner for BeardBelowNoseRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let Some(lm) = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge) else {
            delta_512.fill(0.0);
            return None;
        };
        let eye_mid = HeadFrame::eye_mid(&lm);
        let sub = lm_geom::nose_subnasale(&lm);
        let Some(frame) = HeadFrame::from_landmarks(&lm, eye_mid, sub) else {
            delta_512.fill(0.0);
            return None;
        };
        let ie = frame.inter_eye;
        let nose_v = 0.5 * (frame.proj_v(sub) + frame.proj_v(lm_geom::nose_tip(&lm)));
        HeadRollBelt::KeepBelow {
            v_zero: nose_v - ie * 0.12,
            v_full: nose_v + ie * 0.04,
        }
        .apply(&frame, ctx.edge, delta_512);

        let edge = ctx.edge;
        if lm_geom::is_lm194(&lm) {
            use crate::masks::hlf::fill_polygon_u8;
            let nose = [61, 62, 63, 64, 65, 58, 72, 71, 70, 69, 68].map(|i| lm[i]);
            let mut allowed = vec![0; edge * edge];
            fill_polygon_u8(&mut allowed, edge, edge, &lm[lm194::JAW], 1);
            fill_polygon_u8(&mut allowed, edge, edge, &nose, 0);
            fill_polygon_u8(&mut allowed, edge, edge, &lm[lm194::MOUTH_OUTER], 0);
            // The two concave nostril anchors lie inside the openings. Close
            // those notches down to the subnasale in the head's own frame.
            let to_base = |p: [f32; 2]| {
                let dy = (frame.proj_v(sub) - frame.proj_v(p)).max(0.0);
                [p[0] + dy * frame.ey[0], p[1] + dy * frame.ey[1]]
            };
            for (outer, inner) in [lm_geom::nose_left_nostril_pair(&lm), lm_geom::nose_right_nostril_pair(&lm)] {
                fill_polygon_u8(&mut allowed, edge, edge, &[outer, inner, sub, to_base(outer)], 0);
            }
            // Leave a one-texel border for bilinear reprojection.
            for (i, rgb) in delta_512.chunks_exact_mut(3).enumerate() {
                let x = i % edge;
                if allowed[i] == 0 || x == 0 || x + 1 == edge || i < edge || i + edge >= allowed.len()
                    || [i - edge, i, i + edge].iter().any(|&j| allowed[j - 1..=j + 1].contains(&0))
                {
                    rgb.fill(0.0);
                }
            }
        }

        // Estimate reference upper-cheek skin luminance to detect dense intentional beard hair.
        let mut skin_sum = 0.0f32;
        let mut skin_cnt = 0u32;
        for y in (0..edge).step_by(2) {
            let py = y as f32 + 0.5;
            for x in (0..edge).step_by(2) {
                let px = x as f32 + 0.5;
                let u = ((px - frame.origin[0]) * frame.ex[0] + (py - frame.origin[1]) * frame.ex[1]).abs();
                let v = frame.proj_v([px, py]);
                if u >= ie * 0.28 && u <= ie * 0.85 && v >= ie * 0.18 && v <= nose_v - ie * 0.04 {
                    let p = (y * edge + x) * 3;
                    if p + 2 < ctx.input_px.len() && ctx.mask_px[y * edge + x] > 0.5 {
                        let lum = 0.299 * ctx.input_px[p]
                            + 0.587 * ctx.input_px[p + 1]
                            + 0.114 * ctx.input_px[p + 2];
                        skin_sum += lum;
                        skin_cnt += 1;
                    }
                }
            }
        }
        let skin_lum = if skin_cnt >= 16 { skin_sum / skin_cnt as f32 } else { 0.55 };
        let mut raw = vec![0.0f32; edge * edge];
        let chin_v = frame.proj_v(lm_geom::chin_tip(&lm));
        let mouth_v = 0.5
            * (frame.proj_v(lm_geom::mouth_left_corner(&lm))
                + frame.proj_v(lm_geom::mouth_right_corner(&lm)));
        for y in 0..edge {
            let py = y as f32 + 0.5;
            let row = y * edge;
            for x in 0..edge {
                let px = x as f32 + 0.5;
                let v = frame.proj_v([px, py]);
                if v < nose_v - ie * 0.05 || v > chin_v + ie * 0.35 {
                    continue;
                }
                let u = ((px - frame.origin[0]) * frame.ex[0] + (py - frame.origin[1]) * frame.ex[1]).abs();
                if u > ie * 0.95 {
                    continue;
                }
                let p = (row + x) * 3;
                if p + 2 < ctx.input_px.len() {
                    let lum = 0.299 * ctx.input_px[p]
                        + 0.587 * ctx.input_px[p + 1]
                        + 0.114 * ctx.input_px[p + 2];
                    let dark_drop = (skin_lum - lum).max(0.0);
                    // Structured mustache arch (between nose & mouth) and chin goatee core
                    let in_mustache = v >= nose_v + ie * 0.02
                        && v <= mouth_v + ie * 0.08
                        && u <= ie * 0.48;
                    let in_goatee = v >= mouth_v + ie * 0.06
                        && v <= chin_v + ie * 0.12
                        && u <= ie * 0.42;
                    let dark_w = smoothstep(0.05, 0.16, dark_drop);
                    let prior = if in_mustache || in_goatee {
                        (0.65 + 0.35 * smoothstep(0.025, 0.10, dark_drop)).min(1.0)
                    } else {
                        0.0
                    };
                    raw[row + x] = dark_w.max(prior);
                }
            }
        }
        // 3x3 box smooth so beard edges stay clean and contiguous.
        let mut core = vec![0.0f32; edge * edge];
        for y in 0..edge {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(edge - 1);
            for x in 0..edge {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(edge - 1);
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for ny in y0..=y1 {
                    let nr = ny * edge;
                    for nx in x0..=x1 {
                        acc += raw[nr + nx];
                        cnt += 1.0;
                    }
                }
                core[y * edge + x] = acc / cnt;
            }
        }
        Some(core)
    }
}

/// Side-mask generator for bilateral eyelid-tape removal (`Sypt`), returning a smooth
/// `0.0` (viewer-left upper eyelid) to `1.0` (viewer-right upper eyelid) split mask.
pub(super) struct EyelidTapeSideRefiner;

impl DeltaRefiner for EyelidTapeSideRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, _delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm_geom::nose_subnasale(&lm))?;
        Some(build_head_side_mask(&frame, ctx.edge))
    }
}

/// Smooth periorbital zone gate for crow's-feet & eye-area lines (`Yzw`):
/// covers outer canthi, lower-lid crow's-feet, and temples strictly inside the orbital band.
pub(super) struct PeriorbitalZoneRefiner;

impl DeltaRefiner for PeriorbitalZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm_geom::nose_subnasale(&lm))?;
        let ie = frame.inter_eye;
        HeadRollBelt::KeepBox {
            u_full: ie * 1.25,
            u_zero: ie * 1.55,
            v_top_zero: -ie * 0.46,
            v_top_full: -ie * 0.24,
            v_bot_full: ie * 0.42,
            v_bot_zero: ie * 0.66,
        }
        .apply(&frame, ctx.edge, delta_512);
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Smooth below-brow anatomical belt for forehead wrinkles (`Ttw`):
/// keeps everything above the lower brow edge at 100% and tapers to 0.0 before the eye midline.
pub(super) struct ForeheadBeltRefiner;

impl DeltaRefiner for ForeheadBeltRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm_geom::nose_subnasale(&lm))?;
        let brow_low = lm_geom::max_brow_v(&lm, &frame);
        if brow_low.is_finite() {
            let band = (-brow_low).max(frame.inter_eye * 0.14).max(10.0);
            HeadRollBelt::KeepAbove {
                v_full: brow_low,
                v_zero: brow_low + band * 0.75,
            }
            .apply(&frame, ctx.edge, delta_512);
        }
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Smooth glabella box belt for frown / "11" lines (`Czw`):
/// preserves 100% of the glabella & nasal-bridge zone while tapering to 0.0 outside.
pub(super) struct GlabellaBeltRefiner;

impl DeltaRefiner for GlabellaBeltRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let li = lm_geom::left_eye_inner(&lm);
        let ri = lm_geom::right_eye_inner(&lm);
        let glabella = [(li[0] + ri[0]) * 0.5, (li[1] + ri[1]) * 0.5];
        let frame = HeadFrame::from_landmarks(&lm, glabella, lm_geom::nose_subnasale(&lm))?;
        let ie = frame.inter_eye;
        HeadRollBelt::KeepBox {
            u_full: ie * 0.48,
            u_zero: ie * 0.78,
            v_top_zero: -ie * 1.15,
            v_top_full: -ie * 0.85,
            v_bot_full: ie * 0.05,
            v_bot_zero: ie * 0.25,
        }
        .apply(&frame, ctx.edge, delta_512);
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Smooth marionette-line zone strictly below the mouth corners down to jawline (`Mow`).
pub(super) struct MarionetteZoneRefiner;

impl DeltaRefiner for MarionetteZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let sub = lm_geom::nose_subnasale(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, sub)?;
        let ie = frame.inter_eye;
        let ml = lm_geom::mouth_left_corner(&lm);
        let mr = lm_geom::mouth_right_corner(&lm);
        let mouth_v = frame.proj_v([(ml[0] + mr[0]) * 0.5, (ml[1] + mr[1]) * 0.5]);
        let chin_v = frame.proj_v(lm_geom::chin_tip(&lm));
        HeadRollBelt::KeepBox {
            u_full: ie * 0.88,
            u_zero: ie * 1.15,
            v_top_zero: mouth_v - ie * 0.06,
            v_top_full: mouth_v + ie * 0.04,
            v_bot_full: chin_v + ie * 0.12,
            v_bot_zero: chin_v + ie * 0.34,
        }
        .apply(&frame, ctx.edge, delta_512);
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Smooth nasal-bridge / bunny-line zone (`Bbw`).
pub(super) struct NoseBridgeZoneRefiner;

impl DeltaRefiner for NoseBridgeZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm_geom::nose_subnasale(&lm))?;
        let ie = frame.inter_eye;
        let nose_v = frame.proj_v(lm_geom::nose_tip(&lm));
        HeadRollBelt::KeepBox {
            u_full: ie * 0.40,
            u_zero: ie * 0.66,
            v_top_zero: -ie * 0.22,
            v_top_full: -ie * 0.04,
            v_bot_full: nose_v + ie * 0.08,
            v_bot_zero: nose_v + ie * 0.28,
        }
        .apply(&frame, ctx.edge, delta_512);
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Smooth bilateral outer-cheek wrinkle zone (`Ljw`):
/// covers lateral malar & mid-cheek creases while leaving central nose & glabella untouched.
pub(super) struct CheekZoneRefiner;

impl DeltaRefiner for CheekZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm_geom::nose_subnasale(&lm))?;
        let ie = frame.inter_eye;
        let ml = lm_geom::mouth_left_corner(&lm);
        let mr = lm_geom::mouth_right_corner(&lm);
        let mouth_v = frame.proj_v([(ml[0] + mr[0]) * 0.5, (ml[1] + mr[1]) * 0.5]);
        let edge = ctx.edge;
        for y in 0..edge {
            let py = y as f32 + 0.5;
            let row = y * edge;
            for x in 0..edge {
                let pt = [x as f32 + 0.5, py];
                let u = frame.proj_u(pt).abs();
                let v = frame.proj_v(pt);
                let ku_in = smoothstep(ie * 0.34, ie * 0.62, u);
                let ku_out = 1.0 - smoothstep(ie * 1.18, ie * 1.48, u);
                let kv_top = smoothstep(ie * 0.14, ie * 0.36, v);
                let kv_bot = 1.0 - smoothstep(mouth_v + ie * 0.18, mouth_v + ie * 0.44, v);
                let keep = ku_in * ku_out * kv_top * kv_bot;
                if keep < 1.0 {
                    let p = (row + x) * 3;
                    delta_512[p] *= keep;
                    delta_512[p + 1] *= keep;
                    delta_512[p + 2] *= keep;
                }
            }
        }
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Smooth perioral wrinkle ring around the mouth (`Zzw`).
pub(super) struct PerioralZoneRefiner;

impl DeltaRefiner for PerioralZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let sub = lm_geom::nose_subnasale(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, sub)?;
        let ie = frame.inter_eye;
        let nose_v = frame.proj_v(sub);
        let chin_v = frame.proj_v(lm_geom::chin_tip(&lm));
        HeadRollBelt::KeepBox {
            u_full: ie * 0.44,
            u_zero: ie * 0.62,
            v_top_zero: nose_v - ie * 0.04,
            v_top_full: nose_v + ie * 0.06,
            v_bot_full: chin_v - ie * 0.06,
            v_bot_zero: chin_v + ie * 0.14,
        }
        .apply(&frame, ctx.edge, delta_512);
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Approximate source-image mouth region max side (`max(1.41 * mw, 1.41 * mh)` from landmarks,
/// falling back to `regions.mouth`) used to attenuate lip smoothing on distant/small faces.
fn mouth_source_max_side(context: &crate::retouch::features::Context, slot: usize) -> Option<f64> {
    let face_id = context.slot_faces[slot];
    let fid = usize::try_from(face_id).ok()?;
    let face = context.analysis.context.faces.get(fid)?;
    let mouth_pts: Option<&[[f32; 2]]> = face
        .landmarks_194
        .as_deref()
        .filter(|pts| pts.len() >= lm194::BASE_142)
        .map(|pts| &pts[lm194::MOUTH_OUTER])
        .or_else(|| {
            (face.landmarks.len() == lm106::COUNT).then_some(&face.landmarks[lm106::MOUTH])
        });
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
            let mh = y1 - y0;
            if mw >= 4.0 && mh >= 2.0 {
                return Some((1.41 * mw).max(1.41 * mh));
            }
        }
    }
    let regions = face.regions?;
    let [_, _, mrx, mry] = regions.mouth;
    if regions.mouth.iter().all(|v| v.is_finite()) && mrx > 0.0 && mry > 0.0 {
        let mw = mrx as f64 * 1.6;
        let mh = mry as f64 * 1.6;
        return Some((1.41 * mw).max(1.41 * mh));
    }
    None
}

const SMALL_MOUTH_ATTENUATION_PX: f64 = 300.0;
const SMALL_MOUTH_ATTENUATION_FACTOR: f32 = 0.75;

/// Strict lip-only semantic guard for lip wrinkle smoothing (`Cw`):
/// gates output to `Lips` minus dilated `Teeth`, `OralCavity`, and `Hair`,
/// and applies `0.75x` distance attenuation when the source-image mouth region is `< 300px`.
pub(super) struct LipWrinkleRefiner;

impl DeltaRefiner for LipWrinkleRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        apply_semantic_diff_gate(
            ctx.context,
            ctx.roi,
            ctx.rect,
            ctx.edge,
            LocalToneSemantic::Lips as usize,
            &[
                LocalToneSemantic::Teeth as usize,
                LocalToneSemantic::OralCavity as usize,
                LocalToneSemantic::Hair as usize,
            ],
            (3, 2),
            (1, 1),
            delta_512,
        );
        if mouth_source_max_side(ctx.context, ctx.roi.slot)
            .is_some_and(|side| side < SMALL_MOUTH_ATTENUATION_PX)
        {
            for d in delta_512.iter_mut() {
                *d *= SMALL_MOUTH_ATTENUATION_FACTOR;
            }
        }
        None
    }
}
