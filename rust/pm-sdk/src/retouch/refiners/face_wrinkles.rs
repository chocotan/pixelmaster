use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::smoothstep;
use crate::retouch::guards::anatomy::BOTH_BROW_LANDMARKS;
use crate::retouch::guards::{
    apply_semantic_diff_gate, face_landmarks_in_roi, HeadFrame, HeadRollBelt,
};

/// Suppress hair strand overlap (`SEM_HAIR = 5`) inside facial wrinkle zones so
/// bangs/wisps over forehead, temples, or cheeks are never blurred by `wrinkles_v2`.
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

/// Smooth anatomical zone gate for nasolabial folds (`Flw`):
/// focuses strictly on the nose-alar to mouth-corner fold corridor while preventing
/// cross-zone bleed onto nose dorsum/tip/nostril rims, philtrum, forehead, or chin.
/// Returns a smooth L/R side mask (`0.0 = viewer-left`, `1.0 = viewer-right`) for independent left/right control.
pub(super) struct NasolabialZoneRefiner;

impl DeltaRefiner for NasolabialZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
        let ie = frame.inter_eye;
        let mouth_v = frame.proj_v([
            (lm[52][0] + lm[61][0]) * 0.5,
            (lm[52][1] + lm[61][1]) * 0.5,
        ]);
        HeadRollBelt::KeepBox {
            u_full: ie * 0.96,
            u_zero: ie * 1.28,
            v_top_zero: ie * 0.14,
            v_top_full: ie * 0.34,
            v_bot_full: mouth_v + ie * 0.16,
            v_bot_zero: mouth_v + ie * 0.42,
        }
        .apply(&frame, ctx.edge, delta_512);

        // Explicit anatomical protection over nose bridge (`lm[72]`), nose tip (`lm[80]`),
        // nostril rims (`lm[78, 84]`), alar wings (`lm[77, 83]`), and central philtrum (`lm[52, 61]`)
        // so smoothing/lifting nasolabial creases never fades or washes out nose contour lines.
        let u_rad = frame.proj_u(lm[72]);
        let v_rad = frame.proj_v(lm[72]);
        let u_tip = frame.proj_u(lm[80]);
        let v_tip = frame.proj_v(lm[80]);
        let u_wl = frame.proj_u(lm[77]);
        let v_wl = frame.proj_v(lm[77]);
        let u_bl = frame.proj_u(lm[78]);
        let u_wr = frame.proj_u(lm[83]);
        let v_wr = frame.proj_v(lm[83]);
        let u_br = frame.proj_u(lm[84]);
        let u_ml = frame.proj_u(lm[52]);
        let u_mr = frame.proj_u(lm[61]);
        let u_mouth_mid = 0.5 * (u_ml + u_mr);

        // Nose inner-protect and outer-full margins (all in HeadFrame `u`, left < 0, right > 0).
        let top_in_l = u_rad - ie * 0.14;
        let top_out_l = u_rad - ie * 0.24;
        let top_in_r = u_rad + ie * 0.14;
        let top_out_r = u_rad + ie * 0.24;

        let wing_in_l = u_bl.min(u_tip - ie * 0.11);
        let wing_out_l = (u_wl - ie * 0.01).min(wing_in_l - ie * 0.07);
        let wing_in_r = u_br.max(u_tip + ie * 0.11);
        let wing_out_r = (u_wr + ie * 0.01).max(wing_in_r + ie * 0.07);

        let phil_in_l = (u_mouth_mid - ie * 0.16).max(u_ml + ie * 0.08);
        let phil_out_l = (0.55 * u_ml + 0.45 * u_mouth_mid).min(phil_in_l - ie * 0.06);
        let phil_in_r = (u_mouth_mid + ie * 0.16).min(u_mr - ie * 0.08);
        let phil_out_r = (0.55 * u_mr + 0.45 * u_mouth_mid).max(phil_in_r + ie * 0.06);

        let wall_bounds = |v: f32,
                           v_wing: f32,
                           top_in: f32,
                           top_out: f32,
                           wing_in: f32,
                           wing_out: f32,
                           phil_in: f32,
                           phil_out: f32|
         -> (f32, f32) {
            if v <= v_wing {
                let t = ((v - v_rad) / (v_wing - v_rad).max(1.0)).clamp(0.0, 1.0);
                (top_in + (wing_in - top_in) * t, top_out + (wing_out - top_out) * t)
            } else {
                let t = ((v - v_wing) / (mouth_v - v_wing).max(1.0)).clamp(0.0, 1.0);
                (wing_in + (phil_in - wing_in) * t, wing_out + (phil_out - wing_out) * t)
            }
        };

        let edge = ctx.edge;
        for y in 0..edge {
            let py = y as f32 + 0.5;
            let row = y * edge;
            for x in 0..edge {
                let pt = [x as f32 + 0.5, py];
                let u = frame.proj_u(pt);
                let v = frame.proj_v(pt);

                let (in_l, out_l) =
                    wall_bounds(v, v_wl, top_in_l, top_out_l, wing_in_l, wing_out_l, phil_in_l, phil_out_l);
                let (in_r, out_r) =
                    wall_bounds(v, v_wr, top_in_r, top_out_r, wing_in_r, wing_out_r, phil_in_r, phil_out_r);

                // Below nose tip / nostril sills (`v <= v_tip + 0.12*ie`) suppress any central bridge bleed.
                let tip_floor = smoothstep(v_tip + ie * 0.04, v_tip + ie * 0.15, v);
                let keep_l = 1.0 - smoothstep(out_l, in_l, u);
                let keep_r = smoothstep(in_r, out_r, u);
                let side_keep = if u < u_tip { keep_l } else { keep_r };
                // Near nose midline inside tip height, clamp strictly using both `side_keep` and `tip_floor`.
                let center_protect = if u > in_l && u < in_r && v < v_tip + ie * 0.15 {
                    let du_norm = ((u - u_tip).abs() / (ie * 0.10).max(1.0)).clamp(0.0, 1.0);
                    tip_floor.min(du_norm * tip_floor)
                } else {
                    1.0
                };
                let keep = (side_keep * center_protect).clamp(0.0, 1.0);
                if keep < 1.0 {
                    let p = (row + x) * 3;
                    delta_512[p] *= keep;
                    delta_512[p + 1] *= keep;
                    delta_512[p + 2] *= keep;
                }
            }
        }
        suppress_hair_overlap(ctx, delta_512);
        Some(build_head_side_mask(&frame, ctx.edge))
    }
}

/// Smooth below-nose anatomical belt for facial stubble / beard (`Qhz`, `Qhq`):
/// preserves 100% of philtrum, upper-lip, jawline, and chin below the nasal base
/// while strictly protecting cheeks, nose bridge, and under-eyes.
/// Also returns a dense-beard core protection mask (`0..1`) used when `retouch_huxu_protect`
/// is enabled to preserve intentional mustache/goatee shapes while clearing stray stubble.
pub(super) struct BeardBelowNoseRefiner;

impl DeltaRefiner for BeardBelowNoseRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
        let ie = frame.inter_eye;
        let nose_v = 0.5 * (frame.proj_v(lm[80]) + frame.proj_v(lm[86]));
        HeadRollBelt::KeepBelow {
            v_zero: nose_v - ie * 0.12,
            v_full: nose_v + ie * 0.04,
        }
        .apply(&frame, ctx.edge, delta_512);

        // Estimate reference upper-cheek skin luminance to detect dense intentional beard hair.
        let edge = ctx.edge;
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
        let chin_v = frame.proj_v(lm[0]);
        let mouth_v = 0.5 * (frame.proj_v(lm[52]) + frame.proj_v(lm[61]));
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
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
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
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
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
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
        let brow_low = BOTH_BROW_LANDMARKS
            .iter()
            .map(|&i| frame.proj_v(lm[i]))
            .fold(f32::NEG_INFINITY, f32::max);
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
        let glabella = [(lm[39][0] + lm[89][0]) * 0.5, (lm[39][1] + lm[89][1]) * 0.5];
        let frame = HeadFrame::from_landmarks(&lm, glabella, lm[80])?;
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

/// Smooth marionette-line zone below mouth corners down to jawline (`Mow`).
pub(super) struct MarionetteZoneRefiner;

impl DeltaRefiner for MarionetteZoneRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)?;
        let eye_mid = HeadFrame::eye_mid(&lm);
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
        let ie = frame.inter_eye;
        let mouth_v = frame.proj_v([
            (lm[52][0] + lm[61][0]) * 0.5,
            (lm[52][1] + lm[61][1]) * 0.5,
        ]);
        let chin_v = frame.proj_v(lm[0]);
        HeadRollBelt::KeepBox {
            u_full: ie * 0.96,
            u_zero: ie * 1.28,
            v_top_zero: mouth_v - ie * 0.16,
            v_top_full: mouth_v + ie * 0.02,
            v_bot_full: chin_v + ie * 0.15,
            v_bot_zero: chin_v + ie * 0.40,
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
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
        let ie = frame.inter_eye;
        let nose_v = frame.proj_v(lm[86]);
        HeadRollBelt::KeepBox {
            u_full: ie * 0.40,
            u_zero: ie * 0.66,
            v_top_zero: -ie * 0.22,
            v_top_full: -ie * 0.04,
            v_bot_full: nose_v + ie * 0.08,
            v_bot_zero: nose_v + ie * 0.28,
        }
        .apply(&frame, ctx.edge, delta_512);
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
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
        let ie = frame.inter_eye;
        let mouth_v = frame.proj_v([
            (lm[52][0] + lm[61][0]) * 0.5,
            (lm[52][1] + lm[61][1]) * 0.5,
        ]);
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
        let frame = HeadFrame::from_landmarks(&lm, eye_mid, lm[80])?;
        let ie = frame.inter_eye;
        let nose_v = frame.proj_v(lm[80]);
        let chin_v = frame.proj_v(lm[0]);
        HeadRollBelt::KeepBox {
            u_full: ie * 0.68,
            u_zero: ie * 0.98,
            v_top_zero: nose_v - ie * 0.08,
            v_top_full: nose_v + ie * 0.10,
            v_bot_full: chin_v - ie * 0.04,
            v_bot_zero: chin_v + ie * 0.20,
        }
        .apply(&frame, ctx.edge, delta_512);
        suppress_hair_overlap(ctx, delta_512);
        None
    }
}

/// Strict lip-only semantic guard for lip wrinkle smoothing (`Cw`):
/// gates output to `Lips(8)` minus `Teeth(9)`, avoiding OralCavity erosion inside vermilion.
pub(super) struct LipWrinkleRefiner;

impl DeltaRefiner for LipWrinkleRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        apply_semantic_diff_gate(
            ctx.context,
            ctx.roi,
            ctx.rect,
            ctx.edge,
            8,
            &[9],
            (3, 2),
            (0, 1),
            delta_512,
        );
        None
    }
}
