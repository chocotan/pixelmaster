use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::smoothstep;

/// Anatomical pose guard for accessory-breast removal (`StageId::Furu`):
/// 1. Blocks above-shoulder / strap / collarbone edits.
/// 2. Blocks sternum / center-chest edits in front-facing portraits.
/// 3. Shields occluding forearms/wrists/hands passing across the chest.
pub(super) struct FuruRefiner;

impl DeltaRefiner for FuruRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let face_id = ctx
            .context
            .analysis
            .slot_faces
            .get(ctx.roi.slot)
            .copied()
            .unwrap_or(-1);
        let pose = ctx.context.pose_for_slot(ctx.roi.slot, face_id)?;
        let [l, t, r, b] = ctx.rect;
        let rw = (r.saturating_sub(l)).max(1) as f64;
        let rh = (b.saturating_sub(t)).max(1) as f64;
        let edge_f = edge as f64;
        let ox = (l + ctx.context.origin[0]) as f64;
        let oy = (t + ctx.context.origin[1]) as f64;

        let proj_pt = |kp: [f32; 3], thr: f32| -> Option<[f32; 2]> {
            if kp[2] < thr || !kp[0].is_finite() || !kp[1].is_finite() {
                return None;
            }
            let uv = ctx.context.crop.source_to_output([kp[0] as f64, kp[1] as f64]);
            let gx = uv[0] * ctx.context.canvas.0 as f64;
            let gy = uv[1] * ctx.context.canvas.1 as f64;
            Some([
                ((gx - ox) * edge_f / rw) as f32,
                ((gy - oy) * edge_f / rh) as f32,
            ])
        };

        let kps = &pose.keypoints;
        let (l_sh, r_sh) = (proj_pt(kps[5], 0.25), proj_pt(kps[6], 0.25));
        let (l_el, r_el) = (proj_pt(kps[7], 0.25), proj_pt(kps[8], 0.25));
        let (l_wr, r_wr) = (proj_pt(kps[9], 0.28), proj_pt(kps[10], 0.28));
        let (l_hip, r_hip) = (proj_pt(kps[11], 0.20), proj_pt(kps[12], 0.20));

        let (sh_mx, sh_my) = match (l_sh, r_sh) {
            (Some(a), Some(b)) => ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5),
            (Some(a), None) => (a[0], a[1]),
            (None, Some(b)) => (b[0], b[1]),
            (None, None) => return None,
        };
        let (sh_dx, sh_dy) = match (l_sh, r_sh) {
            (Some(a), Some(b)) => (b[0] - a[0], b[1] - a[1]),
            _ => (0.0, 0.0),
        };
        let sh_w = sh_dx.hypot(sh_dy);
        let hip_mid = match (l_hip, r_hip) {
            (Some(a), Some(b)) => Some(((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)),
            (Some(a), None) => Some((a[0], a[1])),
            (None, Some(b)) => Some((b[0], b[1])),
            (None, None) => None,
        };
        let torso_scale = hip_mid.map_or(0.0, |(hx, hy)| (hx - sh_mx).hypot(hy - sh_my) * 0.66);
        let arm_len = |s: Option<[f32; 2]>, e: Option<[f32; 2]>| match (s, e) {
            (Some(a), Some(b)) => (b[0] - a[0]).hypot(b[1] - a[1]),
            _ => 0.0,
        };
        let ref_scale = sh_w
            .max(torso_scale)
            .max(arm_len(l_sh, l_el).max(arm_len(r_sh, r_el)) * 1.15)
            .max(edge as f32 * 0.8);
        let (down_x, down_y) = if let Some((hx, hy)) = hip_mid {
            let (vx, vy) = (hx - sh_mx, hy - sh_my);
            let len = vx.hypot(vy);
            if len > 4.0 { (vx / len, vy / len) } else { (0.0, 1.0) }
        } else if sh_w > 4.0 {
            let (px, py) = (-sh_dy / sh_w, sh_dx / sh_w);
            if py >= 0.0 { (px, py) } else { (-px, -py) }
        } else {
            (0.0, 1.0)
        };
        let front_pose = l_sh.is_some() && r_sh.is_some() && sh_w >= ref_scale * 0.45;
        let (in_x, in_y) = if sh_w > 4.0 {
            (sh_dx / sh_w, sh_dy / sh_w)
        } else {
            (1.0, 0.0)
        };
        let seg_dist = |px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32| -> f32 {
            let (vx, vy) = (bx - ax, by - ay);
            let l2 = vx * vx + vy * vy;
            let t = if l2 > 1e-4 {
                (((px - ax) * vx + (py - ay) * vy) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (px - (ax + vx * t)).hypot(py - (ay + vy * t))
        };

        let mut occluders: Vec<([f32; 2], [f32; 2], f32)> = Vec::new();
        for (el_opt, wr_opt) in [(l_el, l_wr), (r_el, r_wr)] {
            if let Some(wr) = wr_opt {
                if let Some(el) = el_opt {
                    let (vx, vy) = (wr[0] - el[0], wr[1] - el[1]);
                    let start = [el[0] + 0.30 * vx, el[1] + 0.30 * vy];
                    let hand_tip = [wr[0] + 0.30 * vx, wr[1] + 0.30 * vy];
                    occluders.push((start, hand_tip, (ref_scale * 0.16).max(12.0)));
                } else {
                    occluders.push((wr, wr, (ref_scale * 0.22).max(16.0)));
                }
            }
        }

        for y in 0..edge {
            let fy = y as f32 + 0.5;
            let row = y * edge;
            for x in 0..edge {
                let fx = x as f32 + 0.5;
                let p = (row + x) * 3;
                if delta_512[p] == 0.0 && delta_512[p + 1] == 0.0 && delta_512[p + 2] == 0.0 {
                    continue;
                }
                let (rx, ry) = (fx - sh_mx, fy - sh_my);
                let proj_down = rx * down_x + ry * down_y;
                let mut allow = smoothstep(ref_scale * 0.08, ref_scale * 0.18, proj_down);
                if front_pose {
                    let lat = (rx * in_x + ry * in_y).abs();
                    allow *= smoothstep(sh_w * 0.14, sh_w * 0.25, lat);
                }
                for &(a, b, rad) in &occluders {
                    let d = seg_dist(fx, fy, a[0], a[1], b[0], b[1]);
                    if d < rad * 1.35 {
                        allow *= smoothstep(rad * 0.78, rad * 1.35, d);
                    }
                }
                if allow < 0.999 {
                    delta_512[p] *= allow;
                    delta_512[p + 1] *= allow;
                    delta_512[p + 2] *= allow;
                }
            }
        }
        None
    }
}
