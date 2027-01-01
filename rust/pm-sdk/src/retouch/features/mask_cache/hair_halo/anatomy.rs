//! Source-space protection for facial anatomy and headwear on person-surface hair.
use crate::retouch::{dsp::smoothstep, features::Context};
use pm_ai::anatomy::{lm106, lm194};

/// Source-space anatomical nose & headwear guard derived from the slot's detected face.
pub(super) struct PersonHaloAnatomyGuard {
    nose_bridge_top: [f32; 2],
    nose_tip: [f32; 2],
    nose_center: [f32; 2],
    nose_u: [f32; 2],
    nose_v: [f32; 2],
    bridge_r: f32,
    alar_rx: f32,
    alar_ry: f32,
    eye_mid: [f32; 2],
    face_down: [f32; 2],
    headwear_up_margin: f32,
}

impl PersonHaloAnatomyGuard {
    pub(super) fn for_slot(context: &Context, slot: usize) -> Option<Self> {
        let face = context.face_for_slot(slot)?;
        let fw = (face.bbox[2] - face.bbox[0]).abs();
        let fh = (face.bbox[3] - face.bbox[1]).abs();
        if !fw.is_finite() || !fh.is_finite() || fw < 4.0 || fh < 4.0 {
            return None;
        }
        let finite2 = |p: [f32; 2]| p[0].is_finite() && p[1].is_finite();
        let (bridge_top, tip, subnasale, l_wing, r_wing, eye_mid, chin) = if let Some(lm) = face
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() >= lm194::BASE_142)
        {
            let le = lm[lm194::LEFT_EYE_TOP];
            let re = lm[lm194::RIGHT_EYE_TOP];
            (
                lm[lm194::NOSE_BRIDGE_TOP],
                lm[lm194::NOSE_TIP],
                lm[lm194::NOSE_SUBNASALE],
                lm[lm194::NOSE_LEFT_WING],
                lm[lm194::NOSE_RIGHT_WING],
                [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5],
                lm[lm194::CHIN_TIP],
            )
        } else if face.landmarks.len() == lm106::COUNT {
            let lm = &face.landmarks;
            let le = lm[lm106::LEFT_EYE_TOP];
            let re = lm[lm106::RIGHT_EYE_TOP];
            (
                lm[lm106::NOSE_BRIDGE_TOP],
                lm[lm106::NOSE_TIP],
                lm[lm106::NOSE_SUBNASALE],
                lm[lm106::NOSE_LEFT_WING],
                lm[lm106::NOSE_RIGHT_WING],
                [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5],
                lm[lm106::CHIN_TIP],
            )
        } else {
            let nose = face.kps[2];
            if !finite2(nose) {
                return None;
            }
            let le = face.kps[0];
            let re = face.kps[1];
            let eye_m = if finite2(le) && finite2(re) {
                [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5]
            } else {
                [nose[0], nose[1] - fh * 0.16]
            };
            (
                [nose[0], nose[1] - fh * 0.14],
                nose,
                [nose[0], nose[1] + fh * 0.06],
                [nose[0] - fw * 0.11, nose[1] + fh * 0.03],
                [nose[0] + fw * 0.11, nose[1] + fh * 0.03],
                eye_m,
                [0.5 * (face.bbox[0] + face.bbox[2]), face.bbox[3]],
            )
        };
        if ![bridge_top, tip, subnasale, l_wing, r_wing, eye_mid, chin]
            .into_iter()
            .all(finite2)
        {
            return None;
        }

        let wing_dx = r_wing[0] - l_wing[0];
        let wing_dy = r_wing[1] - l_wing[1];
        let wing_w = wing_dx.hypot(wing_dy);
        let (nose_u, nose_v) = if wing_w > 1.5 {
            let ux = wing_dx / wing_w;
            let uy = wing_dy / wing_w;
            let (vx, vy) = (-uy, ux);
            let down_sign =
                if (subnasale[0] - bridge_top[0]) * vx + (subnasale[1] - bridge_top[1]) * vy >= 0.0
                {
                    1.0
                } else {
                    -1.0
                };
            ([ux, uy], [vx * down_sign, vy * down_sign])
        } else {
            ([1.0, 0.0], [0.0, 1.0])
        };

        let down_dx = chin[0] - eye_mid[0];
        let down_dy = chin[1] - eye_mid[1];
        let down_len = down_dx.hypot(down_dy);
        let face_down = if down_len > 2.0 {
            [down_dx / down_len, down_dy / down_len]
        } else {
            [0.0, 1.0]
        };

        let tip_to_sub = (subnasale[0] - tip[0]).hypot(subnasale[1] - tip[1]);
        let bridge_r = (wing_w * 0.24).max(fw * 0.055).max(1.5);
        let alar_rx = (wing_w * 0.62).max(fw * 0.115).max(2.5);
        let alar_ry = (tip_to_sub * 0.95).max(wing_w * 0.36).max(2.5);
        let nose_center = [
            0.25 * (tip[0] + subnasale[0] + l_wing[0] + r_wing[0]),
            0.25 * (tip[1] + subnasale[1] + l_wing[1] + r_wing[1]),
        ];

        Some(Self {
            nose_bridge_top: bridge_top,
            nose_tip: tip,
            nose_center,
            nose_u,
            nose_v,
            bridge_r,
            alar_rx,
            alar_ry,
            eye_mid,
            face_down,
            headwear_up_margin: (fh * 0.12).max(4.0),
        })
    }

    #[inline]
    pub(super) fn nose_protection(&self, sx: f32, sy: f32) -> f32 {
        // Capsule distance to nose bridge segment (bridge_top -> tip)
        let bx = self.nose_tip[0] - self.nose_bridge_top[0];
        let by = self.nose_tip[1] - self.nose_bridge_top[1];
        let bl2 = bx * bx + by * by;
        let t = if bl2 > 1e-4 {
            (((sx - self.nose_bridge_top[0]) * bx + (sy - self.nose_bridge_top[1]) * by) / bl2)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = self.nose_bridge_top[0] + bx * t;
        let py = self.nose_bridge_top[1] + by * t;
        let d_bridge = (sx - px).hypot(sy - py) / self.bridge_r;

        // Oriented ellipse covering nose tip, alar wings, and nostrils
        let dx = sx - self.nose_center[0];
        let dy = sy - self.nose_center[1];
        let lu = (dx * self.nose_u[0] + dy * self.nose_u[1]) / self.alar_rx;
        let lv = (dx * self.nose_v[0] + dy * self.nose_v[1]) / self.alar_ry;
        let d_alar = lu.hypot(lv);

        let d_norm = d_bridge.min(d_alar);
        1.0 - smoothstep(0.85, 1.18, d_norm)
    }

    /// Returns true for points strictly above the eyebrow/forehead line where `Clothes` pixels
    /// represent hats, crowns, hairbands, or headpieces.
    #[inline]
    pub(super) fn is_above_headwear_line(&self, sx: f32, sy: f32) -> bool {
        let proj_down =
            (sx - self.eye_mid[0]) * self.face_down[0] + (sy - self.eye_mid[1]) * self.face_down[1];
        proj_down < -self.headwear_up_margin
    }
}
