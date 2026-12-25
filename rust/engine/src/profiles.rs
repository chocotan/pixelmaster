//! LightCraft's original basic profile deltas, adapted to PixelMaster controls.
//! Source: pipeline/profiles.rs, b70ae1741e8236757377ca85eecaafb8788a82ab (MIT).
//! Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
//! See docs/technical/licenses/algorithm-MIT.txt.
use crate::AdjustParams;
pub const PROFILES: [(&str, &str); 6] = [
    ("lc.color", "色彩"),
    ("lc.neutral", "中性"),
    ("lc.vivid", "鲜艳"),
    ("lc.landscape", "风景"),
    ("lc.portrait", "人像"),
    ("lc.mono", "单色"),
];
pub fn effective(s: &AdjustParams) -> AdjustParams {
    let k = (s.profile_amount / 100.0).clamp(0.0, 2.0);
    if s.profile_id == 0.0 || k == 0.0 {
        return *s;
    }
    let mut e = *s;
    let add = |v: &mut f32, d: f32| *v = (*v + d * k).clamp(-100.0, 100.0);
    match s.profile_id as u8 {
        1 => {
            add(&mut e.contrast, -18.0);
            add(&mut e.saturation, -10.0);
            add(&mut e.highlights, -10.0);
            add(&mut e.shadows, 8.0);
        }
        2 => {
            add(&mut e.contrast, 16.0);
            add(&mut e.saturation, 14.0);
            add(&mut e.vibrance, 14.0);
            add(&mut e.blacks, -6.0);
        }
        3 => {
            add(&mut e.contrast, 10.0);
            add(&mut e.vibrance, 10.0);
            add(&mut e.hsl[3][1], 14.0);
            add(&mut e.hsl[4][1], 10.0);
            add(&mut e.hsl[5][1], 14.0);
            add(&mut e.hsl[5][2], -6.0);
            add(&mut e.clarity, 6.0);
        }
        4 => {
            add(&mut e.contrast, -6.0);
            add(&mut e.hsl[1][1], -8.0);
            add(&mut e.hsl[1][2], 6.0);
            add(&mut e.hsl[0][1], -5.0);
            add(&mut e.texture, -6.0);
        }
        5 => {
            if k >= 1.0 || s.bw_enabled > 0.5 {
                e.bw_enabled = 1.0;
            } else {
                // Smooth bleach-bypass desaturation ramp for 0% < profile_amount < 100%
                // instead of snapping 100% monochrome and locking out Point Color at 1%.
                e.saturation = (e.saturation - 100.0 * k).clamp(-100.0, 100.0);
            }
            add(&mut e.contrast, 8.0);
        }
        _ => {}
    }
    e
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profiles_are_underneath_user_sliders_and_amount_is_continuous() {
        let mut s = AdjustParams {
            profile_id: 2.0,
            profile_amount: 50.0,
            contrast: 12.0,
            ..Default::default()
        };
        let e = effective(&s);
        assert_eq!(s.contrast, 12.0);
        assert_eq!(e.contrast, 20.0);
        assert_eq!(e.saturation, 7.0);
        s.profile_amount = 0.0;
        assert_eq!(effective(&s).contrast, s.contrast);
        s.profile_id = 5.0;
        s.profile_amount = 100.0;
        assert_eq!(effective(&s).bw_enabled, 1.0);
    }
}
