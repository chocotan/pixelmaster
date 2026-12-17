//! Curated color palettes, makeup theme presets, Rec.601 luma, smoothstep, and procedural
//! studio eye-catchlight patterns shared across portrait semantic overlays.

use pm_render_contract::gpu_abi::color_constants::REC601_LUMA;

pub(super) const HAIR_PRESET_MAX: usize = 13;
pub(super) const EYELIGHT_PRESET_MAX: usize = 12;
pub(super) const LIP_SHADE_MAX: usize = 10;
pub(super) const BLUSH_SHADE_MAX: usize = 8;
pub(super) const CONTACT_SHADE_MAX: usize = 8;
pub(super) const MAKEUP_THEME_MAX: usize = 7;

#[derive(Clone, Copy)]
pub(super) struct HairColorTarget {
    pub(super) rgb: [f32; 3],
    pub(super) luma_bias: f32,
}

#[derive(Clone, Copy)]
pub(super) struct MakeupThemePreset {
    pub(super) lip_id: usize,
    pub(super) lip_weight: f32,
    pub(super) blush_id: usize,
    pub(super) blush_weight: f32,
    pub(super) contact_id: usize,
    pub(super) contact_weight: f32,
}

/// 13 calibrated hair color targets (linear-friendly sRGB triplets + luminance bias):
/// 1:乌黑 2:蓝黑 3:蓝紫 4:清冷灰 5:冷棕 6:葡萄紫 7:亚麻蓝 8:橘棕 9:粉棕 10:藤粉 11:酒红 12:红棕 13:茶棕
pub(super) const HAIR_COLOR_TARGETS: [HairColorTarget; HAIR_PRESET_MAX] = [
    HairColorTarget { rgb: [29.0 / 255.0, 27.0 / 255.0, 24.0 / 255.0], luma_bias: 0.80 },   // 1 乌黑
    HairColorTarget { rgb: [38.0 / 255.0, 44.0 / 255.0, 68.0 / 255.0], luma_bias: 0.88 },   // 2 蓝黑
    HairColorTarget { rgb: [78.0 / 255.0, 62.0 / 255.0, 92.0 / 255.0], luma_bias: 1.00 },   // 3 蓝紫
    HairColorTarget { rgb: [102.0 / 255.0, 100.0 / 255.0, 90.0 / 255.0], luma_bias: 1.08 }, // 4 清冷灰
    HairColorTarget { rgb: [86.0 / 255.0, 66.0 / 255.0, 52.0 / 255.0], luma_bias: 1.02 },   // 5 冷棕
    HairColorTarget { rgb: [96.0 / 255.0, 46.0 / 255.0, 68.0 / 255.0], luma_bias: 1.02 },   // 6 葡萄紫
    HairColorTarget { rgb: [72.0 / 255.0, 74.0 / 255.0, 62.0 / 255.0], luma_bias: 1.04 },   // 7 亚麻蓝
    HairColorTarget { rgb: [134.0 / 255.0, 64.0 / 255.0, 30.0 / 255.0], luma_bias: 1.08 },  // 8 橘棕
    HairColorTarget { rgb: [118.0 / 255.0, 74.0 / 255.0, 72.0 / 255.0], luma_bias: 1.06 },  // 9 粉棕
    HairColorTarget { rgb: [162.0 / 255.0, 102.0 / 255.0, 104.0 / 255.0], luma_bias: 1.14 },// 10 藤粉
    HairColorTarget { rgb: [128.0 / 255.0, 38.0 / 255.0, 38.0 / 255.0], luma_bias: 1.04 },  // 11 酒红
    HairColorTarget { rgb: [88.0 / 255.0, 40.0 / 255.0, 40.0 / 255.0], luma_bias: 0.98 },   // 12 红棕
    HairColorTarget { rgb: [108.0 / 255.0, 66.0 / 255.0, 40.0 / 255.0], luma_bias: 1.04 },  // 13 茶棕
];

/// 10 curated lipstick shades (1:豆沙 2:正红 3:烂番茄 4:奶茶 5:梅子 6:珊瑚橘 7:玫瑰粉 8:红棕 9:蜜桃 10:砖红)
pub(super) const LIPSTICK_SHADES: [[f32; 3]; LIP_SHADE_MAX] = [
    [192.0 / 255.0, 108.0 / 255.0, 114.0 / 255.0],
    [196.0 / 255.0, 34.0 / 255.0, 44.0 / 255.0],
    [206.0 / 255.0, 62.0 / 255.0, 46.0 / 255.0],
    [186.0 / 255.0, 122.0 / 255.0, 102.0 / 255.0],
    [152.0 / 255.0, 52.0 / 255.0, 88.0 / 255.0],
    [224.0 / 255.0, 102.0 / 255.0, 82.0 / 255.0],
    [214.0 / 255.0, 96.0 / 255.0, 128.0 / 255.0],
    [146.0 / 255.0, 54.0 / 255.0, 52.0 / 255.0],
    [228.0 / 255.0, 128.0 / 255.0, 122.0 / 255.0],
    [172.0 / 255.0, 58.0 / 255.0, 48.0 / 255.0],
];

/// 8 curated blush shades (1:蜜桃粉 2:杏橘 3:玫瑰豆沙 4:微醺莓果 5:日杂奶橘 6:晒伤红 7:紫粉膨胀 8:修容裸棕)
pub(super) const BLUSH_SHADES: [[f32; 3]; BLUSH_SHADE_MAX] = [
    [236.0 / 255.0, 146.0 / 255.0, 152.0 / 255.0],
    [234.0 / 255.0, 156.0 / 255.0, 126.0 / 255.0],
    [214.0 / 255.0, 124.0 / 255.0, 136.0 / 255.0],
    [198.0 / 255.0, 92.0 / 255.0, 126.0 / 255.0],
    [238.0 / 255.0, 166.0 / 255.0, 134.0 / 255.0],
    [216.0 / 255.0, 102.0 / 255.0, 96.0 / 255.0],
    [226.0 / 255.0, 152.0 / 255.0, 188.0 / 255.0],
    [186.0 / 255.0, 134.0 / 255.0, 114.0 / 255.0],
];

/// 8 curated contact-lens iris tints (1:琥珀棕 2:混血灰 3:深邃黑 4:橄榄绿 5:雾霾蓝 6:玫瑰粉 7:焦糖金 8:紫罗兰)
pub(super) const CONTACT_SHADES: [[f32; 3]; CONTACT_SHADE_MAX] = [
    [146.0 / 255.0, 98.0 / 255.0, 56.0 / 255.0],
    [122.0 / 255.0, 134.0 / 255.0, 146.0 / 255.0],
    [32.0 / 255.0, 32.0 / 255.0, 36.0 / 255.0],
    [98.0 / 255.0, 126.0 / 255.0, 86.0 / 255.0],
    [88.0 / 255.0, 124.0 / 255.0, 166.0 / 255.0],
    [156.0 / 255.0, 102.0 / 255.0, 118.0 / 255.0],
    [168.0 / 255.0, 122.0 / 255.0, 64.0 / 255.0],
    [126.0 / 255.0, 96.0 / 255.0, 158.0 / 255.0],
];

/// 7 harmonious one-click makeup themes
pub(super) const MAKEUP_THEMES: [MakeupThemePreset; MAKEUP_THEME_MAX] = [
    MakeupThemePreset { lip_id: 4, lip_weight: 0.48, blush_id: 1, blush_weight: 0.35, contact_id: 1, contact_weight: 0.28 },  // 1 清新裸妆
    MakeupThemePreset { lip_id: 9, lip_weight: 0.62, blush_id: 5, blush_weight: 0.55, contact_id: 1, contact_weight: 0.32 },  // 2 日杂蜜桃
    MakeupThemePreset { lip_id: 2, lip_weight: 0.78, blush_id: 6, blush_weight: 0.42, contact_id: 3, contact_weight: 0.38 },  // 3 复古港风
    MakeupThemePreset { lip_id: 7, lip_weight: 0.66, blush_id: 4, blush_weight: 0.62, contact_id: 6, contact_weight: 0.34 },  // 4 纯欲微醺
    MakeupThemePreset { lip_id: 8, lip_weight: 0.72, blush_id: 8, blush_weight: 0.52, contact_id: 2, contact_weight: 0.48 },  // 5 轻欧美
    MakeupThemePreset { lip_id: 1, lip_weight: 0.44, blush_id: 7, blush_weight: 0.38, contact_id: 2, contact_weight: 0.30 },  // 6 清冷白开水
    MakeupThemePreset { lip_id: 10, lip_weight: 0.82, blush_id: 3, blush_weight: 0.46, contact_id: 3, contact_weight: 0.35 }, // 7 氛围红唇
];

#[inline]
pub(super) fn rgb_to_luma_rec601(r: f32, g: f32, b: f32) -> f32 {
    REC601_LUMA[0] * r + REC601_LUMA[1] * g + REC601_LUMA[2] * b
}

#[inline]
pub(super) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluate one of 12 original procedural studio catchlight patterns in normalized iris coordinates
/// `(nx, ny) in [-1, 1]`, returning intensity in `[0, 1]`.
#[inline]
pub(super) fn eval_catchlight_pattern(preset_id: usize, nx: f32, ny: f32) -> f32 {
    let r = nx.hypot(ny);
    if r > 0.96 {
        return 0.0;
    }
    let gauss = |cx: f32, cy: f32, rx: f32, ry: f32| -> f32 {
        let dx = (nx - cx) / rx.max(1e-4);
        let dy = (ny - cy) / ry.max(1e-4);
        let d2 = dx * dx + dy * dy;
        if d2 > 6.0 {
            0.0
        } else {
            (-0.5 * d2).exp()
        }
    };
    let box_soft = |cx: f32, cy: f32, hx: f32, hy: f32, feather: f32| -> f32 {
        let dx = (nx - cx).abs() - hx;
        let dy = (ny - cy).abs() - hy;
        let dist = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0);
        1.0 - smoothstep(-feather, feather, dist)
    };

    let raw = match preset_id {
        // 1: Classic studio softbox round + subtle opposite fill dot
        1 => gauss(-0.34, -0.34, 0.17, 0.17) + 0.45 * gauss(0.32, 0.30, 0.08, 0.08),
        // 2: Soft studio oval window (upper-left)
        2 => gauss(-0.32, -0.30, 0.24, 0.16) + 0.30 * gauss(0.28, 0.34, 0.10, 0.07),
        // 3: Twin vertical studio strip boxes
        3 => {
            0.90 * box_soft(-0.36, -0.22, 0.10, 0.22, 0.06)
                + 0.60 * box_soft(0.36, -0.18, 0.08, 0.18, 0.06)
        }
        // 4: Four-pane natural window reflection
        4 => {
            let p1 = box_soft(-0.40, -0.36, 0.09, 0.09, 0.04);
            let p2 = box_soft(-0.16, -0.36, 0.09, 0.09, 0.04);
            let p3 = box_soft(-0.40, -0.12, 0.09, 0.09, 0.04);
            let p4 = box_soft(-0.16, -0.12, 0.09, 0.09, 0.04);
            0.88 * (p1 + p2 + p3 + p4).min(1.0)
        }
        // 5: Beauty ring-light halo
        5 => {
            let ring = (-((r - 0.56) / 0.085).powi(2)).exp();
            let top_gap = smoothstep(-0.78, -0.45, ny);
            0.78 * ring * (0.55 + 0.45 * top_gap)
        }
        // 6: Crescent moon upper arc + lower rim bounce
        6 => {
            let arc = (-((r - 0.58) / 0.10).powi(2)).exp() * smoothstep(0.15, -0.35, ny);
            let lower =
                0.45 * (-((r - 0.52) / 0.11).powi(2)).exp() * smoothstep(0.05, 0.50, ny);
            (0.90 * arc + lower).min(1.0)
        }
        // 7: Crisp star-sparkle cluster
        7 => {
            let core = gauss(-0.32, -0.32, 0.11, 0.11);
            let cross = ((-((nx + 0.32) / 0.045).powi(2) - ((ny + 0.32) / 0.24).powi(2)).exp()
                + (-((nx + 0.32) / 0.24).powi(2) - ((ny + 0.32) / 0.045).powi(2)).exp())
                * 0.55;
            let dot2 = 0.65 * gauss(0.30, -0.22, 0.07, 0.07);
            let dot3 = 0.50 * gauss(-0.12, 0.38, 0.06, 0.06);
            (core + cross + dot2 + dot3).min(1.0)
        }
        // 8: Soft beauty dish upper-center
        8 => 0.92 * gauss(0.0, -0.40, 0.26, 0.15) + 0.35 * gauss(0.0, 0.44, 0.32, 0.08),
        // 9: Cinema soft-square key + micro kicker
        9 => {
            0.88 * box_soft(-0.32, -0.30, 0.15, 0.15, 0.07)
                + 0.50 * gauss(0.34, 0.26, 0.06, 0.06)
        }
        // 10: Natural outdoor sky dome + subtle lower bounce
        10 => {
            let sky = smoothstep(0.12, -0.58, ny) * (1.0 - smoothstep(0.55, 0.88, r)) * 0.72;
            let dot = 0.75 * gauss(-0.26, -0.34, 0.13, 0.11);
            (sky + dot).min(1.0)
        }
        // 11: Studio umbrella octagon soft glow
        11 => {
            0.82 * gauss(-0.28, -0.28, 0.22, 0.22)
                * (1.0 - 0.15 * (4.0 * ny.atan2(nx)).cos().abs())
        }
        // 12: Delicate dual specular pearl dots
        _ => 0.95 * gauss(-0.30, -0.30, 0.12, 0.12) + 0.70 * gauss(-0.08, -0.44, 0.065, 0.065),
    };
    // Subtle iris-edge feather so catchlight never clips harshly at limbal ring
    let edge = 1.0 - smoothstep(0.76, 0.95, r);
    (raw * edge).clamp(0.0, 1.0)
}
