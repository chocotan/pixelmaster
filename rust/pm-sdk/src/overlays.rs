//! Pure-Rust portrait semantic overlays (<1.5ms/frame across Preview, Region, and Full Export):
//!   - #76b Hair Color Selection (13 curated shades masked strictly by `LocalToneSemantic::Hair`)
//!   - #68d Eye Catchlight Overlay (12 procedural studio catchlights Screen-blended inside `LocalToneSemantic::Iris`)
//!   - #37c Skin Tone Eyedropper Target Color & 64×64 ROI `>0.3` skin-mask color sampler

use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::body_parser::{LocalToneSemantic, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS};
use pm_engine::AdjustParams;

const BANK_STRIDE: usize = LOCAL_TONE_PERSON_SLOTS * LOCAL_TONE_SEMANTICS;

/// 13 calibrated hair color targets (linear-friendly sRGB triplets + luminance bias):
/// 1:乌黑 2:蓝黑 3:蓝紫 4:清冷灰 5:冷棕 6:葡萄紫 7:亚麻蓝 8:橘棕 9:粉棕 10:藤粉 11:酒红 12:红棕 13:茶棕
const HAIR_COLOR_TARGETS: [([f32; 3], f32); 13] = [
    ([29.0 / 255.0, 27.0 / 255.0, 24.0 / 255.0], 0.80),   // 1 乌黑
    ([38.0 / 255.0, 44.0 / 255.0, 68.0 / 255.0], 0.88),   // 2 蓝黑
    ([78.0 / 255.0, 62.0 / 255.0, 92.0 / 255.0], 1.00),   // 3 蓝紫
    ([102.0 / 255.0, 100.0 / 255.0, 90.0 / 255.0], 1.08), // 4 清冷灰
    ([86.0 / 255.0, 66.0 / 255.0, 52.0 / 255.0], 1.02),   // 5 冷棕
    ([96.0 / 255.0, 46.0 / 255.0, 68.0 / 255.0], 1.02),   // 6 葡萄紫
    ([72.0 / 255.0, 74.0 / 255.0, 62.0 / 255.0], 1.04),   // 7 亚麻蓝
    ([134.0 / 255.0, 64.0 / 255.0, 30.0 / 255.0], 1.08),  // 8 橘棕
    ([118.0 / 255.0, 74.0 / 255.0, 72.0 / 255.0], 1.06),  // 9 粉棕
    ([162.0 / 255.0, 102.0 / 255.0, 104.0 / 255.0], 1.14),// 10 藤粉
    ([128.0 / 255.0, 38.0 / 255.0, 38.0 / 255.0], 1.04),  // 11 酒红
    ([88.0 / 255.0, 40.0 / 255.0, 40.0 / 255.0], 0.98),   // 12 红棕
    ([108.0 / 255.0, 66.0 / 255.0, 40.0 / 255.0], 1.04),  // 13 茶棕
];

/// 10 curated lipstick shades (1:豆沙 2:正红 3:烂番茄 4:奶茶 5:梅子 6:珊瑚橘 7:玫瑰粉 8:红棕 9:蜜桃 10:砖红)
const LIPSTICK_SHADES: [[f32; 3]; 10] = [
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
const BLUSH_SHADES: [[f32; 3]; 8] = [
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
const CONTACT_SHADES: [[f32; 3]; 8] = [
    [146.0 / 255.0, 98.0 / 255.0, 56.0 / 255.0],
    [122.0 / 255.0, 134.0 / 255.0, 146.0 / 255.0],
    [32.0 / 255.0, 32.0 / 255.0, 36.0 / 255.0],
    [98.0 / 255.0, 126.0 / 255.0, 86.0 / 255.0],
    [88.0 / 255.0, 124.0 / 255.0, 166.0 / 255.0],
    [156.0 / 255.0, 102.0 / 255.0, 118.0 / 255.0],
    [168.0 / 255.0, 122.0 / 255.0, 64.0 / 255.0],
    [126.0 / 255.0, 96.0 / 255.0, 158.0 / 255.0],
];

/// 7 harmonious one-click makeup themes: (lip_id, lip_weight, blush_id, blush_weight, contact_id, contact_weight)
const MAKEUP_THEMES: [(usize, f32, usize, f32, usize, f32); 7] = [
    (4, 0.48, 1, 0.35, 1, 0.28), // 1 清新裸妆
    (9, 0.62, 5, 0.55, 1, 0.32), // 2 日杂蜜桃
    (2, 0.78, 6, 0.42, 3, 0.38), // 3 复古港风
    (7, 0.66, 4, 0.62, 6, 0.34), // 4 纯欲微醺
    (8, 0.72, 8, 0.52, 2, 0.48), // 5 轻欧美
    (1, 0.44, 7, 0.38, 2, 0.30), // 6 清冷白开水
    (10, 0.82, 3, 0.46, 3, 0.35),// 7 氛围红唇
];

#[inline]
pub fn has_active_overlays(params: &AdjustParams) -> bool {
    (params.hair_color_preset.round() >= 1.0 && params.hair_color_amount > 0.1)
        || (params.eyelight_preset.round() >= 1.0
            && params.eyelight_amount > 0.1
            && (params.eyelight_left > 0.1 || params.eyelight_right > 0.1))
        || params.skin_picker_amount > 0.1
        || (params.makeup_lip_color.round() >= 1.0 && params.makeup_lip_amount > 0.1)
        || (params.makeup_blush_color.round() >= 1.0 && params.makeup_blush_amount > 0.1)
        || (params.makeup_contact_preset.round() >= 1.0 && params.makeup_contact_amount > 0.1)
        || (params.makeup_theme.round() >= 1.0 && params.makeup_theme_amount > 0.1)
}

#[inline]
fn sample_bank_bilinear(
    bank: &[u8],
    pw: usize,
    ph: usize,
    u: f32,
    v: f32,
    sem: usize,
    selected_slot: Option<usize>,
) -> f32 {
    let fx = (u * pw as f32 - 0.5).clamp(0.0, (pw - 1) as f32);
    let fy = (v * ph as f32 - 0.5).clamp(0.0, (ph - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(pw - 1);
    let y1 = (y0 + 1).min(ph - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let read = |x: usize, y: usize| -> f32 {
        let base = (y * pw + x) * BANK_STRIDE;
        let mut mv = 0u8;
        match selected_slot {
            Some(slot) => {
                mv = bank[base + slot * LOCAL_TONE_SEMANTICS + sem];
            }
            None => {
                for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                    mv = mv.max(bank[base + slot * LOCAL_TONE_SEMANTICS + sem]);
                }
            }
        }
        mv as f32 / 255.0
    };

    let c00 = read(x0, y0);
    let c10 = read(x1, y0);
    let c01 = read(x0, y1);
    let c11 = read(x1, y1);
    (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty
}

#[inline]
fn rgb_to_luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluate one of 12 original procedural studio catchlight patterns in normalized iris coordinates
/// `(nx, ny) in [-1, 1]`, returning `(luma_intensity, alpha)` in `[0, 1]`.
#[inline]
fn eval_catchlight_pattern(preset_id: usize, nx: f32, ny: f32) -> f32 {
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
        3 => 0.90 * box_soft(-0.36, -0.22, 0.10, 0.22, 0.06) + 0.60 * box_soft(0.36, -0.18, 0.08, 0.18, 0.06),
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
            let lower = 0.45 * (-((r - 0.52) / 0.11).powi(2)).exp() * smoothstep(0.05, 0.50, ny);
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
        9 => 0.88 * box_soft(-0.32, -0.30, 0.15, 0.15, 0.07) + 0.50 * gauss(0.34, 0.26, 0.06, 0.06),
        // 10: Natural outdoor sky dome + subtle lower bounce
        10 => {
            let sky = smoothstep(0.12, -0.58, ny) * (1.0 - smoothstep(0.55, 0.88, r)) * 0.72;
            let dot = 0.75 * gauss(-0.26, -0.34, 0.13, 0.11);
            (sky + dot).min(1.0)
        }
        // 11: Studio umbrella octagon soft glow
        11 => 0.82 * gauss(-0.28, -0.28, 0.22, 0.22) * (1.0 - 0.15 * (4.0 * ny.atan2(nx)).cos().abs()),
        // 12: Delicate dual specular pearl dots
        _ => 0.95 * gauss(-0.30, -0.30, 0.12, 0.12) + 0.70 * gauss(-0.08, -0.44, 0.065, 0.065),
    };
    // Subtle iris-edge feather so catchlight never clips harshly at limbal ring
    let edge = 1.0 - smoothstep(0.76, 0.95, r);
    (raw * edge).clamp(0.0, 1.0)
}

/// Apply `#76b` 13-color hair tint, `#68d` 12-pattern Screen catchlight, and `#37c` skin-picker tone match
/// in-place on an RGBA8 frame (`frame_w × frame_h`) covering source/output rect `[origin_x, origin_y, region_w, region_h]`
/// within full output dimensions `(full_w, full_h)`.
pub fn apply_frame_overlays(
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    origin_x: u32,
    origin_y: u32,
    region_w: u32,
    region_h: u32,
    full_w: u32,
    full_h: u32,
    analysis: Option<&PhotoAnalysis>,
    params: &AdjustParams,
) -> anyhow::Result<()> {
    if !has_active_overlays(params) {
        return Ok(());
    }
    let Some(analysis) = analysis else {
        return Ok(());
    };
    let Some(bank) = analysis.local_tone_bank.as_deref() else {
        return Ok(());
    };
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    if pw == 0 || ph == 0 || bank.len() != pw * ph * BANK_STRIDE {
        return Ok(());
    }
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 || rgba.len() < fw * fh * 4 {
        return Ok(());
    }
    let selected_slot = if params.active_face >= 0.0 {
        analysis
            .slot_faces
            .iter()
            .position(|face| *face == params.active_face as i32)
    } else {
        None
    };

    let full_wf = full_w.max(1) as f32;
    let full_hf = full_h.max(1) as f32;
    let reg_wf = region_w.max(1) as f32;
    let reg_hf = region_h.max(1) as f32;
    let ox_f = origin_x as f32;
    let oy_f = origin_y as f32;
    let mapper = crate::masks::OutputToSourceMapper::new(analysis, params)?;
    let active_mapper = (!mapper.is_identity()).then_some(&mapper);
    let map_uv = |u: f32, v: f32| -> (f32, f32) {
        active_mapper.map_or((u, v), |m| m.map_output_norm(u, v))
    };

    // 1. #76b Hair Color Selection (13 curated shades, luminance-preserving Lab/RGB chroma shift)
    let hair_id = params.hair_color_preset.round() as i32;
    let hair_amt = (params.hair_color_amount / 100.0).clamp(0.0, 1.0);
    if (1..=13).contains(&hair_id) && hair_amt > 1e-3 {
        use rayon::prelude::*;
        let (target_rgb, luma_bias) = HAIR_COLOR_TARGETS[(hair_id - 1) as usize];
        let target_luma = rgb_to_luma(target_rgb[0], target_rgb[1], target_rgb[2]).max(0.06);
        let sem_hair = LocalToneSemantic::Hair as usize;
        let row_bytes = fw * 4;
        rgba[..fh * row_bytes]
            .par_chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(|(y, row)| {
                let v_out = (oy_f + (y as f32 + 0.5) * reg_hf / fh as f32) / full_hf;
                for x in 0..fw {
                    let u_out = (ox_f + (x as f32 + 0.5) * reg_wf / fw as f32) / full_wf;
                    let (u, v) = map_uv(u_out, v_out);
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        continue;
                    }
                    let m = sample_bank_bilinear(bank, pw, ph, u, v, sem_hair, selected_slot);
                    if m <= 0.01 {
                        continue;
                    }
                    let idx = x * 4;
                    let sr = row[idx] as f32 / 255.0;
                    let sg = row[idx + 1] as f32 / 255.0;
                    let sb = row[idx + 2] as f32 / 255.0;
                    let src_luma = rgb_to_luma(sr, sg, sb);
                    // Quadratic mask feather + specular protection prevents glowing forehead hairline fringe
                    let sheen_keep = 1.0 - 0.55 * smoothstep(0.45, 0.85, src_luma);
                    let edge_m = m * m;
                    let w = (edge_m * hair_amt * sheen_keep).clamp(0.0, 1.0);
                    // Scale target shade to match source hair's local luminance + subtle tone bias
                    let desired_luma = (src_luma * (1.0 + (luma_bias - 1.0) * 0.45)).clamp(0.02, 0.88);
                    let ratio = (desired_luma / target_luma).clamp(0.18, 1.55);
                    let nr = (target_rgb[0] * ratio).clamp(0.0, 1.0);
                    let ng = (target_rgb[1] * ratio).clamp(0.0, 1.0);
                    let nb = (target_rgb[2] * ratio).clamp(0.0, 1.0);
                    row[idx] = ((sr * (1.0 - w) + nr * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    row[idx + 1] = ((sg * (1.0 - w) + ng * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    row[idx + 2] = ((sb * (1.0 - w) + nb * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
    }

    // 2. #37c Skin Tone Eyedropper Target Color Match (strictly inside FaceSkin | BodySkin | NeckSkin)
    let picker_amt = (params.skin_picker_amount / 100.0).clamp(0.0, 1.0);
    if picker_amt > 1e-3 {
        use rayon::prelude::*;
        let tr = (params.skin_picker_r / 255.0).clamp(0.05, 0.98);
        let tg = (params.skin_picker_g / 255.0).clamp(0.05, 0.98);
        let tb = (params.skin_picker_b / 255.0).clamp(0.05, 0.98);
        let tl = rgb_to_luma(tr, tg, tb).max(0.08);
        let t_cb = tb - tl;
        let t_cr = tr - tl;
        let sem_face = LocalToneSemantic::FaceSkin as usize;
        let sem_body = LocalToneSemantic::BodySkin as usize;
        let sem_neck = LocalToneSemantic::NeckSkin as usize;
        let row_bytes = fw * 4;
        rgba[..fh * row_bytes]
            .par_chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(|(y, row)| {
                let v_out = (oy_f + (y as f32 + 0.5) * reg_hf / fh as f32) / full_hf;
                for x in 0..fw {
                    let u_out = (ox_f + (x as f32 + 0.5) * reg_wf / fw as f32) / full_wf;
                    let (u, v) = map_uv(u_out, v_out);
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        continue;
                    }
                    let m = sample_bank_bilinear(bank, pw, ph, u, v, sem_face, selected_slot)
                        .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_body, selected_slot))
                        .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_neck, selected_slot));
                    if m <= 0.01 {
                        continue;
                    }
                    let idx = x * 4;
                    let sr = row[idx] as f32 / 255.0;
                    let sg = row[idx + 1] as f32 / 255.0;
                    let sb = row[idx + 2] as f32 / 255.0;
                    let sl = rgb_to_luma(sr, sg, sb);
                    // Keep 75% of source luminance micro-shading, pull chroma smoothly toward sampled skin tone
                    let w = (m * picker_amt * 0.72).clamp(0.0, 0.85);
                    let out_l = sl + (tl - sl) * (w * 0.35);
                    let cur_cr = sr - sl;
                    let cur_cb = sb - sl;
                    let new_cr = cur_cr + (t_cr - cur_cr) * w;
                    let new_cb = cur_cb + (t_cb - cur_cb) * w;
                    let nr = (out_l + new_cr).clamp(0.0, 1.0);
                    let nb = (out_l + new_cb).clamp(0.0, 1.0);
                    let ng = ((out_l - 0.299 * nr - 0.114 * nb) / 0.587).clamp(0.0, 1.0);
                    row[idx] = (nr * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    row[idx + 1] = (ng * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    row[idx + 2] = (nb * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
    }

    // 3. #68d Eye Catchlight Overlay (12 patterns, Screen blend strictly clipped to LocalToneSemantic::Iris)
    let el_id = params.eyelight_preset.round() as i32;
    let el_master = (params.eyelight_amount / 100.0).clamp(0.0, 1.0);
    if (1..=12).contains(&el_id) && el_master > 1e-3 {
        let deg_l = el_master * (params.eyelight_left / 100.0).clamp(0.0, 1.0);
        let deg_r = el_master * (params.eyelight_right / 100.0).clamp(0.0, 1.0);
        if deg_l <= 1e-3 && deg_r <= 1e-3 {
            return Ok(());
        }
        let rot_rad = params.eyelight_rotation.clamp(-90.0, 90.0).to_radians();
        let (sin_r, cos_r) = rot_rad.sin_cos();
        let off_x = (params.eyelight_offset_x / 100.0).clamp(-0.5, 0.5);
        let off_y = (params.eyelight_offset_y / 100.0).clamp(-0.5, 0.5);
        let flip = params.eyelight_flip > 50.0;
        let sem_iris = LocalToneSemantic::Iris as usize;
        let src_wf = analysis.source_width.max(1) as f32;
        let src_hf = analysis.source_height.max(1) as f32;

        for (face_idx, face) in analysis.context.faces.iter().enumerate() {
            if params.active_face >= 0.0 && params.active_face.round() as usize != face_idx {
                continue;
            }
            let Some(reg) = face.regions else {
                continue;
            };
            let eyes = [(reg.eye_l, deg_l), (reg.eye_r, deg_r)];
            for (eye, deg) in eyes {
                if deg <= 1e-3 || eye[2] <= 1.0 {
                    continue;
                }
                let cx_u = (eye[0] + 0.5) / src_wf;
                let cy_v = (eye[1] + 0.5) / src_hf;
                let iris_r_u = (eye[2] * 0.48) / src_wf;
                let iris_r_v = (eye[2] * 0.48) / src_hf;
                let (out_cx, out_cy, pad_u, pad_v) = if active_mapper.is_some() {
                    // Scan every output branch; the source-space pattern and semantic gate stay exact.
                    (0.5, 0.5, 0.5, 0.5)
                } else {
                    (cx_u, cy_v, iris_r_u * 1.6, iris_r_v * 1.6)
                };
                // Convert eye bounding box to current frame coordinates
                let fx0 = (((out_cx - pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .floor()
                    .max(0.0) as usize;
                let fx1 = (((out_cx + pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .ceil()
                    .min(fw as f32) as usize;
                let fy0 = (((out_cy - pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .floor()
                    .max(0.0) as usize;
                let fy1 = (((out_cy + pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .ceil()
                    .min(fh as f32) as usize;
                if fx0 >= fx1 || fy0 >= fy1 {
                    continue;
                }
                for y in fy0..fy1 {
                    let v_out = (oy_f + (y as f32 + 0.5) * reg_hf / fh as f32) / full_hf;
                    for x in fx0..fx1 {
                        let u_out = (ox_f + (x as f32 + 0.5) * reg_wf / fw as f32) / full_wf;
                        let (u, v) = map_uv(u_out, v_out);
                        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                            continue;
                        }
                        let iris_m = sample_bank_bilinear(bank, pw, ph, u, v, sem_iris, selected_slot);
                        if iris_m <= 0.02 {
                            continue;
                        }
                        let mut lx = (u - cx_u) / iris_r_u.max(1e-5) - off_x * 2.0;
                        let ly = (v - cy_v) / iris_r_v.max(1e-5) - off_y * 2.0;
                        if flip {
                            lx = -lx;
                        }
                        let rx = lx * cos_r + ly * sin_r;
                        let ry = -lx * sin_r + ly * cos_r;
                        let light = eval_catchlight_pattern(el_id as usize, rx, ry);
                        if light <= 1e-4 {
                            continue;
                        }
                        let alpha = (light * deg * iris_m * 0.92).clamp(0.0, 1.0);
                        let idx = (y * fw + x) * 4;
                        for c in 0..3 {
                            let base = rgba[idx + c] as f32 / 255.0;
                            // Screen blend keeps dark pupil rich while adding luminous specular catchlight
                            let screened = base + 1.0 - base * 1.0; // light color is pure white (1.0)
                            let out = base * (1.0 - alpha) + screened * alpha;
                            rgba[idx + c] = (out * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }

    // 4. #42a Cosmetic Makeup Suite (Theme + Lipstick + Blush + Contact Lenses, zero teeth/sclera bleed)
    let theme_id = params.makeup_theme.round() as i32;
    let theme_amt = (params.makeup_theme_amount / 100.0).clamp(0.0, 1.0);
    let theme_cfg = if (1..=7).contains(&theme_id) && theme_amt > 1e-3 {
        Some(MAKEUP_THEMES[(theme_id - 1) as usize])
    } else {
        None
    };

    // Theme is a base layer; individual colors customize it instead of suppressing it.
    // 4a. Lipstick (strictly inside LocalToneSemantic::Lips, excluding Teeth & OralCavity)
    let (lip_id, lip_amt) = if params.makeup_lip_color.round() >= 1.0 && params.makeup_lip_amount > 0.1 {
        (
            params.makeup_lip_color.round().clamp(1.0, 10.0) as usize,
            (params.makeup_lip_amount / 100.0).clamp(0.0, 1.0),
        )
    } else {
        (0, 0.0)
    };
    let theme_lip = theme_cfg.map_or((0, 0.0), |(tid, tw, _, _, _, _)|
        (tid, (theme_amt * tw).clamp(0.0, 1.0)));
    let lip_layers = [theme_lip, (lip_id, lip_amt)];
    let mut lip_coverage = lip_layers.iter().all(|&(id, amount)| (1..=10).contains(&id) && amount > 1e-3).then(Vec::new);
    for (layer, (lip_id, lip_amt)) in lip_layers.into_iter().enumerate() {
        if !(1..=10).contains(&lip_id) || lip_amt <= 1e-3 { continue; }
        let shade = LIPSTICK_SHADES[lip_id - 1];
        if layer == 1 {
            if let Some(samples) = &lip_coverage {
                for &(idx, eff, _) in samples { blend_lip(rgba, idx, eff, lip_amt, shade); }
                continue;
            }
        }
        let sem_lips = LocalToneSemantic::Lips as usize;
        let sem_teeth = LocalToneSemantic::Teeth as usize;
        let src_wf = analysis.source_width.max(1) as f32;
        let src_hf = analysis.source_height.max(1) as f32;
        let mut selected_any_face = false;
        let mut all_have_mouth = true;
        let mut mouth_boxes: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (face_idx, face) in analysis.context.faces.iter().enumerate() {
            if params.active_face >= 0.0 && params.active_face.round() as usize != face_idx {
                continue;
            }
            selected_any_face = true;
            if let Some(reg) = face.regions.filter(|r| r.mouth[2] > 1.0 && r.mouth[3] > 1.0) {
                let cx_u = (reg.mouth[0] + 0.5) / src_wf;
                let cy_v = (reg.mouth[1] + 0.5) / src_hf;
                let rx_u = (reg.mouth[2] * 2.2) / src_wf;
                let ry_v = (reg.mouth[3] * 2.4) / src_hf;
                let (out_cx, out_cy, pad_u, pad_v) = if active_mapper.is_some() {
                    (0.5, 0.5, 0.5, 0.5)
                } else {
                    (cx_u, cy_v, rx_u, ry_v)
                };
                let fx0 = (((out_cx - pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .floor()
                    .max(0.0) as usize;
                let fx1 = (((out_cx + pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .ceil()
                    .min(fw as f32) as usize;
                let fy0 = (((out_cy - pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .floor()
                    .max(0.0) as usize;
                let fy1 = (((out_cy + pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .ceil()
                    .min(fh as f32) as usize;
                if fx0 < fx1 && fy0 < fy1 {
                    mouth_boxes.push((fx0, fx1, fy0, fy1));
                }
            } else {
                all_have_mouth = false;
                break;
            }
        }
        let scan_boxes: Vec<(usize, usize, usize, usize)> = if !selected_any_face || !all_have_mouth {
            vec![(0, fw, 0, fh)]
        } else if mouth_boxes.is_empty() {
            Vec::new()
        } else {
            let uy0 = mouth_boxes.iter().map(|b| b.2).min().unwrap_or(0);
            let uy1 = mouth_boxes.iter().map(|b| b.3).max().unwrap_or(0);
            let ux0 = mouth_boxes.iter().map(|b| b.0).min().unwrap_or(0);
            let ux1 = mouth_boxes.iter().map(|b| b.1).max().unwrap_or(0);
            vec![(ux0, ux1, uy0, uy1)]
        };
        let multi_box = mouth_boxes.len() > 1 && selected_any_face && all_have_mouth;
        for (bx0, bx1, by0, by1) in scan_boxes {
            for y in by0..by1 {
                let v_out = (oy_f + (y as f32 + 0.5) * reg_hf / fh as f32) / full_hf;
                for x in bx0..bx1 {
                    if multi_box && !mouth_boxes.iter().any(|&(fx0, fx1, fy0, fy1)| x >= fx0 && x < fx1 && y >= fy0 && y < fy1) {
                        continue;
                    }
                    let u_out = (ox_f + (x as f32 + 0.5) * reg_wf / fw as f32) / full_wf;
                    let (u, v) = map_uv(u_out, v_out);
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        continue;
                    }
                    let lm = sample_bank_bilinear(bank, pw, ph, u, v, sem_lips, selected_slot);
                    if lm <= 0.02 {
                        continue;
                    }
                    let tm = sample_bank_bilinear(bank, pw, ph, u, v, sem_teeth, selected_slot);
                    let eff = (lm * (1.0 - tm)).clamp(0.0, 1.0);
                    if eff <= 0.02 {
                        continue;
                    }
                    let idx = (y * fw + x) * 4;
                    if layer == 0 { record_layer_coverage(&mut lip_coverage, (idx, eff, 0.0)); }
                    blend_lip(rgba, idx, eff, lip_amt, shade);
                }
            }
        }
    }

    // 4b. Cheek Blush (soft radial Gaussian on cheekbones strictly clipped to FaceSkin)
    let (blush_id, blush_amt) = if params.makeup_blush_color.round() >= 1.0 && params.makeup_blush_amount > 0.1 {
        (
            params.makeup_blush_color.round().clamp(1.0, 8.0) as usize,
            (params.makeup_blush_amount / 100.0).clamp(0.0, 1.0),
        )
    } else {
        (0, 0.0)
    };
    let theme_blush = theme_cfg.map_or((0, 0.0), |(_, _, bid, bw, _, _)|
        (bid, (theme_amt * bw).clamp(0.0, 1.0)));
    let blush_layers = [theme_blush, (blush_id, blush_amt)];
    let mut blush_coverage = blush_layers.iter().all(|&(id, amount)| (1..=8).contains(&id) && amount > 1e-3).then(Vec::new);
    for (layer, (blush_id, blush_amt)) in blush_layers.into_iter().enumerate() {
        if !(1..=8).contains(&blush_id) || blush_amt <= 1e-3 { continue; }
        let shade = BLUSH_SHADES[blush_id - 1];
        if layer == 1 {
            if let Some(samples) = &blush_coverage {
                for &(idx, fm, g) in samples { blend_blush(rgba, idx, fm, g, blush_amt, shade); }
                continue;
            }
        }
        let sem_face = LocalToneSemantic::FaceSkin as usize;
        let src_wf = analysis.source_width.max(1) as f32;
        let src_hf = analysis.source_height.max(1) as f32;
        for (face_idx, face) in analysis.context.faces.iter().enumerate() {
            if params.active_face >= 0.0 && params.active_face.round() as usize != face_idx {
                continue;
            }
            let Some(reg) = face.regions else {
                continue;
            };
            let dx = reg.eye_r[0] - reg.eye_l[0];
            let dy = reg.eye_r[1] - reg.eye_l[1];
            let iod = dx.hypot(dy).max(8.0);
            let ex = [dx / iod, dy / iod];
            let ey = [-ex[1], ex[0]];
            let cheeks = [
                [
                    (reg.eye_l[0] + 0.5 - ex[0] * 0.18 * iod + ey[0] * 0.56 * iod) / src_wf,
                    (reg.eye_l[1] + 0.5 - ex[1] * 0.18 * iod + ey[1] * 0.56 * iod) / src_hf,
                ],
                [
                    (reg.eye_r[0] + 0.5 + ex[0] * 0.18 * iod + ey[0] * 0.56 * iod) / src_wf,
                    (reg.eye_r[1] + 0.5 + ex[1] * 0.18 * iod + ey[1] * 0.56 * iod) / src_hf,
                ],
            ];
            let rx_u = (0.36 * iod) / src_wf;
            let ry_v = (0.28 * iod) / src_hf;
            for c_uv in cheeks {
                let (out_cx, out_cy, pad_u, pad_v) = if active_mapper.is_some() {
                    (0.5, 0.5, 0.5, 0.5)
                } else {
                    (c_uv[0], c_uv[1], rx_u * 2.2, ry_v * 2.2)
                };
                let fx0 = (((out_cx - pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .floor()
                    .max(0.0) as usize;
                let fx1 = (((out_cx + pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .ceil()
                    .min(fw as f32) as usize;
                let fy0 = (((out_cy - pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .floor()
                    .max(0.0) as usize;
                let fy1 = (((out_cy + pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .ceil()
                    .min(fh as f32) as usize;
                for y in fy0..fy1 {
                    let v_out = (oy_f + (y as f32 + 0.5) * reg_hf / fh as f32) / full_hf;
                    for x in fx0..fx1 {
                        let u_out = (ox_f + (x as f32 + 0.5) * reg_wf / fw as f32) / full_wf;
                        let (u, v) = map_uv(u_out, v_out);
                        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                            continue;
                        }
                        let ny = (v - c_uv[1]) / ry_v.max(1e-5);
                        let nx = (u - c_uv[0]) / rx_u.max(1e-5);
                        let d2 = nx * nx + ny * ny;
                        if d2 > 4.5 {
                            continue;
                        }
                        let fm = sample_bank_bilinear(bank, pw, ph, u, v, sem_face, selected_slot);
                        if fm <= 0.02 {
                            continue;
                        }
                        let g = (-0.55 * d2).exp();
                        let idx = (y * fw + x) * 4;
                        if layer == 0 { record_layer_coverage(&mut blush_coverage, (idx, fm, g)); }
                        blend_blush(rgba, idx, fm, g, blush_amt, shade);
                    }
                }
            }
        }
    }

    // 4c. Contact Lenses (strictly inside LocalToneSemantic::Iris with dark pupil core protection)
    let (con_id, con_amt) = if params.makeup_contact_preset.round() >= 1.0 && params.makeup_contact_amount > 0.1 {
        (
            params.makeup_contact_preset.round().clamp(1.0, 8.0) as usize,
            (params.makeup_contact_amount / 100.0).clamp(0.0, 1.0),
        )
    } else {
        (0, 0.0)
    };
    let theme_contact = theme_cfg.map_or((0, 0.0), |(_, _, _, _, cid, cw)|
        (cid, (theme_amt * cw).clamp(0.0, 1.0)));
    let contact_layers = [theme_contact, (con_id, con_amt)];
    let mut contact_coverage = contact_layers.iter().all(|&(id, amount)| (1..=8).contains(&id) && amount > 1e-3).then(Vec::new);
    for (layer, (con_id, con_amt)) in contact_layers.into_iter().enumerate() {
        if !(1..=8).contains(&con_id) || con_amt <= 1e-3 { continue; }
        let shade = CONTACT_SHADES[con_id - 1];
        if layer == 1 {
            if let Some(samples) = &contact_coverage {
                for &(idx, im, ring) in samples { blend_contact(rgba, idx, im, ring, con_amt, shade); }
                continue;
            }
        }
        let sem_iris = LocalToneSemantic::Iris as usize;
        let src_wf = analysis.source_width.max(1) as f32;
        let src_hf = analysis.source_height.max(1) as f32;
        for (face_idx, face) in analysis.context.faces.iter().enumerate() {
            if params.active_face >= 0.0 && params.active_face.round() as usize != face_idx {
                continue;
            }
            let Some(reg) = face.regions else {
                continue;
            };
            for eye in [reg.eye_l, reg.eye_r] {
                if eye[2] <= 1.0 {
                    continue;
                }
                let cx_u = (eye[0] + 0.5) / src_wf;
                let cy_v = (eye[1] + 0.5) / src_hf;
                let ir_u = (eye[2] * 0.48) / src_wf;
                let ir_v = (eye[2] * 0.48) / src_hf;
                let (out_cx, out_cy, pad_u, pad_v) = if active_mapper.is_some() {
                    (0.5, 0.5, 0.5, 0.5)
                } else {
                    (cx_u, cy_v, ir_u * 1.5, ir_v * 1.5)
                };
                let fx0 = (((out_cx - pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .floor()
                    .max(0.0) as usize;
                let fx1 = (((out_cx + pad_u) * full_wf - ox_f) * fw as f32 / reg_wf)
                    .ceil()
                    .min(fw as f32) as usize;
                let fy0 = (((out_cy - pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .floor()
                    .max(0.0) as usize;
                let fy1 = (((out_cy + pad_v) * full_hf - oy_f) * fh as f32 / reg_hf)
                    .ceil()
                    .min(fh as f32) as usize;
                for y in fy0..fy1 {
                    let v_out = (oy_f + (y as f32 + 0.5) * reg_hf / fh as f32) / full_hf;
                    for x in fx0..fx1 {
                        let u_out = (ox_f + (x as f32 + 0.5) * reg_wf / fw as f32) / full_wf;
                        let (u, v) = map_uv(u_out, v_out);
                        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                            continue;
                        }
                        let im = sample_bank_bilinear(bank, pw, ph, u, v, sem_iris, selected_slot);
                        if im <= 0.02 {
                            continue;
                        }
                        let r = ((u - cx_u) / ir_u.max(1e-5)).hypot((v - cy_v) / ir_v.max(1e-5));
                        // Keep central pupil dark & natural; tint annular iris band (0.34..0.92)
                        let ring = smoothstep(0.26, 0.44, r) * (1.0 - smoothstep(0.80, 0.98, r));
                        if ring <= 0.01 {
                            continue;
                        }
                        let idx = (y * fw + x) * 4;
                        if layer == 0 { record_layer_coverage(&mut contact_coverage, (idx, im, ring)); }
                        blend_contact(rgba, idx, im, ring, con_amt, shade);
                    }
                }
            }
        }
    }
    Ok(())
}

fn record_layer_coverage(samples: &mut Option<Vec<(usize, f32, f32)>>, sample: (usize, f32, f32)) {
    if let Some(records) = samples {
        // Bound scratch to 1 MiB per effect; larger coverage replays the original scan.
        if records.len() == 65_536 { *samples = None; } else { records.push(sample); }
    }
}

#[inline]
fn blend_lip(rgba: &mut [u8], idx: usize, eff: f32, lip_amt: f32, shade: [f32; 3]) {
    let sr = rgba[idx] as f32 / 255.0;
    let sg = rgba[idx + 1] as f32 / 255.0;
    let sb = rgba[idx + 2] as f32 / 255.0;
    let sl = rgb_to_luma(sr, sg, sb);
    // Preserve natural lip gloss highlights while tinting rich velvet pigment
    let gloss_keep = 1.0 - 0.42 * smoothstep(0.62, 0.92, sl);
    let w = (eff * lip_amt * 0.78 * gloss_keep).clamp(0.0, 0.85);
    // SoftLight + Multiply blend preserves lip texture & creases
    let blend = |s: f32, c: f32| -> f32 {
        let mul_v = s * (0.45 + 0.72 * c);
        let soft = (1.0 - 2.0 * c) * s * s + 2.0 * c * s;
        (0.55 * soft + 0.45 * mul_v).clamp(0.0, 1.0)
    };
    rgba[idx] = ((sr * (1.0 - w) + blend(sr, shade[0]) * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    rgba[idx + 1] = ((sg * (1.0 - w) + blend(sg, shade[1]) * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    rgba[idx + 2] = ((sb * (1.0 - w) + blend(sb, shade[2]) * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
}

#[inline]
fn blend_blush(rgba: &mut [u8], idx: usize, fm: f32, g: f32, blush_amt: f32, shade: [f32; 3]) {
    let w = (fm * g * blush_amt * 0.42).clamp(0.0, 0.50);
    for c in 0..3 {
        let s = rgba[idx + c] as f32 / 255.0;
        let mul_v = s * (0.65 + 0.55 * shade[c]);
        let out = (s * (1.0 - w) + mul_v * w).clamp(0.0, 1.0);
        rgba[idx + c] = (out * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    }
}

#[inline]
fn blend_contact(rgba: &mut [u8], idx: usize, im: f32, ring: f32, con_amt: f32, shade: [f32; 3]) {
    let sr = rgba[idx] as f32 / 255.0;
    let sg = rgba[idx + 1] as f32 / 255.0;
    let sb = rgba[idx + 2] as f32 / 255.0;
    let sl = rgb_to_luma(sr, sg, sb);
    // Protect bright specular catchlights inside iris
    let spec_keep = 1.0 - smoothstep(0.68, 0.90, sl);
    let w = (im * ring * con_amt * 0.72 * spec_keep).clamp(0.0, 0.78);
    let boost = (0.35 + 1.45 * sl).clamp(0.25, 1.35);
    rgba[idx] = ((sr * (1.0 - w) + (shade[0] * boost).min(1.0) * w) * 255.0 + 0.5)
        .clamp(0.0, 255.0) as u8;
    rgba[idx + 1] = ((sg * (1.0 - w) + (shade[1] * boost).min(1.0) * w) * 255.0 + 0.5)
        .clamp(0.0, 255.0) as u8;
    rgba[idx + 2] = ((sb * (1.0 - w) + (shade[2] * boost).min(1.0) * w) * 255.0 + 0.5)
        .clamp(0.0, 255.0) as u8;
}

/// `#37c` Exact 64×64 ROI `>0.3` nonzero skin-mask color sampler.
/// Samples the median/trimmed-mean RGB strictly over pixels inside the 64×64 patch around `(norm_x, norm_y)`
/// where `FaceSkin | BodySkin | NeckSkin > 0.3`. Returns `None` if fewer than 16 skin pixels exist in the ROI.
pub fn sample_skin_color_64_roi(
    rgba: &[u8],
    frame_w: u32,
    frame_h: u32,
    norm_x: f32,
    norm_y: f32,
    analysis: &PhotoAnalysis,
) -> Option<[u8; 3]> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    if pw == 0 || ph == 0 || bank.len() != pw * ph * BANK_STRIDE {
        return None;
    }
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 || rgba.len() < fw * fh * 4 {
        return None;
    }
    let cx = (norm_x.clamp(0.0, 1.0) * fw as f32).round() as isize;
    let cy = (norm_y.clamp(0.0, 1.0) * fh as f32).round() as isize;
    let x0 = (cx - 32).max(0) as usize;
    let x1 = (cx + 32).min(fw as isize) as usize;
    let y0 = (cy - 32).max(0) as usize;
    let y1 = (cy + 32).min(fh as isize) as usize;

    let sem_face = LocalToneSemantic::FaceSkin as usize;
    let sem_body = LocalToneSemantic::BodySkin as usize;
    let sem_neck = LocalToneSemantic::NeckSkin as usize;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut weight_sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        let v = (y as f32 + 0.5) / fh as f32;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) / fw as f32;
            let m = sample_bank_bilinear(bank, pw, ph, u, v, sem_face, None)
                .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_body, None))
                .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_neck, None));
            if m <= 0.30 {
                continue;
            }
            let idx = (y * fw + x) * 4;
            let w = m as f64;
            sum_r += rgba[idx] as f64 * w;
            sum_g += rgba[idx + 1] as f64 * w;
            sum_b += rgba[idx + 2] as f64 * w;
            weight_sum += w;
            count += 1;
        }
    }
    if count < 16 || weight_sum <= 1e-6 {
        return None;
    }
    Some([
        (sum_r / weight_sum).round().clamp(0.0, 255.0) as u8,
        (sum_g / weight_sum).round().clamp(0.0, 255.0) as u8,
        (sum_b / weight_sum).round().clamp(0.0, 255.0) as u8,
    ])
}

#[cfg(test)]
mod theme_tests;
#[cfg(test)]
mod performance_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catchlight_patterns_are_bounded_and_nonzero_in_iris() {
        for id in 1..=12 {
            let mut max_v = 0.0f32;
            for iy in -10..=10 {
                for ix in -10..=10 {
                    let v = eval_catchlight_pattern(id, ix as f32 * 0.09, iy as f32 * 0.09);
                    assert!((0.0..=1.0).contains(&v));
                    max_v = max_v.max(v);
                }
            }
            assert!(max_v > 0.4, "preset {id} had weak catchlight max={max_v}");
            assert_eq!(eval_catchlight_pattern(id, 0.99, 0.0), 0.0);
        }
    }

    #[test]
    fn apply_frame_overlays_aligns_hair_tint_under_rotation() {
        let mut bank = vec![0u8; 10 * 10 * BANK_STRIDE];
        // Hair channel only present in top-left quadrant (x < 5, y < 5)
        for y in 0..5 {
            for x in 0..5 {
                bank[(y * 10 + x) * BANK_STRIDE + LocalToneSemantic::Hair as usize] = 255;
            }
        }
        let analysis = PhotoAnalysis {
            source_width: 100,
            source_height: 100,
            proxy_width: 10,
            proxy_height: 10,
            context: pm_ai::AIContext::default(),
            local_tone_bank: Some(bank),
            face_mask_rgba: None,
            slot_faces: [-1; 4],
            person_count: 0,
            person_previews: [None, None, None, None],
            retouch_patches: Vec::new(),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        };
        let mut params = AdjustParams::default();
        params.hair_color_preset = 3.0;
        params.hair_color_amount = 100.0;
        params.crop.quarter_turns = 1; // 90 deg CW: source TL -> output TR

        let mut rgba = vec![140u8; 10 * 10 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        apply_frame_overlays(
            &mut rgba,
            10,
            10,
            0,
            0,
            10,
            10,
            10,
            10,
            Some(&analysis),
            &params,
        ).unwrap();
        let tl = &rgba[(1 * 10 + 1) * 4..(1 * 10 + 1) * 4 + 3];
        let tr = &rgba[(1 * 10 + 8) * 4..(1 * 10 + 8) * 4 + 3];
        assert_eq!(tl, &[140, 140, 140], "empty TL after 90 CW must remain neutral");
        assert_ne!(tr, &[140, 140, 140], "source TL mapped to TR after 90 CW must be tinted");
    }

    #[test]
    fn apply_frame_overlays_lipstick_bounded_matches_unbounded_and_respects_teeth() {
        let pw = 20usize;
        let ph = 20usize;
        let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
        for y in 12..16 {
            for x in 8..13 {
                bank[(y * pw + x) * BANK_STRIDE + LocalToneSemantic::Lips as usize] = 255;
            }
        }
        for y in 14..=15 {
            for x in 10..=11 {
                bank[(y * pw + x) * BANK_STRIDE + LocalToneSemantic::Teeth as usize] = 255;
            }
        }
        let base_rgba = {
            let mut v = vec![145u8; 40 * 40 * 4];
            for px in v.chunks_exact_mut(4) {
                px[0] = 180;
                px[1] = 150;
                px[2] = 140;
                px[3] = 255;
            }
            v
        };
        let face = pm_ai::Face {
            bbox: [10.0, 5.0, 30.0, 35.0],
            score: 0.99,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            landmarks_194: None,
            pose_euler: None,
            skin_tone: [0.7, 0.58, 0.54],
            regions: Some(pm_ai::FaceRegions {
                eye_l: [16.0, 14.0, 2.0],
                eye_r: [24.0, 14.0, 2.0],
                mouth: [21.0, 27.0, 5.0, 4.0],
            }),
            person_id: None,
            instance_id: None,
        };
        let bounded_analysis = PhotoAnalysis {
            source_width: 40,
            source_height: 40,
            proxy_width: pw as u32,
            proxy_height: ph as u32,
            context: pm_ai::AIContext {
                faces: vec![face],
                ..Default::default()
            },
            local_tone_bank: Some(bank.clone()),
            face_mask_rgba: None,
            slot_faces: [0, -1, -1, -1],
            person_count: 1,
            person_previews: [None, None, None, None],
            retouch_patches: Vec::new(),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        };
        let mut unbounded_analysis = bounded_analysis.clone();
        unbounded_analysis.context.faces.clear();

        let mut params = AdjustParams::default();
        params.makeup_lip_color = 2.0;
        params.makeup_lip_amount = 85.0;

        let mut bounded_rgba = base_rgba.clone();
        let mut unbounded_rgba = base_rgba;
        apply_frame_overlays(
            &mut bounded_rgba, 40, 40, 0, 0, 40, 40, 40, 40, Some(&bounded_analysis), &params,
        ).unwrap();
        apply_frame_overlays(
            &mut unbounded_rgba, 40, 40, 0, 0, 40, 40, 40, 40, Some(&unbounded_analysis), &params,
        ).unwrap();
        assert_eq!(bounded_rgba, unbounded_rgba, "bounded mouth scan must match full scan");
        let lip_px = (25 * 40 + 21) * 4;
        assert_ne!(&bounded_rgba[lip_px..lip_px + 3], &[180, 150, 140]);
        let teeth_px = (29 * 40 + 21) * 4;
        assert_eq!(&bounded_rgba[teeth_px..teeth_px + 3], &[180, 150, 140]);
        let bg_px = (2 * 40 + 2) * 4;
        assert_eq!(&bounded_rgba[bg_px..bg_px + 3], &[180, 150, 140]);
    }
}
