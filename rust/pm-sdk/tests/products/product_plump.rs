//! Full-face plumping through the SDK. Rectangles are fixed annotations on neutral
//! 1000×1500 real portraits and the 1024×1024 dedicated portrait.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
struct Portrait {
    name: &'static str,
    face: Rect,
    guards: &'static [Rect],
}

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_plump = amount;
    r
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn orientation(
    out: &Path,
    s: &mut Session,
    p: &Portrait,
    base: &RgbaImage,
    full: &RgbaImage,
    (w, h): (u32, u32),
) -> Result<()> {
    // Check integer-coordinate identity separately from the fitted preview.
    let [l, t, r, b] = p.face.map(|v| v * h / base.height());
    let native = s.render_region(&recipe(0.), l, t, r - l, b - t, false)?;
    for (label, turns, flip_h) in [
        ("rotate", 1, false),
        ("mirror", 0, true),
        ("both", 1, true),
        ("rotate180", 2, false),
        ("vertical", 2, true),
        ("rotate270", 3, false),
        ("anti_diagonal", 3, true),
    ] {
        if turns > 1 && p.name != "plump_01" {
            continue;
        }
        let mut edit = recipe(0.);
        edit.params.crop.quarter_turns = turns;
        edit.params.crop.flip_h = flip_h;
        let restore = |mut frame: RgbaImage| {
            if flip_h {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            match turns {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            }
        };
        let [x, y, x2, y2] = match turns {
            1 => [h - b, l, h - t, r],
            2 => [w - r, h - b, w - l, h - t],
            3 => [t, w - r, b, w - l],
            _ => [l, t, r, b],
        };
        let width = if turns % 2 == 0 { w } else { h };
        let left = if flip_h { width - x2 } else { x };
        let patch = s.render_region(&edit, left, y, x2 - x, y2 - y, false)?;
        let patch =
            RgbaImage::from_raw(x2 - x, y2 - y, patch.rgba).context("原尺寸区域数据不完整")?;
        let native_equal = restore(patch).as_raw() == &native.rgba;
        let neutral = restore(qa::preview(s, &edit, 1500)?);
        edit.params.retouch_plump = 100.;
        let edited = restore(qa::preview(s, &edit, 1500)?);
        ensure!(
            neutral.dimensions() == base.dimensions() && edited.dimensions() == base.dimensions(),
            "方向还原后预览尺寸不符"
        );
        let (mut dot, mut a2, mut b2, mut peak, mut spill) = (0., 0., 0., 0u8, 0);
        let (mut neutral_peak, mut effect_peak) = (0u8, 0f64);
        for (x, y, src) in base.enumerate_pixels() {
            let q = edited[(x, y)];
            if q != neutral[(x, y)]
                && (!inside(p.face, x, y) || p.guards.iter().any(|&r| inside(r, x, y)))
            {
                spill += 1;
            }
            for c in 0..3 {
                let a = f64::from(full[(x, y)][c]) - f64::from(src[c]);
                let b = f64::from(q[c]) - f64::from(neutral[(x, y)][c]);
                dot += a * b;
                a2 += a * a;
                b2 += b * b;
                peak = peak.max(full[(x, y)][c].abs_diff(q[c]));
                neutral_peak = neutral_peak.max(src[c].abs_diff(neutral[(x, y)][c]));
                effect_peak = effect_peak.max((a - b).abs());
            }
        }
        let cosine = dot / (a2 * b2).sqrt().max(1.);
        let ratio = (b2 / a2.max(1.)).sqrt();
        qa::record(
            out,
            &format!("plump.{}.{label}", p.name),
            "还原方向后的丰盈分布、幅值及保护",
            native_equal
                && neutral_peak <= u8::from(h != base.height())
                && effect_peak <= 1.
                && cosine >= 0.99
                && (0.95..=1.05).contains(&ratio)
                && spill == 0,
            json!({"quarter_turns":turns,"flip_h":flip_h,"native_exact":native_equal,
                "base_exact":neutral==*base,"neutral_peak":neutral_peak,"effect_peak":effect_peak,
                "cos":cosine,"ratio":ratio,"peak_mismatch":peak,"spill":spill}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, p: Portrait) -> Result<()> {
    let name = p.name;
    let dedicated = name == "plump_01";
    let input = if dedicated {
        qa::suites().join("plump_50/images/plump_01.png")
    } else {
        qa::photo(&format!("{name}.jpg"))?
    };
    let mut s = qa::session(&input)?;
    // The first edit must trigger face analysis without an explicit analyze call.
    let full = qa::preview(&mut s, &recipe(100.), 1500)?;
    let face_count = s
        .analysis_snapshot()
        .context("丰盈首次编辑没有人像分析结果")?
        .context
        .faces
        .len();
    let half = qa::preview(&mut s, &recipe(50.), 1500)?;
    let base = qa::preview(&mut s, &recipe(0.), 1500)?;
    let dim = if dedicated {
        (1024, 1024)
    } else {
        (1000, 1500)
    };
    ensure!(
        [&base, &half, &full]
            .iter()
            .all(|im| im.dimensions() == dim),
        "{name} 实拍标注与预览尺寸不符"
    );
    let mut guards = vec![0; p.guards.len()];
    let (mut outside, mut alpha, mut peak, mut visible, mut bright) = (0, 0, 0u8, 0, 0);
    let (mut dot, mut power, mut dy_sum) = (0., 0., 0.);
    // The reference lifts this subject's forehead, midface and hollow cheeks.
    // The same subject's central chin is already lit and should stay quiet.
    let regions = [
        [420, 240, 600, 310],
        [333, 490, 425, 569],
        [605, 490, 690, 570],
        [300, 600, 380, 686],
        [650, 600, 735, 686],
    ];
    let chin = [465, 766, 548, 810];
    let mut chin_peak = 0;
    let mut lifted = [0; 5];
    for (x, y, src) in base.enumerate_pixels() {
        let (q, m) = (full[(x, y)], half[(x, y)]);
        if q == *src && m == *src {
            continue;
        }
        alpha += usize::from(src[3] != q[3] || src[3] != m[3]);
        outside += usize::from(!inside(p.face, x, y));
        for (&r, n) in p.guards.iter().zip(&mut guards) {
            *n += usize::from(inside(r, x, y));
        }
        let d = [0, 1, 2].map(|c| f64::from(q[c]) - f64::from(src[c]));
        let dy = 0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2];
        dy_sum += dy;
        bright += usize::from(dy >= 3.);
        if dedicated && dy >= 3. {
            for (&r, n) in regions.iter().zip(&mut lifted) {
                *n += usize::from(inside(r, x, y));
            }
        }
        let diff = (0..3).map(|c| q[c].abs_diff(src[c])).max().unwrap();
        if dedicated && inside(chin, x, y) {
            chin_peak = chin_peak.max(diff);
        }
        peak = peak.max(diff);
        visible += usize::from(diff >= 3);
        for c in 0..3 {
            dot += d[c] * (f64::from(m[c]) - f64::from(src[c]));
            power += d[c] * d[c];
        }
    }
    let gain = dot / power.max(1.);
    qa::record(
        out,
        &format!("plump.{name}.effect"),
        "面部丰盈首调、提亮和半档响应",
        face_count > 0 && bright >= 20 && dy_sum > 0. && (gain - 0.5).abs() <= 0.08,
        json!({"faces":face_count,"dimensions":dim,"peak":peak,"visible_ge3":visible,"brighter_ge3":bright,"sum_dY":dy_sum,"half_projection":gain}),
    )?;
    qa::record(
        out,
        &format!("plump.{name}.guard"),
        "眼唇、眉毛、配饰或遮挡物和脸外保护",
        outside == 0 && alpha == 0 && guards.iter().all(|&n| n == 0),
        json!({"face":p.face,"guard_rects":p.guards,"guard_changed":guards,"outside":outside,"alpha":alpha}),
    )?;
    let [l, t, r, b] = p.face;
    let w = r - l;
    RgbImage::from_fn(4 * w, b - t, |x, y| {
        let at = (l + x % w, t + y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => base[at][c],
            1 => half[at][c],
            2 => full[at][c],
            _ => full[at][c].abs_diff(base[at][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{name}_0_50_100_x8.png")))?;
    if dedicated {
        qa::record(
            out,
            "plump.zones",
            "额头、中庭与凹陷双颊提亮，已亮下巴保持自然",
            lifted.iter().all(|&n| n >= 20) && chin_peak < 3,
            json!({"regions":regions,"brighter_ge3":lifted,"chin":chin,"chin_peak":chin_peak}),
        )?;
        let path = out.join("plump_01_export.png");
        s.export(
            &recipe(100.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let exported = image::open(path)?.to_rgba8();
        let tile = s.render_region(&recipe(100.), l, t, w, b - t, false)?;
        let crop = imageops::crop_imm(&full, l, t, w, b - t).to_image();
        let tile_exact = tile.width == w && tile.height == b - t && tile.rgba == *crop.as_raw();
        let reset = qa::preview(&mut s, &recipe(0.), 1500)?;
        qa::record(
            out,
            "plump.export",
            "原尺寸预览与局部、PNG 导出、归零一致",
            exported == full && tile_exact && reset == base,
            json!({"export_exact":exported==full,"region_exact":tile_exact,"reset_exact":reset==base,"dimensions":exported.dimensions()}),
        )?;
    }
    if dedicated || matches!(name, "DSC01881" | "DSC00476") {
        orientation(
            out,
            &mut s,
            &p,
            &base,
            &full,
            image::image_dimensions(&input)?,
        )?;
    }
    Ok(())
}

fn separate_faces(out: &Path) -> Result<()> {
    let path = out.join("pair.png");
    image::open(qa::photo("383A0158.jpg")?)?
        .resize(1200, 1200, imageops::FilterType::Triangle)
        .to_rgb8()
        .save(&path)?;
    let mut s = qa::session(&path)?;
    let both = qa::preview(&mut s, &recipe(100.), 1200)?;
    let base = qa::preview(&mut s, &recipe(0.), 1200)?;
    let analysis = s.analysis_snapshot().context("缺失双人分析")?;
    let faces = &analysis.context.faces;
    ensure!(faces.len() == 2, "双人合照检出 {} 张脸", faces.len());
    let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
    let boxes = [[182, 282, 294, 410], [438, 260, 554, 400]];
    for (index, face) in [left, 1 - left].into_iter().enumerate() {
        let mut r = recipe(100.);
        r.params.active_face = face as f32;
        let selected = qa::preview(&mut s, &r, 1200)?;
        ensure!(
            base.dimensions() == selected.dimensions()
                && both.dimensions() == selected.dimensions(),
            "双人合照选择人物后画幅变化"
        );
        let mut peaks = [0; 2];
        let mut all_peaks = [0; 2];
        for (side, [l, t, right, b]) in boxes.into_iter().enumerate() {
            for y in t..b {
                for x in l..right {
                    for c in 0..3 {
                        let src = base[(x, y)][c];
                        peaks[side] = peaks[side].max(src.abs_diff(selected[(x, y)][c]));
                        all_peaks[side] = all_peaks[side].max(src.abs_diff(both[(x, y)][c]));
                    }
                }
            }
        }
        let board = format!("pair_{index}_all_selected_x8.png");
        RgbImage::from_fn(4 * 430, 196, |x, y| {
            let xy = (159 + x % 430, 234 + y);
            Rgb([0, 1, 2].map(|c| match x / 430 {
                0 => base[xy][c],
                1 => both[xy][c],
                2 => selected[xy][c],
                _ => selected[xy][c].abs_diff(base[xy][c]).saturating_mul(8),
            }))
        })
        .save(out.join(&board))?;
        qa::record(
            out,
            &format!("plump.pair.{index}"),
            "仅丰盈选中人物，另一张脸保持原样",
            all_peaks.iter().all(|&a| a >= 3) && peaks[index] >= 3 && peaks[1 - index] == 0,
            json!({"board":board,"selected":face,"xyxy":boxes,"all_peaks":all_peaks,"selected_peaks":peaks}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn plump() -> Result<()> {
    qa::run("plump", |out| {
        for p in [
            // The two eyes and mouth are first in every list.
            Portrait {
                name: "DSC01881",
                face: [320, 215, 670, 650],
                guards: &[
                    [425, 385, 457, 395],
                    [544, 390, 573, 402],
                    [463, 520, 521, 545],
                    [415, 343, 441, 347],
                    [455, 638, 528, 678],
                    [417, 160, 558, 196],
                ],
            },
            Portrait {
                name: "DSC06729",
                face: [370, 427, 683, 785],
                guards: &[
                    [451, 574, 471, 583],
                    [566, 561, 586, 570],
                    [510, 685, 540, 691],
                    [352, 510, 389, 517],
                    [515, 565, 524, 568],
                    [379, 666, 420, 714],
                ],
            },
            Portrait {
                name: "DSC00476",
                face: [330, 192, 864, 765],
                guards: &[
                    [462, 425, 477, 438],
                    [617, 432, 635, 445],
                    [514, 617, 571, 636],
                    [726, 426, 754, 445],
                    [658, 382, 685, 389],
                    [520, 324, 550, 343],
                ],
            },
            Portrait {
                name: "DSC08947",
                face: [300, 314, 559, 617],
                guards: &[
                    [387, 448, 399, 455],
                    [460, 443, 469, 450],
                    [423, 525, 450, 535],
                    [489, 498, 540, 506],
                    // Nail, fingertip and finger body traced on the original.
                    [486, 497, 491, 501],
                    [491, 495, 497, 504],
                    [497, 495, 540, 507],
                ],
            },
            Portrait {
                name: "plump_01",
                face: [184, 100, 842, 880],
                guards: &[
                    [381, 429, 411, 445],
                    [615, 429, 640, 445],
                    [477, 686, 548, 717],
                    [366, 357, 419, 368],
                ],
            },
        ] {
            let name = p.name;
            scene(out, p).with_context(|| format!("全脸丰盈 {name}"))?;
        }
        separate_faces(out)?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut s, &recipe(0.), 1500)?;
        let full = qa::preview(&mut s, &recipe(100.), 1500)?;
        qa::record(
            out,
            "plump.no_face",
            "无脸画面逐像素保持",
            full == base,
            json!({"unchanged":full==base,"dimensions":full.dimensions()}),
        )
    })
}
