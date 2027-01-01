//! ToothE2E and its optional filling pass on independently located mouths.
//! All probe rectangles refer to 1500-pixel previews in source orientation.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn recipe(clean: f32, fill: bool) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_teeth_blemish = clean;
    r.params.retouch_teeth_edge = if fill { 100. } else { 0. };
    r
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn check_mouth(
    out: &Path,
    id: &str,
    [mouth, upper, lower, target]: [Rect; 4],
    frames: [&RgbaImage; 4],
) -> Result<()> {
    let [base, half, full, both] = frames;
    let [x0, y0, x1, y1] = mouth;
    let (w, h) = (x1 - x0, y1 - y0);
    ensure!(
        frames.iter().all(|f| f.dimensions() == base.dimensions())
            && x1 <= base.width()
            && y1 <= base.height(),
        "{id} 画幅或口部标注不符"
    );
    let mut board = RgbImage::new(3 * w, 3 * h);
    let mut ramp = [0u64; 3];
    let mut half_dot = 0.0;
    let mut full_energy = 0.0;
    for (i, (a, b)) in [(base, half), (base, full), (full, both)]
        .into_iter()
        .enumerate()
    {
        let mut spill = 0;
        let mut lip = [0u8; 2];
        let mut peak = 0;
        let mut changed = 0;
        let mut target_changed = 0;
        let mut alpha_changed = 0;
        let mut target_sum = [0.0; 3];
        for (x, y, before) in a.enumerate_pixels() {
            let after = b.get_pixel(x, y);
            alpha_changed += usize::from(before[3] != after[3]);
            let delta = [0, 1, 2].map(|c| before[c].abs_diff(after[c]));
            let max = *delta.iter().max().unwrap();
            if !contains(mouth, x, y) {
                spill += usize::from(max > 0);
                continue;
            }
            for (k, guard) in [upper, lower].into_iter().enumerate() {
                if contains(guard, x, y) {
                    lip[k] = lip[k].max(max);
                }
            }
            peak = peak.max(max);
            changed += usize::from(max >= 3);
            if contains(target, x, y) {
                target_changed += usize::from(max >= 3);
                for ch in 0..3 {
                    let d = f64::from(after[ch]) - f64::from(before[ch]);
                    target_sum[ch] += d;
                    if i == 1 {
                        half_dot += d * (f64::from(half[(x, y)][ch]) - f64::from(before[ch]));
                        full_energy += d * d;
                    }
                }
            }
            ramp[i] += u64::from(max);
            let (u, v) = (x - x0, y - y0 + i as u32 * h);
            board.put_pixel(u, v, Rgb([0, 1, 2].map(|c| before[c])));
            board.put_pixel(w + u, v, Rgb([0, 1, 2].map(|c| after[c])));
            board.put_pixel(2 * w + u, v, Rgb(delta.map(|v| v.saturating_mul(8))));
        }
        let area = (target[2] - target[0]) * (target[3] - target[1]);
        let [red, green, blue] = target_sum.map(|v| v / f64::from(area));
        let dy = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
        // These two open smiles have warm enamel. A stain correction should
        // reduce the warm cast, and filling should brighten the dark incisal rim.
        let direction = dy > 0. && (i == 2 || blue > red);
        qa::record(
            out,
            &format!("{id}.{}", ["half", "full", "edge"][i]),
            ["祛瑕疵半档", "祛瑕疵满档", "边缘补齐相对祛瑕疵满档的增量"][i],
            direction && spill == 0 && lip == [0, 0] && target_changed > 0 && alpha_changed == 0,
            json!({"mouth":mouth,"lip_boxes":[upper,lower],"lip_peaks":lip,"peak":peak,
                "target_delta_y":dy,"target_delta_b_minus_r":blue-red,
                "target":target,"target_ge3":target_changed,"alpha_changed":alpha_changed,
                "outside_changed":spill,"changed_ge3":changed,"sum":ramp[i],
                "board":format!("{id}.png"), "diff_x":8,"row":i}),
        )?;
    }
    board.save(out.join(format!("{id}.png")))?;
    let half_gain = half_dot / full_energy.max(1.);
    qa::record(
        out,
        &format!("{id}.ramp"),
        "祛瑕疵从半档到满档增量递增",
        ramp[0] > 0 && ramp[1] > ramp[0] && (half_gain - 0.5).abs() <= 0.08,
        json!({"half":ramp[0],"full":ramp[1],"half_gain":half_gain}),
    )
}

fn orientation(
    out: &Path,
    session: &mut Session,
    [base, full, both]: [&RgbaImage; 3],
    [mouth, upper, lower, _]: [Rect; 4],
) -> Result<()> {
    for (id, undo) in [
        (
            "flip_h",
            imageops::flip_horizontal::<RgbaImage> as fn(&RgbaImage) -> RgbaImage,
        ),
        ("flip_v", imageops::flip_vertical::<RgbaImage>),
        ("rotate", imageops::rotate270::<RgbaImage>),
    ] {
        let mut render = |clean, edge| -> Result<_> {
            let mut r = recipe(clean, edge);
            r.params.crop.flip_h = id == "flip_h";
            r.params.crop.flip_v = id == "flip_v";
            r.params.crop.quarter_turns = u8::from(id == "rotate");
            Ok(undo(&qa::preview(session, &r, 1500)?))
        };
        let neutral = render(0., false)?;
        let clean = render(100., false)?;
        let edited = render(100., true)?;
        ensure!(
            [&neutral, &clean, &edited]
                .iter()
                .all(|p| p.dimensions() == base.dimensions()),
            "还原画布后嘴部画幅不一致"
        );
        // The resampler can round individual neutral channels differently when
        // sampling a reversed axis. Measure each increment on its own baseline.
        let (mut base_peak, mut base_changed) = (0, 0);
        for (a, c) in base.as_raw().iter().zip(neutral.as_raw()) {
            base_peak = base_peak.max(a.abs_diff(*c));
            base_changed += usize::from(a != c);
        }
        for (name, a, b, c, d) in [
            ("clean", base, full, &neutral, &clean),
            ("edge", full, both, &clean, &edited),
        ] {
            let (mut aa, mut ab, mut bb) = (0_f64, 0_f64, 0_f64);
            let mut spill = 0;
            for (x, y, p) in c.enumerate_pixels() {
                let q = d.get_pixel(x, y);
                if !contains(mouth, x, y) || contains(upper, x, y) || contains(lower, x, y) {
                    spill += usize::from(p != q);
                    continue;
                }
                for ch in 0..3 {
                    let da = f64::from(b[(x, y)][ch]) - f64::from(a[(x, y)][ch]);
                    let db = f64::from(q[ch]) - f64::from(p[ch]);
                    aa += da * da;
                    ab += da * db;
                    bb += db * db;
                }
            }
            let ratio = (bb / aa.max(1.)).sqrt();
            let cosine = ab / (aa * bb).sqrt().max(1.);
            qa::record(
                out,
                &format!("{id}.{name}"),
                "旋转或镜像后牙齿修复位置、方向和幅值",
                spill == 0 && cosine >= 0.99 && (0.95..=1.05).contains(&ratio),
                json!({"neutral_matches":base==&neutral,"neutral_peak":base_peak,
                    "neutral_changed_channels":base_changed,"protected_changed":spill,
                    "effect_cos":cosine,"ratio":ratio}),
            )?;
        }
    }
    Ok(())
}

fn delivery(out: &Path, s: &mut Session, mouth: Rect, size: (u32, u32)) -> Result<()> {
    let [x, y, r, b] = mouth.map(|v| v * size.1 / 1500);
    let (w, h) = (r - x, b - y);
    let on = recipe(100., true);
    let patch = s.render_region(&on, x, y, w, h, false)?;
    let off = s.render_region(&recipe(0., false), x, y, w, h, false)?;
    let path = out.join("DSC07526-native.png");
    s.export(
        &on,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(path)?.into_rgba8();
    ensure!(exported.dimensions() == size, "原尺寸导出画幅变化");
    let roi = imageops::crop_imm(&exported, x, y, w, h).to_image();
    let peak = patch
        .rgba
        .iter()
        .zip(roi.as_raw())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(255);
    let hits = patch
        .rgba
        .iter()
        .zip(&off.rgba)
        .filter(|(a, b)| a.abs_diff(**b) >= 3)
        .count();
    qa::record(
        out,
        "delivery",
        "双项满档原尺寸局部预览与 PNG 导出",
        patch.rgba.len() == roi.as_raw().len()
            && off.rgba.len() == patch.rgba.len()
            && hits > 0
            && peak <= 1,
        json!({"native_size":size,"region":[x,y,w,h],"peak_u8":peak,"active_channels":hits}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn tooth_clean_and_optional_filling() -> Result<()> {
    qa::run("teeth_repair", |out| {
        for (id, boxes) in [
            (
                "DSC07526",
                [
                    [416, 515, 548, 630],
                    [469, 556, 491, 561],
                    [467, 580, 495, 586],
                    [460, 562, 505, 576],
                ],
            ),
            (
                "DSC00393",
                [
                    [710, 478, 955, 623],
                    [805, 527, 845, 534],
                    [812, 570, 845, 577],
                    [786, 540, 855, 563],
                ],
            ),
        ] {
            let mut s = qa::session(&qa::photo(&format!("{id}.jpg"))?)?;
            let full = qa::preview(&mut s, &recipe(100., false), 1500)?;
            let analysis = s
                .analysis_snapshot()
                .context("首次编辑未获得牙齿所需人脸分析")?;
            ensure!(
                analysis
                    .context
                    .faces
                    .iter()
                    .any(|f| f.landmarks_194.as_ref().is_some_and(|p| p.len() >= 142)),
                "{id} 缺少口部关键点"
            );
            let both = qa::preview(&mut s, &recipe(100., true), 1500)?;
            let half = qa::preview(&mut s, &recipe(50., false), 1500)?;
            let base = qa::preview(&mut s, &recipe(0., false), 1500)?;
            check_mouth(out, id, boxes, [&base, &half, &full, &both])?;
            if id == "DSC07526" {
                orientation(out, &mut s, [&base, &full, &both], boxes)?;
                let replay = qa::preview(&mut s, &recipe(100., true), 1500)?;
                qa::record(
                    out,
                    "replay",
                    "恢复画布及双项满档后效果一致",
                    replay == both,
                    json!({}),
                )?;
                delivery(
                    out,
                    &mut s,
                    boxes[0],
                    (analysis.source_width, analysis.source_height),
                )?;
            }
        }
        for (id, label) in [
            ("20250614_0034", "闭口时两项严格直通"),
            ("DSC05202", "张口但没有可见牙齿时两项严格直通"),
        ] {
            let mut s = qa::session(&qa::photo(&format!("{id}.jpg"))?)?;
            let off = qa::preview(&mut s, &recipe(0., false), 1500)?;
            let clean = qa::preview(&mut s, &recipe(100., false), 1500)?;
            let fill = qa::preview(&mut s, &recipe(100., true), 1500)?;
            let faces = s
                .analysis_snapshot()
                .context("缺少未露齿样本的人脸分析")?
                .context
                .faces
                .len();
            qa::record(
                out,
                &format!("{id}.no_teeth"),
                label,
                faces > 0 && off == clean && off == fill,
                json!({"faces":faces,"clean":off==clean,"both":off==fill}),
            )?;
        }
        Ok(())
    })
}
