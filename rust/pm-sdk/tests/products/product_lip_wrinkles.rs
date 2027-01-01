//! Lipline repair on independently marked 1500 px previews (half-open rectangles).
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

struct Scene {
    name: &'static str,
    mouth: Rect,
    lower_lip: Rect,
    guards: [Rect; 2],
    protected: &'static str,
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn recipe(degree: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_lip_wrinkles = degree;
    r
}

// The marked creases run vertically. Measure their horizontal luma contrast
// independently of a change in mean brightness or a broad shading gradient.
fn texture(image: &RgbaImage, [l, t, r, b]: Rect) -> f64 {
    let mut energy = 0.;
    for y in t..b {
        let luma = |x| {
            let [r, g, b, _] = image[(x, y)].0.map(f64::from);
            0.2126 * r + 0.7152 * g + 0.0722 * b
        };
        for x in l + 1..r - 1 {
            energy += (2. * luma(x) - luma(x - 1) - luma(x + 1)).powi(2);
        }
    }
    energy
}

fn check(
    out: &Path,
    scene: &Scene,
    tag: &str,
    reference: [&RgbaImage; 2],
    [off, on]: [&RgbaImage; 2],
) -> Result<()> {
    let [base, full] = reference;
    let [l, t, r, b] = scene.mouth;
    ensure!(
        [full, off, on]
            .iter()
            .all(|im| im.dimensions() == base.dimensions())
            && r <= base.width()
            && b <= base.height(),
        "{} {tag} 还原后画布或唇部标注不匹配",
        scene.name
    );
    let mut board = RgbImage::new(3 * (r - l), b - t);
    let mut guard_peak = [0; 2];
    let (mut outside, mut alpha, mut active, mut peak) = (0, 0, 0, 0);
    let (mut aa, mut ab, mut bb) = (0_f64, 0_f64, 0_f64);
    for (x, y, p) in off.enumerate_pixels() {
        let q = on[(x, y)];
        alpha += usize::from(p[3] != q[3]);
        if !inside(scene.mouth, x, y) {
            outside += usize::from(*p != q);
            continue;
        }
        let delta = [0, 1, 2].map(|c| {
            let a = f64::from(full[(x, y)][c]) - f64::from(base[(x, y)][c]);
            let b = f64::from(q[c]) - f64::from(p[c]);
            aa += a * a;
            ab += a * b;
            bb += b * b;
            p[c].abs_diff(q[c])
        });
        let d = *delta.iter().max().unwrap();
        if inside(scene.lower_lip, x, y) {
            active += usize::from(d >= 3);
            peak = peak.max(d);
        }
        for (i, rect) in scene.guards.iter().enumerate() {
            if inside(*rect, x, y) {
                guard_peak[i] = guard_peak[i].max(d);
            }
        }
        for (j, rgb) in [
            [p[0], p[1], p[2]],
            [q[0], q[1], q[2]],
            delta.map(|v| v.saturating_mul(8)),
        ]
        .into_iter()
        .enumerate()
        {
            board.put_pixel(x - l + j as u32 * (r - l), y - t, Rgb(rgb));
        }
    }
    let name = format!("{}.{tag}", scene.name);
    board.save(out.join(format!("{name}.png")))?;
    let gain = ab / aa.max(1.);
    let ratio = (bb / aa.max(1.)).sqrt();
    let cos = ab / (aa * bb).sqrt().max(1.);
    let before = texture(off, scene.lower_lip);
    let after = texture(on, scene.lower_lip);
    let response = if tag == "half" {
        (gain - 0.5).abs() <= 0.08 && cos >= 0.95
    } else {
        (0.95..=1.05).contains(&ratio) && cos >= 0.99
    };
    qa::record(
        out,
        &name,
        "下唇纹理减弱、增量方向与强度、牙齿及周边保护",
        active > 0
            && after < before
            && alpha == 0
            && outside == 0
            && guard_peak == [0, 0]
            && response,
        json!({"mouth":scene.mouth,"lower_lip":scene.lower_lip,"target_ge3":active,"target_peak":peak,
            "texture_energy_before":before,"texture_energy_after":after,"protected":scene.protected,
            "guards":scene.guards,"guard_peak":guard_peak,"outside_changed":outside,"alpha_changed":alpha,
            "effect_cos":cos,"gain":gain,"ratio":ratio,"board":format!("{name}.png"),"diff_x":8}),
    )
}

fn delivery(
    out: &Path,
    s: &mut Session,
    size: (u32, u32),
    mouth: Rect,
    preview: &RgbaImage,
) -> Result<()> {
    let [x, y, r, b] = mouth.map(|v| v * size.0.max(size.1) / 1500);
    let (w, h) = (r - x, b - y);
    let edit = recipe(100.);
    let patch = s.render_region(&edit, x, y, w, h, false)?;
    let off = s.render_region(&recipe(0.), x, y, w, h, false)?;
    let path = out.join("native.png");
    s.export(
        &edit,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(&path)?.into_rgba8();
    ensure!(exported.dimensions() == size, "祛唇纹原尺寸 PNG 画幅变化");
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
        "native",
        "原尺寸口部局部预览与 PNG 导出一致",
        patch.rgba.len() == roi.as_raw().len()
            && patch.rgba.len() == off.rgba.len()
            && peak <= 1
            && hits > 0,
        json!({"size":size,"xywh":[x,y,w,h],"max_abs_u8":peak,"changed_channels_ge3":hits}),
    )?;
    drop(exported);
    // A native patch alone cannot catch a signed residual sampled at a
    // different phase from the source pyramid in a fit-to-window preview.
    s.open(&path)?;
    let replay = qa::preview(s, &recipe(0.), 1500)?;
    ensure!(
        replay.dimensions() == preview.dimensions(),
        "回读 PNG 后画幅变化"
    );
    let [l, t, r, b] = mouth;
    let mut peak = 0;
    let mut changed = 0;
    for y in t..b {
        for x in l..r {
            let diff = (0..3)
                .map(|c| replay[(x, y)][c].abs_diff(preview[(x, y)][c]))
                .max()
                .unwrap();
            peak = peak.max(diff);
            changed += usize::from(diff > 1);
        }
    }
    qa::record(
        out,
        "reopen",
        "缩放预览与导出 PNG 回读后的唇部一致",
        peak <= 1,
        json!({"mouth":mouth,"max_abs_u8":peak,"pixels_ge2":changed}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn lip_wrinkles() -> Result<()> {
    qa::run("lip_wrinkles", |out| {
        for scene in [
            Scene {
                name: "DSC07526",
                mouth: [416, 515, 548, 630],
                lower_lip: [467, 581, 497, 588],
                guards: [[474, 566, 495, 570], [434, 602, 441, 613]],
                protected: "牙齿、手指",
            },
            Scene {
                name: "DSC00393",
                mouth: [710, 478, 955, 623],
                lower_lip: [801, 570, 851, 583],
                guards: [[803, 545, 848, 555], [790, 600, 844, 610]],
                protected: "牙齿、下巴",
            },
            Scene {
                name: "20250614_0034",
                mouth: [663, 413, 791, 525],
                lower_lip: [704, 470, 737, 477],
                guards: [[695, 421, 718, 430], [694, 493, 751, 512]],
                protected: "鼻翼、下巴",
            },
        ] {
            let mut s = qa::session(&qa::photo(&format!("{}.jpg", scene.name))?)?;
            let full = qa::preview(&mut s, &recipe(100.), 1500)?;
            let a = s
                .analysis_snapshot()
                .context("祛唇纹首次编辑缺少人脸分析")?;
            ensure!(
                a.context
                    .faces
                    .iter()
                    .any(|f| f.landmarks_194.as_ref().is_some_and(|p| p.len() == 194)),
                "{} 没有完整的唇部定位关键点",
                scene.name
            );
            let half = qa::preview(&mut s, &recipe(50.), 1500)?;
            let base = qa::preview(&mut s, &recipe(0.), 1500)?;
            check(out, &scene, "full", [&base, &full], [&base, &full])?;
            check(out, &scene, "half", [&base, &full], [&base, &half])?;
            if scene.name == "DSC07526" {
                for (tag, undo) in [
                    (
                        "flip_h",
                        imageops::flip_horizontal::<RgbaImage> as fn(&RgbaImage) -> RgbaImage,
                    ),
                    ("flip_v", imageops::flip_vertical::<RgbaImage>),
                    ("rotate90", imageops::rotate270::<RgbaImage>),
                ] {
                    let mut rendered = |amount| -> Result<_> {
                        let mut r = recipe(amount);
                        r.params.crop.flip_h = tag == "flip_h";
                        r.params.crop.flip_v = tag == "flip_v";
                        r.params.crop.quarter_turns = u8::from(tag == "rotate90");
                        Ok(undo(&qa::preview(&mut s, &r, 1500)?))
                    };
                    let off = rendered(0.)?;
                    let on = rendered(100.)?;
                    check(out, &scene, tag, [&base, &full], [&off, &on])?;
                }
                let replay = qa::preview(&mut s, &recipe(100.), 1500)?;
                qa::record(
                    out,
                    "replay",
                    "还原方向后满档重放一致",
                    full == replay,
                    json!({}),
                )?;
                delivery(
                    out,
                    &mut s,
                    (a.source_width, a.source_height),
                    scene.mouth,
                    &full,
                )?;
            }
        }
        Ok(())
    })
}
