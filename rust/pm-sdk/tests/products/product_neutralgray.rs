//! SkinDB stereoscopic lighting. Regions were placed on the neutral photographs.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn lighting([master, facial, contour]: [f32; 3]) -> Recipe {
    let mut recipe = Recipe::default();
    recipe.params.neutral_gray_stereoscopic = master;
    recipe.params.retouch_feature_lighting = facial;
    recipe.params.retouch_contour_lighting = contour;
    recipe
}

#[derive(Default)]
struct Difference {
    visible: usize,
    brighter: usize,
    darker: usize,
    sum: u64,
    peak: u8,
    outside: usize,
    alpha: usize,
    protected: Vec<usize>,
}

fn measure(base: &RgbaImage, on: &RgbaImage, face: Rect, locks: &[Rect]) -> Difference {
    let mut d = Difference {
        protected: vec![0; locks.len()],
        ..Default::default()
    };
    for (i, (a, b)) in base.pixels().zip(on.pixels()).enumerate() {
        if a == b {
            continue;
        }
        let (x, y) = (i as u32 % base.width(), i as u32 / base.width());
        d.alpha += usize::from(a[3] != b[3]);
        d.outside += usize::from(!inside(face, x, y));
        for (&rect, n) in locks.iter().zip(&mut d.protected) {
            *n += usize::from(inside(rect, x, y));
        }
        let diff = [0, 1, 2].map(|c| i32::from(b[c]) - i32::from(a[c]));
        let peak = diff.iter().map(|v| v.unsigned_abs() as u8).max().unwrap();
        let dy = 299 * diff[0] + 587 * diff[1] + 114 * diff[2];
        d.peak = d.peak.max(peak);
        d.sum += diff
            .iter()
            .map(|v| u64::from(v.unsigned_abs()))
            .sum::<u64>();
        d.visible += usize::from(peak >= 3);
        d.brighter += usize::from(dy >= 1000);
        d.darker += usize::from(dy <= -1000);
    }
    d
}

fn signed_luma(base: &RgbaImage, on: &RgbaImage, [l, t, r, b]: Rect) -> f64 {
    let mut sum = 0.0;
    for y in t..b {
        for x in l..r {
            let d = [0, 1, 2].map(|c| f64::from(on[(x, y)][c]) - f64::from(base[(x, y)][c]));
            sum += 0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2];
        }
    }
    sum / f64::from((r - l) * (b - t))
}

// Measure the stereo contribution independently of flat smoothing, also after
// rotating or reflecting the canvas. Compare only after undoing the exact transform.
fn orientations(out: &Path, s: &mut Session, name: &str, face: Rect, locks: &[Rect]) -> Result<()> {
    let anchors = match name {
        "DSC01881" => [
            [489, 412, 503, 459],
            [393, 490, 411, 520],
            [580, 490, 598, 520],
        ],
        "DSC08829" => [
            [466, 543, 489, 564],
            [391, 607, 407, 624],
            [555, 618, 573, 638],
        ],
        "DSC06729" => [
            [504, 612, 523, 633],
            [454, 684, 468, 698],
            [609, 654, 624, 668],
        ],
        _ => anyhow::bail!("未设置 {name} 的鼻梁和下颌锚点"),
    };
    let mut reference = None;
    for (id, turn, flip) in [("orig", 0, false), ("rot90", 1, false), ("flip", 0, true)] {
        let mut render = |flat, stereo| -> Result<RgbaImage> {
            let mut r = lighting([stereo, 0., 0.]);
            r.params.skin_smooth = flat;
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = flip;
            let frame = qa::preview(s, &r, 1500)?;
            let restored = if flip {
                imageops::flip_horizontal(&frame)
            } else if turn == 1 {
                imageops::rotate270(&frame)
            } else {
                frame
            };
            ensure!(restored.dimensions() == (1000, 1500), "方向还原尺寸异常");
            Ok(restored)
        };
        let frames = [
            render(0., 0.)?,
            render(0., 100.)?,
            render(75., 0.)?,
            render(75., 100.)?,
        ];
        let orig: &[RgbaImage; 4] = reference.as_ref().unwrap_or(&frames);
        // Non-integral preview downsampling can shift the underlying, unedited
        // frame by one code value. Keep native orientation exact below.
        let baseline = measure(&orig[0], &frames[0], face, &[]);
        for (index, mode) in [(0, "stereo"), (2, "flat_stereo")] {
            let (off, on) = (&frames[index], &frames[index + 1]);
            let (a, b) = (&orig[index], &orig[index + 1]);
            let (mut dot, mut xx, mut yy) = (0.0, 0.0, 0.0);
            for ((a, b), (c, d)) in a
                .as_raw()
                .iter()
                .zip(b.as_raw())
                .zip(off.as_raw().iter().zip(on.as_raw()))
            {
                let x = f64::from(*b) - f64::from(*a);
                let y = f64::from(*d) - f64::from(*c);
                dot += x * y;
                xx += x * x;
                yy += y * y;
            }
            let ratio = (yy / xx.max(1.)).sqrt();
            let cos = dot / (xx * yy).sqrt().max(1.);
            let dy = anchors.map(|rect| signed_luma(off, on, rect));
            let d = measure(&frames[0], on, face, locks);
            let flat_effect = index == 0 || (off != &frames[0] && on != &frames[1]);
            qa::record(
                out,
                &format!("{name}.{mode}.{id}"),
                if index == 0 {
                    "立体单开方向及眼线保护"
                } else {
                    "平整与立体组合中的立体方向及眼线保护"
                },
                baseline.peak <= 1
                    && baseline.alpha == 0
                    && flat_effect
                    && (0.95..=1.05).contains(&ratio)
                    && cos >= 0.99
                    && dy[0] > 0.
                    && dy[1] < 0.
                    && dy[2] < 0.
                    && d.outside == 0
                    && d.alpha == 0
                    && d.protected.iter().all(|&n| n == 0),
                json!({"base_equal":orig[0]==frames[0],"base_peak":baseline.peak,
                    "base_abs_sum":baseline.sum,"stereo_cos":cos,"stereo_ratio":ratio,
                    "flat_contributes":flat_effect,"nose_and_jaws":anchors,"signed_luma":dy,
                    "protected_pixels":d.protected,"outside":d.outside,"alpha":d.alpha}),
            )?;
        }
        if reference.is_none() {
            reference = Some(frames);
        }
    }
    Ok(())
}

fn scene(out: &Path, name: &str, face: Rect, locks: &[Rect], sweep: bool) -> Result<()> {
    let input = qa::photo(&format!("{name}.jpg"))?;
    let mut session = qa::session(&input)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    ensure!(
        base.dimensions() == (1000, 1500),
        "{name} 预览尺寸与锚点不匹配"
    );
    let [l, t, r, b] = face;
    let w = r - l;
    let mut cases = vec![
        ("half", "立体 50，五官和轮廓各 80", [50., 80., 80.]),
        ("full", "立体 100，五官和轮廓各 80", [100., 80., 80.]),
    ];
    if sweep {
        cases.extend([
            ("solo_half", "立体 50，关闭子项", [50., 0., 0.]),
            ("implicit", "仅设置主控", [100., 0., 0.]),
            ("partial", "立体 100，五官和轮廓各 40", [100., 40., 40.]),
            ("facial", "立体满档，仅开五官", [100., 100., 0.]),
            ("contour", "立体满档，仅开轮廓", [100., 0., 100.]),
            ("both", "立体、五官及轮廓满档", [100., 100., 100.]),
            ("wg_half", "独立五官 50", [0., 50., 0.]),
            ("wg", "独立五官", [0., 100., 0.]),
            ("lk_half", "独立轮廓 50", [0., 0., 50.]),
            ("lk", "独立轮廓", [0., 0., 100.]),
            ("legacy", "既有双子项配方", [0., 100., 100.]),
            ("start", "满档子项下主控从 0 调到 1", [1., 100., 100.]),
        ]);
    }
    cases.push(("reset", "立体及子项归零", [0., 0., 0.]));
    let mut implicit = None;
    let mut full = None;
    let mut wg = None;
    let mut standalone_half_sum = 0;
    let mut implicit_sum = 0;
    let mut full_sum = 0;
    let mut half_sum = 0;
    for (id, label, levels) in cases {
        let on = qa::preview(&mut session, &lighting(levels), 1500)?;
        ensure!(base.dimensions() == on.dimensions(), "{name} {id} 尺寸变化");
        let d = measure(&base, &on, face, locks);
        let reference = match id {
            "partial" | "facial" | "contour" | "legacy" | "start" => implicit.as_ref(),
            "lk" => wg.as_ref(),
            "implicit" | "both" => full.as_ref(),
            _ => None,
        };
        let compared = reference.map(|prior| measure(prior, &on, face, locks));
        let comparison_sum = compared.as_ref().map(|d| d.sum);
        let comparison_peak = compared.as_ref().map(|d| d.peak);
        let response = match id {
            "reset" => base == on,
            "half" => d.visible > 0,
            "full" => d.sum > half_sum && d.brighter > 0 && d.darker > 0 && d.visible > 0,
            "implicit" => d.sum > standalone_half_sum && d.sum < full_sum && d.visible > 0,
            "partial" => d.sum > implicit_sum && d.sum < full_sum,
            "facial" | "contour" => comparison_sum.is_some_and(|v| v > 0) && d.visible > 0,
            "legacy" => comparison_sum == Some(0) && d.visible > 0,
            "start" => comparison_peak.is_some_and(|v| v <= 1) && d.visible > 0,
            "wg" => d.sum > standalone_half_sum && d.visible > 0,
            "lk" => {
                d.sum > standalone_half_sum
                    && comparison_sum.is_some_and(|v| v > 0)
                    && d.visible > 0
            }
            "both" => d.sum > full_sum && d.visible > 0,
            _ => d.visible > 0,
        };
        let board = format!("{name}-{id}.png");
        RgbImage::from_fn(w * 3, b - t, |x, y| {
            let p = base[(l + x % w, t + y)];
            let q = on[(l + x % w, t + y)];
            Rgb([0, 1, 2].map(|c| match x / w {
                0 => p[c],
                1 => q[c],
                _ => p[c].abs_diff(q[c]).saturating_mul(8),
            }))
        })
        .save(out.join(&board))?;
        qa::record(
            out,
            &format!("{name}.{id}"),
            label,
            response && d.alpha == 0 && d.outside == 0 && d.protected.iter().all(|&n| n == 0),
            json!({"master_facial_contour":levels, "face":face, "locks":locks,
                "changed_ge3":d.visible,"brighter_ge1":d.brighter,"darker_ge1":d.darker,
                "rgb_abs_sum":d.sum, "peak":d.peak,"alpha":d.alpha,"outside":d.outside,
                "protected_pixels":d.protected,"comparison_rgb_abs_sum":comparison_sum,
                "comparison_peak":comparison_peak,
                "board":board,"difference_gain":8}),
        )?;
        match id {
            "half" => half_sum = d.sum,
            "full" => {
                full_sum = d.sum;
                full = Some(on);
            }
            "implicit" => {
                implicit_sum = d.sum;
                implicit = Some(on);
            }
            "wg" => wg = Some(on),
            "solo_half" | "wg_half" | "lk_half" => standalone_half_sum = d.sum,
            _ => (),
        }
    }
    orientations(out, &mut session, name, face, locks)?;
    if sweep {
        let (width, height) = image::image_dimensions(input)?;
        let edge = width.max(height);
        let recipe = lighting([70., 60., 90.]);
        let neutral = qa::preview(&mut session, &Recipe::default(), edge)?;
        for (id, turn, flip) in [("rot90", 1, false), ("flip", 0, true)] {
            let mut r = Recipe::default();
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = flip;
            let f = qa::preview(&mut session, &r, edge)?;
            let restored = if flip {
                imageops::flip_horizontal(&f)
            } else {
                imageops::rotate270(&f)
            };
            qa::record(
                out,
                &format!("{name}.native.{id}"),
                "原尺寸零档方向还原",
                restored == neutral,
                json!({"base_equal":restored==neutral, "width":width,"height":height}),
            )?;
        }
        let preview = qa::preview(&mut session, &recipe, edge)?;
        let path = out.join(format!("{name}-export.png"));
        session.export(
            &recipe,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let export = image::open(path)?.to_rgba8();
        let changed = neutral
            .pixels()
            .zip(preview.pixels())
            .filter(|(a, b)| a != b)
            .count();
        let mismatch = preview
            .pixels()
            .zip(export.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            out,
            &format!("{name}.export"),
            "中性灰立体原尺寸预览和 PNG 导出",
            changed > 0 && preview.dimensions() == (width, height) && preview == export,
            json!({"changed":changed,"mismatch":mismatch,"preview":preview.dimensions(),
                   "export":export.dimensions(),"master_facial_contour":[70,60,90]}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn neutralgray() -> Result<()> {
    qa::run("neutralgray", |out| {
        // Eyes, lips, eyebrows, microphone and hair.
        scene(
            out,
            "DSC01881",
            [320, 215, 670, 650],
            &[
                [425, 385, 457, 395],
                [544, 390, 573, 402],
                [463, 520, 521, 545],
                [415, 343, 441, 347],
                [455, 638, 528, 678],
                [417, 160, 558, 196],
            ],
            true,
        )?;
        // Eyes, lips, hair and headpiece.
        scene(
            out,
            "DSC08829",
            [348, 398, 637, 716],
            &[
                [405, 492, 429, 503],
                [525, 481, 548, 490],
                [471, 614, 502, 625],
                [440, 321, 536, 413],
                [669, 264, 723, 317],
            ],
            false,
        )?;
        // Eyes, lips, hairpin, eyeglasses and hand.
        scene(
            out,
            "DSC06729",
            [370, 427, 683, 785],
            &[
                [451, 574, 471, 583],
                [566, 561, 586, 570],
                [510, 685, 540, 691],
                [352, 510, 389, 517],
                [515, 565, 524, 568],
                [379, 666, 420, 714],
            ],
            false,
        )
    })
}
