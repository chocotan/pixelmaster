//! SkinDB flat facial smoothing on production previews, including first edit and crop orientation.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn smooth(level: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.skin_smooth = level;
    r
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

// Average absolute luminance curvature over cheeks and forehead, away from makeup edges.
fn unevenness(img: &RgbaImage, radius: u32) -> f64 {
    let y_at = |x, y| {
        let p = img[(x, y)];
        0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
    };
    let mut sum = 0.0;
    let mut n = 0;
    for [l, t, r, b] in [
        [391, 435, 439, 465],
        [551, 433, 602, 466],
        [454, 283, 535, 322],
    ] {
        for y in t..b {
            for x in l..r {
                let surround = y_at(x - radius, y)
                    + y_at(x + radius, y)
                    + y_at(x, y - radius)
                    + y_at(x, y + radius);
                sum += (y_at(x, y) - 0.25 * surround).abs();
                n += 1;
            }
        }
    }
    sum / f64::from(n)
}

fn orientations(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    native: bool,
) -> Result<()> {
    let edge = base.width().max(base.height());
    for (id, label, turn, flip_h) in [
        ("rot90", "旋转 90°", 1, false),
        ("flip", "左右镜像", 0, true),
    ] {
        let mut render = |level| -> Result<RgbaImage> {
            let mut r = smooth(level);
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = flip_h;
            let frame = qa::preview(s, &r, edge)?;
            Ok(if flip_h {
                imageops::flip_horizontal(&frame)
            } else {
                imageops::rotate270(&frame)
            })
        };
        let neutral = render(0.)?;
        let on = render(100.)?;
        ensure!(base.dimensions() == neutral.dimensions() && on.dimensions() == full.dimensions());
        let (mut norm, mut changed, mut dot, mut peak) = (0., 0., 0., 0u8);
        let (mut base_peak, mut base_mismatch) = (0u8, 0usize);
        for ((a, b), (c, d)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(neutral.as_raw().iter().zip(on.as_raw()))
        {
            base_peak = base_peak.max(a.abs_diff(*c));
            base_mismatch += usize::from(a != c);
            let x = f64::from(*b) - f64::from(*a);
            let y = f64::from(*d) - f64::from(*c);
            norm += x * x;
            changed += y * y;
            dot += x * y;
            peak = peak.max(b.abs_diff(*d));
        }
        let ratio = (changed / norm.max(1.)).sqrt();
        let cosine = dot / (norm * changed).sqrt().max(1.);
        // Keep an exact native orientation check. With non-integral preview scaling,
        // record the neutral resampler's rounding separately from the actual edit.
        let size = if native { "native" } else { "scaled" };
        qa::record(
            out,
            &format!("skin_smooth.{size}.{id}"),
            &format!("{edge} 像素长边{label}后平整作用位置和幅度"),
            base_peak <= u8::from(!native) && (0.95..=1.05).contains(&ratio) && cosine >= 0.99,
            json!({"edge":edge,"native":native,"base_equal":neutral == *base,"base_peak":base_peak,
                "base_mismatch_channels":base_mismatch,"effect_ratio":ratio,"cos":cosine,"peak_delta":peak}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, name: &str, face: Rect, locks: &[Rect], detailed: bool) -> Result<()> {
    let path = qa::photo(&format!("{name}.jpg"))?;
    let mut s = qa::session(&path)?;
    let base = qa::preview(&mut s, &Recipe::default(), 1500)?;
    ensure!(
        base.dimensions() == (1000, 1500),
        "{name} 预览尺寸与标注不一致"
    );
    let [l, t, r, b] = face;
    let w = r - l;
    let mut last = 0u64;
    let mut full = None;
    let levels = if detailed {
        &[25, 50, 90, 95, 100][..]
    } else {
        &[50, 100][..]
    };
    for &level in levels {
        let on = qa::preview(&mut s, &smooth(level as f32), 1500)?;
        ensure!(on.dimensions() == base.dimensions());
        let mut protected = vec![0usize; locks.len()];
        let (mut brighter, mut darker, mut visible, mut outside, mut alpha) = (0, 0, 0, 0, 0);
        let (mut sum, mut peak) = (0u64, 0u8);
        for (i, (a, p)) in base.pixels().zip(on.pixels()).enumerate() {
            if a == p {
                continue;
            }
            let (x, y) = (i as u32 % base.width(), i as u32 / base.width());
            outside += i32::from(!inside(face, x, y));
            alpha += i32::from(a[3] != p[3]);
            for (&rect, n) in locks.iter().zip(&mut protected) {
                *n += usize::from(inside(rect, x, y));
            }
            let d = [0, 1, 2].map(|c| i32::from(p[c]) - i32::from(a[c]));
            let dy = d[0] * 299 + d[1] * 587 + d[2] * 114;
            brighter += i32::from(dy >= 1000);
            darker += i32::from(dy <= -1000);
            let magnitude = d.map(|x| x.unsigned_abs() as u8);
            sum += magnitude.into_iter().map(u64::from).sum::<u64>();
            let mx = *magnitude.iter().max().unwrap();
            peak = peak.max(mx);
            visible += i32::from(mx >= 3);
        }
        let board = format!("{name}-{level}.png");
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
            &format!("skin_smooth.{name}.{level}"),
            "面部平整响应与五官、配饰、背景保护",
            sum > last
                && visible > 0
                && brighter > 0
                && darker > 0
                && outside == 0
                && alpha == 0
                && protected.iter().all(|&n| n == 0),
            json!({"level":level,"rgb_abs_sum":sum,"peak":peak,"changed_ge3":visible,"brighter_ge1":brighter,"darker_ge1":darker,"outside":outside,"alpha":alpha,
                "protected_pixels":protected,"locks":locks,"face":face,"board":board,"difference_gain":8}),
        )?;
        last = sum;
        if level == 100 {
            full = Some(on);
        }
    }
    let full = full.unwrap();
    let reset = qa::preview(&mut s, &smooth(0.), 1500)?;
    qa::record(
        out,
        &format!("skin_smooth.{name}.reset"),
        "平整关闭后逐像素还原",
        reset == base,
        json!({"equal":reset==base}),
    )?;
    if detailed {
        let floor = qa::preview(&mut s, &smooth(1.), 1500)?;
        qa::record(
            out,
            "skin_smooth.minimum",
            "平整单开在参考启动阈值 1% 保持原图",
            floor == base,
            json!({"level":1, "equal":floor == base}),
        )?;
        let texture_ratio = unevenness(&full, 1) / unevenness(&base, 1);
        let medium_ratio = unevenness(&full, 6) / unevenness(&base, 6);
        qa::record(
            out,
            "skin_smooth.detail",
            "面颊和额头的中尺度明暗起伏减小，保留细节",
            medium_ratio < 1. && texture_ratio > 0.9,
            json!({"texture_ratio_1px":texture_ratio,"unevenness_ratio_6px":medium_ratio}),
        )?;
        let mut alias = Recipe::default();
        alias.params.retouch_neutral_gray = 100.;
        let legacy = qa::preview(&mut s, &alias, 1500)?;
        alias.params.skin_smooth = 100.;
        let both = qa::preview(&mut s, &alias, 1500)?;
        qa::record(
            out,
            "skin_smooth.alias",
            "兼容旧中性灰满档，双开不重复叠加",
            legacy == full && both == full,
            json!({"legacy_equal":legacy==full,"both_equal":both==full}),
        )?;
        let (width, height) = image::image_dimensions(path)?;
        let edge = width.max(height);
        orientations(out, &mut s, &base, &full, edge == 1500)?;
        let recipe = smooth(75.);
        let neutral = qa::preview(&mut s, &smooth(0.), edge)?;
        if edge != 1500 {
            let full_native = qa::preview(&mut s, &smooth(100.), edge)?;
            orientations(out, &mut s, &neutral, &full_native, true)?;
        }
        let preview = qa::preview(&mut s, &recipe, edge)?;
        let export_path = out.join(format!("{name}-export.png"));
        s.export(
            &recipe,
            ExportOptions {
                path: export_path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let export = image::open(export_path)?.to_rgba8();
        let changed = preview
            .pixels()
            .zip(neutral.pixels())
            .filter(|(a, b)| a != b)
            .count();
        let mismatch = preview
            .pixels()
            .zip(export.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            out,
            "skin_smooth.export",
            "原尺寸平整预览与无损导出",
            changed > 0 && preview.dimensions() == (width, height) && preview == export,
            json!({"level":75,"changed":changed,"mismatch":mismatch,"preview":preview.dimensions(),"export":export.dimensions()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn skin_smooth() -> Result<()> {
    qa::run("skin_smooth", |out| {
        // The same annotated neutral regions as the independent stereo control check.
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
