//! Textured smoothing uses the native face patch. Coordinates below are
//! annotated on the upright 1000 × 1500 previews, before any retouching.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4];

fn recipe(strength: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_textured_smooth = strength;
    r
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn board(out: &Path, id: &str, base: &RgbaImage, on: &RgbaImage, [l, t, r, b]: Rect) -> Result<()> {
    let width = r - l;
    RgbImage::from_fn(3 * width, b - t, |x, y| {
        let p = base[(l + x % width, t + y)];
        let q = on[(l + x % width, t + y)];
        Rgb([0, 1, 2].map(|c| match x / width {
            0 => p[c],
            1 => q[c],
            _ => p[c].abs_diff(q[c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}.png")))?;
    Ok(())
}

fn orientation(
    out: &Path,
    session: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    face: Rect,
) -> Result<()> {
    let analysis = session
        .analysis_snapshot()
        .context("质感磨皮缺少原尺寸画布")?;
    let (w, h) = (analysis.source_width, analysis.source_height);
    let (x, y) = (w / 2, h / 3);
    let (pw, ph) = (112, 96);
    let native = session.render_region(&Recipe::default(), x, y, pw, ph, false)?;
    for (id, turns, horizontal, vertical) in [
        ("rotate_90", 1, false, false),
        ("flip_h", 0, true, false),
        ("flip_v", 0, false, true),
        ("rotate_90_flip_h", 1, true, false),
    ] {
        let mut r = recipe(0.);
        r.params.crop.quarter_turns = turns;
        r.params.crop.flip_h = horizontal;
        r.params.crop.flip_v = vertical;
        let upright = |mut frame: RgbaImage| {
            if horizontal {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if vertical {
                imageops::flip_vertical_in_place(&mut frame);
            }
            if turns == 1 {
                imageops::rotate270(&frame)
            } else {
                frame
            }
        };
        // Check exact orientation on the native pixel grid. A scaled preview
        // re-samples the source independently even without a retouch stage.
        let (mut u, mut v, rw, rh, ow, oh) = if turns == 1 {
            (h - y - ph, x, ph, pw, h, w)
        } else {
            (x, y, pw, ph, w, h)
        };
        if horizontal {
            u = ow - u - rw;
        }
        if vertical {
            v = oh - v - rh;
        }
        let patch = session.render_region(&r, u, v, rw, rh, false)?;
        let patch = upright(RgbaImage::from_raw(rw, rh, patch.rgba).context("原尺寸预览片段缺失")?);
        let exact = patch.as_raw() == &native.rgba;
        let off = upright(qa::preview(session, &r, EDGE)?);
        r.params.retouch_textured_smooth = 100.;
        let on = upright(qa::preview(session, &r, EDGE)?);
        ensure!(
            off.dimensions() == base.dimensions() && on.dimensions() == base.dimensions(),
            "{id} 质感磨皮还原后画幅不一致"
        );
        let (mut xx, mut yy, mut xy, mut peak, mut outside) = (0., 0., 0., 0u8, 0usize);
        let (mut neutral_peak, mut neutral_changes) = (0u8, 0usize);
        for (x, y, p) in base.enumerate_pixels() {
            let (q, a, b) = (full[(x, y)], off[(x, y)], on[(x, y)]);
            outside += usize::from((a != b && !contains(face, x, y)) || a[3] != b[3]);
            neutral_changes += usize::from(a != *p);
            for c in 0..3 {
                let u = f64::from(q[c]) - f64::from(p[c]);
                let v = f64::from(b[c]) - f64::from(a[c]);
                neutral_peak = neutral_peak.max(a[c].abs_diff(p[c]));
                xx += u * u;
                yy += v * v;
                xy += u * v;
                peak = peak.max((u - v).abs() as u8);
            }
        }
        let cosine = xy / (xx * yy).sqrt().max(1.);
        let ratio = (yy / xx.max(1.)).sqrt();
        board(out, id, &off, &on, face)?;
        qa::record(
            out,
            id,
            "画布旋转或镜像后质感磨皮位置、方向和强度一致",
            exact
                && neutral_peak <= u8::from(base.dimensions() != (w, h))
                && cosine >= 0.99
                && (0.95..=1.05).contains(&ratio)
                && outside == 0,
            json!({"native_neutral_equal":exact,"native_xywh":[x,y,pw,ph],
                "neutral_equal":off==*base,"neutral_peak":neutral_peak,"neutral_changed":neutral_changes,
                "cos":cosine,"ratio":ratio,"effect_peak_error":peak,
                "outside_or_alpha":outside,"board":format!("{id}.png"),"difference_gain":8}),
        )?;
    }
    Ok(())
}

// Judge the signed correction, independently of how the preview resizes its
// underlying photograph. Each preview pixel integrates a native pixel area.
fn preview_consistency(
    out: &Path,
    neutral: &RgbaImage,
    small: &RgbaImage,
    original: &RgbaImage,
    export: &RgbaImage,
    face: Rect,
) -> Result<()> {
    ensure!(
        export.dimensions() == original.dimensions(),
        "原尺寸画幅异常"
    );
    let sx = export.width() as f64 / small.width() as f64;
    let sy = export.height() as f64 / small.height() as f64;
    let [l, t, r, b] = face;
    let (mut xx, mut xy, mut yy, mut peak) = (0., 0., 0., 0.);
    for y in t..b {
        let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
        for x in l..r {
            let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
            let mut sum = [0.; 3];
            for j in y0 as u32..y1.ceil() as u32 {
                let wy = y1.min((j + 1) as f64) - y0.max(j as f64);
                for i in x0 as u32..x1.ceil() as u32 {
                    let wx = x1.min((i + 1) as f64) - x0.max(i as f64);
                    for c in 0..3 {
                        sum[c] += (f64::from(export[(i, j)][c]) - f64::from(original[(i, j)][c]))
                            * wx
                            * wy;
                    }
                }
            }
            for c in 0..3 {
                let u = (sum[c] / (sx * sy)).round();
                let v = f64::from(small[(x, y)][c]) - f64::from(neutral[(x, y)][c]);
                xx += u * u;
                yy += v * v;
                xy += u * v;
                peak = f64::max(peak, (u - v).abs());
            }
        }
    }
    let cosine = xy / (xx * yy).sqrt().max(1.);
    let ratio = (yy / xx.max(1.)).sqrt();
    qa::record(
        out,
        "preview_scale",
        "缩放预览保持质感磨皮的方向和幅度",
        cosine >= 0.98 && (0.95..=1.05).contains(&ratio),
        json!({"cos":cosine,"ratio":ratio,"peak_error":peak,"preview":small.dimensions(),"export":export.dimensions()}),
    )
}

fn cascade(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    face: Rect,
) -> Result<()> {
    let mut edit = recipe(0.);
    edit.params.retouch_blemish = 100.;
    let blemish = qa::preview(s, &edit, EDGE)?;
    edit.params.retouch_textured_smooth = 100.;
    let both = qa::preview(s, &edit, EDGE)?;
    let restored = qa::preview(s, &recipe(100.), EDGE)?;
    ensure!(
        blemish.dimensions() == base.dimensions() && both.dimensions() == base.dimensions(),
        "联动后的尺寸发生变化"
    );
    let (mut first, mut second, mut changed, mut peak) = (0, 0, 0, 0);
    let [l, t, r, b] = face;
    for y in t..b {
        for x in l..r {
            let (p, q, a, b) = (base[(x, y)], full[(x, y)], blemish[(x, y)], both[(x, y)]);
            first += usize::from(p != a);
            second += usize::from(a != b);
            // Exclude channel saturation. A stale endpoint simply adds the
            // original residual again, even where blemishes were repaired.
            let error = (0..3)
                .filter(|&c| {
                    [p[c], q[c], a[c], b[c]]
                        .iter()
                        .all(|v| (1..255).contains(v))
                })
                .map(|c| {
                    (i32::from(q[c]) - i32::from(p[c]) - i32::from(b[c]) + i32::from(a[c])).abs()
                })
                .max()
                .unwrap_or(0);
            peak = peak.max(error);
            changed += usize::from(error >= 2);
        }
    }
    board(out, "cascade", &blemish, &both, face)?;
    qa::record(
        out,
        "cascade",
        "祛斑祛痘后质感磨皮基于已修复的人脸重新计算",
        first > 0 && second > 0 && changed > 0 && restored == *full,
        json!({"blemish_pixels":first,"textured_pixels":second,"different_residual_ge2":changed,
            "peak":peak,"restored":restored==*full,"board":"cascade.png","difference_gain":8}),
    )
}

fn scene(out: &Path, name: &str, face: Rect, cheek: Rect, protected: &[Rect]) -> Result<()> {
    let file = qa::photo(&format!("{name}.jpg"))?;
    let mut s = qa::session(&file)?;
    // First edit must acquire its own analysis. No analysis or masks are preloaded.
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s
        .analysis_snapshot()
        .context("质感磨皮首次调节未取得人脸分析")?;
    let faces = analysis
        .context
        .faces
        .iter()
        .filter(|f| {
            f.landmarks_194.as_ref().is_some_and(|p| p.len() == 194)
                && contains(
                    face,
                    (f.kps[2][0] * 1000. / analysis.source_width as f32) as u32,
                    (f.kps[2][1] * 1500. / analysis.source_height as f32) as u32,
                )
        })
        .count();
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let threshold = qa::preview(&mut s, &recipe(1.), EDGE)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(
        [&base, &full, &half, &threshold]
            .iter()
            .all(|i| i.dimensions() == (1000, 1500)),
        "{name} 构图与质感磨皮实拍标注不匹配"
    );
    let (mut visible, mut bright, mut dark, mut outside, mut alpha) = (0, 0, 0, 0, 0);
    let (mut guards, mut sums, mut peak) = (vec![0u8; protected.len()], [0u64; 2], 0u8);
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let h = half[(x, y)];
        if q == *p && h == *p {
            continue;
        }
        alpha += usize::from(p[3] != q[3] || p[3] != h[3]);
        outside += usize::from(!contains(face, x, y));
        let max = (0..3)
            .map(|c| p[c].abs_diff(q[c]).max(p[c].abs_diff(h[c])))
            .max()
            .unwrap();
        for (i, &rect) in protected.iter().enumerate() {
            if contains(rect, x, y) {
                guards[i] = guards[i].max(max);
            }
        }
        let d = [0, 1, 2].map(|c| i32::from(q[c]) - i32::from(p[c]));
        let dy = 299 * d[0] + 587 * d[1] + 114 * d[2];
        bright += usize::from(dy >= 2000);
        dark += usize::from(dy <= -2000);
        if contains(cheek, x, y) {
            for c in 0..3 {
                sums[0] += u64::from(p[c].abs_diff(h[c]));
                sums[1] += u64::from(p[c].abs_diff(q[c]));
            }
            peak = peak.max(max);
            visible += usize::from(dy.abs() >= 2000);
        }
    }
    board(out, name, &base, &full, face)?;
    qa::record(
        out,
        name,
        "质感磨皮首调、脸颊明暗变化、眼唇颈部及配饰保护",
        faces == 1
            && threshold == base
            && visible > 0
            && bright > 0
            && dark > 0
            && sums[0] > 0
            && sums[1] > sums[0]
            && guards.iter().all(|&v| v == 0)
            && outside == 0
            && alpha == 0,
        json!({"lm194_subjects":faces,"detections":analysis.context.faces.len(),"strength1_is_zero":threshold==base,"face":face,"cheek":cheek,
            "bright_ge2":bright,"dark_ge2":dark,"cheek_ge2":visible,"cheek_peak":peak,
            "cheek_abs_rgb_50_100":sums,"guards":protected,"eyes_lip_neck_occluder_peak":guards,
            "outside":outside,"alpha":alpha,"board":format!("{name}.png"),"difference_gain":8}),
    )?;
    if name == "DSC06036" {
        cascade(out, &mut s, &base, &full, face)?;
        orientation(out, &mut s, &base, &full, face)?;
    } else if name == "DSC00476" {
        let (w, h) = image::image_dimensions(file)?;
        let native_base = qa::preview(&mut s, &recipe(0.), w.max(h))?;
        let preview = qa::preview(&mut s, &recipe(100.), w.max(h))?;
        let path = out.join("export.png");
        s.export(
            &recipe(100.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let export = image::open(path)?.into_rgba8();
        preview_consistency(out, &base, &full, &native_base, &export, face)?;
        let mismatch = preview
            .pixels()
            .zip(export.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            out,
            "export",
            "原尺寸质感磨皮预览与 PNG 导出逐像素一致",
            preview.dimensions() == (w, h) && preview != native_base && preview == export,
            json!({"preview":preview.dimensions(),"export":export.dimensions(),"mismatch":mismatch}),
        )?;
    }
    Ok(())
}

fn pair(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let faces = [[205, 325, 395, 535], [527, 296, 720, 523]];
    for idx in 0..2 {
        let mut r = recipe(100.);
        r.params.active_face = idx as f32;
        let on = qa::preview(&mut s, &r, EDGE)?;
        let analysis = s.analysis_snapshot().context("双人质感磨皮缺少人脸分析")?;
        ensure!(
            analysis.context.faces.len() == 2 && base.dimensions() == on.dimensions(),
            "双人样本的检出数量或画幅不符"
        );
        let right = analysis.context.faces[idx].bbox[0] > 0.45 * analysis.source_width as f32;
        let face = faces[usize::from(right)];
        let mut hit = 0;
        let mut leak = 0;
        for (x, y, p) in base.enumerate_pixels() {
            let q = on[(x, y)];
            if q == *p {
                continue;
            }
            hit += usize::from(contains(face, x, y) && (0..3).any(|c| p[c].abs_diff(q[c]) >= 2));
            leak += usize::from(!contains(face, x, y) || p[3] != q[3]);
        }
        let id = format!("pair_{idx}");
        board(out, &id, &base, &on, [180, 275, 750, 562])?;
        qa::record(
            out,
            &id,
            "双人只调整指定脸部，旁人、衣服与背景不变",
            hit > 0 && leak == 0,
            json!({"selected":idx,"face":face,"changed_ge2":hit,
                "outside_or_alpha":leak,"board":format!("{id}.png"),"difference_gain":8}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn textured_smooth() -> Result<()> {
    qa::run("textured_smooth", |out| {
        scene(
            out,
            "DSC06036",
            [355, 335, 742, 751],
            [451, 550, 517, 621],
            &[
                [465, 509, 485, 525],
                [606, 486, 622, 502],
                [546, 652, 583, 664],
                [472, 748, 589, 764],
                [625, 406, 657, 418],
            ],
        )?;
        scene(
            out,
            "DSC00476",
            [345, 172, 852, 776],
            [603, 496, 695, 574],
            &[
                [463, 422, 478, 437],
                [619, 432, 636, 446],
                [510, 610, 564, 641],
                [542, 790, 667, 853],
                [739, 399, 793, 439],
            ],
        )?;
        scene(
            out,
            "DSC06729",
            [360, 417, 688, 780],
            [546, 630, 586, 666],
            &[
                [451, 574, 471, 583],
                [566, 561, 586, 570],
                [510, 685, 540, 691],
                [521, 784, 565, 801],
                [515, 565, 524, 568],
                [426, 650, 435, 653],
                [434, 654, 438, 656],
                [710, 0, 1000, 225],
            ],
        )?;
        scene(
            out,
            "DSC08947",
            [319, 328, 555, 593],
            [378, 469, 407, 503],
            &[
                [388, 448, 399, 455],
                [460, 444, 469, 450],
                [426, 527, 448, 535],
                [428, 580, 452, 588],
                [489, 499, 540, 507],
                [486, 497, 491, 501],
            ],
        )?;
        pair(out)?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let on = qa::preview(&mut s, &recipe(100.), EDGE)?;
        let neutral = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        qa::record(
            out,
            "empty",
            "没有人脸的图像保持原样",
            on == neutral,
            json!({"dimensions":on.dimensions()}),
        )
    })
}
