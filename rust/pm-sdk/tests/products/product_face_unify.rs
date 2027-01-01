//! AI face tone unification. The camera portrait rectangles use a 620 px long edge
//! unless specified otherwise. Dedicated suite samples are measured at native size.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1200;

fn recipe(value: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_face_skin_unify = value;
    r
}

fn scale(r: Rect) -> Rect {
    r.map(|v| (v * EDGE + 310) / 620)
}

fn open_portrait(out: &Path, id: &str) -> Result<Session> {
    let path = out.join(format!("{id}.png"));
    image::open(qa::photo(&format!("{id}.jpg"))?)?
        .resize(EDGE, EDGE, imageops::FilterType::Triangle)
        .to_rgb8()
        .save(&path)?;
    qa::session(&path)
}

fn board(out: &Path, key: &str, [l, t, r, b]: Rect, frames: [&RgbaImage; 3]) -> Result<()> {
    let w = r - l;
    RgbImage::from_fn(5 * w, b - t, |x, y| {
        let xy = (l + x % w, t + y);
        let col = (x / w) as usize;
        Rgb([0, 1, 2].map(|c| {
            if col < 3 {
                frames[col][xy][c]
            } else {
                frames[col - 2][xy][c]
                    .abs_diff(frames[0][xy][c])
                    .saturating_mul(8)
            }
        }))
    })
    .save(out.join(format!("{key}_x8.png")))?;
    Ok(())
}

fn compare(a: &RgbaImage, b: &RgbaImage, c: &RgbaImage, d: &RgbaImage) -> Result<(f64, f64, u8)> {
    ensure!(
        [b, c, d].iter().all(|v| v.dimensions() == a.dimensions()),
        "AI 匀肤改变了画幅"
    );
    let (mut xx, mut yy, mut xy, mut peak) = (0., 0., 0., 0u8);
    for ((p, q), (s, t)) in a.pixels().zip(b.pixels()).zip(c.pixels().zip(d.pixels())) {
        for k in 0..3 {
            let x = f64::from(q[k]) - f64::from(p[k]);
            let y = f64::from(t[k]) - f64::from(s[k]);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            peak = peak.max(q[k].abs_diff(t[k]));
        }
    }
    Ok((
        (yy / xx.max(1.)).sqrt(),
        xy / (xx * yy).sqrt().max(1.),
        peak,
    ))
}

// Joint standard deviation of Cb and Cr in annotated patches of bare skin.
fn spread(im: &RgbaImage, patches: &[Rect]) -> f64 {
    let (mut n, mut u, mut v, mut uv2) = (0., 0., 0., 0.);
    for &[l, t, r, b] in patches {
        for y in t..b {
            for x in l..r {
                let [r, g, b, _] = im[(x, y)].0.map(f64::from);
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                let cb = (b - luma) / 1.772;
                let cr = (r - luma) / 1.402;
                n += 1.;
                u += cb;
                v += cr;
                uv2 += cb * cb + cr * cr;
            }
        }
    }
    ((uv2 - (u * u + v * v) / n) / n).max(0.).sqrt()
}

fn orientation(
    out: &Path,
    s: &mut Session,
    a: &RgbaImage,
    b: &RgbaImage,
    rect: Rect,
) -> Result<()> {
    for (id, turns, h, v) in [
        ("rotate", 1, false, false),
        ("rotate180", 2, false, false),
        ("rotate270", 3, false, false),
        ("flip_h", 0, true, false),
        ("flip_v", 0, false, true),
        ("transpose", 1, true, false),
        ("combined", 3, true, false),
    ] {
        let mut render = |amount| -> Result<RgbaImage> {
            let mut r = recipe(amount);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut image = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut image)
            }
            if v {
                imageops::flip_vertical_in_place(&mut image)
            }
            Ok(match turns {
                1 => imageops::rotate270(&image),
                2 => imageops::rotate180(&image),
                3 => imageops::rotate90(&image),
                _ => image,
            })
        };
        let neutral = render(0.)?;
        let edited = render(100.)?;
        let (ratio, cos, peak) = compare(a, b, &neutral, &edited)?;
        board(out, id, rect, [a, b, &edited])?;
        qa::record(
            out,
            &format!("face_unify.{id}"),
            "还原画布后检查面部匀肤方向和幅度",
            a == &neutral && (0.95..=1.05).contains(&ratio) && cos >= 0.99,
            json!({"turns":turns,"flip_h":h,"flip_v":v,"neutral_equal":a==&neutral,
                "ratio":ratio,"cos":cos,"peak":peak}),
        )?;
    }
    Ok(())
}

fn portrait(out: &Path, id: &str, rect: Rect, patches: &[Rect], guards: &[Rect]) -> Result<()> {
    let mut s = open_portrait(out, id)?;
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let detected = s
        .analysis_snapshot()
        .context("首次 AI 面部匀肤未分析人脸")?;
    let boxes: Vec<_> = detected
        .context
        .faces
        .iter()
        .map(|f| (f.bbox, f.score))
        .collect();
    let faces = boxes.len();
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (ratio, cos, _) = compare(&base, &full, &base, &half)?;
    let [l, t, r, b] = scale(rect);
    let mut guards: Vec<_> = guards.iter().copied().map(scale).collect();
    // The forehead ornament and narrow cheek stroke were annotated directly
    // on the lossless 1200 px preview. Preserve these original coordinates.
    match id {
        "DSC00476" => guards.push([416, 259, 440, 274]),
        "DSC08947" => guards.push([378, 390, 386, 393]),
        _ => {}
    }
    let patches: Vec<_> = patches.iter().copied().map(scale).collect();
    ensure!(
        guards
            .iter()
            .chain(&patches)
            .chain([&[l, t, r, b]])
            .all(|&[x, y, u, v]| x < u && y < v && u <= base.width() && v <= base.height()),
        "{id} 匀肤标注超出画布"
    );
    let (mut outside, mut alpha, mut active, mut peak) = (0u8, 0u8, 0usize, 0u8);
    let mut protected = vec![0u8; guards.len()];
    let mut outside_xy = None;
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let m = half[(x, y)];
        alpha = alpha.max(p[3].abs_diff(q[3])).max(p[3].abs_diff(m[3]));
        let diff = |pixel: image::Rgba<u8>| (0..3).map(|c| p[c].abs_diff(pixel[c])).max().unwrap();
        let d = diff(q);
        let drift = d.max(diff(m));
        if drift == 0 {
            continue;
        }
        if x < l || x >= r || y < t || y >= b {
            if drift > outside {
                outside = drift;
                outside_xy = Some([x, y]);
            }
        } else {
            peak = peak.max(d);
            active += usize::from(d >= 3);
        }
        for (i, &[x0, y0, x1, y1]) in guards.iter().enumerate() {
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                protected[i] = protected[i].max(drift)
            }
        }
    }
    let chroma = [&base, &half, &full].map(|im| spread(im, &patches));
    board(out, id, [l, t, r, b], [&base, &half, &full])?;
    if outside > 0 {
        board(
            out,
            &format!("{id}_outside"),
            [0, 0, base.width(), base.height()],
            [&base, &half, &full],
        )?;
    }
    qa::record(
        out,
        &format!("face_unify.{id}.strength"),
        "首次编辑、半档和满档匀肤",
        cold && faces > 0
            && active > 100
            && peak >= 5
            && (0.45..=0.55).contains(&ratio)
            && cos >= 0.95,
        json!({"first_edit":cold,"faces":faces,"ge3":active,"peak":peak,"half_ratio":ratio,
            "cos":cos,"patches":patches,"chroma_sd":chroma}),
    )?;
    qa::record(
        out,
        &format!("face_unify.{id}.guards"),
        "眼、唇、彩绘、遮挡物、面外与透明度保护",
        outside == 0 && alpha == 0 && protected.iter().all(|&x| x == 0),
        json!({"face":[l,t,r,b],"guards":guards,"peaks":protected,"outside":outside,"outside_xy":outside_xy,"detected":boxes,"alpha":alpha}),
    )?;
    if id == "DSC00476" {
        // A hard hand veto once left an orange band on the adjacent cheek.
        // Inspect the signed edit, independent of the original hand edge.
        let mut jump = 0;
        let mut visible = 0;
        for y in 409..464 {
            for x in 561..610 {
                for c in 0..3 {
                    let delta = |xy| i16::from(full[xy][c]) - i16::from(base[xy][c]);
                    let v = delta((x, y));
                    visible = visible.max(v.abs());
                    jump = jump
                        .max((v - delta((x - 1, y))).abs())
                        .max((v - delta((x, y - 1))).abs());
                }
            }
        }
        qa::record(
            out,
            "face_unify.hand_edge",
            "手边面颊保持匀肤，避免出现色带",
            visible >= 20 && jump < 8,
            json!({"xyxy":[560,408,610,464],"peak":visible,"max_delta_step":jump}),
        )?;
    }
    if id == "DSC00393" {
        qa::record(
            out,
            "face_unify.chroma",
            "裸肤区域的色度离散度随强度降低",
            chroma[2] < chroma[1] && chroma[1] < chroma[0],
            json!({"sd_cb_cr":chroma,"xyxy":patches}),
        )?;
        orientation(out, &mut s, &base, &full, [l, t, r, b])?;
        let rcp = recipe(100.);
        let path = out.join("export.png");
        s.export(
            &rcp,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let png = image::open(path)?.to_rgba8();
        let tile = s.render_region(&rcp, l, t, r - l, b - t, false)?;
        let crop = imageops::crop_imm(&full, l, t, r - l, b - t).to_image();
        let tile_equal = tile.width == r - l && tile.height == b - t && tile.rgba == *crop.as_raw();
        let reset = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        qa::record(
            out,
            "face_unify.export",
            "画布复原后局部、导出与全幅同尺寸预览一致，归零恢复",
            full == png && tile_equal && reset == base,
            json!({"png_equal":full==png,"tile_equal":tile_equal,"reset_equal":reset==base}),
        )?;
    }
    Ok(())
}

fn selection(out: &Path) -> Result<()> {
    let mut s = open_portrait(out, "383A0158")?;
    let all = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let analysis = s.analysis_snapshot().context("双人匀肤缺失分析")?;
    let faces = &analysis.context.faces;
    ensure!(
        faces.len() == 2,
        "双人匀肤应检出两张脸，实际 {}",
        faces.len()
    );
    let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
    let boxes = [[182, 282, 294, 410], [438, 260, 554, 400]];
    for (side, slot) in [left, 1 - left].into_iter().enumerate() {
        let mut r = recipe(100.);
        r.params.active_face = slot as f32;
        let single = qa::preview(&mut s, &r, EDGE)?;
        ensure!(
            base.dimensions() == single.dimensions() && single.dimensions() == all.dimensions(),
            "单选人物改变画幅"
        );
        let mut active = [0; 2];
        let mut selected = [0; 2];
        for (k, [l, t, right, b]) in boxes.into_iter().enumerate() {
            for y in t..b {
                for x in l..right {
                    for c in 0..3 {
                        let v = base[(x, y)][c];
                        active[k] = active[k].max(v.abs_diff(all[(x, y)][c]));
                        selected[k] = selected[k].max(v.abs_diff(single[(x, y)][c]));
                    }
                }
            }
        }
        board(
            out,
            &format!("pair{side}"),
            [159, 234, 589, 430],
            [&base, &all, &single],
        )?;
        qa::record(
            out,
            &format!("face_unify.pair{side}"),
            "双人合照只改变指定人物",
            active.iter().all(|&x| x >= 3) && selected[side] >= 3 && selected[1 - side] == 0,
            json!({"side":side,"selected_slot":slot,"xyxy":boxes,"both_peaks":active,"selected_peaks":selected}),
        )?;
    }
    Ok(())
}

fn redness(out: &Path, sample: &str, cheeks: [Rect; 2], makeup: bool) -> Result<()> {
    let input = qa::suites()
        .join("face_skin_unify_50/images")
        .join(format!("{sample}.png"));
    let mut s = qa::session(&input)?;
    let base = qa::preview(&mut s, &recipe(0.), 1280)?;
    let full = qa::preview(&mut s, &recipe(100.), 1280)?;
    ensure!(
        base.dimensions() == image::image_dimensions(&input)?
            && base.dimensions() == full.dimensions(),
        "{sample} 专属原图尺寸不一致"
    );
    let median = |im: &RgbaImage, [x0, y0, x1, y1]: Rect| -> i16 {
        let mut values = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                let p = im[(x, y)];
                values.push(i16::from(p[0]) - i16::from(p[1]));
            }
        }
        let mid = values.len() / 2;
        *values.select_nth_unstable(mid).1
    };
    let before = cheeks.map(|r| median(&base, r));
    let after = cheeks.map(|r| median(&full, r));
    let changes = [0, 1].map(|i| before[i] - after[i]);
    let ok = if makeup {
        changes.iter().all(|c| c.abs() <= 2)
    } else {
        // Both cheeks have visible flushing. The matched reference gives a
        // median R−G of 42 and 40, respectively.
        changes.iter().all(|&c| c > 0) && (after[0] - 42).abs() <= 5 && (after[1] - 40).abs() <= 5
    };
    let half = qa::preview(&mut s, &recipe(50.), 1280)?;
    let top = cheeks[0][1] - 120;
    board(
        out,
        sample,
        [120, top, 904, top + 330],
        [&base, &half, &full],
    )?;
    qa::record(
        out,
        &format!("face_unify.{sample}"),
        if makeup {
            "保留鲜艳腮红核心"
        } else {
            "两颊弥漫泛红均有改善"
        },
        ok,
        json!({"cheeks":cheeks,"before_median_rg":before,"after_median_rg":after,"drop":changes}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn face_unify() -> Result<()> {
    qa::run("face_unify", |out| {
        portrait(
            out,
            "DSC00393",
            [202, 52, 432, 287],
            &[
                [323, 98, 389, 127],
                [273, 177, 316, 209],
                [386, 173, 398, 193],
            ],
            &[
                [316, 159, 330, 163],
                [381, 159, 390, 163],
                [333, 227, 355, 233],
                [278, 57, 341, 64],
            ],
        )?;
        portrait(
            out,
            "DSC00476",
            [130, 69, 362, 337],
            &[[180, 209, 203, 242], [255, 213, 285, 251]],
            &[
                [191, 175, 198, 183],
                [254, 178, 262, 184],
                [213, 255, 236, 264],
                [298, 176, 312, 184],
                [310, 93, 325, 115],
            ],
        )?;
        portrait(
            out,
            "DSC08947",
            [124, 130, 231, 255],
            &[[167, 195, 183, 207], [187, 207, 194, 216]],
            &[
                [160, 185, 165, 188],
                [190, 183, 194, 186],
                [175, 217, 186, 221],
                [202, 206, 223, 209],
            ],
        )?;
        portrait(
            out,
            "DSC06729",
            [138, 176, 296, 332],
            &[[194, 267, 210, 278], [232, 260, 247, 274]],
            &[
                [188, 237, 194, 241],
                [233, 231, 239, 235],
                [213, 282, 223, 286],
                [213, 233, 219, 235],
                [157, 275, 173, 295],
            ],
        )?;
        selection(out)?;
        redness(
            out,
            "face_skin_unify_02",
            [[260, 580, 350, 670], [665, 580, 755, 670]],
            false,
        )?;
        redness(
            out,
            "face_skin_unify_46",
            [[260, 505, 350, 580], [680, 505, 755, 580]],
            true,
        )?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
        let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
        qa::record(
            out,
            "face_unify.no_face",
            "无脸无肤色目标时画面直通",
            base == full,
            json!({"identical":base==full}),
        )
    })
}
