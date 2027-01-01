//! Body moisture on marked real skin, including both sides of a dark-stage portrait.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.body_moisturize = amount;
    r
}

fn inside([x0, y0, x1, y1]: Rect, x: u32, y: u32) -> bool {
    (x0..x1).contains(&x) && (y0..y1).contains(&y)
}

fn board(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage, [x0, y0, x1, y1]: Rect) -> Result<()> {
    let w = x1 - x0;
    RgbImage::from_fn(3 * w, y1 - y0, |x, y| {
        let p = (x0 + x % w, y0 + y);
        Rgb([0, 1, 2].map(|k| match x / w {
            0 => a[p][k],
            1 => b[p][k],
            _ => a[p][k].abs_diff(b[p][k]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_x8.png")))?;
    Ok(())
}

fn detail(image: &RgbaImage, patches: &[Rect]) -> f64 {
    // Standard deviation of the 3x3 luminance Laplacian on skin interiors.
    let luma = |x, y| {
        let p = image[(x, y)];
        0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
    };
    let (mut n, mut sum, mut sq) = (0., 0., 0.);
    for &[l, t, r, b] in patches {
        for y in t..b {
            for x in l..r {
                let d = luma(x - 1, y - 1)
                    + luma(x + 1, y - 1)
                    + luma(x - 1, y + 1)
                    + luma(x + 1, y + 1)
                    - 4. * luma(x, y);
                n += 1.;
                sum += d;
                sq += d * d;
            }
        }
    }
    (sq / n - (sum / n).powi(2)).max(0.).sqrt()
}

fn guards(a: &RgbaImage, b: &RgbaImage, locked: &[Rect]) -> Vec<u8> {
    locked
        .iter()
        .map(|&[l, t, r, bot]| {
            let mut peak = 0;
            for y in t..bot {
                for x in l..r {
                    for k in 0..4 {
                        peak = peak.max(a[(x, y)][k].abs_diff(b[(x, y)][k]));
                    }
                }
            }
            peak
        })
        .collect()
}

fn orientations(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    on: &RgbaImage,
    locked: &[Rect],
) -> Result<()> {
    for (id, turn, flip) in [
        ("rotate90", 1, false),
        ("mirror", 0, true),
        ("rotate180", 2, false),
        ("rotate270", 3, false),
        ("diagonal", 1, true),
        ("vertical", 2, true),
        ("antidiagonal", 3, true),
    ] {
        let mut render = |level| -> Result<RgbaImage> {
            let mut r = recipe(level);
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = flip;
            let mut frame = qa::preview(s, &r, 1500)?;
            if flip {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            Ok(match turn {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            })
        };
        let a = render(0.)?;
        let b = render(100.)?;
        if id == "rotate90" {
            let mut r = recipe(0.);
            r.params.crop.quarter_turns = turn;
            r.params.face_moisturize = 100.;
            let face = imageops::rotate270(&qa::preview(s, &r, 1500)?);
            r.params.body_moisturize = 100.;
            let both = imageops::rotate270(&qa::preview(s, &r, 1500)?);
            let face_peak = guards(&a, &face, &locked[..1])[0];
            let drift = guards(&face, &both, &locked[..1])[0];
            qa::record(
                out,
                "dual.rotate90",
                "旋转后增加身体水润不改变脸部单开效果",
                face_peak >= 3 && drift == 0,
                json!({"face_peak":face_peak,"drift":drift}),
            )?;
        }
        ensure!(
            a.dimensions() == base.dimensions() && b.dimensions() == base.dimensions(),
            "转向还原尺寸不符"
        );
        let (mut norm, mut test, mut dot, mut peak, mut neutral) = (0., 0., 0., 0u8, 0u8);
        for ((p, q), (r, t)) in base
            .as_raw()
            .iter()
            .zip(on.as_raw())
            .zip(a.as_raw().iter().zip(b.as_raw()))
        {
            let x = f64::from(*q) - f64::from(*p);
            let y = f64::from(*t) - f64::from(*r);
            norm += x * x;
            test += y * y;
            dot += x * y;
            peak = peak.max(q.abs_diff(*t));
            neutral = neutral.max(p.abs_diff(*r));
        }
        let ratio = (test / norm.max(1.)).sqrt();
        let cosine = dot / (norm * test).sqrt().max(1.);
        let guard = guards(&a, &b, locked);
        board(out, id, &a, &b, [150, 350, 810, 1150])?;
        qa::record(
            out,
            id,
            "身体水润转向还原后作用位置、强度和保护区",
            neutral <= 1
                && (0.95..=1.05).contains(&ratio)
                && cosine >= 0.99
                && guard.iter().all(|v| *v == 0),
            json!({"ratio":ratio,"cosine":cosine,"peak":peak,"neutral_peak":neutral,"guards":guard,"board":format!("{id}_x8.png")}),
        )?;
    }
    Ok(())
}

fn zoom(out: &Path, s: &mut Session, input: &Path) -> Result<()> {
    // Historical non-aligned pan window on a >25 MP source.
    let (x, y, w, h) = (1701, 3485, 900, 900);
    let mut render = |amount| -> Result<RgbaImage> {
        let frame = s.render_region(&recipe(amount), x, y, w, h, false)?;
        ensure!(
            (frame.pixel_width, frame.pixel_height) == (w, h),
            "原寸窗口尺寸不符"
        );
        RgbaImage::from_raw(w, h, frame.rgba).context("原寸窗口像素不完整")
    };
    let base = render(0.)?;
    let on = render(100.)?;
    board(out, "zoom", &base, &on, [0, 0, w, h])?;
    let (sw, sh) = image::image_dimensions(input)?;
    for (name, turned) in [("zoom.rotate90", true), ("zoom.mirror", false)] {
        let mut r = recipe(100.);
        r.params.crop.quarter_turns = if turned { 1 } else { 0 };
        r.params.crop.flip_h = !turned;
        let (tx, ty, tw, th) = if turned {
            (sh - y - h, x, h, w)
        } else {
            (sw - x - w, y, w, h)
        };
        let f = s.render_region(&r, tx, ty, tw, th, false)?;
        ensure!(
            (f.pixel_width, f.pixel_height) == (tw, th),
            "转向窗口尺寸不符"
        );
        let frame = RgbaImage::from_raw(tw, th, f.rgba).context("转向窗口像素不完整")?;
        let restored = if turned {
            imageops::rotate270(&frame)
        } else {
            imageops::flip_horizontal(&frame)
        };
        let max_error = on
            .as_raw()
            .iter()
            .zip(restored.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        qa::record(
            out,
            name,
            "高分辨率转向窗口还原后保持源图采样相位",
            max_error <= 1,
            json!({"max_error":max_error,"roi":[tx,ty,tw,th]}),
        )?;
    }
    let path = out.join("DSC04674-export.png");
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
    let size = export.dimensions();
    ensure!(size == image::image_dimensions(input)?, "导出尺寸不符");
    let mut err = 0;
    let mut visible = 0;
    let mut peak = 0;
    for (u, v, p) in on.enumerate_pixels() {
        let mut effect = 0;
        for k in 0..4 {
            err = err.max(p[k].abs_diff(export[(x + u, y + v)][k]));
            effect = effect.max(p[k].abs_diff(base[(u, v)][k]));
        }
        visible += usize::from(effect >= 3);
        peak = peak.max(effect);
    }
    qa::record(
        out,
        "zoom.export",
        "非对齐原寸窗口与高分辨率导出",
        peak >= 10 && visible > 0 && err <= 1,
        json!({"roi":[x,y,w,h],"export_size":size,"peak":peak,"ge3":visible,"max_error":err,"board":"zoom_x8.png"}),
    )
}

fn portrait(out: &Path, id: &str, skin: &[Rect], locked: &[Rect], area: Rect) -> Result<()> {
    let path = qa::photo(&format!("{id}.jpg"))?;
    let mut s = qa::session(&path)?;
    let device = s.probe_backend()?.device_name;
    let base = qa::preview(&mut s, &Recipe::default(), 1500)?;
    ensure!(base.dimensions() == (1000, 1500), "{id} 预览尺寸与标注不符");
    base.save(out.join(format!("{id}-base.png")))?;
    let mut previous = vec![0u64; skin.len()];
    for level in [50, 100, 0] {
        let on = qa::preview(&mut s, &recipe(level as f32), 1500)?;
        ensure!(base.dimensions() == on.dimensions(), "水润改变画幅");
        if level == 50 {
            let people = s.analysis_snapshot().map_or(0, |a| a.person_count);
            qa::record(
                out,
                &format!("{id}.first"),
                "首次单开身体水润自动取得人物解析",
                people > 0 && base != on,
                json!({"people":people,"changed":base!=on,"device":device}),
            )?;
        }
        let mut sum = vec![0u64; skin.len()];
        let mut visible = vec![0usize; skin.len()];
        let mut opposed = 0usize;
        let mut alpha = 0usize;
        for (x, y, p) in base.enumerate_pixels() {
            let q = on[(x, y)];
            if *p == q {
                continue;
            }
            alpha += usize::from(p[3] != q[3]);
            for (i, &rect) in skin.iter().enumerate() {
                if !inside(rect, x, y) {
                    continue;
                }
                let d = [0, 1, 2].map(|k| i16::from(q[k]) - i16::from(p[k]));
                let lo = *d.iter().min().unwrap();
                let hi = *d.iter().max().unwrap();
                visible[i] += usize::from(hi.max(-lo) >= 3);
                sum[i] += d
                    .into_iter()
                    .map(|n| u64::from(n.unsigned_abs()))
                    .sum::<u64>();
                // A luma-only proportional gain cannot give opposite signed channel changes.
                opposed += usize::from(lo < 0 && hi > 0 && hi - lo >= 3);
            }
        }
        let guard = guards(&base, &on, locked);
        let ok = match level {
            0 => base == on,
            50 => sum.iter().all(|s| *s > 0),
            _ => {
                opposed > 0
                    && sum.iter().zip(&previous).all(|(a, b)| a > b)
                    && visible.iter().all(|v| *v > 0)
            }
        };
        let key = format!("{id}.{level}");
        qa::record(
            out,
            &key,
            "身体水润强度、色度方向、非皮肤和透明度保护",
            ok && alpha == 0 && guard.iter().all(|&v| v == 0),
            json!({"level":level,"skin":skin,"locks":locked,"guards":guard,"rgb_abs_sum":sum,"ge3":visible,"opposed":opposed,"alpha":alpha,"identity":base==on}),
        )?;
        previous = sum;
        if level == 100 {
            on.save(out.join(format!("{id}-100.png")))?;
            board(out, id, &base, &on, area)?;
            let retention = detail(&on, skin) / detail(&base, skin).max(1e-6);
            qa::record(
                out,
                &format!("{id}.detail"),
                "身体皮肤高频纹理保留",
                retention >= 0.95,
                json!({"hf_lap_retention":retention,"board":format!("{id}_x8.png")}),
            )?;
            if id == "DSC04674" {
                orientations(out, &mut s, &base, &on, locked)?;
                let mut both = recipe(100.);
                both.params.face_moisturize = 100.;
                let stacked = qa::preview(&mut s, &both, 1500)?;
                let body_error = guards(&on, &stacked, skin);
                let face_change = guards(&on, &stacked, &locked[..1])[0];
                let spill = guards(&base, &stacked, &locked[1..]);
                qa::record(
                    out,
                    "dual",
                    "脸部和身体水润同开，身体不重复叠加",
                    body_error.iter().all(|v| *v == 0)
                        && face_change >= 3
                        && spill.iter().all(|v| *v == 0),
                    json!({"body_error":body_error,"face_peak":face_change,"guard_peaks":spill}),
                )?;
            }
        }
    }
    if id == "DSC04674" {
        let torso_path = out.join("arms.png");
        imageops::crop_imm(&base, 130, 800, 740, 330)
            .to_image()
            .save(&torso_path)?;
        let mut torso = qa::session(&torso_path)?;
        let off = qa::preview(&mut torso, &recipe(0.), 1500)?;
        let active = qa::preview(&mut torso, &recipe(100.), 1500)?;
        let analysis = torso.analysis_snapshot().context("无脸身体图缺少解析")?;
        ensure!(
            active.dimensions() == (740, 330) && off.dimensions() == active.dimensions(),
            "手臂画幅不符"
        );
        let peaks = guards(
            &off,
            &active,
            &[[101, 101, 150, 184], [568, 99, 609, 188], [10, 10, 50, 220]],
        );
        qa::record(
            out,
            "arms",
            "无脸手臂仍生效，背景保持原样",
            analysis.context.faces.is_empty() && peaks[0] >= 3 && peaks[1] >= 3 && peaks[2] == 0,
            json!({"faces":analysis.context.faces.len(),"poses":analysis.context.poses.len(),"people":analysis.person_count,"peaks":peaks}),
        )?;
        drop(torso);
        zoom(out, &mut s, &path)?;
    }
    Ok(())
}

// Exercise the separate bounded floating-point stream on an image that
// spans multiple tiles without writing another full-size camera export.
fn hdr(out: &Path) -> Result<()> {
    let proxy = out.join("stage.png");
    image::open(qa::photo("DSC04674.jpg")?)?
        .resize_exact(512, 768, imageops::FilterType::Triangle)
        .save(&proxy)?;
    let mut s = qa::session(&proxy)?;
    let mut render = |level, turn| -> Result<Vec<[f32; 4]>> {
        let mut r = recipe(level);
        r.params.crop.quarter_turns = turn;
        r.params.hdr_enabled = true;
        let path = out.join(format!("hdr-{turn}-{level}.exr"));
        let result = s.export(
            &r,
            ExportOptions {
                path: path.clone(),
                format: "exr".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let (w, h) = if turn == 0 { (512, 768) } else { (768, 512) };
        ensure!((result.width, result.height) == (w, h), "EXR 画幅不符");
        let pixels = exr::prelude::read_first_rgba_layer_from_file(
            path,
            |size, _| vec![[f32::NAN; 4]; size.area()],
            move |dst, pos, rgba: (f32, f32, f32, f32)| {
                let i = if turn == 0 {
                    pos.y() * 512 + pos.x()
                } else {
                    (767 - pos.x()) * 512 + pos.y()
                };
                dst[i] = [rgba.0, rgba.1, rgba.2, rgba.3];
            },
        )?
        .layer_data
        .channel_data
        .pixels;
        ensure!(
            pixels.len() == 512 * 768
                && pixels
                    .iter()
                    .all(|p| p[3] == 1. && p.iter().all(|v| v.is_finite())),
            "EXR 非有限值或透明度错误"
        );
        Ok(pixels)
    };
    let base = render(0., 0)?;
    let on = render(100., 0)?;
    let rotated = render(100., 1)?;
    let mut error = 0f32;
    let mut changed = 0;
    let mut background = 0;
    for (i, ((a, b), c)) in base.iter().zip(&on).zip(&rotated).enumerate() {
        for k in 0..3 {
            error = error.max((b[k] - c[k]).abs());
        }
        changed += usize::from(a != b);
        background += usize::from(i < 128 * 512 && a != b);
    }
    qa::record(
        out,
        "hdr.rotate90",
        "OpenEXR 流式导出保留背景、透明度和旋转方向",
        changed > 0 && background == 0 && error <= 1e-5,
        json!({"changed":changed,"background":background,"max_linear_error":error,"extent":[512,768]}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn body_moisture() -> Result<()> {
    qa::run("body_moisture", |out| {
        let mut s = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut s, &recipe(0.), 1500)?;
        let on = qa::preview(&mut s, &recipe(100.), 1500)?;
        let changed = base
            .pixels()
            .zip(on.pixels())
            .filter(|(a, b)| a != b)
            .count();
        let peak = base
            .as_raw()
            .iter()
            .zip(on.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        let people = s.analysis_snapshot().map(|a| a.person_count);
        qa::record(
            out,
            "negative",
            "无人像色卡保持逐像素一致",
            base == on,
            json!({"changed":changed,"peak":peak,"people":people}),
        )?;
        drop(s);
        hdr(out)?;
        // Warm light. Upper torso, shoulder, left and right arms. Guard face, hair,
        // necklace, dress, prop and background.
        portrait(
            out,
            "DSC06401",
            &[
                [648, 809, 745, 890],
                [826, 795, 890, 913],
                [370, 1100, 451, 1134],
                [875, 1283, 901, 1388],
            ],
            &[
                [628, 494, 742, 617],
                [768, 780, 778, 859],
                [648, 730, 694, 759],
                [614, 956, 687, 1014],
                [115, 342, 297, 674],
                [0, 0, 1000, 268],
            ],
            [220, 450, 950, 1490],
        )?;
        // Stage portrait. Neck and both arms. Guard face, mic, hair, dress and backdrop.
        portrait(
            out,
            "DSC04674",
            &[
                [442, 638, 517, 660],
                [231, 901, 280, 984],
                [698, 899, 739, 988],
            ],
            &[
                [400, 448, 536, 589],
                [484, 688, 521, 742],
                [378, 336, 513, 369],
                [307, 723, 424, 809],
                [446, 1100, 612, 1423],
                [0, 0, 1000, 290],
            ],
            [150, 350, 810, 1150],
        )?;
        Ok(())
    })
}
