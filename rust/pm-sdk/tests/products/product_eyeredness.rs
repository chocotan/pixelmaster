//! Check the redness control independently of the whitening and flash-red-eye controls.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{Backend, ExportOptions, Recipe, SdkConfig, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;
type Rect = [u32; 4];

struct Portrait {
    id: &'static str,
    eyes: [Rect; 2],
    iris: [Rect; 2],
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn recipe(degree: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_eye_redness = degree;
    r
}

fn red_excess(rgb: image::Rgba<u8>) -> i64 {
    // Twice the red excess over mean G/B. Equal offsets in all channels cancel.
    2 * i64::from(rgb[0]) - i64::from(rgb[1]) - i64::from(rgb[2])
}

fn check_edits(
    out: &Path,
    p: &Portrait,
    base: &RgbaImage,
    half: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    let mut energy = [[0f64; 3]; 2];
    let mut active = [0; 2];
    let mut peak = [0; 2];
    let mut excess_removed = [[0i64; 2]; 2];
    let (mut outside, mut iris, mut alpha) = (0, 0, 0);
    let left = p.eyes[0][0] - 20;
    let top = p.eyes[0][1].min(p.eyes[1][1]) - 20;
    let w = p.eyes[1][2] + 20 - left;
    let h = p.eyes[0][3].max(p.eyes[1][3]) + 20 - top;
    let mut board = RgbImage::new(4 * w, h);
    for (x, y, &a) in base.enumerate_pixels() {
        let b = half[(x, y)];
        let c = full[(x, y)];
        if (left..left + w).contains(&x) && (top..top + h).contains(&y) {
            for (i, pixel) in [a, b, c].into_iter().enumerate() {
                board[(x - left + w * i as u32, y - top)] = Rgb([pixel[0], pixel[1], pixel[2]]);
            }
            board[(x - left + 3 * w, y - top)] =
                Rgb([0, 1, 2].map(|i| a[i].abs_diff(c[i]).saturating_mul(8)));
        }
        if a == b && a == c {
            continue;
        }
        alpha += usize::from(a[3] != b[3] || a[3] != c[3]);
        let Some(k) = p.eyes.iter().position(|&r| inside(r, x, y)) else {
            outside += 1;
            continue;
        };
        if inside(p.iris[k], x, y) {
            iris += 1;
        }
        excess_removed[k][0] += red_excess(a) - red_excess(b);
        excess_removed[k][1] += red_excess(a) - red_excess(c);
        let delta = (0..3).map(|i| a[i].abs_diff(c[i])).max().unwrap();
        active[k] += usize::from(delta >= 3);
        peak[k] = peak[k].max(delta);
        for i in 0..3 {
            let u = f64::from(b[i]) - f64::from(a[i]);
            let v = f64::from(c[i]) - f64::from(a[i]);
            energy[k][0] += u * u;
            energy[k][1] += v * v;
            energy[k][2] += u * v;
        }
    }
    let ratio = energy.map(|[u, v, _]| (u / v.max(1.)).sqrt());
    let cosine = energy.map(|[u, v, dot]| dot / (u * v).sqrt().max(1.));
    let board_name = format!("{}_x8.png", p.id);
    board.save(out.join(&board_name))?;
    qa::record(
        out,
        &format!("{}.response", p.id),
        "祛红血丝双眼逐档降低相对红度，半档同向",
        (0..2).all(|k| {
            active[k] >= 4
                && excess_removed[k][0] > 0
                && excess_removed[k][1] > excess_removed[k][0]
                && (0.4..=0.65).contains(&ratio[k])
                && cosine[k] >= 0.9
        }),
        json!({"eye_windows":p.eyes, "active_ge3":active,"peak":peak,"half_ratio":ratio,"half_cosine":cosine,
               "removed_2r_g_b":excess_removed, "board":board_name}),
    )?;
    qa::record(
        out,
        &format!("{}.guard", p.id),
        "祛红血丝保留虹膜中心、眼外红妆、镜框及透明度",
        outside == 0 && iris == 0 && alpha == 0,
        json!({"iris_windows":p.iris, "iris_changed":iris, "outside_changed":outside, "alpha_changed":alpha}),
    )
}

// A supplemental SDK fixture with visible veins. Measure red pixels chosen
// from the neutral sclera, independently of model confidence or output.
fn bloodshot(out: &Path) -> Result<()> {
    let path = qa::suites().join("eye_care_50/images/eye_care_31.png");
    let mut session = qa::session(&path)?;
    let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
    let half = qa::preview(&mut session, &recipe(50.), EDGE)?;
    let full = qa::preview(&mut session, &recipe(100.), EDGE)?;
    ensure!(
        [&base, &half, &full]
            .iter()
            .all(|im| im.dimensions() == (1024, 1024)),
        "unexpected bloodshot anchor size"
    );
    let portrait = Portrait {
        id: "eye_care_31",
        eyes: [[192, 452, 404, 550], [630, 452, 844, 550]],
        iris: [[276, 475, 317, 510], [720, 475, 761, 510]],
    };
    check_edits(out, &portrait, &base, &half, &full)?;
    // Known failure mode: bleaching of the caruncle or loss of the eyelid rim.
    let protected = [
        [372, 514, 388, 529],
        [647, 518, 663, 528],
        [245, 454, 342, 468],
        [704, 454, 788, 468],
        [228, 538, 363, 548],
        [674, 536, 808, 545],
    ];
    let mut peaks = [0; 6];
    for (k, [l, t, r, b]) in protected.into_iter().enumerate() {
        for y in t..b {
            for x in l..r {
                for image in [&half, &full] {
                    for c in 0..3 {
                        peaks[k] = peaks[k].max(base[(x, y)][c].abs_diff(image[(x, y)][c]));
                    }
                }
            }
        }
    }
    qa::record(
        out,
        "rim",
        "祛红血丝避免漂白泪阜及擦除上下睑缘",
        peaks.iter().all(|&p| p <= 1),
        json!({"caruncle_upper_lower_windows":protected,"peak":peaks}),
    )?;
    let windows = [
        [230, 491, 256, 522],
        [337, 504, 357, 525],
        [681, 499, 701, 525],
        [786, 490, 807, 518],
    ];
    let mut count = [0; 4];
    let mut red = [[0i64; 3]; 4];
    for (k, [l, t, r, b]) in windows.into_iter().enumerate() {
        for y in t..b {
            for x in l..r {
                if red_excess(base[(x, y)]) >= 70 {
                    count[k] += 1;
                    for (i, image) in [&base, &half, &full].into_iter().enumerate() {
                        red[k][i] += red_excess(image[(x, y)]);
                    }
                }
            }
        }
    }
    qa::record(
        out,
        "vessels",
        "双眼鼻侧及颞侧明显红血丝处相对红度逐档降低",
        (0..4).all(|k| {
            count[k] >= 40
                && red[k][0] > red[k][1]
                && red[k][1] > red[k][2]
                && red[k][0] - red[k][2] >= 6 * count[k]
        }),
        json!({"windows":windows,"pixels":count,"sum_2r_g_b_at_0_50_100":red}),
    )
}

fn check_orientation(
    out: &Path,
    session: &mut Session,
    (w, h): (u32, u32),
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    // Native integer crops isolate the transform from the fit preview's
    // independent resampling of the source in each orientation.
    let [l, t, r, b] = [316, 306, 566, 396].map(|i| i * h / EDGE);
    let native = session.render_region(&recipe(0.), l, t, r - l, b - t, false)?;
    for (name, turns, flip_h, flip_v) in [
        ("turn90", 1, false, false),
        ("turn180", 2, false, false),
        ("turn270", 3, false, false),
        ("horizontal", 0, true, false),
        ("vertical", 0, false, true),
        ("diagonal", 1, true, false),
        ("antidiagonal", 1, false, true),
    ] {
        let mut edit = recipe(0.);
        edit.params.crop.quarter_turns = turns;
        edit.params.crop.flip_h = flip_h;
        edit.params.crop.flip_v = flip_v;
        let upright = |mut frame: RgbaImage| {
            if flip_h {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if flip_v {
                imageops::flip_vertical_in_place(&mut frame);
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
        let (tw, th) = if turns % 2 == 0 { (w, h) } else { (h, w) };
        let ox = if flip_h { tw - x2 } else { x };
        let oy = if flip_v { th - y2 } else { y };
        let patch = session.render_region(&edit, ox, oy, x2 - x, y2 - y, false)?;
        let patch = RgbaImage::from_raw(x2 - x, y2 - y, patch.rgba)
            .ok_or_else(|| anyhow::anyhow!("unexpected {name} native size"))?;
        let native_equal = upright(patch).as_raw() == &native.rgba;
        let off = upright(qa::preview(session, &edit, EDGE)?);
        edit.params.retouch_eye_redness = 100.;
        let on = upright(qa::preview(session, &edit, EDGE)?);
        ensure!(
            off.dimensions() == base.dimensions() && on.dimensions() == base.dimensions(),
            "unexpected {name} size"
        );
        let mut norm = [0f64; 3];
        let mut peak = 0f64;
        let mut neutral_peak = 0;
        for ((a, b), (c, d)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(off.as_raw().iter().zip(on.as_raw()))
        {
            let x = f64::from(*b) - f64::from(*a);
            let y = f64::from(*d) - f64::from(*c);
            norm[0] += x * x;
            norm[1] += y * y;
            norm[2] += x * y;
            peak = peak.max((x - y).abs());
            neutral_peak = neutral_peak.max(a.abs_diff(*c));
        }
        let ratio = (norm[1] / norm[0].max(1.)).sqrt();
        let cos = norm[2] / (norm[0] * norm[1]).sqrt().max(1.);
        qa::record(
            out,
            name,
            "祛红血丝在旋转与镜像后保持方向和幅度",
            native_equal
                && neutral_peak <= 1
                && (0.95..=1.05).contains(&ratio)
                && cos >= 0.99
                && peak <= 1.,
            json!({"turns":turns,"flip_h":flip_h,"flip_v":flip_v,"native_equal":native_equal,"neutral_peak":neutral_peak,"ratio":ratio,"cosine":cos,"peak_diff":peak}),
        )?;
    }
    Ok(())
}

fn check_portrait(out: &Path, p: &Portrait) -> Result<()> {
    let path = qa::photo(&format!("{}.jpg", p.id))?;
    let mut session = Session::new(SdkConfig {
        backend: Backend::Cpu,
        cache_dir: Some(out.join("cold")),
        ..SdkConfig::from_environment()?
    })?;
    session.open(&path)?;
    let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
    let fresh = session.analysis_snapshot().is_none();
    let half = qa::preview(&mut session, &recipe(50.), EDGE)?;
    let full = qa::preview(&mut session, &recipe(100.), EDGE)?;
    let models = session
        .revision_snapshot()?
        .map(|v| v.sdk.retouch.models)
        .unwrap_or_default();
    let reset = qa::preview(&mut session, &recipe(0.), EDGE)?;
    ensure!(
        [&base, &half, &full, &reset]
            .iter()
            .all(|im| im.dimensions() == (800, EDGE)),
        "expected an 800 by 1200 portrait"
    );
    qa::record(
        out,
        &format!("{}.first", p.id),
        "祛红血丝从未分析照片独立生效，归零无残留",
        fresh
            && session.analysis_snapshot().is_some()
            && reset == base
            && models
                .iter()
                .any(|m| m.id.contains("eye-redness") && m.session_loaded)
            && !models
                .iter()
                .any(|m| m.id.contains("whiten") && m.session_loaded),
        json!({"models":models,"initially_unanalyzed":fresh,"reset_equal":reset==base}),
    )?;
    check_edits(out, p, &base, &half, &full)?;
    if p.id == "DSC00476" {
        let (w, h) = image::image_dimensions(path)?;
        check_orientation(out, &mut session, (w, h), &base, &full)?;
        let mut r = recipe(100.);
        r.params.crop.flip_h = true;
        // Native file exports exceed the full-frame preview envelope. Compare
        // the same source pixels using the SDK's 1:1 region preview.
        let [left, y, right, bottom] = [316, 306, 566, 396].map(|i| i * h / EDGE);
        let (x, rw, rh) = (w - right, right - left, bottom - y);
        let preview = session.render_region(&r, x, y, rw, rh, false)?;
        let file = out.join("mirror.png");
        session.export(
            &r,
            ExportOptions {
                path: file.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let export = image::open(file)?.into_rgba8();
        ensure!(
            export.dimensions() == (w, h),
            "native mirror export size mismatch"
        );
        let reference = imageops::crop_imm(&export, x, y, rw, rh).to_image();
        r.params.retouch_eye_redness = 0.;
        let off = session.render_region(&r, x, y, rw, rh, false)?;
        ensure!(
            preview.rgba.len() == reference.as_raw().len() && off.rgba.len() == preview.rgba.len(),
            "empty or truncated eye region"
        );
        let mismatch = preview
            .rgba
            .iter()
            .zip(reference.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(255);
        let changed = preview
            .rgba
            .iter()
            .zip(&off.rgba)
            .filter(|(a, b)| a.abs_diff(**b) >= 3)
            .count();
        qa::record(
            out,
            "export",
            "镜像后祛红血丝原尺寸局部预览与 PNG 导出一致",
            mismatch <= 1 && changed > 0,
            json!({"size":export.dimensions(),"patch_xywh":[x,y,rw,rh],"peak_error":mismatch,"changed_channels_ge3":changed}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn eyeredness() -> Result<()> {
    qa::run("eyeredness", |out| {
        let bad = [-1., 101., f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .map(|v| recipe(v).validate().is_ok());
        qa::record(
            out,
            "range",
            "祛红血丝只接受有限的 0 到 100",
            !bad.contains(&true),
            json!({"invalid_accepted":bad}),
        )?;
        // Fixed manual landmarks on the neutral previews, independent of model masks.
        for p in [
            Portrait {
                id: "DSC00476",
                eyes: [[336, 326, 419, 370], [460, 331, 546, 376]],
                iris: [[374, 341, 384, 350], [498, 347, 508, 356]],
            },
            Portrait {
                id: "DSC06729",
                eyes: [[342, 449, 396, 481], [428, 437, 486, 469]],
                iris: [[367, 459, 374, 466], [454, 447, 461, 454]],
            },
        ] {
            check_portrait(out, &p)?;
        }
        bloodshot(out)?;
        let mut session = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
        let on = qa::preview(&mut session, &recipe(100.), EDGE)?;
        let models = session
            .revision_snapshot()?
            .map(|v| v.sdk.retouch.models)
            .unwrap_or_default();
        qa::record(
            out,
            "faceless",
            "无人脸时祛红血丝直通且不加载模型",
            base == on && models.is_empty(),
            json!({"equal":base==on,"models":models}),
        )
    })
}
