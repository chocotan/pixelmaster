//! Face frequency separation. Exercise the SDK's first render, two bands, selection and PNG path.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;
type Rect = [u32; 4];

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn recipe([amount, high, low]: [f32; 3]) -> Recipe {
    let mut r = Recipe::default();
    r.params.face_hl_smooth = amount;
    r.params.face_hl_high = high;
    r.params.face_hl_low = low;
    r
}

// Local skin samples are fixed independently of the parser. Measure pores with a
// Laplacian and broader variations with the difference of two box averages.
fn bands(img: &RgbaImage, [l, t, r, b]: Rect) -> [f64; 2] {
    let y_at = |x, y| {
        let p = img[(x, y)];
        0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
    };
    let mut energies = [0.; 2];
    for y in t..b {
        for x in l..r {
            let mean = |d: u32| {
                let sum = (y - d..=y + d)
                    .flat_map(|v| (x - d..=x + d).map(move |u| y_at(u, v)))
                    .sum::<f64>();
                sum / f64::from((2 * d + 1).pow(2))
            };
            let detail = y_at(x, y)
                - 0.25 * (y_at(x - 1, y) + y_at(x + 1, y) + y_at(x, y - 1) + y_at(x, y + 1));
            energies[0] += detail * detail;
            energies[1] += (mean(1) - mean(6)).powi(2);
        }
    }
    energies.map(|s| (s / f64::from((r - l) * (b - t))).sqrt())
}

// Least-squares response on resolved RGB changes. Weak channels lose most of a step to rounding.
fn response(base: &RgbaImage, step: &RgbaImage, full: &RgbaImage) -> (f64, usize) {
    let (mut dot, mut norm, mut n) = (0_i64, 0_i64, 0);
    for ((a, b), c) in base.pixels().zip(step.pixels()).zip(full.pixels()) {
        for k in 0..3 {
            let d = i64::from(c[k]) - i64::from(a[k]);
            if d.abs() >= 4 {
                dot += d * (i64::from(b[k]) - i64::from(a[k]));
                norm += d * d;
                n += 1;
            }
        }
    }
    (dot as f64 / norm.max(1) as f64, n)
}

fn scene(
    out: &Path,
    name: &str,
    face: Rect,
    skin: Rect,
    locks: &[Rect],
    export: bool,
) -> Result<()> {
    let input = qa::photo(&format!("{name}.jpg"))?;
    let mut s = qa::session(&input)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let [l, t, r, b] = face;
    ensure!(
        r <= base.width() && b <= base.height() && base.width().max(base.height()) == EDGE,
        "{name} preview geometry"
    );
    let modes = [
        ("a30", [30., 50., 50.]),
        ("a65", [65., 50., 50.]),
        ("full", [100., 50., 50.]),
        ("soft", [100., 0., 50.]),
        ("sharp", [100., 100., 50.]),
        ("low0", [100., 50., 0.]),
        ("low100", [100., 50., 100.]),
        ("ref50", [50., 55., 50.]),
        ("ref100", [100., 55., 50.]),
        ("max", [100., 100., 100.]),
        ("off", [0., 100., 100.]),
    ];
    let frames = modes
        .iter()
        .map(|(_, controls)| qa::preview(&mut s, &recipe(*controls), EDGE))
        .collect::<Result<Vec<_>>>()?;
    let mut board = RgbImage::new((r - l) * 3, (b - t) * modes.len() as u32);
    let mut energy = Vec::new();
    base.save(out.join(format!("{name}-base.png")))?;
    for (row, ((key, levels), on)) in modes.iter().zip(&frames).enumerate() {
        ensure!(
            base.dimensions() == on.dimensions(),
            "{name} {key} changed dimensions"
        );
        let (mut visible, mut outside, mut alpha) = (0, 0, 0);
        let mut guard = vec![0u8; locks.len()];
        for (x, y, p) in base.enumerate_pixels() {
            let q = on[(x, y)];
            if *p == q {
                continue;
            }
            let peak = (0..3).map(|c| p[c].abs_diff(q[c])).max().unwrap();
            alpha += usize::from(p[3] != q[3]);
            if !contains(face, x, y) {
                outside += 1;
            } else if peak >= 3 {
                visible += 1;
            }
            for (i, rect) in locks.iter().enumerate() {
                if contains(*rect, x, y) {
                    guard[i] = guard[i].max(peak);
                }
            }
        }
        for y in t..b {
            for x in l..r {
                let a = base[(x, y)];
                let z = on[(x, y)];
                let line = (y - t) + row as u32 * (b - t);
                board[(x - l, line)] = Rgb([a[0], a[1], a[2]]);
                board[(x - l + (r - l), line)] = Rgb([z[0], z[1], z[2]]);
                board[(x - l + 2 * (r - l), line)] =
                    Rgb([0, 1, 2].map(|k| a[k].abs_diff(z[k]).saturating_mul(8)));
            }
        }
        energy.push(bands(on, skin));
        if matches!(*key, "ref50" | "ref100" | "sharp" | "max") {
            on.save(out.join(format!("{name}-{key}.png")))?;
        }
        let ok = if levels[0] == 0. {
            *on == base
        } else {
            visible >= 10
        };
        qa::record(
            out,
            &format!("{name}.{key}"),
            "面部高低频生效范围与眼唇、遮挡物保护",
            ok && outside == 0 && alpha == 0 && guard.iter().all(|&p| p == 0),
            json!({"amount_high_low":levels,"visible_ge3":visible,"outside":outside,"alpha":alpha,
            "face":face,"skin":skin,"protected":locks,"peaks":guard,"band_rms":energy[row],
            "board":format!("{name}.png"),"row":row,"difference_gain":8}),
        )?;
    }
    board.save(out.join(format!("{name}.png")))?;
    for (i, target) in [(0, 0.5), (1, 0.75)] {
        let (slope, channels) = response(&base, &frames[i], &frames[2]);
        qa::record(
            out,
            &format!("{name}.curve{i}"),
            "主量分段混合曲线",
            channels >= 100 && (slope - target).abs() <= 0.06,
            json!({"amount":modes[i].1[0],"expected":target,"response":slope,"channels_ge4":channels}),
        )?;
    }
    for (band, keys, label) in [
        (0, [3, 2, 4], "高频从柔化到增强"),
        (1, [5, 2, 6], "低频逐档降低肤色起伏"),
    ] {
        let values = keys.map(|i| energy[i][band]);
        let [a, b, c] = values;
        let ok = if band == 0 {
            a < b && b < c
        } else {
            a > b && b > c
        };
        qa::record(
            out,
            &format!("{name}.band{band}"),
            label,
            ok,
            json!({"levels":[0,50,100],"rms":values,"skin":skin}),
        )?;
    }
    if export {
        let (w, h) = image::image_dimensions(input)?;
        let neutral = qa::preview(&mut s, &Recipe::default(), w.max(h))?;
        neutral.save(out.join(format!("{name}-native-neutral.png")))?;
        let r = recipe([100., 55., 50.]);
        let preview = qa::preview(&mut s, &r, w.max(h))?;
        let file = out.join(format!("{name}-export.png"));
        s.export(
            &r,
            ExportOptions {
                path: file.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let png = image::open(file)?.into_rgba8();
        let changed = neutral
            .pixels()
            .zip(preview.pixels())
            .filter(|(a, b)| a != b)
            .count();
        let mismatch = png
            .pixels()
            .zip(preview.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            out,
            &format!("{name}.png"),
            "原尺寸预览与实际导出逐像素比对",
            preview.dimensions() == (w, h) && preview == png && changed > 0,
            json!({"changed":changed,"mismatch":mismatch,"preview":preview.dimensions(),"export":png.dimensions()}),
        )?;
    }
    Ok(())
}

fn selection(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let mut r = recipe([100., 100., 100.]);
    let all = qa::preview(&mut s, &r, EDGE)?;
    let a = s.analysis_snapshot().context("missing face analysis")?;
    ensure!(
        a.context.faces.len() == 2,
        "expected two faces on 383A0158, found {}",
        a.context.faces.len()
    );
    let faces = [[165, 256, 315, 430], [420, 240, 592, 420]];
    for (i, f) in a.context.faces.iter().enumerate() {
        let side = usize::from(f.bbox[0] > a.source_width as f32 * 0.5);
        r.params.active_face = i as f32;
        let selected = qa::preview(&mut s, &r, EDGE)?;
        let (mut changed, mut spill, mut mismatch) = (0, 0, 0);
        for (x, y, p) in selected.enumerate_pixels() {
            if contains(faces[side], x, y) {
                changed += usize::from(*p != base[(x, y)]);
                mismatch += usize::from(*p != all[(x, y)]);
            } else {
                spill += usize::from(*p != base[(x, y)]);
            }
        }
        qa::record(
            out,
            &format!("pair.{i}"),
            "选择单人只磨选中脸且与双人同时处理一致",
            changed >= 100 && spill == 0 && mismatch == 0,
            json!({"selected":i,"bounds":faces[side],"changed":changed,"spill":spill,"mismatch":mismatch}),
        )?;
        selected.save(out.join(format!("pair-{i}.png")))?;
    }
    Ok(())
}

fn poster(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC06729.jpg")?)?;
    let original = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let on = qa::preview(&mut s, &recipe([100., 100., 100.]), EDGE)?;
    ensure!(original.dimensions() == on.dimensions(), "poster geometry");
    let (mut subject, mut background) = (0, 0);
    for (x, y, p) in original.enumerate_pixels() {
        let q = on[(x, y)];
        if contains([320, 358, 520, 601], x, y) {
            subject += usize::from((0..3).any(|c| p[c].abs_diff(q[c]) >= 3));
        } else if contains([560, 0, 795, 180], x, y) {
            background += usize::from(*p != q);
        }
    }
    qa::record(
        out,
        "poster",
        "眼镜人像生效，右上方海报无变化",
        subject >= 10 && background == 0,
        json!({"photo":"DSC06729.jpg","subject_ge3":subject,"poster_changed":background,
               "detected":s.analysis_snapshot().map(|a|a.context.faces.len())}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn face_hl() -> Result<()> {
    qa::run("face_hl", |out| {
        // Matte cap, eye, teeth and neck. Then stage makeup with hands, and a low-key microphone portrait.
        scene(
            out,
            "DSC00393",
            [455, 125, 815, 545],
            [516, 340, 568, 381],
            &[
                [534, 65, 728, 115],
                [615, 308, 637, 315],
                [640, 435, 670, 443],
                [490, 543, 634, 587],
            ],
            false,
        )?;
        scene(
            out,
            "DSC00239",
            [306, 215, 592, 608],
            [481, 443, 535, 485],
            &[
                [288, 410, 322, 458],
                [608, 437, 654, 541],
                [373, 401, 397, 413],
                [425, 516, 455, 531],
            ],
            false,
        )?;
        scene(
            out,
            "DSC01881",
            [250, 143, 548, 510],
            [314, 338, 355, 365],
            &[
                [341, 308, 359, 315],
                [351, 267, 368, 272],
                [371, 418, 414, 435],
                [371, 519, 421, 541],
            ],
            true,
        )?;
        selection(out)?;
        poster(out)?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let original = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        let on = qa::preview(&mut s, &recipe([100., 100., 100.]), EDGE)?;
        qa::record(
            out,
            "no_face",
            "无脸画面双频全开保持原图",
            original == on,
            json!({"size":on.dimensions()}),
        )
    })
}
