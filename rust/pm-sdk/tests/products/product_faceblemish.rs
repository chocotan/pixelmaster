//! Adult facial blemish controls, including first-use analysis and orientation.
//! Rectangles are hand annotations on the uncropped source at 620 px long edge.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
struct Sample {
    id: &'static str,
    face: Rect,
    target: Rect,
    guards: &'static [Rect],
    role: &'static str,
}
const SAMPLES: &[Sample] = &[
    Sample {
        id: "face_blemish_01",
        face: [80, 28, 545, 555],
        target: [157, 301, 240, 398],
        guards: &[
            [203, 249, 251, 260],
            [366, 248, 399, 259],
            [283, 424, 339, 449],
            [185, 201, 229, 207],
        ],
        role: "acne",
    },
    Sample {
        id: "face_blemish_22",
        face: [105, 46, 404, 436],
        target: [148, 251, 208, 299],
        guards: &[
            [176, 232, 196, 240],
            [282, 214, 300, 222],
            [238, 335, 271, 346],
            [90, 255, 111, 302],
        ],
        role: "spot",
    },
    Sample {
        id: "face_blemish_41",
        face: [68, 24, 550, 563],
        target: [140, 96, 480, 500],
        guards: &[
            [210, 249, 245, 263],
            [370, 250, 399, 261],
            [276, 423, 339, 446],
        ],
        role: "clean",
    },
    Sample {
        id: "face_blemish_45",
        face: [67, 20, 560, 561],
        target: [140, 96, 480, 500],
        guards: &[
            [208, 238, 245, 248],
            [374, 238, 400, 248],
            [276, 420, 344, 444],
            [173, 308, 187, 322],
            [428, 278, 442, 292],
            [243, 410, 250, 417],
        ],
        role: "mole",
    },
    Sample {
        id: "DSC00393",
        face: [202, 52, 432, 287],
        target: [308, 84, 331, 102],
        guards: &[
            [316, 159, 330, 163],
            [381, 159, 390, 163],
            [333, 227, 355, 233],
            [278, 57, 341, 64],
        ],
        role: "real_acne",
    },
    Sample {
        id: "DSC00476",
        face: [130, 69, 362, 337],
        target: [155, 134, 322, 306],
        guards: &[
            [191, 175, 198, 183],
            [254, 178, 262, 184],
            [213, 255, 236, 264],
            [298, 176, 312, 184],
            [310, 93, 325, 115],
        ],
        role: "hand",
    },
];

fn recipe(master: f32, acne: f32, spot: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_blemish = master;
    r.params.retouch_acne = acne;
    r.params.retouch_spot = spot;
    r
}
const EDGE: u32 = 1500;

fn compare(base: &RgbaImage, full: &RgbaImage, alt: &RgbaImage) -> (f64, f64, u8) {
    let (mut dot, mut lhs, mut rhs, mut peak) = (0., 0., 0., 0u8);
    for ((&p, &q), &r) in base.as_raw().iter().zip(full.as_raw()).zip(alt.as_raw()) {
        let x = f64::from(q) - f64::from(p);
        let y = f64::from(r) - f64::from(p);
        dot += x * y;
        lhs += x * x;
        rhs += y * y;
        peak = peak.max(q.abs_diff(r));
    }
    (dot / lhs.max(1.), dot / (lhs * rhs).sqrt().max(1.), peak)
}

fn controls(
    out: &Path,
    s: &mut Session,
    id: &str,
    base: &RgbaImage,
    [full, half, acne, spot]: [&RgbaImage; 4],
) -> Result<()> {
    let mut show = |m, a, f| qa::preview(s, &recipe(m, a, f), EDGE);
    let zero = show(100., 0., 0.)?;
    let disabled = show(0., 100., 0.)?;
    qa::record(
        out,
        &format!("faceblemish.{id}.off"),
        "子项全关或主项归零时直通",
        zero == *base && disabled == *base,
        json!({"children_zero":zero==*base,"master_zero":disabled==*base}),
    )?;
    let low = show(10., 100., 100.)?;
    for (name, amount, reference) in [("low", 10., &low), ("half", 50., half)] {
        let equal = show(100., amount, amount)?;
        let (gain, cos, peak) = compare(base, reference, &equal);
        qa::record(
            out,
            &format!("faceblemish.{id}.equal.{name}"),
            "痘斑同档与主项同档一致",
            peak <= 1 && (0.98..=1.02).contains(&gain) && cos >= 0.99,
            json!({"level":amount,"projection":gain,"cos":cos,"peak_delta":peak}),
        )?;
    }
    for (name, a, f, reference) in [("acne", 50., 0., acne), ("spot", 0., 50., spot)] {
        let mid = show(100., a, f)?;
        let expected = show(50., 2. * a, 2. * f)?;
        let peak = compare(base, &expected, &mid).2;
        let (gain, cos, _) = compare(base, reference, &mid);
        qa::record(
            out,
            &format!("faceblemish.{id}.single.{name}"),
            "单独子项半档等于主项半档",
            peak <= 1 && (reference == base || (0.40..=0.60).contains(&gain)),
            json!({"projection":gain,"cos":cos,"peak_delta":peak,"full_active":reference!=base}),
        )?;
    }
    let warm = show(100., 100., 100.)?;
    qa::record(
        out,
        &format!("faceblemish.{id}.warm"),
        "切换子项后满档结果可重现",
        warm == *full,
        json!({"peak_delta":compare(base,full,&warm).2}),
    )?;
    Ok(())
}

fn orientation(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    let mixed = qa::preview(s, &recipe(70., 40., 90.), EDGE)?;
    for (name, turns, h, v) in [
        ("rotate", 1, false, false),
        ("rotate180", 2, false, false),
        ("rotate270", 3, false, false),
        ("horizontal", 0, true, false),
        ("vertical", 0, false, true),
        ("combined", 3, true, false),
        ("transpose", 1, true, false),
    ] {
        let mut render = |mut r: Recipe| -> Result<RgbaImage> {
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut frame = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if v {
                imageops::flip_vertical_in_place(&mut frame);
            }
            Ok(match turns {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            })
        };
        let neutral = render(recipe(0., 100., 100.))?;
        let edit = render(recipe(100., 100., 100.))?;
        let unequal = render(recipe(70., 40., 90.))?;
        ensure!(
            [&neutral, &edit, &unequal]
                .iter()
                .all(|im| im.dimensions() == base.dimensions()),
            "旋转还原后画幅不一致"
        );
        let (gain, cos, peak) = compare(base, full, &edit);
        let (sub_gain, sub_cos, sub_peak) = compare(base, &mixed, &unequal);
        qa::record(
            out,
            &format!("faceblemish.{name}"),
            "还原画布后的祛斑祛痘响应",
            neutral == *base
                && (0.95..=1.05).contains(&gain)
                && cos >= 0.99
                && (0.95..=1.05).contains(&sub_gain)
                && sub_cos >= 0.99,
            json!({"turns":turns,"flip_h":h,"flip_v":v,"base_equal":neutral==*base,"projection":gain,"cos":cos,"peak_delta":peak,"mixed_projection":sub_gain,"mixed_cos":sub_cos,"mixed_peak_delta":sub_peak}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, sample: &Sample) -> Result<()> {
    let id = sample.id;
    let file = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("face_blemish_50/images/{id}.png"))
    };
    let mut s = qa::session(&file)?;
    let mut show = |m, a, f| qa::preview(&mut s, &recipe(m, a, f), EDGE);
    let base = show(0., 100., 100.)?;
    let full = show(100., 100., 100.)?;
    let half = show(50., 100., 100.)?;
    let acne = show(100., 100., 0.)?;
    let spot = show(100., 0., 100.)?;
    let dim = base.dimensions();
    let edits = [&full, &half, &acne, &spot];
    ensure!(
        edits.iter().all(|im| im.dimensions() == dim),
        "滑块改变画幅"
    );
    let face_count = s
        .analysis_snapshot()
        .context("首次人像编辑缺少分析")?
        .context
        .faces
        .len();
    let scale = |r: Rect| r.map(|x| (x * dim.0.max(dim.1) + 310) / 620);
    let [l, t, r, b] = scale(sample.face);
    let target = scale(sample.target);
    let guards: Vec<_> = sample.guards.iter().copied().map(scale).collect();
    let contains = |[x0, y0, x1, y1]: Rect, x, y| x >= x0 && x < x1 && y >= y0 && y < y1;
    ensure!(
        guards
            .iter()
            .chain([&target, &[l, t, r, b]])
            .all(|&[x0, y0, x1, y1]| x0 < x1 && x1 <= dim.0 && y0 < y1 && y1 <= dim.1),
        "标注超出画幅"
    );
    let (mut spill, mut alpha, mut protected) = (0u8, 0u8, vec![0u8; guards.len()]);
    let (mut active, mut peak, mut power) = ([0usize; 4], [0u8; 4], [0f64; 4]);
    let (mut luma, mut red_green) = ([0f64; 4], [0f64; 4]);
    let mut add_peak = 0i16;
    for (x, y, p) in base.enumerate_pixels() {
        let mut drift = 0;
        let inside = contains(target, x, y);
        for (j, im) in edits.iter().enumerate() {
            let q = im[(x, y)];
            alpha = alpha.max(q[3].abs_diff(p[3]));
            let mut d = 0;
            for c in 0..3 {
                let k = p[c].abs_diff(q[c]);
                d = d.max(k);
                if inside {
                    power[j] += f64::from(k).powi(2);
                }
            }
            drift = drift.max(d);
            if inside {
                peak[j] = peak[j].max(d);
                active[j] += usize::from(d >= 3);
                let [dr, dg, db] = [0, 1, 2].map(|c| f64::from(q[c]) - f64::from(p[c]));
                luma[j] += 0.299 * dr + 0.587 * dg + 0.114 * db;
                red_green[j] += dr - dg;
            }
        }
        if drift == 0 {
            continue;
        }
        if !contains([l, t, r, b], x, y) {
            spill = spill.max(drift);
        }
        for (j, &rect) in guards.iter().enumerate() {
            if contains(rect, x, y) {
                protected[j] = protected[j].max(drift);
            }
        }
        for c in 0..3 {
            let v = |im: &RgbaImage| i16::from(im[(x, y)][c]);
            add_peak = add_peak.max((v(&full) + v(&base) - v(&acne) - v(&spot)).abs());
        }
    }
    let (gain, cos, _) = compare(&base, &full, &half);
    let area = f64::from((target[2] - target[0]) * (target[3] - target[1]));
    let rate = 100. * active[0] as f64 / area;
    let positive = match sample.role {
        "acne" | "real_acne" => {
            active[2] >= 10
                && peak[2] >= 5
                && power[2] > power[3]
                && luma[2] > 0.
                && red_green[2] < 0.
        }
        "spot" => active[3] >= 10 && peak[3] >= 5 && power[3] > power[2] && luma[3] > 0.,
        "clean" | "mole" => rate <= 1.5,
        _ => active[0] >= 10,
    };
    qa::record(
        out,
        &format!("faceblemish.{id}.effect"),
        "同图主项、半档、祛痘、祛斑局部响应",
        face_count > 0 && positive && (full == base || (0.42..=0.58).contains(&gain)),
        json!({"role":sample.role,"faces":face_count,"target":target,"dimensions":dim,"ge3":active,"peak":peak,"power":power,"mean_dY":luma.map(|v|v/area),"mean_dR_minus_dG":red_green.map(|v|v/area),"ge3_pct":rate,"half_projection":gain,"half_cos":cos}),
    )?;
    qa::record(
        out,
        &format!("faceblemish.{id}.guard"),
        "眼唇、遮挡、痣、脸外和透明度保护",
        protected.iter().all(|&v| v == 0) && spill == 0 && alpha == 0,
        json!({"face":[l,t,r,b],"guards":guards,"guard_peaks":protected,"outside":spill,"alpha":alpha}),
    )?;
    qa::record(
        out,
        &format!("faceblemish.{id}.split"),
        "两个子项互补，重建祛斑祛痘主项",
        add_peak <= 2,
        json!({"peak_add_error":add_peak}),
    )?;
    let w = r - l;
    RgbImage::from_fn(6 * w, b - t, |x, y| {
        let at = (l + x % w, t + y);
        let panel = (x / w) as usize;
        let values = [&base, &half, &full, &acne, &spot];
        Rgb([0, 1, 2].map(|c| {
            if panel < 5 {
                values[panel][at][c]
            } else {
                full[at][c].abs_diff(base[at][c]).saturating_mul(8)
            }
        }))
    })
    .save(out.join(format!("{id}_0_50_100_acne_spot_x8.png")))?;
    if matches!(sample.role, "acne" | "spot") {
        controls(out, &mut s, id, &base, edits)?;
    }
    if sample.role == "spot" {
        orientation(out, &mut s, &base, &full)?;
        let path = out.join("full.png");
        s.export(
            &recipe(100., 100., 100.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let exported = image::open(path)?.to_rgba8();
        let reset = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        qa::record(
            out,
            "faceblemish.export",
            "旋转测试后原尺寸 PNG 与预览一致，复位恢复原图",
            exported == full && reset == base,
            json!({"dimensions":exported.dimensions(),"export_equal":exported==full,"reset_equal":reset==base}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn faceblemish() -> Result<()> {
    qa::run("faceblemish", |out| {
        for sample in SAMPLES {
            scene(out, sample).with_context(|| format!("祛斑祛痘 {}", sample.id))?;
        }
        Ok(())
    })
}
