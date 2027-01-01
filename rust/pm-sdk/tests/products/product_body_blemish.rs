//! Body blemish SDK acceptance. Rectangles refer to the uncropped source at
//! the indicated annotation size. Measure the final frame, including HD tiles.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

struct Scene {
    id: &'static str,
    size: [u32; 2],
    skin: &'static [Rect],
    protected: &'static [(&'static str, Rect)],
}

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_body_blemish = amount;
    r
}

// Two fine chains pass over exposed wrist skin. Follow their centerlines
// rather than treating all skin within their bounding rectangle as jewelry.
fn bracelet(out: &Path, base: &RgbaImage, half: &RgbaImage, full: &RgbaImage) -> Result<()> {
    let chains: [&[[f32; 2]]; 2] = [
        &[
            [586., 660.],
            [590., 658.],
            [597., 659.],
            [599., 660.],
            [602., 661.],
            [608., 672.],
            [609., 675.],
            [610., 687.],
            [607., 691.],
        ],
        &[
            [579., 666.],
            [584., 664.],
            [589., 665.],
            [598., 670.],
            [606., 676.],
            [609., 683.],
            [609., 687.],
        ],
    ];
    let mut peaks = [0u8; 2];
    let mut pixels = [0usize; 2];
    let mut box_changes = 0usize;
    let (w, h) = base.dimensions();
    for y in 646 * h / 1200..696 * h / 1200 {
        for x in 576 * w / 800..620 * w / 800 {
            let at = (x, y);
            let d = [half, full]
                .iter()
                .flat_map(|im| [0, 1, 2].map(|c| base[at][c].abs_diff(im[at][c])))
                .max()
                .unwrap();
            let u = (x as f32 + 0.5) * 800. / w as f32 - 0.5;
            let v = (y as f32 + 0.5) * 1200. / h as f32 - 0.5;
            box_changes +=
                usize::from((588.0..616.0).contains(&u) && (654.0..682.0).contains(&v) && d >= 3);
            for (i, chain) in chains.iter().enumerate() {
                if chain.windows(2).any(|seg| {
                    let ([ax, ay], [bx, by]) = (seg[0], seg[1]);
                    let (dx, dy) = (bx - ax, by - ay);
                    let t = (((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
                    (u - ax - t * dx).hypot(v - ay - t * dy) <= 1.5
                }) {
                    pixels[i] += 1;
                    peaks[i] = peaks[i].max(d);
                }
            }
        }
    }
    qa::record(
        out,
        "383A0158.bracelet",
        "腕部两条细链无可见变化",
        pixels.iter().all(|&n| n > 0) && peaks.iter().all(|&p| p < 3),
        json!({"peaks":peaks,"pixels":pixels,"original_box_ge3":box_changes}),
    )
}

fn orientation(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    for (name, turns, flip_h, flip_v) in [
        ("rotate90", 1, false, false),
        ("rotate180", 2, false, false),
        ("rotate270", 3, false, false),
        ("flip_h", 0, true, false),
        ("flip_v", 0, false, true),
        ("transpose", 1, true, false),
        ("transverse", 3, true, false),
    ] {
        let mut render = |amount| -> Result<_> {
            let mut r = recipe(amount);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = flip_h;
            r.params.crop.flip_v = flip_v;
            let mut frame = qa::preview(s, &r, 1280)?;
            if flip_h {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if flip_v {
                imageops::flip_vertical_in_place(&mut frame);
            }
            let frame = match turns {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            };
            ensure!(frame.dimensions() == base.dimensions(), "还原画幅不一致");
            Ok(frame)
        };
        let zero = render(0.)?;
        let on = render(100.)?;
        let (mut dot, mut first, mut second, mut peak) = (0., 0., 0., 0f64);
        for ((&p, &q), (&a, &b)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(zero.as_raw().iter().zip(on.as_raw()))
        {
            let x = f64::from(q) - f64::from(p);
            let y = f64::from(b) - f64::from(a);
            dot += x * y;
            first += x * x;
            second += y * y;
            peak = peak.max((x - y).abs());
        }
        let cos = dot / (first * second).sqrt().max(1.);
        let ratio = (second / first.max(1.)).sqrt();
        qa::record(
            out,
            &format!("body_blemish.{name}"),
            "旋转或镜像后的身体祛瑕位置与强度",
            zero == *base && cos >= 0.99 && (0.95..=1.05).contains(&ratio) && peak <= 1.,
            json!({"neutral_equal":zero==*base,"cos":cos,"ratio":ratio,"max_delta_error":peak}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, sample: Scene) -> Result<()> {
    let id = sample.id;
    let dedicated = id.starts_with("body_blemish_");
    let path = if dedicated {
        qa::suites().join(format!("body_blemish_50/images/{id}.png"))
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let mut s = qa::session(&path)?;
    let edge = if dedicated { 1280 } else { 1200 };
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100.), edge)?;
    let a = s
        .analysis_snapshot()
        .context("身体祛瑕疵首次编辑缺少人物分析")?;
    let bank = a.bank().context("身体祛瑕疵缺少按人语义分割")?;
    let base = qa::preview(&mut s, &recipe(0.), edge)?;
    let half = qa::preview(&mut s, &recipe(50.), edge)?;
    let replay = qa::preview(&mut s, &recipe(100.), edge)?;
    let reset = qa::preview(&mut s, &recipe(0.), edge)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&half, &full, &replay, &reset]
            .iter()
            .all(|im| im.dimensions() == (w, h)),
        "{id} 身体祛瑕疵改变画幅"
    );
    let [aw, ah] = sample.size;
    let scale = |[l, t, r, b]: Rect| [l * w / aw, t * h / ah, r * w / aw, b * h / ah];
    let targets: Vec<_> = sample.skin.iter().copied().map(scale).collect();
    let guards: Vec<_> = sample
        .protected
        .iter()
        .map(|&(name, r)| (name, scale(r)))
        .collect();
    let inside = |[l, t, r, b]: Rect, x, y| (l..r).contains(&x) && (t..b).contains(&y);
    let mut guard_peaks = vec![0u8; guards.len()];
    let mut counts = vec![0usize; targets.len()];
    let mut max_rgb = vec![0u8; targets.len()];
    let (mut light, mut red) = (vec![0i64; targets.len()], vec![0i64; targets.len()]);
    let (mut changed, mut skin, mut alpha) = (0usize, 0usize, 0usize);
    let (mut dot, mut energy) = (0f64, 0f64);
    let mut spill = [0usize; 4];
    let mut spill_peaks = [0u8; 4];
    let mut peak = 0;
    let (pw, ph) = (a.proxy_width, a.proxy_height);
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let m = half[(x, y)];
        alpha += usize::from(p[3] != q[3] || p[3] != m[3]);
        let diff = |b: image::Rgba<u8>| (0..3).map(|c| p[c].abs_diff(b[c])).max().unwrap();
        let d = diff(q);
        let any = d.max(diff(m));
        peak = peak.max(any);
        let i = (((2 * y + 1) * ph / (2 * h)) * pw + (2 * x + 1) * pw / (2 * w)) as usize;
        let mask = |kind: Sem| {
            (0..bank.slots())
                .map(|k| bank.slot(i, k)[kind as usize])
                .max()
                .unwrap_or(0)
        };
        let body = mask(Sem::BodySkin);
        skin += usize::from(body >= 128);
        if any == 0 {
            continue;
        }
        for (k, &(_, guard)) in guards.iter().enumerate() {
            if inside(guard, x, y) {
                guard_peaks[k] = guard_peaks[k].max(any);
            }
        }
        for (k, outside) in [
            body == 0,
            mask(Sem::AllFace) >= 204,
            mask(Sem::Clothes) >= 204,
            mask(Sem::Hair) >= 204,
        ]
        .into_iter()
        .enumerate()
        {
            if outside {
                spill[k] += usize::from(any >= 3);
                spill_peaks[k] = spill_peaks[k].max(any);
            }
        }
        if d < 3 {
            continue;
        }
        changed += 1;
        for c in 0..3 {
            let v = f64::from(q[c]) - f64::from(p[c]);
            dot += v * (f64::from(m[c]) - f64::from(p[c]));
            energy += v * v;
        }
        for (k, &r) in targets.iter().enumerate() {
            if inside(r, x, y) {
                counts[k] += 1;
                max_rgb[k] = max_rgb[k].max(d);
                let [dr, dg, db] = [0, 1, 2].map(|c| i64::from(q[c]) - i64::from(p[c]));
                light[k] += 299 * dr + 587 * dg + 114 * db;
                red[k] += dg - dr;
            }
        }
    }
    let gain = dot / energy.max(1.);
    let effect_ok = if targets.is_empty() {
        skin > 0 && 1000 * changed <= 15 * skin
    } else {
        counts.iter().all(|&n| n >= 20) && (0.4..=0.6).contains(&gain)
    };
    let board = format!("{id}_0_50_100_x8.png");
    RgbImage::from_fn(4 * w, h, |x, y| {
        let at = (x % w, y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => base[at][c],
            1 => half[at][c],
            2 => full[at][c],
            _ => base[at][c].abs_diff(full[at][c]).saturating_mul(8),
        }))
    })
    .save(out.join(&board))?;
    qa::record(
        out,
        &format!("{id}.effect"),
        "身体祛瑕疵首次编辑、局部幅度及干净皮肤",
        cold && effect_ok,
        json!({"cold":cold,"size":[w,h],"faces":a.context.faces.len(),"skin":skin,
            "ge3":changed,"peak":peak,"targets":targets,"local_ge3":counts,"local_peaks":max_rgb,
            "sum_dY_x1000":light,"sum_RG_reduction":red,"half_projection":gain,"board":board}),
    )?;
    qa::record(
        out,
        &format!("{id}.guards"),
        "脸部、衣物、头发、首饰、背景与透明度保护",
        alpha == 0 && guard_peaks.iter().all(|&p| p < 3) && spill == [0; 4],
        json!({"guards":guards,"guard_peaks":guard_peaks,"alpha":alpha,
            "order":["outside_body","face","clothes","hair"],"ge3":spill,"peaks":spill_peaks}),
    )?;
    qa::record(
        out,
        &format!("{id}.replay"),
        "满档回放一致，清零后精确还原",
        full == replay && base == reset,
        json!({"replay":full==replay,"reset":base==reset}),
    )?;
    if id == "383A0158" {
        bracelet(out, &base, &half, &full)?;
        // This portrait has a clear gap between the two people. Assign
        // ownership by the detected face centers, independent of slot order.
        let faces = &a.context.faces;
        ensure!(faces.len() == 2, "双人实拍未检出两张人脸");
        let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
        for selected in 0..2 {
            let mut r = recipe(100.);
            r.params.active_face = selected as f32;
            let image = qa::preview(&mut s, &r, edge)?;
            ensure!(image.dimensions() == (w, h), "选人后画幅不一致");
            let mut hits = 0usize;
            let mut other = 0usize;
            let mut error = 0u8;
            for (x, y, p) in base.enumerate_pixels() {
                let edited = image[(x, y)];
                if (x < 380 * w / aw) == (selected == left) {
                    hits += usize::from((0..3).any(|c| p[c].abs_diff(edited[c]) >= 3));
                    for c in 0..3 {
                        error = error.max(edited[c].abs_diff(full[(x, y)][c]));
                    }
                } else {
                    other += usize::from(*p != edited);
                }
            }
            qa::record(
                out,
                &format!("{id}.person_{selected}"),
                "单人祛瑕生效，另一人不变",
                hits >= 20 && other == 0 && error <= 1,
                json!({"left_index":left,"selected":selected,"ge3":hits,
                    "other_changes":other,"error_to_all":error}),
            )?;
        }
    }
    if id == "body_blemish_01" {
        qa::record(
            out,
            "body_blemish.dark_spots",
            "局部暗红点变亮，红绿差减小",
            light.iter().all(|&d| d > 0) && red.iter().all(|&d| d > 0),
            json!({"targets":targets,"sum_dY_x1000":light,"sum_RG_reduction":red}),
        )?;
    }
    if dedicated {
        let path = out.join(format!("{id}_export.png"));
        s.export(
            &recipe(100.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let png = image::open(path)?.to_rgba8();
        qa::record(
            out,
            &format!("{id}.export"),
            "原尺寸预览与 PNG 导出一致",
            png == full,
            json!({"preview":full.dimensions(),"export":png.dimensions(),
                "changed":png.pixels().zip(full.pixels()).filter(|(p,q)| p!=q).count()}),
        )?;
    }
    if id == "body_blemish_01" {
        orientation(out, &mut s, &base, &full)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn body_blemish() -> Result<()> {
    qa::run("body_blemish", |out| {
        for sample in [
            Scene {
                id: "body_blemish_01",
                size: [800, 1000],
                skin: &[
                    [507, 592, 525, 612],
                    [202, 648, 222, 668],
                    [356, 670, 376, 690],
                ],
                protected: &[
                    ("脸与脸上痘印", [390, 172, 551, 367]),
                    ("发髻", [255, 153, 354, 238]),
                    ("白裙", [427, 920, 480, 990]),
                    ("背景", [0, 0, 100, 1000]),
                ],
            },
            Scene {
                id: "body_blemish_02",
                size: [800, 1000],
                skin: &[[151, 607, 255, 703], [545, 606, 645, 724]],
                protected: &[
                    ("头发", [319, 131, 467, 365]),
                    ("背心", [381, 606, 422, 800]),
                    ("背景", [0, 0, 70, 1000]),
                ],
            },
            Scene {
                id: "body_blemish_41",
                size: [800, 1000],
                skin: &[],
                protected: &[
                    ("脸", [272, 217, 526, 390]),
                    ("项链吊坠", [385, 650, 420, 701]),
                    ("白衣", [211, 838, 555, 997]),
                    ("背景", [0, 0, 120, 400]),
                ],
            },
            Scene {
                id: "383A0158",
                size: [800, 1200],
                skin: &[
                    [156, 612, 184, 652],
                    [603, 451, 641, 514],
                    [415, 565, 435, 630],
                ],
                protected: &[
                    ("左脸", [196, 317, 270, 395]),
                    ("右脸", [475, 305, 543, 372]),
                    // Follow the pearls as the cord curves below the skin.
                    ("珍珠项链左", [214, 456, 221, 462]),
                    ("珍珠项链中", [221, 461, 244, 469]),
                    ("珍珠项链右", [244, 459, 249, 466]),
                    ("手链蝴蝶", [597, 658, 604, 663]),
                    ("手链水钻", [606, 671, 612, 679]),
                    ("手链反光点", [608, 685, 612, 689]),
                    ("红手套", [216, 688, 268, 712]),
                    ("金裙", [415, 773, 683, 1063]),
                    ("背景", [0, 0, 800, 190]),
                ],
            },
        ] {
            scene(out, sample)?;
        }
        Ok(())
    })
}
