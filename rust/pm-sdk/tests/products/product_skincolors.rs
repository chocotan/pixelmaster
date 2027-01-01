//! Measure the rendered swatches, the signed controls and protection on real portraits.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, RgbaImage};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4];

fn swatch(id: u8, amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.skin_tone_preset = f32::from(id);
    r.params.skin_tone_preset_amount = amount;
    r
}

// Signed mean RGB and the largest channel change in the original preview pixels.
fn delta(a: &RgbaImage, b: &RgbaImage, [l, t, r, d]: Rect) -> ([f64; 3], u8) {
    let mut sum = [0i64; 3];
    let mut peak = 0;
    for y in t..d {
        for x in l..r {
            for c in 0..3 {
                let (p, q) = (a[(x, y)][c], b[(x, y)][c]);
                sum[c] += i64::from(q) - i64::from(p);
                peak = peak.max(p.abs_diff(q));
            }
        }
    }
    (sum.map(|s| s as f64 / f64::from((r - l) * (d - t))), peak)
}

fn portrait(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC01881.jpg")?)?;
    let gpu = s.probe_backend()?;
    eprintln!(
        "skincolors renderer={} device={}",
        gpu.backend, gpu.device_name
    );
    let neutral = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(neutral.dimensions() == (1000, 1500), "正脸样本构图有变化");
    let save = |name: &str, im: &RgbaImage| {
        imageops::crop_imm(im, 320, 220, 360, 490)
            .to_image()
            .save(out.join(format!("{name}.png")))
    };
    save("neutral", &neutral)?;
    // DSC01881: two cheek patches and independent eye, lip, tooth, microphone, hair and wall probes.
    let cheeks = [[414, 436, 444, 453], [548, 432, 565, 454]];
    let first = qa::preview(&mut s, &swatch(1, 60.), EDGE)?;
    let peak = delta(&neutral, &first, cheeks[0]).1;
    let analyzed = s.analysis_snapshot().is_some();
    qa::record(
        out,
        "cold",
        "首次选择肤色触发分析并生效",
        analyzed && peak >= 3,
        json!({"analysis":analyzed, "peak":peak}),
    )?;
    if !analyzed {
        // Keep the first-use failure and isolate the color math in the remaining rows.
        s.analyze(false)?;
    }
    let protected = [
        [436, 385, 444, 394],
        [554, 391, 562, 397],
        [480, 550, 508, 556],
        [489, 536, 504, 540],
        [483, 650, 499, 670],
        [376, 222, 409, 255],
        [14, 135, 100, 258],
    ];
    let analysis = s.analysis_snapshot().context("肤色操作缺少分析结果")?;
    let bank = analysis.bank().context("缺少皮肤及五官掩码")?;
    let mask_at = |x, y| {
        let x = ((x as f32 + 0.5) * analysis.proxy_width as f32 / neutral.width() as f32) as usize;
        let y =
            ((y as f32 + 0.5) * analysis.proxy_height as f32 / neutral.height() as f32) as usize;
        bank.slot(y * analysis.proxy_width as usize + x, 0)
    };
    eprintln!("cheek masks {:?}", cheeks.map(|[x, y, _, _]| mask_at(x, y)));
    let mut cases = Vec::new();
    for (id, amount) in [
        (1, 60),
        (2, 60),
        (3, 60),
        (4, 60),
        (6, 50),
        (5, 50),
        (7, 70),
        (8, 50),
    ] {
        for degree in [amount, 100] {
            cases.push((
                format!("preset{id}-{degree}"),
                "肤色选择与程度",
                swatch(id, degree as f32),
            ));
        }
    }
    for (key, label, values) in [
        ("whiten", "美白", [50., 100.]),
        ("ruddy", "红润", [50., 100.]),
        ("temp", "肤色色温", [-100., 100.]),
        ("tint", "肤色色调", [-100., 100.]),
        ("light", "皮肤明度", [-100., 100.]),
    ] {
        for value in values {
            let mut r = Recipe::default();
            match key {
                "whiten" => r.params.skin_whiten = value,
                "ruddy" => r.params.skin_ruddy = value,
                "temp" => r.params.skin_temperature = value,
                "tint" => r.params.skin_tint = value,
                _ => r.params.face_bright = value,
            }
            cases.push((format!("{key}{value}"), label, r));
        }
    }
    for (id, [r, g, b]) in [
        [243., 221., 209.],
        [239., 202., 192.],
        [226., 184., 162.],
        [222., 192., 158.],
        [207., 160., 130.],
        [184., 130., 98.],
    ]
    .into_iter()
    .enumerate()
    {
        let mut recipe = Recipe::default();
        let p = &mut recipe.params;
        [p.skin_picker_r, p.skin_picker_g, p.skin_picker_b] = [r, g, b];
        p.skin_picker_amount = 90.;
        cases.push((format!("picker{id}"), "自定义肤色色卡", recipe));
    }
    let mut chain = swatch(7, 70.);
    chain.params.skin_whiten = 42.;
    chain.params.skin_ruddy = 34.;
    chain.params.skin_temperature = 31.;
    chain.params.skin_tint = -23.;
    cases.push(("chain".into(), "五项串联", chain.clone()));
    chain.params.skin_translucency = 60.;
    cases.push(("combined".into(), "透亮叠加五项", chain.clone()));
    let mut seen = Vec::new();
    for (id, label, r) in cases {
        let on = qa::preview(&mut s, &r, EDGE)?;
        ensure!(on.dimensions() == neutral.dimensions(), "肤色调节改变画幅");
        let cheeks_rgb = cheeks.map(|area| delta(&neutral, &on, area).0);
        let [red, green, blue] = [0, 1, 2].map(|i| (cheeks_rgb[0][i] + cheeks_rgb[1][i]) * 0.5);
        let p = &r.params;
        let response = if p.skin_whiten > 0. {
            red + green + blue > 0.
        } else if p.skin_ruddy > 0. {
            red > green
        } else if p.skin_temperature != 0. {
            (red - blue) * f64::from(p.skin_temperature) > 0.
        } else if p.skin_tint != 0. {
            (red + blue - 2. * green) * f64::from(p.skin_tint) > 0.
        } else if p.face_bright != 0. {
            (red + green + blue) * f64::from(p.face_bright) > 0.
        } else {
            true
        };
        let guards = protected.map(|area| delta(&neutral, &on, area).1);
        if id == "picker0" {
            for [l, t, r, d] in protected {
                let (v, x, y) = (l..r)
                    .flat_map(|x| (t..d).map(move |y| (x, y)))
                    .map(|(x, y)| {
                        let peak = (0..3)
                            .map(|c| neutral[(x, y)][c].abs_diff(on[(x, y)][c]))
                            .max()
                            .unwrap();
                        (peak, x, y)
                    })
                    .max()
                    .unwrap();
                eprintln!("guard peak={v} at {x} {y}: {:?}", mask_at(x, y));
            }
        }
        let alpha = neutral
            .pixels()
            .zip(on.pixels())
            .filter(|(a, b)| a[3] != b[3])
            .count();
        let active = cheeks_rgb.iter().all(|d| d.iter().any(|c| c.abs() >= 1.));
        let unique = !seen.contains(&cheeks_rgb);
        seen.push(cheeks_rgb);
        save(&id, &on)?;
        qa::record(
            out,
            &id,
            label,
            active && unique && response && alpha == 0 && guards.iter().all(|&v| v < 3),
            json!({"cheeks_rgb":cheeks_rgb,"eye_lip_tooth_mic_hair_wall_max":guards,"alpha":alpha,
            "direction":response,"unique":unique,"active":active,"file":format!("{id}.png")}),
        )?;
    }
    for (key, r) in [
        ("off", swatch(0, 100.)),
        ("zero", swatch(7, 0.)),
        ("reset", Recipe::default()),
    ] {
        let on = qa::preview(&mut s, &r, EDGE)?;
        qa::record(
            out,
            key,
            "关闭和零程度还原原图",
            on == neutral,
            json!({"dimensions":on.dimensions()}),
        )?;
    }
    let file = out.join("combined-full.png");
    s.export(
        &chain,
        ExportOptions {
            path: file.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let export = image::open(file)?.to_rgba8();
    let preview = qa::preview(&mut s, &chain, export.width().max(export.height()))?;
    let unequal = preview
        .pixels()
        .zip(export.pixels())
        .filter(|(a, b)| a != b)
        .count();
    qa::record(
        out,
        "export",
        "原尺寸预览与 PNG 一致",
        preview.dimensions() == export.dimensions() && unequal == 0,
        json!({"size":export.dimensions(),"different_pixels":unequal}),
    )?;
    // Use the same portrait, converted to perfectly achromatic samples.
    let gray = out.join("grey.png");
    imageops::grayscale(&neutral).save(&gray)?;
    let mut s = qa::session(&gray)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let on = qa::preview(&mut s, &swatch(3, 100.), EDGE)?;
    let chroma = on
        .pixels()
        .map(|v| v[0].max(v[1]).max(v[2]) - v[0].min(v[1]).min(v[2]))
        .max()
        .unwrap_or(0);
    let peak = delta(&base, &on, cheeks[0]).1;
    qa::record(
        out,
        "grey",
        "黑白照片保留灰阶且亮度生效",
        chroma <= 1 && peak >= 3,
        json!({"chroma":chroma,"peak":peak}),
    )
}

fn pair(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(
        base.width().abs_diff(1000) <= 1 && base.height() == 1500,
        "双人样本构图有变化"
    );
    for i in [0, 1] {
        let mut r = swatch(7, 70.);
        r.params.active_face = i as f32;
        let on = qa::preview(&mut s, &r, EDGE)?;
        let a = s.analysis_snapshot().context("双人调色缺少分析结果")?;
        ensure!(
            a.context.faces.len() == 2,
            "双人样本检出 {} 张脸",
            a.context.faces.len()
        );
        let idx = usize::from(a.context.faces[i].bbox[0] > a.source_width as f32 * 0.45);
        let cheeks = [[260, 445, 282, 464], [651, 421, 670, 444]];
        let target = delta(&base, &on, cheeks[idx]);
        let other = delta(
            &base,
            &on,
            [[227, 353, 367, 513], [548, 325, 692, 500]][1 - idx],
        );
        let bg = delta(&base, &on, [400, 337, 493, 522]);
        let dress = delta(&base, &on, [596, 677, 677, 742]);
        imageops::crop_imm(&on, 166, 280, 605, 493)
            .to_image()
            .save(out.join(format!("pair{i}.png")))?;
        qa::record(
            out,
            &format!("pair{i}"),
            "双人单选与旁人、背景、裙装保护",
            target.1 >= 3 && other.1 < 3 && bg.1 < 3 && dress.1 < 3,
            json!({"selected_cheek":target,"other":other,"wall":bg,"dress":dress,"side":idx}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn skincolors() -> Result<()> {
    qa::run("skincolors", |out| {
        portrait(out)?;
        pair(out)
    })
}
