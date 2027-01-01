//! End-to-end coverage of the master and both flyaway controls.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem, FACE_PROTECTION};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1280;

fn recipe(master: f32, bg: f32, person: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_hair_remove = master;
    r.params.retouch_hair_remove_bg = bg;
    r.params.retouch_hair_remove_person = person;
    r
}

fn compare(
    base: &RgbaImage,
    full: &RgbaImage,
    other_base: &RgbaImage,
    other: &RgbaImage,
) -> Result<(f64, f64, u8)> {
    ensure!(
        [full, other_base, other]
            .iter()
            .all(|i| i.dimensions() == base.dimensions()),
        "调整后画幅不符"
    );
    let (mut xx, mut yy, mut xy, mut peak) = (0., 0., 0., 0u8);
    for ((&a, &b), (&c, &d)) in base
        .as_raw()
        .iter()
        .zip(full.as_raw())
        .zip(other_base.as_raw().iter().zip(other.as_raw()))
    {
        let x = f64::from(b) - f64::from(a);
        let y = f64::from(d) - f64::from(c);
        xx += x * x;
        yy += y * y;
        xy += x * y;
        peak = peak.max(b.abs_diff(d));
    }
    Ok((
        xy / (xx * yy).sqrt().max(1.),
        (yy / xx.max(1.)).sqrt(),
        peak,
    ))
}

fn orientation(
    out: &Path,
    id: &str,
    s: &mut Session,
    base: &RgbaImage,
    bg: &RgbaImage,
    person: &RgbaImage,
) -> Result<()> {
    let analysis = s.analysis_snapshot().context("旋转前缺少原始画幅")?;
    let native = base.dimensions() == (analysis.source_width, analysis.source_height);
    for (op, flip) in [("rotate", false), ("mirror", true)] {
        let mut render = |mut r: Recipe| -> Result<RgbaImage> {
            r.params.crop.quarter_turns = u8::from(!flip);
            r.params.crop.flip_h = flip;
            let frame = qa::preview(s, &r, EDGE)?;
            Ok(if flip {
                imageops::flip_horizontal(&frame)
            } else {
                imageops::rotate270(&frame)
            })
        };
        let neutral = render(Recipe::default())?;
        let (_, _, neutral_peak) = compare(base, base, base, &neutral)?;
        for (name, full, r) in [
            ("bg", bg, recipe(100., 100., 0.)),
            ("person", person, recipe(100., 0., 100.)),
        ] {
            let edited = render(r)?;
            let (cos, ratio, peak) = compare(base, full, &neutral, &edited)?;
            qa::record(
                out,
                &format!("flyaway.{id}.{op}.{name}"),
                "旋转或镜像后还原方向，分区效果同向等幅",
                // The same scaled image can differ by one rounding level in
                // the unedited renderer. Compare each edit to its own base.
                neutral_peak <= u8::from(!native)
                    && (!native || peak <= 1)
                    && cos >= 0.99
                    && (0.95..=1.05).contains(&ratio),
                json!({"native":native,"neutral_equal":neutral==*base,"neutral_peak":neutral_peak,"cos":cos,"ratio":ratio,"peak_difference":peak}),
            )?;
        }
    }
    Ok(())
}

// Fixed source annotations, independent of model output. A narrow dark hair
// crosses lighter pixels on both sides. Measure that contrast on the same
// pixels before and after editing, keeping eyes and the main hair out.
fn strands(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    edited: &RgbaImage,
    [l, t, r, b]: [u32; 4],
) -> Result<()> {
    let (mut source, mut result, mut n) = (0., 0., 0);
    for y in t..b {
        for x in l..r {
            let contrast = |img: &RgbaImage| {
                let light = |u| {
                    let p = img[(u, y)];
                    0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
                };
                (light(x - 5).min(light(x + 5)) - light(x)).max(0.)
            };
            let before = contrast(base);
            if before > 5. {
                source += before;
                result += contrast(edited);
                n += 1;
            }
        }
    }
    qa::record(
        out,
        &format!("flyaway.contrast.{name}"),
        "细发丝相对两侧的暗线对比度下降",
        n >= 100 && result < 0.90 * source,
        json!({"rect":[l,t,r,b],"samples":n,"post_pre":result/source.max(1.)}),
    )
}

fn guard(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    edited: &RgbaImage,
    rect: [u32; 4],
) -> Result<()> {
    let [l, t, r, b] = rect;
    let (mut peak, mut changed) = (0, 0);
    for y in t..b {
        for x in l..r {
            let d = (0..3)
                .map(|k| base[(x, y)][k].abs_diff(edited[(x, y)][k]))
                .max()
                .unwrap();
            peak = peak.max(d);
            changed += usize::from(d >= 3);
        }
    }
    qa::record(
        out,
        &format!("flyaway.guard.{name}"),
        "人工标注保护区保留原图",
        peak == 0,
        json!({"rect":rect,"peak":peak,"changed_ge3":changed}),
    )
}

fn scene(out: &Path, id: &str) -> Result<()> {
    let path = if id.starts_with("hair_") {
        let (feature, _) = id.rsplit_once('_').unwrap();
        qa::suite_png(feature, id)
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let mut s = qa::session(&path)?;
    if id == "hair_flyaway_01" {
        // Probe scheduling on the untouched session. A tiny active slider
        // may round to an all-zero byte delta even when it ran inference.
        let below = s
            .prepare_render_analysis_job(&recipe(9., 1., 1.), false)?
            .is_some();
        let at = s
            .prepare_render_analysis_job(&recipe(10., 1., 1.), false)?
            .is_some();
        qa::record(
            out,
            "flyaway.threshold",
            "主控与子控相乘后在千分之一启用人像分析",
            !below && at && s.analysis_snapshot().is_none(),
            json!({"below_requested":below,"boundary_requested":at,"analysis_installed":s.analysis_snapshot().is_some()}),
        )?;
    }
    let full = qa::preview(&mut s, &recipe(100., 100., 100.), EDGE)?;
    let analysis = s.analysis_snapshot().context("首次编辑缺少人像分析")?;
    let bank = analysis.bank().context("首次编辑缺少分区掩码")?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let bg = qa::preview(&mut s, &recipe(100., 100., 0.), EDGE)?;
    let person = qa::preview(&mut s, &recipe(100., 0., 100.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&bg, &person, &full]
            .iter()
            .all(|im| im.dimensions() == (w, h)),
        "分区调整后画幅不符"
    );
    let mut alpha = 0;
    let mut guard_peak = [0u8; 6];
    let mut guard_count = [0usize; 6];
    let mut guard_area = [0usize; 6];
    let mut guard_branches = [[0u8; 2]; 6];
    let mut active = [0usize; 2];
    let mut peak = [0u8; 2];
    let mut residual = 0;
    for (x, y, p) in base.enumerate_pixels() {
        let (b, c, d) = (bg[(x, y)], person[(x, y)], full[(x, y)]);
        alpha += usize::from([b, c, d].iter().any(|q| q[3] != p[3]));
        let px = ((2 * x + 1) * analysis.proxy_width) / (2 * w);
        let py = ((2 * y + 1) * analysis.proxy_height) / (2 * h);
        let pos = (py * analysis.proxy_width + px) as usize;
        let mut guards = [false; 6];
        let mut foreground = 0;
        for slot in 0..bank.slots() {
            let m = bank.slot(pos, slot);
            let fine = |part| {
                analysis.fine_masks[slot]
                    .as_ref()
                    .map_or(0, |f| f.sample(px, py, part))
            };
            guards[0] |= FACE_PROTECTION
                .into_iter()
                .any(|sem| m[sem as usize] >= 192);
            guards[1] |= fine(FineSemantic::EyeGlasses) >= 192;
            guards[2] |= fine(FineSemantic::LeftHand).max(fine(FineSemantic::RightHand)) >= 192;
            // Hair includes genuine stray strands. Check solid interiors with
            // the same 9-pixel footprint as the endpoint's eroded core guard.
            let inside = |u: u32, v: u32| {
                let i = (v * analysis.proxy_width + u) as usize;
                bank.slot(i, slot)[Sem::Hair as usize] >= 245
            };
            guards[3] |= m[Sem::Hair as usize] == 255
                && px >= 4
                && py >= 4
                && px + 4 < analysis.proxy_width
                && py + 4 < analysis.proxy_height
                && [px - 4, px, px + 4]
                    .into_iter()
                    .all(|u| [py - 4, py, py + 4].into_iter().all(|v| inside(u, v)));
            guards[4] |= m[Sem::AllSkin as usize].max(m[Sem::Clothes as usize]) >= 245;
            foreground = foreground.max(m[Sem::WholePerson as usize]);
        }
        guards[5] = foreground == 0;
        let diff = |q: image::Rgba<u8>| (0..3).map(|i| p[i].abs_diff(q[i])).max().unwrap();
        let (db, dc, dd) = (diff(b), diff(c), diff(d));
        for i in 0..6 {
            let v = match i {
                4 => db,
                5 => dc,
                _ => db.max(dc).max(dd),
            };
            if guards[i] {
                guard_area[i] += 1;
                guard_branches[i][0] = guard_branches[i][0].max(db);
                guard_branches[i][1] = guard_branches[i][1].max(dc);
                guard_peak[i] = guard_peak[i].max(v);
                guard_count[i] += usize::from(v >= 3);
            }
        }
        for (j, v) in [db, dc].into_iter().enumerate() {
            active[j] += usize::from(v >= 3);
            peak[j] = peak[j].max(v);
        }
        for k in 0..3 {
            let expected =
                (i16::from(b[k]) + i16::from(c[k]) - i16::from(p[k])).clamp(0, 255) as u8;
            residual = residual.max(expected.abs_diff(d[k]));
        }
    }
    let negative = id == "hair_flyaway_50";
    let signal_ok = if negative {
        active
            .into_iter()
            .all(|n| n as f64 <= 0.015 * f64::from(w * h))
    } else {
        active.iter().all(|&n| n >= 20)
    };
    qa::record(
        out,
        &format!("flyaway.{id}.split"),
        if negative {
            "干净短发与眼镜负例的分区变化面积"
        } else {
            "背景与人物独立生效，合并时无重复叠加"
        },
        signal_ok && residual <= 2,
        json!({"size":[w,h],"faces":analysis.context.faces.len(),"active_ge3":active,"peak":peak,"sum_error":residual}),
    )?;
    qa::record(
        out,
        &format!("flyaway.{id}.protection"),
        "五官、眼镜、手部、主发、背景与人物交叉污染",
        alpha == 0
            && guard_peak == [0; 6]
            && guard_area[0] > 0
            && guard_area[3] > 0
            && (id != "DSC00476" || guard_area[2] > 0),
        json!({"order":["organs","glasses","hands","hair","bg_on_skin_clothes","person_on_bg"],"peak":guard_peak,"branches":guard_branches,"area":guard_area,"changed_ge3":guard_count,"alpha_changed":alpha}),
    )?;
    for (name, img) in [
        ("base", &base),
        ("bg", &bg),
        ("person", &person),
        ("both", &full),
    ] {
        img.save(out.join(format!("{id}_{name}.png")))?;
    }
    RgbImage::from_fn(2 * w, h, |x, y| {
        let p = (x % w, y);
        let im = if x < w { &bg } else { &person };
        Rgb([0, 1, 2].map(|i| base[p][i].abs_diff(im[p][i]).saturating_mul(8)))
    })
    .save(out.join(format!("{id}_bg_person_x8.png")))?;
    match id {
        "hair_flyaway_01" => {
            strands(out, "temple", &base, &bg, [164, 360, 230, 535])?;
            strands(out, "shoulder", &base, &person, [230, 1030, 396, 1125])?;
            guard(out, "bun", &base, &full, [398, 121, 568, 259])?;
        }
        "hair_strand_01" => {
            strands(out, "bangs", &base, &person, [472, 260, 594, 360])?;
            strands(out, "neck", &base, &person, [388, 845, 460, 1012])?;
            guard(out, "background_on_neck", &base, &bg, [388, 845, 460, 1012])?;
        }
        "hair_flyaway_23" => {
            guard(out, "tile_joint", &base, &bg, [810, 360, 844, 732])?;
        }
        "20250614_0034" => {
            guard(out, "music_stand", &base, &full, [500, 494, 525, 519])?;
            orientation(out, id, &mut s, &base, &bg, &person)?;
        }
        "hair_flyaway_50" => {
            guard(out, "eyeglass_bridge", &base, &full, [425, 470, 556, 533])?;
        }
        _ => {}
    }
    if id == "hair_flyaway_01" {
        let half = qa::preview(&mut s, &recipe(50., 0., 100.), EDGE)?;
        let other = qa::preview(&mut s, &recipe(100., 0., 50.), EDGE)?;
        let (cos, ratio, _) = compare(&base, &person, &base, &half)?;
        // Half intensity can round e.g. an odd one-level change to zero.
        // Inspect every output channel to within the two roundings' 1-u8 error.
        let half_error = base
            .as_raw()
            .iter()
            .zip(person.as_raw())
            .zip(half.as_raw())
            .map(|((&a, &b), &c)| (u16::from(a) + u16::from(b)).abs_diff(2 * u16::from(c)))
            .max()
            .unwrap();
        let off = qa::preview(&mut s, &recipe(100., 0., 0.), EDGE)?;
        let reset = qa::preview(&mut s, &recipe(0., 100., 100.), EDGE)?;
        let mid_bg = qa::preview(&mut s, &recipe(50., 100., 0.), EDGE)?;
        let sub_bg = qa::preview(&mut s, &recipe(100., 50., 0.), EDGE)?;
        let (bg_cos, bg_ratio, _) = compare(&base, &bg, &base, &mid_bg)?;
        let mut legacy = Recipe::default();
        legacy.params.retouch_hair_flyaway = 100.;
        legacy.params.retouch_hair_strand = 100.;
        let old = qa::preview(&mut s, &legacy, EDGE)?;
        qa::record(
            out,
            "flyaway.bg_control",
            "背景半档总控与子控等效，满档兼容旧配方",
            mid_bg == sub_bg && mid_bg != base && mid_bg != bg && old == full,
            json!({"cos":bg_cos,"ratio":bg_ratio,"equivalent":mid_bg==sub_bg,"legacy_equal":old==full}),
        )?;
        qa::record(
            out,
            "flyaway.strength",
            "人物半档比例、总控与子控相乘、归零恢复",
            half_error <= 2
                && (0.45..=0.55).contains(&ratio)
                && half == other
                && off == base
                && reset == base,
            json!({"cos":cos,"ratio":ratio,"max_twice_half_error":half_error,"equivalent":half==other,"off":off==base,"reset":reset==base}),
        )?;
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
        let (cos, ratio, peak) = compare(&base, &full, &base, &exported)?;
        qa::record(
            out,
            "flyaway.export",
            "原尺寸预览与 PNG 导出一致",
            full == exported,
            json!({"cos":cos,"ratio":ratio,"peak":peak}),
        )?;
        orientation(out, id, &mut s, &base, &bg, &person)?;
    }
    Ok(())
}

// Both flyaway branches must read the same color-adjusted input. A fresh
// session for each path prevents persisted deltas from masking stale RAM.
fn color_then_flyaways(out: &Path) -> Result<()> {
    let input = qa::photo("DSC00476.jpg")?;
    let open = || -> Result<Session> {
        let mut config = pm_sdk::SdkConfig::from_environment()?;
        config.backend = pm_sdk::Backend::Cpu;
        config.cache_dir = None;
        let mut sdk = Session::new(config)?;
        sdk.open(&input)?;
        Ok(sdk)
    };
    let adjusted = |background| {
        let mut r = recipe(100., background, 100.);
        r.params.retouch_hair_color_unify = 100.;
        r
    };
    let direct = qa::preview(&mut open()?, &adjusted(100.), EDGE)?;
    let mut sdk = open()?;
    let person = qa::preview(&mut sdk, &adjusted(0.), EDGE)?;
    let partial = qa::preview(&mut sdk, &adjusted(13.), EDGE)?;
    let combined = qa::preview(&mut sdk, &adjusted(100.), EDGE)?;
    let reset = qa::preview(&mut sdk, &adjusted(0.), EDGE)?;
    let mismatch = direct
        .pixels()
        .zip(combined.pixels())
        .filter(|(a, b)| a != b)
        .count();
    qa::record(
        out,
        "flyaway.color_order",
        "发色统一后两路祛碎发不受拖动顺序影响",
        direct == combined && person == reset && partial != person && partial != combined,
        json!({"mismatch":mismatch,"reset_equal":person==reset,"partial_changed":partial!=person,
            "background":[0,13,100,0],"image":"DSC00476"}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_flyaway() -> Result<()> {
    qa::run("hair_flyaway", |out| {
        for id in [
            "hair_flyaway_01",
            "hair_strand_01",
            "hair_flyaway_23",
            "hair_flyaway_50",
            "20250614_0034",
            "DSC00476",
            "DSC06729",
        ] {
            scene(out, id).with_context(|| format!("祛碎发 {id}"))?;
        }
        color_then_flyaways(out)
    })
}
