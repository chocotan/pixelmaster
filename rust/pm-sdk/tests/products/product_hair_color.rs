//! Hair dye presets and degree on unmodified SDR frames, independent of HairColorUnify.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::LocalToneSemantic;
use pm_sdk::{BgModify, ExportOptions, ModifyPlane, Recipe};
use serde_json::json;
use std::path::Path;

// Hand-marked on the long-edge 768 views, separate from parser coverage.
const EDGE: u32 = 768;
type Rect = [u32; 4];
const CROWN: Rect = [213, 84, 285, 116];
const GUARDS: [Rect; 6] = [
    [232, 146, 277, 164], // forehead
    [204, 189, 306, 210], // eyes
    [225, 259, 280, 291], // mouth
    [228, 329, 267, 353], // microphone
    [90, 414, 172, 463],  // costume
    [374, 51, 467, 199],  // wall
];

fn dye(key: u8, degree: u8) -> Recipe {
    let mut recipe = Recipe::default();
    recipe.params.hair_color_catalog = 3;
    recipe.params.hair_color_preset = f32::from(key);
    recipe.params.hair_color_amount = f32::from(degree);
    recipe
}

fn patch(base: &RgbaImage, on: &RgbaImage, [l, t, r, b]: Rect) -> ([f64; 3], u8, u32) {
    let mut sum = [0i64; 3];
    let mut peak = 0;
    let mut active = 0;
    for y in t..b {
        for x in l..r {
            let mut d = 0;
            for c in 0..3 {
                let (a, z) = (base[(x, y)][c], on[(x, y)][c]);
                sum[c] += i64::from(z) - i64::from(a);
                d = d.max(a.abs_diff(z));
            }
            active += u32::from(d >= 3);
            peak = peak.max(d);
        }
    }
    (
        sum.map(|v| v as f64 / f64::from((r - l) * (b - t))),
        peak,
        active,
    )
}

fn board(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    on: &RgbaImage,
    [l, t, r, b]: Rect,
) -> Result<()> {
    let w = r - l;
    RgbImage::from_fn(w * 3, b - t, |x, y| {
        let pos = (l + x % w, t + y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => base[pos][c],
            1 => on[pos][c],
            _ => base[pos][c].abs_diff(on[pos][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{name}_off_on_x8.png")))?;
    Ok(())
}

// Relative strength and direction are measured on the original RGBA bytes, not the board.
fn compare(base: &RgbaImage, full: &RgbaImage, other: &RgbaImage) -> (f64, f64, u8) {
    let (mut aa, mut bb, mut ab, mut peak) = (0., 0., 0., 0);
    for ((&v, &x), &y) in base.iter().zip(full.iter()).zip(other.iter()) {
        let a = f64::from(x) - f64::from(v);
        let b = f64::from(y) - f64::from(v);
        aa += a * a;
        bb += b * b;
        ab += a * b;
        peak = peak.max(x.abs_diff(y));
    }
    (ab / (aa * bb).sqrt().max(1.), ab / aa.max(1.), peak)
}

fn portrait(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC01881.jpg")?)?;
    let gpu = s.probe_backend()?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(base.dimensions() == (512, 768), "单人发色样本构图已变");
    let cold = s.analysis_snapshot().is_none();
    let recipe = dye(3, 100);
    let full = qa::preview(&mut s, &recipe, EDGE)?;
    let a = s.analysis_snapshot().context("首次预设未建立人像分析")?;
    let crown = patch(&base, &full, CROWN);
    qa::record(
        out,
        "first",
        "首次发色编辑直接触发人像分析",
        cold && a.context.faces.len() == 1 && crown.2 > 100,
        json!({"cold":cold,"device":gpu.device_name,"faces":a.context.faces.len(),"crown":crown}),
    )?;
    let mut seen = Vec::new();
    for key in 1..=13 {
        let on = qa::preview(&mut s, &dye(key, 100), EDGE)?;
        ensure!(on.dimensions() == base.dimensions(), "发色改变了画幅");
        let (rgb, peak, active) = patch(&base, &on, CROWN);
        let guards = GUARDS.map(|rect| patch(&base, &on, rect).1);
        let alpha = base
            .pixels()
            .zip(on.pixels())
            .filter(|(p, q)| p[3] != q[3])
            .count();
        let unique = !seen.contains(&rgb);
        seen.push(rgb);
        let directed = match key {
            1 | 3 | 5 | 12 | 13 => rgb[0] > rgb[2],
            7 | 9 | 10 => rgb[2] > rgb[0],
            _ => true,
        };
        let name = format!("preset{key:02}");
        board(out, &name, &base, &on, [130, 32, 375, 377])?;
        qa::record(
            out,
            &name,
            "十三种发色独立显色并保护五官、麦克风、衣服及背景",
            unique
                && directed
                && active > 100
                && peak >= 5
                && alpha == 0
                && guards.iter().all(|&v| v == 0),
            json!({"crown_rgb":rgb,"peak":peak,"active":active,"unique":unique,"direction":directed,"guard_peaks":guards,"alpha_changes":alpha}),
        )?;
    }
    for level in [25, 50, 75] {
        let img = qa::preview(&mut s, &dye(3, level), EDGE)?;
        let (cos, gain, _) = compare(&base, &full, &img);
        qa::record(
            out,
            &format!("degree{level}"),
            "发色程度单次缩放且方向一致",
            cos > 0.99 && (gain - f64::from(level) / 100.).abs() < 0.025,
            json!({"cos":cos,"gain":gain}),
        )?;
    }
    let mut black = dye(1, 100);
    black.params.hair_color_catalog = 1;
    let mut saved = dye(4, 100);
    saved.params.hair_color_catalog = 2;
    let v1 = qa::preview(&mut s, &black, EDGE)?;
    let v2 = qa::preview(&mut s, &saved, EDGE)?;
    let current = qa::preview(&mut s, &dye(4, 100), EDGE)?;
    qa::record(
        out,
        "legacy",
        "旧色卡按保存时的键值渲染，第二版自然黑仍是黑色",
        v1 == v2 && v2 != base && v2 != current,
        json!({"catalog1_key1":patch(&base,&v1,CROWN),"catalog2_key4":patch(&base,&v2,CROWN),"catalog3_key4":patch(&base,&current,CROWN)}),
    )?;
    for (name, turns, mirror) in [
        ("rotate90", 1, false),
        ("mirror", 0, true),
        ("transpose", 1, true),
    ] {
        let mut draw = |degree| -> Result<RgbaImage> {
            let mut r = dye(3, degree);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = mirror;
            let mut img = qa::preview(&mut s, &r, EDGE)?;
            if mirror {
                imageops::flip_horizontal_in_place(&mut img);
            }
            if turns == 1 {
                img = imageops::rotate270(&img);
            }
            ensure!(img.dimensions() == base.dimensions(), "还原变换后尺寸不符");
            Ok(img)
        };
        let neutral = draw(0)?;
        let edited = draw(100)?;
        let (cos, gain, peak) = compare(&base, &full, &edited);
        let bg_peak = compare(&base, &base, &neutral).2;
        qa::record(
            out,
            name,
            "旋转及镜像还原后发色位置和程度一致",
            cos > 0.999 && (gain - 1.).abs() < 0.01 && peak <= 1 && bg_peak <= 1,
            json!({"cos":cos,"gain":gain,"peak":peak,"base_peak":bg_peak}),
        )?;
    }
    for (name, r) in [
        ("off", dye(0, 100)),
        ("zero", dye(3, 0)),
        ("reset", Recipe::default()),
    ] {
        let img = qa::preview(&mut s, &r, EDGE)?;
        qa::record(
            out,
            name,
            "关闭、程度归零及复位原样还原",
            base == img,
            json!({"peak":compare(&base,&base,&img).2}),
        )?;
    }
    // Simulate a valid background correction wholly disjoint from this person's hair.
    let install = s.gingiva_snapshot()?.install();
    s.set_hair_bg_modify(
        install,
        BgModify::Ready(ModifyPlane {
            size: [16, 16],
            stride: 16,
            origin: [0, 0],
            bytes: vec![255; 256].into(),
            to_hp: [[1., 0., 0.], [0., 1., 0.]],
            revision: 1,
        }),
    )?;
    let excluded = qa::preview(&mut s, &recipe, EDGE)?;
    s.set_hair_bg_modify(install, BgModify::Disabled)?;
    let restored = qa::preview(&mut s, &recipe, EDGE)?;
    qa::record(
        out,
        "background",
        "背景修改与头发不相交时跳过，关闭保护后恢复",
        excluded == base && restored == full,
        json!({"excluded":excluded==base,"restored":restored==full}),
    )?;
    let path = out.join("full.png");
    s.export(
        &recipe,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let export = image::open(&path)?.to_rgba8();
    let native = qa::preview(&mut s, &recipe, a.source_width.max(a.source_height))?;
    ensure!(
        export.dimensions() == (a.source_width, a.source_height)
            && export.dimensions() == native.dimensions(),
        "导出或预览未达到原生尺寸"
    );
    let l = export.width() * 3 / 8;
    let t = export.height() / 10;
    let region = s.render_region(&recipe, l, t, 160, 112, false)?;
    let crop = imageops::crop_imm(&export, l, t, 160, 112).to_image();
    let region_match = crop.as_raw() == &region.rgba;
    // Display the exported file with the same SDK mip chain as the original.
    // Triangle filtering encoded sRGB bytes is kept as a separate diagnostic.
    let triangle = imageops::resize(
        &export,
        base.width(),
        base.height(),
        imageops::FilterType::Triangle,
    );
    let mut replay = qa::session(&path)?;
    let small = qa::preview(&mut replay, &Recipe::default(), EDGE)?;
    ensure!(
        small.dimensions() == base.dimensions(),
        "缩图回读画幅与预览不符"
    );
    let on_color = patch(&base, &full, CROWN).0;
    let exported_color = patch(&base, &small, CROWN).0;
    let approx = (0..3).all(|c| (on_color[c] - exported_color[c]).abs() <= 3.);
    qa::record(
        out,
        "export",
        "原尺寸预览、局部和 PNG 一致，缩放后核心发色稳定",
        export == native && region_match && approx,
        json!({"size":export.dimensions(),"preview":export==native,"region":region_match,"crown":on_color,
               "sdk_reopened_crown":exported_color,"srgb_triangle_crown":patch(&base,&triangle,CROWN).0}),
    )?;
    let gray = out.join("gray.png");
    imageops::grayscale(&base).save(&gray)?;
    let mut mono = qa::session(&gray)?;
    let before = qa::preview(&mut mono, &Recipe::default(), EDGE)?;
    let after = qa::preview(&mut mono, &recipe, EDGE)?;
    let chroma = after
        .pixels()
        .map(|v| v[0].max(v[1]).max(v[2]) - v[0].min(v[1]).min(v[2]))
        .max()
        .unwrap_or(0);
    let target = patch(&before, &after, CROWN);
    board(out, "gray", &before, &after, [130, 32, 375, 377])?;
    qa::record(
        out,
        "gray",
        "黑白人像保持灰阶且发区有明度响应",
        chroma == 0 && target.2 > 100,
        json!({"max_chroma":chroma,"crown":target}),
    )
}

fn pair(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let all = qa::preview(&mut s, &dye(3, 100), EDGE)?;
    let a = s.analysis_snapshot().context("双人发色缺少人像分析")?;
    ensure!(
        a.context.faces.len() == 2,
        "合影应有两人，当前检出 {}",
        a.context.faces.len()
    );
    let left = usize::from(a.context.faces[0].bbox[0] > a.context.faces[1].bbox[0]);
    let crowns = [[117, 171, 148, 183], [315, 157, 344, 175]];
    for i in 0..2 {
        let mut r = dye(3, 100);
        r.params.active_face = (left ^ i) as f32;
        let selected = qa::preview(&mut s, &r, EDGE)?;
        let hit = patch(&base, &selected, crowns[i]);
        let missing = patch(&all, &selected, crowns[i]).1;
        let other = patch(&base, &selected, crowns[1 - i]).1;
        // The right fringe crosses the eyebrow. Keep it distinct from the iris;
        // loose strands also enter the wall at either side of the gap.
        let fringe = patch(&base, &selected, [333, 196, 341, 201]).1;
        // Warm light on the right temple can be mistaken for a garment.
        let rim = patch(&base, &selected, [358, 175, 368, 206]);
        let rim_ok = if i == 1 { rim.2 >= 248 } else { rim.1 == 0 };
        let guards = [
            [132, 212, 169, 227],
            [304, 203, 341, 219],
            [232, 214, 250, 292],
            [300, 356, 377, 399],
        ]
        .map(|p| patch(&base, &selected, p).1);
        let id = format!("pair{i}");
        board(out, &id, &base, &selected, [62, 116, 421, 409])?;
        qa::record(
            out,
            &id,
            "双人独立选中，旁人头发、脸部、背景与礼服不变",
            hit.2 > 100 && missing == 0 && other == 0 && rim_ok && guards.iter().all(|&v| v == 0),
            json!({"face":left^i,"crown":hit,"other_peak":other,"all_vs_selected":missing,"guard_peaks":guards,"right_fringe_peak":fringe,"right_rim":rim}),
        )?;
    }
    Ok(())
}

fn stand(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("20250614_0034.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let on = qa::preview(&mut s, &dye(3, 100), EDGE)?;
    let a = s.analysis_snapshot().context("遮挡样本缺少人像分析")?;
    let bank = a.bank().context("遮挡样本缺少语义掩码")?;
    let at = |x: u32, y: u32| {
        let i = ((y * a.proxy_height / base.height()) * a.proxy_width
            + x * a.proxy_width / base.width()) as usize;
        let m = bank.slot(i, 0);
        [
            LocalToneSemantic::WholePerson,
            LocalToneSemantic::Hair,
            LocalToneSemantic::Clothes,
            LocalToneSemantic::AllFace,
        ]
        .map(|c| m[c as usize])
    };
    let hair = patch(&base, &on, [283, 250, 319, 282]);
    let occluder = patch(&base, &on, [300, 297, 315, 311]);
    let guards = [
        [341, 135, 376, 155],
        [334, 175, 396, 203],
        [337, 225, 407, 251],
        [570, 40, 730, 200],
    ]
    .map(|r| patch(&base, &on, r).1);
    board(out, "stand", &base, &on, [208, 48, 553, 364])?;
    qa::record(
        out,
        "occlusion",
        "前景谱架及五官不染色，发梢仍有响应",
        hair.2 > 100 && occluder.1 == 0 && guards.iter().all(|&v| v == 0),
        json!({"hair":hair,"stand":occluder,"guard_peaks":guards,"person_hair_clothes_face":{"stand":at(307,304),"hair":at(307,274)}}),
    )
}

fn mirror_portrait(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC00307.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let mut r = dye(3, 100);
    r.params.active_face = 0.;
    let on = qa::preview(&mut s, &r, EDGE)?;
    let a = s.analysis_snapshot().context("梳妆镜实拍缺少分析")?;
    let hit = patch(&base, &on, [143, 179, 216, 203]);
    let other = patch(&base, &on, [350, 36, 511, 327]);
    let hand = patch(&base, &on, [312, 303, 353, 330]);
    board(out, "reflection", &base, &on, [60, 36, 511, 391])?;
    qa::record(
        out,
        "reflection",
        "单选镜中人物时保护前景背头及化妆师手部",
        hit.2 >= 100 && other.1 == 0 && hand.1 == 0,
        json!({"faces":a.context.faces.len(),"people":a.person_count,"hair":hit,"other":other,"hand":hand,"board":"reflection_off_on_x8.png"}),
    )
}

fn hair_styles(out: &Path) -> Result<()> {
    let back = qa::suites().join("body_blemish_50/images/body_blemish_02.png");
    for (id, path, crowns, guards) in [
        (
            "pink",
            qa::photo("DSC06729.jpg")?,
            [[220, 212, 311, 239], [347, 316, 368, 362]],
            // The bang crosses the bridge. Check the two eyes separately.
            &[
                [224, 291, 247, 301],
                [277, 282, 306, 295],
                [266, 317, 309, 323],
                [245, 326, 301, 355],
                [191, 330, 201, 340],
                [174, 228, 190, 245],
                [194, 256, 200, 263], // metal pendant below the hair clip
                [108, 438, 177, 523],
                [380, 0, 493, 75],
            ][..],
        ),
        (
            "braids",
            qa::photo("DSC08947.jpg")?,
            [[181, 177, 233, 201], [299, 440, 314, 485]],
            &[
                [194, 228, 208, 236],
                [234, 225, 245, 234],
                [287, 245, 318, 254],
                [226, 372, 269, 407],
                [13, 248, 94, 349],
            ],
        ),
        (
            "blonde",
            qa::photo("DSC02385.jpg")?,
            [[275, 129, 298, 168], [322, 194, 343, 242]],
            &[
                [216, 144, 224, 159], // yellow hair clip
                [226, 191, 245, 198],
                [243, 250, 271, 264],
                [80, 461, 128, 500],
            ],
        ),
        (
            "shoulder",
            qa::photo("DSC07082.jpg")?,
            [[283, 386, 299, 398], [283, 399, 299, 411]],
            &[
                [176, 220, 243, 237], // head wrap
                [185, 284, 251, 306],
                [368, 310, 432, 328],
                [133, 407, 217, 451],
            ],
        ),
        (
            "back",
            back,
            [[260, 142, 347, 214], [260, 55, 301, 92]],
            &[
                [300, 413, 335, 426],
                [140, 477, 207, 569],
                [288, 500, 331, 584],
                [465, 86, 582, 209],
            ],
        ),
    ] {
        let mut s = qa::session(&path)?;
        let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        let on = qa::preview(&mut s, &dye(3, 100), EDGE)?;
        let a = s.analysis_snapshot().context("不同发型样本缺少分析")?;
        let hits = crowns.map(|p| patch(&base, &on, p));
        let protected: Vec<_> = guards.iter().map(|&p| patch(&base, &on, p).1).collect();
        board(out, id, &base, &on, [0, 0, base.width(), base.height()])?;
        qa::record(
            out,
            id,
            "彩色发、辫梢与无脸背影保留响应，五官、手、衣物及背景受保护",
            a.context.faces.is_empty() == (id == "back")
                && hits.iter().all(|h| h.2 > 100)
                && protected.iter().all(|&p| p == 0),
            json!({"faces":a.context.faces.len(),"people":a.person_count,"targets":hits,"guard_peaks":protected}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_color() -> Result<()> {
    qa::run("hair_color", |out| {
        portrait(out)?;
        pair(out)?;
        stand(out)?;
        hair_styles(out)?;
        mirror_portrait(out)?;
        let mut session = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        let on = qa::preview(&mut session, &dye(3, 100), EDGE)?;
        qa::record(
            out,
            "negative",
            "无人物色卡逐像素保持不变",
            on == base,
            json!({"dimensions":on.dimensions(),"peak":compare(&base,&base,&on).2}),
        )
    })
}
