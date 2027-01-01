//! Black-box checks for the jawline shadow on front and opposite profile views.
//! Regions are hand-labelled in the upright, long-edge 640 images.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem, FACE_PROTECTION};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 640;
type Rect = [u32; 4];

struct Scene {
    id: &'static str,
    jaw: Rect,
    // Eye, lips, hair or occluding hand, and clothing.
    guard: [Rect; 4],
    area: Rect,
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn recipe(degree: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_jawline = degree;
    r
}

fn orientation(
    out: &Path,
    id: &str,
    session: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (label, turns, h, v) in [
        ("rotate", 1, false, false),
        ("mirror", 0, true, false),
        ("transpose", 1, false, true),
    ] {
        let mut render = |level| -> Result<RgbaImage> {
            let mut r = recipe(level);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut img = qa::preview(session, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut img);
            }
            if v {
                imageops::flip_vertical_in_place(&mut img);
            }
            Ok(if turns == 1 {
                imageops::rotate270(&img)
            } else {
                img
            })
        };
        let off = render(0.)?;
        let on = render(100.)?;
        ensure!(
            off.dimensions() == base.dimensions() && on.dimensions() == base.dimensions(),
            "{id} 还原方向后画幅不符"
        );
        let (mut xy, mut xx, mut yy, mut peak) = (0., 0., 0., 0u8);
        for ((&a, &b), (&c, &d)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(off.as_raw().iter().zip(on.as_raw()))
        {
            let x = f64::from(b) - f64::from(a);
            let y = f64::from(d) - f64::from(c);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            peak = peak.max(b.abs_diff(d));
        }
        let cosine = xy / (xx * yy).sqrt().max(1.);
        let ratio = (yy / xx.max(1.)).sqrt();
        qa::record(
            out,
            &format!("jawline.{id}.{label}"),
            "还原旋转或镜像后下颌阴影同向等幅",
            off == *base && cosine >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"quarter_turns":turns,"flip_h":h,"flip_v":v,"neutral_equal":off==*base,"cos":cosine,"ratio":ratio,"peak":peak}),
        )?;
    }
    Ok(())
}

fn check(out: &Path, scene: Scene) -> Result<()> {
    let id = scene.id;
    let path = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites()
            .join("jawline_50/images")
            .join(format!("{id}.png"))
    };
    let photo = image::open(path)?
        .resize(EDGE, EDGE, imageops::FilterType::Lanczos3)
        .to_rgb8();
    let input = out.join(format!("{id}.png"));
    photo.save(&input)?;
    let mut s = qa::session(&input)?;
    // Exercise the first non-neutral edit without an explicit analysis request.
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s.analysis_snapshot().context("首次调节缺少人像分析")?;
    let bank = analysis.bank().context("下颌线缺少人像解析")?;
    let faces = analysis
        .context
        .faces
        .iter()
        .filter(|f| f.landmarks_194.as_ref().is_some_and(|p| p.len() == 194))
        .count();
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let again = qa::preview(&mut s, &recipe(100.), EDGE)?;
    ensure!(
        [&base, &full, &half, &again]
            .iter()
            .all(|f| f.dimensions() == photo.dimensions()),
        "{id} 画幅变化"
    );
    let [l, t, r, b] = scene.area;
    ensure!(
        r <= base.width()
            && b <= base.height()
            && scene
                .guard
                .iter()
                .chain([&scene.jaw])
                .all(|&[x, y, u, v]| x < u && y < v && u <= base.width() && v <= base.height()),
        "{id} 标注越界"
    );
    let (mut dark, mut light, mut peak, mut alpha, mut outside) = (0, 0, 0, 0, 0);
    let mut guards = [0u8; 4];
    let (mut luma, mut dot, mut power) = (0., 0., 0.);
    let mut channels = [0.; 3];
    let mut lower_neck = 0;
    let mut semantic_hits = [0usize; 6];
    let mut semantic_peak = [0u8; 6];
    ensure!(
        (analysis.proxy_width, analysis.proxy_height) == base.dimensions(),
        "{id} 分割画幅与标注不符"
    );
    for (x, y, p) in base.enumerate_pixels() {
        let (q, m) = (full[(x, y)], half[(x, y)]);
        if *p == q && *p == m {
            continue;
        }
        alpha += usize::from(p[3] != q[3] || p[3] != m[3]);
        let d = [0, 1, 2].map(|i| f64::from(q[i]) - f64::from(p[i]));
        let max = (0..3)
            .map(|i| p[i].abs_diff(q[i]).max(p[i].abs_diff(m[i])))
            .max()
            .unwrap();
        let pos = (y * analysis.proxy_width + x) as usize;
        let mut neck = false;
        for slot in 0..bank.slots() {
            let mask = bank.slot(pos, slot);
            neck |= mask[Sem::NeckSkin as usize] > 0;
            let hand = analysis.fine_masks[slot].as_ref().map_or(0, |fine| {
                [
                    FineSemantic::LeftHand,
                    FineSemantic::RightHand,
                    FineSemantic::LeftLowArm,
                    FineSemantic::RightLowArm,
                ]
                .into_iter()
                .fold(0u8, |sum, part| sum.saturating_add(fine.sample(x, y, part)))
            });
            let organ = FACE_PROTECTION
                .map(|sem| mask[sem as usize])
                .into_iter()
                .max()
                .unwrap();
            let lens = analysis.fine_masks[slot]
                .as_ref()
                .map_or(0, |fine| fine.sample(x, y, FineSemantic::EyeGlasses));
            for (i, score) in [
                hand,
                organ,
                lens,
                mask[Sem::Hair as usize],
                mask[Sem::Clothes as usize],
                mask[Sem::Background as usize],
            ]
            .into_iter()
            .enumerate()
            {
                if score >= 128 {
                    semantic_hits[i] += 1;
                    semantic_peak[i] = semantic_peak[i].max(max);
                }
            }
        }
        for (i, &rect) in scene.guard.iter().enumerate() {
            if contains(rect, x, y) {
                guards[i] = guards[i].max(max);
            }
        }
        // The model also covers visible neck below the illustrated jaw crop.
        // Audit its single-level truncation separately from forbidden pixels.
        if y >= b && neck && (l..r).contains(&x) {
            lower_neck = lower_neck.max(max);
        } else if !contains(scene.area, x, y) {
            outside += usize::from(max > 0);
        }
        if !contains(scene.jaw, x, y) {
            continue;
        }
        peak = peak.max(max);
        let dy = 0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2];
        luma += dy;
        dark += usize::from(dy <= -3.);
        light += usize::from(dy >= 3.);
        for i in 0..3 {
            channels[i] += d[i];
            if dy <= -6. {
                dot += d[i] * (f64::from(m[i]) - f64::from(p[i]));
                power += d[i] * d[i];
            }
        }
    }
    let gain = dot / power.max(1.);
    let w = r - l;
    let board = format!("{id}_0_50_100_x8.png");
    RgbImage::from_fn(w * 4, b - t, |x, y| {
        let at = (l + x % w, t + y);
        let rgb = |img: &RgbaImage| [0, 1, 2].map(|i| img[at][i]);
        Rgb(match x / w {
            0 => rgb(&base),
            1 => rgb(&half),
            2 => rgb(&full),
            _ => [0, 1, 2].map(|i| base[at][i].abs_diff(full[at][i]).saturating_mul(8)),
        })
    })
    .save(out.join(&board))?;
    qa::record(
        out,
        &format!("jawline.{id}.shadow"),
        "首次下颌线调节产生连续可调阴影，归零再编辑一致",
        faces > 0
            && dark >= 20
            && dark > light
            && luma < 0.
            && channels.iter().all(|&v| v < 0.)
            && (0.4..=0.65).contains(&gain)
            && again == full,
        json!({"faces_lm194":faces,"jaw":scene.jaw,"dark_ge3":dark,"light_ge3":light,"luma_sum":luma,"channel_sums":channels,"peak":peak,"half_projection_dark_ge6":gain,"replay_exact":again==full,"board":board}),
    )?;
    qa::record(
        out,
        &format!("jawline.{id}.protect"),
        "眼唇、遮挡、衣物、背景与透明度保护",
        outside == 0
            && alpha == 0
            && guards == [0; 4]
            && lower_neck <= 1
            && semantic_hits == [0; 6],
        json!({"areas":scene.guard,"peaks":guards,"area":scene.area,"outside_changed":outside,"alpha_changed":alpha,
            "lower_neck_peak":lower_neck,"semantic_order":["arm","organ","glasses","hair","clothes","background"],
            "semantic_hits":semantic_hits,"semantic_peaks":semantic_peak}),
    )?;
    if matches!(id, "DSC00307" | "jawline_30" | "jawline_34") {
        orientation(out, id, &mut s, &base, &full)?;
    }
    if id == "DSC00307" {
        let path = out.join("jawline_export.png");
        s.export(
            &recipe(100.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let exported = image::open(path)?.to_rgba8();
        let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
        qa::record(
            out,
            "jawline.export",
            "下颌线原尺寸预览与 PNG 导出一致，归零恢复",
            full == exported && reset == base && full != base,
            json!({"size":full.dimensions(),"export_equal":full==exported,"reset_equal":reset==base}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn jawline() -> Result<()> {
    qa::run("jawline", |out| {
        for scene in [
            Scene {
                id: "DSC00307",
                jaw: [110, 340, 231, 412],
                guard: [
                    [135, 248, 151, 260],
                    [165, 327, 194, 335],
                    [258, 287, 301, 325],
                    [155, 491, 185, 530],
                ],
                area: [63, 211, 300, 475],
            },
            Scene {
                id: "DSC00697",
                jaw: [121, 332, 249, 392],
                guard: [
                    [172, 226, 186, 235],
                    [193, 316, 219, 324],
                    [33, 175, 84, 229],
                    [97, 380, 130, 406],
                ],
                area: [82, 181, 316, 407],
            },
            Scene {
                id: "DSC08947",
                jaw: [156, 228, 215, 256],
                guard: [
                    [164, 190, 170, 195],
                    [180, 223, 193, 229],
                    [218, 212, 246, 216],
                    [182, 272, 214, 298],
                ],
                area: [111, 158, 249, 284],
            },
            Scene {
                id: "jawline_30",
                jaw: [175, 329, 348, 453],
                guard: [
                    [176, 228, 192, 239],
                    [139, 347, 156, 356],
                    [341, 115, 421, 183],
                    [370, 543, 451, 596],
                ],
                area: [92, 165, 445, 520],
            },
            Scene {
                id: "jawline_34",
                jaw: [231, 361, 444, 506],
                guard: [
                    [413, 239, 426, 251],
                    [447, 385, 470, 394],
                    [91, 132, 195, 187],
                    [144, 615, 202, 635],
                ],
                area: [125, 170, 551, 585],
            },
            Scene {
                id: "jawline_01",
                jaw: [161, 360, 345, 440],
                guard: [
                    [203, 234, 215, 246],
                    [235, 338, 270, 352],
                    [218, 60, 287, 92],
                    [34, 507, 112, 575],
                ],
                area: [111, 202, 399, 506],
            },
        ] {
            let id = scene.id;
            check(out, scene).with_context(|| format!("下颌线 {id}"))?;
        }
        Ok(())
    })
}
