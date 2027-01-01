//! First-edit stretch mark removal on annotated abdomen/thigh closeups,
//! bare skin, knitwear and real portraits with hands over covered torsos.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::FineSemantic;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1280;
type Rect = [u32; 4];

fn recipe(strength: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_stretch_marks = strength;
    r
}

fn check_geometry(
    out: &Path,
    id: &str,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (label, turn, mirror) in [("turn", 1, false), ("mirror", 0, true)] {
        let mut render = |degree| -> Result<_> {
            let mut r = recipe(degree);
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = mirror;
            let frame = qa::preview(s, &r, EDGE)?;
            Ok(if mirror {
                imageops::flip_horizontal(&frame)
            } else {
                imageops::rotate270(&frame)
            })
        };
        let a = render(0.)?;
        let b = render(100.)?;
        ensure!(
            a.dimensions() == base.dimensions() && b.dimensions() == base.dimensions(),
            "方向还原后画幅改变"
        );
        let (mut aa, mut ab, mut bb, mut peak) = (0., 0., 0., 0_f64);
        for ((p, q), (r, t)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(a.as_raw().iter().zip(b.as_raw()))
        {
            let e = f64::from(*q) - f64::from(*p);
            let f = f64::from(*t) - f64::from(*r);
            aa += e * e;
            ab += e * f;
            bb += f * f;
            peak = peak.max((f - e).abs());
        }
        let ratio = (bb / aa.max(1.)).sqrt();
        let cos = ab / (aa * bb).sqrt().max(1.);
        qa::record(
            out,
            &format!("{id}.{label}"),
            "旋转或镜像后还原方向，妊娠纹修复范围与方向一致",
            peak <= 1. && cos >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"max_error":peak,"cos":cos,"ratio":ratio,"neutral_equal":a==*base}),
        )?;
    }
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
        "满档原尺寸预览与 PNG 导出一致",
        png == *full,
        json!({"preview":full.dimensions(),"export":png.dimensions(),"diff_pixels":png.pixels().zip(full.pixels()).filter(|(a,b)|a!=b).count()}),
    )
}

// Source annotations use thousandths along each axis. They are independent
// of inference and the body parser's semantic boundaries.
fn scene(out: &Path, id: &str, target: Option<Rect>, guards: &[Rect]) -> Result<()> {
    let input = if id.starts_with("stretch_marks_") {
        qa::suites().join(format!("stretch_marks_50/images/{id}.png"))
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let mut s = qa::session(&input)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s
        .analysis_snapshot()
        .context("首次祛妊娠纹编辑未获得画面分析")?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let replay = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&full, &half, &replay, &reset]
            .iter()
            .all(|im| im.dimensions() == (w, h)),
        "{id} 画幅变化"
    );
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let guards: Vec<_> = guards.iter().copied().map(scale).collect();
    let target = target.map(scale);
    let mut harm = vec![0u8; guards.len()];
    let (mut alpha, mut changed, mut peak) = (0, 0, 0);
    let mut active = 0;
    let mut energy = [0_u64; 2];
    let mut structural = [0_u64; 2];
    let mut parts = [0u32; FineSemantic::COUNT];
    let mut bounds = [w, h, 0, 0];
    let mut target_parts = [0u64; FineSemantic::COUNT];
    if let Some([l, t, r, b]) = target {
        for y in t..b {
            for x in l..r {
                let u = (2 * x + 1) * analysis.proxy_width / (2 * w);
                let v = (2 * y + 1) * analysis.proxy_height / (2 * h);
                use FineSemantic::*;
                for k in [
                    Torso,
                    LeftUpLeg,
                    RightUpLeg,
                    LeftLowLeg,
                    RightLowLeg,
                    LeftUpArm,
                    RightUpArm,
                    LeftLowArm,
                    RightLowArm,
                    LeftHand,
                    RightHand,
                    UpperCloth,
                    LowerCloth,
                ] {
                    target_parts[k as usize] += u64::from(
                        analysis
                            .fine_masks
                            .iter()
                            .flatten()
                            .map(|f| f.sample(u, v, k))
                            .max()
                            .unwrap_or_default(),
                    );
                }
            }
        }
    }
    let mut board = RgbImage::new(4 * w, h);
    for (x, y, &p) in base.enumerate_pixels() {
        let (m, q) = (half[(x, y)], full[(x, y)]);
        let diff = [0, 1, 2].map(|c| p[c].abs_diff(q[c]));
        for (i, px) in [p, m, q].into_iter().enumerate() {
            board.put_pixel(x + w * i as u32, y, Rgb([px[0], px[1], px[2]]));
        }
        board.put_pixel(x + 3 * w, y, Rgb(diff.map(|d| d.saturating_mul(8))));
        if p == q && p == m {
            continue;
        }
        bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x + 1),
            bounds[3].max(y + 1),
        ];
        alpha += usize::from(p[3] != q[3] || p[3] != m[3]);
        let inside = |[l, t, r, b]: Rect| (l..r).contains(&x) && (t..b).contains(&y);
        let d = *diff.iter().max().unwrap();
        let mid = (0..3).map(|c| p[c].abs_diff(m[c])).max().unwrap();
        peak = peak.max(d);
        for (i, &rect) in guards.iter().enumerate() {
            if inside(rect) {
                harm[i] = harm[i].max(d).max(mid);
            }
        }
        if target.is_some_and(inside) {
            energy[0] += u64::from(mid);
            energy[1] += u64::from(d);
            if d >= 3 {
                active += 1;
                // Compare local contrast at the very same marked pixels.
                for (i, im) in [&base, &full].into_iter().enumerate() {
                    for c in 0..3 {
                        let v = |u, v| i32::from(im[(u, v)][c]);
                        let residual =
                            4 * v(x, y) - v(x - 8, y) - v(x + 8, y) - v(x, y - 8) - v(x, y + 8);
                        structural[i] += u64::from(residual.unsigned_abs());
                    }
                }
            }
        }
        if d >= 3 {
            changed += 1;
            let u = (2 * x + 1) * analysis.proxy_width / (2 * w);
            let v = (2 * y + 1) * analysis.proxy_height / (2 * h);
            use FineSemantic::*;
            for k in [
                Torso,
                LeftUpLeg,
                RightUpLeg,
                LeftUpArm,
                RightUpArm,
                LeftLowArm,
                RightLowArm,
                LeftHand,
                RightHand,
                UpperCloth,
                LowerCloth,
            ] {
                if analysis
                    .fine_masks
                    .iter()
                    .flatten()
                    .any(|f| f.sample(u, v, k) >= 128)
                {
                    parts[k as usize] += 1;
                }
            }
        }
    }
    let proof = format!("{id}_0_50_100_x8.jpg");
    board.save(out.join(&proof))?;
    qa::record(
        out,
        &format!("{id}.guards"),
        "衣物、手臂、背景及不透明度保护",
        harm.iter().all(|&p| p == 0) && alpha == 0,
        json!({"guards":guards,"guard_peaks":harm,"alpha_changes":alpha,"changed_ge3":changed,"peak":peak,
        "fine_ge3":parts,"changed_bounds":(bounds[0]<bounds[2]).then_some(bounds),"poses":analysis.context.poses.len(),"faces":analysis.context.faces.len(),"size":[w,h],"proof":proof}),
    )?;
    if let Some(rect) = target {
        qa::record(
            out,
            &format!("{id}.strength"),
            "纹理区域中档到满档响应递增，局部纹理对比度下降",
            active >= 24 && energy[0] > 0 && energy[1] > energy[0] && structural[1] < structural[0],
            json!({"target":rect,"target_parser_sum":target_parts,"ge3":active,"sum_50_100":energy,"contrast_0_100":structural,
                "diagnosis":if active<24 {"纹理区不足 24 个像素变化达到 3 色阶，核查人体解析和裁片覆盖"} else {""}}),
        )?;
    } else {
        let cast_shadow = matches!(id, "stretch_marks_48" | "stretch_marks_50");
        qa::record(
            out,
            &format!("{id}.quiet"),
            if cast_shadow {
                "百叶窗投影保留，不能把明暗条带当成纹理"
            } else {
                "无目标人像静默区"
            },
            if cast_shadow {
                changed == 0
            } else {
                changed * 1000 <= 15 * w * h
            },
            json!({"changed_ge3":changed,"pixels":w*h,"peak":peak,"cast_shadow":cast_shadow}),
        )?;
    }
    qa::record(
        out,
        &format!("{id}.replay"),
        "重复满档和清零无漂移",
        full == replay && reset == base,
        json!({"replay":full==replay,"reset":reset==base}),
    )?;
    if matches!(
        id,
        "stretch_marks_01" | "stretch_marks_02" | "stretch_marks_06"
    ) {
        check_geometry(out, id, &mut s, &base, &full)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn stretch() -> Result<()> {
    qa::run("stretch", |out| {
        scene(
            out,
            "stretch_marks_01",
            Some([402, 515, 595, 792]),
            &[
                [0, 0, 1000, 160],
                [0, 902, 1000, 1000],
                [950, 0, 1000, 1000],
                [0, 0, 88, 1000],
            ],
        )?;
        scene(
            out,
            "stretch_marks_02",
            Some([335, 574, 650, 680]),
            &[
                [0, 0, 1000, 470],
                [0, 870, 1000, 1000],
                [0, 0, 232, 1000],
                [855, 0, 1000, 1000],
            ],
        )?;
        scene(
            out,
            "stretch_marks_06",
            Some([380, 821, 520, 914]),
            &[[0, 0, 1000, 645], [0, 0, 250, 1000], [850, 0, 1000, 1000]],
        )?;
        // Upper ends of the same marks that cross the waist. A straight
        // cutoff at the shoulder-to-hip midpoint leaves this strip unedited.
        scene(
            out,
            "stretch_marks_15",
            Some([590, 410, 720, 462]),
            &[[0, 0, 1000, 286], [0, 0, 118, 1000], [0, 942, 1000, 1000]],
        )?;
        scene(
            out,
            "stretch_marks_16",
            Some([610, 390, 737, 442]),
            &[[0, 0, 1000, 230], [0, 0, 100, 1000], [0, 850, 1000, 1000]],
        )?;
        scene(
            out,
            "stretch_marks_17",
            Some([425, 680, 510, 752]),
            &[
                [0, 0, 1000, 586],
                [0, 0, 340, 1000],
                [705, 0, 1000, 1000],
                [0, 834, 1000, 1000],
            ],
        )?;
        scene(
            out,
            "stretch_marks_21",
            Some([365, 413, 552, 565]),
            &[
                [0, 0, 1000, 50],
                [0, 0, 133, 648],
                [0, 648, 60, 1000],
                [800, 0, 1000, 315],
            ],
        )?;
        scene(
            out,
            "stretch_marks_23",
            Some([162, 607, 316, 737]),
            &[[140, 75, 860, 410], [0, 0, 44, 1000], [960, 0, 1000, 1000]],
        )?;
        scene(
            out,
            "stretch_marks_27",
            Some([436, 393, 746, 842]),
            &[[0, 0, 1000, 102], [935, 0, 1000, 1000]],
        )?;
        scene(
            out,
            "stretch_marks_41",
            None,
            &[[0, 0, 1000, 624], [0, 0, 265, 1000], [772, 0, 1000, 1000]],
        )?;
        scene(
            out,
            "stretch_marks_48",
            None,
            &[[0, 0, 1000, 714], [0, 0, 316, 1000], [820, 0, 1000, 1000]],
        )?;
        scene(out, "stretch_marks_50", None, &[[0, 0, 1000, 105]])?;
        for id in [
            "stretch_marks_45",
            "DSC08947",
            "DSC02590",
            "DSC00393",
            "383A0158",
        ] {
            scene(out, id, None, &[[0, 0, 1000, 1000]])?;
        }
        Ok(())
    })
}
