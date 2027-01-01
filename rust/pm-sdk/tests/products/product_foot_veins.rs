//! Production SDK probes for the lower-leg and foot control, including the
//! hands, bench, trousers, sandal straps and shoes next to the target skin.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage};
use pm_render_contract::semantics::FineSemantic;
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

// Fixed source annotations in thousandths of each axis. Upper and lower
// bounds on the original portrait remain separate from the parser check.
type Rect = [u32; 4];

struct Scene {
    id: &'static str,
    targets: &'static [Rect],
    guards: &'static [Rect],
}

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_foot_veins = amount;
    r
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn scene(out: &Path, scene: Scene) -> Result<()> {
    let id = scene.id;
    let input = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("foot_veins_50/images/{id}.png"))
    };
    let mut session = qa::session(&input)?;
    // No explicit analyze call. Exercise the first edit and replay of its cached material.
    let base = qa::preview(&mut session, &recipe(0.), 1200)?;
    let full = qa::preview(&mut session, &recipe(100.), 1200)?;
    let analysis = session
        .analysis_snapshot()
        .context("脚部美化首次编辑缺少画面分析")?;
    let half = qa::preview(&mut session, &recipe(50.), 1200)?;
    let replay = qa::preview(&mut session, &recipe(100.), 1200)?;
    let reset = qa::preview(&mut session, &recipe(0.), 1200)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&full, &half, &replay, &reset]
            .iter()
            .all(|im| im.dimensions() == (w, h)),
        "{id} 画幅变化"
    );
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let guards: Vec<_> = scene.guards.iter().copied().map(scale).collect();
    let targets: Vec<_> = scene.targets.iter().copied().map(scale).collect();
    let mut guard_peaks = vec![0u8; guards.len()];
    let mut energy = vec![[0u64; 2]; targets.len()];
    let mut active = vec![0usize; targets.len()];
    let mut old_guard_hits = Vec::new();
    let mut alpha = 0;
    let mut peak = 0;
    let mut changed = 0;
    let mut spill = 0;
    let mut touching = [0usize; 2];
    let mut peak_shoe = [0u8; 2];
    let mut board = RgbImage::new(4 * w, h);
    for (x, y, p) in base.enumerate_pixels() {
        let (m, q) = (half[(x, y)], full[(x, y)]);
        let rgb = |v: image::Rgba<u8>| Rgb([v[0], v[1], v[2]]);
        board.put_pixel(x, y, rgb(*p));
        board.put_pixel(x + w, y, rgb(m));
        board.put_pixel(x + 2 * w, y, rgb(q));
        board.put_pixel(
            x + 3 * w,
            y,
            Rgb([0, 1, 2].map(|c| p[c].abs_diff(q[c]).saturating_mul(8))),
        );
        if *p == q && *p == m {
            continue;
        }
        alpha += usize::from(p[3] != q[3] || p[3] != m[3]);
        let [d50, d100] = [m, q].map(|a| (0..3).map(|c| p[c].abs_diff(a[c])).max().unwrap());
        peak = peak.max(d100);
        for (i, &r) in guards.iter().enumerate() {
            if inside(r, x, y) {
                guard_peaks[i] = guard_peaks[i].max(d50).max(d100);
            }
        }
        for (i, &r) in targets.iter().enumerate() {
            if inside(r, x, y) {
                active[i] += usize::from(d100 >= 3);
                energy[i][0] += u64::from(d50);
                energy[i][1] += u64::from(d100);
            }
        }
        let px = (2 * x + 1) * analysis.proxy_width / (2 * w);
        let py = (2 * y + 1) * analysis.proxy_height / (2 * h);
        let [calf, foot, shoe] = [
            &[FineSemantic::LeftLowLeg, FineSemantic::RightLowLeg][..],
            &[FineSemantic::LeftFoot, FineSemantic::RightFoot],
            &[
                FineSemantic::LeftShoe,
                FineSemantic::RightShoe,
                FineSemantic::LeftSock,
                FineSemantic::RightSock,
            ],
        ]
        .map(|parts| {
            analysis
                .fine_masks
                .iter()
                .flatten()
                .flat_map(|f| parts.iter().map(move |&k| f.sample(px, py, k)))
                .max()
                .unwrap_or_default()
        });
        // Boundaries between a sock and skin may cross a proxy pixel. Measure
        // both the nearest label and the resampled confidence at the edit.
        let [u, v] = [(x, w, analysis.proxy_width), (y, h, analysis.proxy_height)].map(
            |(q, size, proxy)| {
                ((q as f64 + 0.5) * proxy as f64 / size as f64 - 0.5).clamp(0., (proxy - 1) as f64)
            },
        );
        let shoe_at = |i, j| {
            analysis
                .fine_masks
                .iter()
                .flatten()
                .flat_map(|f| {
                    [
                        FineSemantic::LeftShoe,
                        FineSemantic::RightShoe,
                        FineSemantic::LeftSock,
                        FineSemantic::RightSock,
                    ]
                    .map(|k| f.sample(i, j, k))
                })
                .max()
                .unwrap_or_default() as f64
        };
        let mix = |a, b, t| a * (1. - t) + b * t;
        let row = |j| {
            mix(
                shoe_at(u.floor() as u32, j),
                shoe_at(u.ceil() as u32, j),
                u.fract(),
            )
        };
        let projected = mix(row(v.floor() as u32), row(v.ceil() as u32), v.fract()).round() as u8;
        peak_shoe[0] = peak_shoe[0].max(projected);
        touching[0] += usize::from(projected >= 26);
        if d100 < 3 {
            continue;
        }
        changed += 1;
        peak_shoe[1] = peak_shoe[1].max(projected);
        touching[1] += usize::from(projected >= 26);
        spill += usize::from(calf.saturating_add(foot) < 128 || shoe >= 26);
        if id == "foot_veins_01" && inside(scale([228, 44, 737, 348]), x, y) {
            old_guard_hits.push([x, y, d100.into(), calf.into(), foot.into(), shoe.into()]);
        }
    }
    let proof = format!("{id}_0_50_100_x8.png");
    board.save(out.join(&proof))?;
    qa::record(
        out,
        &format!("{id}.isolation"),
        "脚部祛青筋保护非目标部位、鞋袜及不透明度",
        alpha == 0 && spill == 0 && touching[0] == 0 && guard_peaks.iter().all(|&d| d < 3),
        json!({"size":[w,h],"guards":guards,"guard_peaks":guard_peaks,"alpha":alpha,"outside_skin_ge3":spill,"changed_ge3":changed,
            "peak":peak,"board":proof,"projected_shoe_peak_all_ge3":peak_shoe,"projected_shoe_changes_all_ge3":touching,"proxy":[analysis.proxy_width,analysis.proxy_height],"old_guard_x_y_delta_calf_foot_shoes":old_guard_hits}),
    )?;
    if id == "foot_veins_44" {
        let [l, t, r, b] = scale([535, 650, 650, 675]);
        let mut skin = 0;
        for y in t..b {
            for x in l..r {
                let px = (2 * x + 1) * analysis.proxy_width / (2 * w);
                let py = (2 * y + 1) * analysis.proxy_height / (2 * h);
                skin += usize::from(analysis.fine_masks.iter().flatten().any(|f| {
                    use FineSemantic::*;
                    [LeftLowLeg, RightLowLeg]
                        .iter()
                        .any(|&k| f.sample(px, py, k) >= 128)
                        && [LeftShoe, RightShoe, LeftSock, RightSock]
                            .iter()
                            .all(|&k| f.sample(px, py, k) < 26)
                }));
            }
        }
        qa::record(
            out,
            "foot_veins_44.quiet",
            "袜口裸踝静默区",
            skin > 0 && changed * 1000 <= 15 * skin,
            json!({"ankle":[l,t,r,b],"exposed_pixels":skin,"changed_ge3":changed,"peak":peak}),
        )?;
    }
    if !targets.is_empty() {
        qa::record(
            out,
            &format!("{id}.strength"),
            "裸足及小腿中间档与满档响应",
            active.iter().all(|&n| n >= 20)
                && energy.iter().all(|[half, full]| *half > 0 && full > half),
            json!({"target":targets,"changed_ge3":active,"sum_max_abs_50_100":energy,"poses":analysis.context.poses.len(),
                "diagnosis":if active.contains(&0) {"目标皮肤无 3 色阶以上响应，复核解析覆盖及可见青筋"} else {""}}),
        )?;
    }
    qa::record(
        out,
        &format!("{id}.replay"),
        "满档回放一致且清零精确还原",
        replay == full && reset == base,
        json!({"same_100":replay==full,"same_0":reset==base}),
    )?;
    if matches!(id, "foot_veins_01" | "foot_veins_31" | "DSC02636") {
        for mirror in [false, true] {
            let mut render = |amount| -> Result<_> {
                let mut oriented = recipe(amount);
                oriented.params.crop.quarter_turns = u8::from(!mirror);
                oriented.params.crop.flip_h = mirror;
                let frame = qa::preview(&mut session, &oriented, 1200)?;
                Ok(if mirror {
                    image::imageops::flip_horizontal(&frame)
                } else {
                    image::imageops::rotate270(&frame)
                })
            };
            // Subtract each orientation's own neutral frame before comparing.
            let neutral = render(0.)?;
            let adjusted = render(100.)?;
            ensure!(
                neutral.dimensions() == (w, h) && adjusted.dimensions() == (w, h),
                "{id} 还原方向后尺寸不一致"
            );
            let mut max_delta_error = 0i16;
            let mut reference = 0_f64;
            let mut measured = 0.;
            for ((&a, &b), (&c, &d)) in base
                .as_raw()
                .iter()
                .zip(full.as_raw())
                .zip(neutral.as_raw().iter().zip(adjusted.as_raw()))
            {
                let orig = i16::from(b) - i16::from(a);
                let actual = i16::from(d) - i16::from(c);
                reference += f64::from(orig).powi(2);
                measured += f64::from(actual).powi(2);
                max_delta_error = max_delta_error.max((orig - actual).abs());
            }
            let ratio = (measured / reference.max(1.)).sqrt();
            let label = if mirror { "flip_h" } else { "rotate90" };
            qa::record(
                out,
                &format!("{id}.{label}"),
                "逆变换后脚部响应与源图一致",
                max_delta_error <= 1 && (0.95..=1.05).contains(&ratio),
                json!({"max_delta_error_u8":max_delta_error,"effect_ratio":ratio}),
            )?;
        }
    }
    if matches!(id, "foot_veins_01" | "foot_veins_44") {
        let native = qa::preview(&mut session, &recipe(100.), 1280)?;
        let path = out.join(format!("{id}_export.png"));
        session.export(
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
            native == png,
            json!({"preview":native.dimensions(),"export":png.dimensions(),
            "changed_pixels":native.pixels().zip(png.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn foot_veins() -> Result<()> {
    qa::run("foot_veins", |out| {
        for sample in [
            Scene {
                id: "foot_veins_01",
                targets: &[
                    [200, 637, 450, 978],
                    [480, 637, 736, 978],
                    [350, 348, 700, 630],
                ],
                guards: &[
                    [0, 0, 1000, 155],
                    [0, 155, 255, 1000],
                    [875, 155, 1000, 1000],
                    [0, 962, 1000, 1000],
                ],
            },
            Scene {
                id: "foot_veins_31",
                targets: &[[400, 610, 525, 770], [572, 600, 650, 752]],
                guards: &[
                    [0, 0, 1000, 442],
                    [532, 819, 586, 830],
                    [720, 792, 750, 813],
                    [0, 0, 290, 1000],
                    [0, 960, 1000, 1000],
                ],
            },
            Scene {
                // This is a hard negative with a sliver of exposed ankle
                // between the jeans and sock. Shoe coverage is tested everywhere.
                id: "foot_veins_44",
                targets: &[],
                guards: &[
                    [0, 0, 1000, 650],
                    [0, 650, 535, 1000],
                    [650, 650, 1000, 1000],
                    [535, 675, 650, 1000],
                ],
            },
            Scene {
                id: "foot_veins_45",
                targets: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "DSC02636",
                targets: &[[430, 718, 625, 931]],
                guards: &[
                    [0, 0, 1000, 655],
                    [0, 650, 400, 1000],
                    [650, 650, 1000, 1000],
                ],
            },
            Scene {
                id: "DSC08947",
                targets: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "DSC02258",
                targets: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
        ] {
            scene(out, sample)?;
        }
        Ok(())
    })
}
