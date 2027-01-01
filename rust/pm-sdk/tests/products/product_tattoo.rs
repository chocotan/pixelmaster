//! Real SDK renders of black ink, a colored arm tattoo next to matching
//! fabric, a watch, jewelry and stage lights on unmarked skin.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const FRAME: Rect = [0, 0, 1000, 1000];
const EDGE: u32 = 1200;

struct Scene {
    id: &'static str,
    ink: &'static [Rect],
    guards: &'static [Rect],
}

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_tattoo_remove = amount;
    r
}

fn check_geometry(
    out: &Path,
    id: &str,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (label, turn, mirror) in [("r90", 1, false), ("flip", 0, true), ("r90_flip", 1, true)] {
        let mut render = |strength| -> Result<_> {
            let mut r = recipe(strength);
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = mirror;
            let mut im = qa::preview(s, &r, EDGE)?;
            if mirror {
                imageops::flip_horizontal_in_place(&mut im);
            }
            Ok(if turn == 1 {
                imageops::rotate270(&im)
            } else {
                im
            })
        };
        let (off, on) = (render(0.)?, render(100.)?);
        ensure!(
            off.dimensions() == base.dimensions() && on.dimensions() == base.dimensions(),
            "{id} 方向还原后尺寸变化"
        );
        let (mut aa, mut bb, mut ab, mut peak, mut differing) = (0f64, 0f64, 0f64, 0f64, 0usize);
        for ((p, q), (a, b)) in base
            .pixels()
            .zip(full.pixels())
            .zip(off.pixels().zip(on.pixels()))
        {
            differing +=
                usize::from((0..4).any(|i| {
                    i16::from(q[i]) - i16::from(p[i]) != i16::from(b[i]) - i16::from(a[i])
                }));
            for i in 0..4 {
                let x = f64::from(q[i]) - f64::from(p[i]);
                let y = f64::from(b[i]) - f64::from(a[i]);
                aa += x * x;
                bb += y * y;
                ab += x * y;
                peak = peak.max((x - y).abs());
            }
        }
        let gain = (bb / aa.max(1.)).sqrt();
        let cos = ab / (aa * bb).sqrt().max(1.);
        qa::record(
            out,
            &format!("{id}.{label}"),
            "逆变换后去墨方向和幅度与正向一致",
            peak <= 1. && cos >= 0.99 && (0.95..=1.05).contains(&gain),
            json!({"max_delta_error_u8":peak,"different_pixels":differing,"gain":gain,"cos":cos,"neutral_equal":off==*base}),
        )?;
    }
    Ok(())
}

fn inspect(out: &Path, scene: Scene) -> Result<()> {
    let id = scene.id;
    let path = if id.starts_with("tattoo_remove_") {
        qa::suites().join(format!("tattoo_remove_50/images/{id}.png"))
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let mut s = qa::session(&path)?;
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s
        .analysis_snapshot()
        .context("祛纹身首次编辑缺少画面分析")?;
    let bank = analysis.bank().context("祛纹身首次编辑缺少人体解析")?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let replay = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&full, &half, &replay, &reset]
            .iter()
            .all(|v| v.dimensions() == (w, h)),
        "{id} 画幅变化"
    );
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let ink: Vec<_> = scene.ink.iter().copied().map(scale).collect();
    let guards: Vec<_> = scene.guards.iter().copied().map(scale).collect();
    let mut active = vec![0usize; ink.len()];
    let mut energy = vec![[0u64; 2]; ink.len()];
    let mut lift = vec![[0i64; 2]; ink.len()];
    let mut guard_peaks = vec![0u8; guards.len()];
    let mut spill = [0usize; 3];
    let (mut peak, mut changed, mut alpha, mut any) = (0u8, 0usize, 0usize, 0usize);
    let mut board = RgbImage::new(4 * w, h);
    for (x, y, p) in base.enumerate_pixels() {
        let (q, m) = (full[(x, y)], half[(x, y)]);
        let inside = |[l, t, r, b]: Rect| (l..r).contains(&x) && (t..b).contains(&y);
        for (k, px) in [*p, m, q].into_iter().enumerate() {
            board.put_pixel(x + k as u32 * w, y, Rgb([px[0], px[1], px[2]]));
        }
        board.put_pixel(
            x + 3 * w,
            y,
            Rgb([0, 1, 2].map(|i| p[i].abs_diff(q[i]).saturating_mul(8))),
        );
        if *p == q && *p == m {
            continue;
        }
        alpha += usize::from(p[3] != q[3] || p[3] != m[3]);
        let [d50, d100] = [m, q].map(|px| (0..3).map(|i| p[i].abs_diff(px[i])).max().unwrap());
        peak = peak.max(d100);
        any += usize::from(d100 > 0);
        for (r, g) in guards.iter().zip(&mut guard_peaks) {
            if inside(*r) {
                *g = (*g).max(d50).max(d100);
            }
        }
        for (k, r) in ink.iter().enumerate() {
            if inside(*r) {
                active[k] += usize::from(d100 >= 3);
                for (j, px) in [m, q].into_iter().enumerate() {
                    energy[k][j] += u64::from([d50, d100][j]);
                    lift[k][j] += (0..3)
                        .map(|c| i64::from(px[c]) - i64::from(p[c]))
                        .sum::<i64>();
                }
            }
        }
        if d100 < 3 {
            continue;
        }
        changed += 1;
        let u = (2 * x + 1) * analysis.proxy_width / (2 * w);
        let v = (2 * y + 1) * analysis.proxy_height / (2 * h);
        for (n, sem) in spill
            .iter_mut()
            .zip([Sem::AllFace, Sem::Hair, Sem::Clothes])
        {
            *n += usize::from((0..bank.slots()).any(|slot| {
                bank.slot((v * analysis.proxy_width + u) as usize, slot)[sem as usize] >= 128
            }));
        }
    }
    let proof = format!("{id}_0_50_100_x8.png");
    board.save(out.join(&proof))?;
    qa::record(
        out,
        &format!("{id}.guard"),
        "保护脸、头发、衣物、配饰和无纹身皮肤",
        alpha == 0 && spill == [0; 3] && guard_peaks.iter().all(|&p| p == 0),
        json!({"guards":guards,"peaks":guard_peaks,"face_hair_clothes_ge3":spill,"alpha_changes":alpha,
            "changed_any":any,"changed_ge3":changed,"peak":peak,"proof":proof,"size":[w,h],
            "source":[analysis.source_width,analysis.source_height],"people":analysis.person_count,
            "diagnosis":if ink.is_empty()&&peak>0{"负例有误改，需核对阴影、布料和配饰"}else{""}}),
    )?;
    if !ink.is_empty() {
        qa::record(
            out,
            &format!("{id}.ink"),
            "纹身区墨迹在中档和满档逐级减淡",
            active.iter().all(|&n| n >= 20)
                && energy.iter().all(|[a, b]| *a > 0 && b > a)
                && lift.iter().all(|[a, b]| *a > 0 && b > a),
            json!({"ink":ink,"changed_ge3":active,"sum_max_abs_50_100":energy,"signed_rgb_sum_50_100":lift,
                "diagnosis":if active.contains(&0){"标注纹身无可见变化，需核对引导掩码和模型残差"}else{""}}),
        )?;
    }
    qa::record(
        out,
        &format!("{id}.replay"),
        "首次编辑后满档回放与清零逐像素一致",
        replay == full && reset == base,
        json!({"cold":cold,"exact_full":replay==full,"exact_reset":reset==base}),
    )?;
    if matches!(
        id,
        "tattoo_remove_06" | "tattoo_remove_17" | "tattoo_remove_30"
    ) {
        check_geometry(out, id, &mut s, &base, &full)?;
    }
    if matches!(id, "tattoo_remove_06" | "tattoo_remove_41") {
        let native = qa::preview(
            &mut s,
            &recipe(100.),
            analysis.source_width.max(analysis.source_height),
        )?;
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
        let export = image::open(path)?.to_rgba8();
        qa::record(
            out,
            &format!("{id}.export"),
            "原尺寸预览和 PNG 导出一致",
            native == export,
            json!({"preview":native.dimensions(),"export":export.dimensions(),
                "different_pixels":native.pixels().zip(export.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn tattoo() -> Result<()> {
    qa::run("tattoo", |out| {
        // Original-image rectangles in thousandths, independent of model output.
        for scene in [
            Scene {
                id: "tattoo_remove_06",
                ink: &[[605, 605, 715, 815]],
                guards: &[
                    [0, 0, 1000, 575],
                    [0, 575, 575, 1000],
                    [760, 575, 1000, 1000],
                ],
            },
            Scene {
                id: "tattoo_remove_17",
                ink: &[[106, 660, 255, 909]],
                guards: &[
                    [0, 0, 1000, 545],
                    [375, 545, 1000, 1000],
                    [0, 545, 95, 1000],
                    [300, 713, 340, 825],
                ],
            },
            Scene {
                id: "tattoo_remove_28",
                ink: &[[545, 455, 658, 587], [468, 595, 674, 751]],
                guards: &[[0, 0, 1000, 425], [0, 425, 315, 1000], [0, 830, 1000, 1000]],
            },
            Scene {
                id: "tattoo_remove_30",
                ink: &[[130, 190, 400, 525], [590, 190, 881, 525]],
                guards: &[[0, 766, 1000, 1000], [450, 10, 550, 530]],
            },
        ] {
            inspect(out, scene)?;
        }
        for id in [
            "tattoo_remove_41",
            "tattoo_remove_43",
            "tattoo_remove_46",
            "DSC03043",
            "DSC01488",
            "DSC02148",
            "20250614_0034",
            "20250614_0218",
            "DSC08947",
        ] {
            inspect(
                out,
                Scene {
                    id,
                    ink: &[],
                    guards: &[FRAME],
                },
            )?;
        }
        Ok(())
    })
}
