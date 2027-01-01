//! Shoulder/underarm folds. Annotations refer to the source image in thousandths.
//! Use real photographs as well as the shared shoulder/clavicle diagnostic images.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1280;

struct Scene {
    id: &'static str,
    folds: &'static [Rect],
    guards: &'static [Rect],
}

fn recipe(value: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_armpit_fold = value;
    r
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

// Use the original image alone to identify the darkest fifth of each
// annotated fold. Brightening its shadow should be progressive at 50 and 100.
fn shadow_lift(
    [l, t, r, b]: Rect,
    base: &RgbaImage,
    half: &RgbaImage,
    full: &RgbaImage,
) -> [f64; 2] {
    let mut samples = Vec::new();
    for y in t..b {
        for x in l..r {
            samples.push([base, half, full].map(|im| {
                let p = im[(x, y)];
                0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
            }));
        }
    }
    samples.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
    samples.truncate(samples.len() / 5);
    [1, 2].map(|k| samples.iter().map(|p| p[k] - p[0]).sum::<f64>() / samples.len().max(1) as f64)
}

fn orientation(
    out: &Path,
    s: &mut Session,
    id: &str,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (turns, flip, name) in [
        (1, false, "rotate90"),
        (0, true, "flip_h"),
        (3, true, "rotate270_flip_h"),
        (2, false, "rotate180"),
        (3, false, "rotate270"),
        (1, true, "rotate90_flip_h"),
        (0, false, "flip_v"),
    ] {
        if id.starts_with("DSC") && matches!(name, "rotate180" | "rotate270" | "rotate90_flip_h") {
            continue;
        }
        let mut render = |value| -> Result<_> {
            let mut r = recipe(value);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = flip;
            r.params.crop.flip_v = name == "flip_v";
            let mut frame = qa::preview(s, &r, EDGE)?;
            if flip {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if r.params.crop.flip_v {
                imageops::flip_vertical_in_place(&mut frame);
            }
            Ok(match turns {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            })
        };
        let (a, b) = (render(0.)?, render(100.)?);
        ensure!(
            a.dimensions() == base.dimensions() && b.dimensions() == base.dimensions(),
            "逆变换尺寸不一致"
        );
        let (mut aa, mut bb, mut ab, mut max_err) = (0f64, 0f64, 0f64, 0f64);
        for (((&p, &q), &r), &t) in base.iter().zip(full.iter()).zip(a.iter()).zip(b.iter()) {
            let x = f64::from(q) - f64::from(p);
            let y = f64::from(t) - f64::from(r);
            aa += x * x;
            bb += y * y;
            ab += x * y;
            max_err = max_err.max((x - y).abs());
        }
        let gain = (bb / aa.max(1.)).sqrt();
        let cos = ab / (aa * bb).sqrt().max(1.);
        qa::record(
            out,
            &format!("{id}.{name}"),
            "旋转镜像逆变换后腋下改动的位置和幅度一致",
            max_err <= 1. && cos >= 0.99 && (0.95..=1.05).contains(&gain),
            json!({"gain":gain,"cos":cos,"delta_error_max_u8":max_err,"base_equal":a==*base}),
        )?;
    }
    Ok(())
}

fn inspect(out: &Path, scene: Scene) -> Result<()> {
    let id = scene.id;
    let path = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("armpit_clavicle_50/images/{id}.png"))
    };
    let mut s = qa::session(&path)?;
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s
        .analysis_snapshot()
        .context("祛副乳首次编辑未获得画面分析")?;
    let bank = analysis.bank().context("未获得身体皮肤分区")?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let replay = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
    if !scene.folds.is_empty() || id.starts_with("armpit_clavicle_") {
        let mask = RgbImage::from_fn(pw, ph, |x, y| {
            let at = |part| {
                analysis
                    .fine_masks
                    .iter()
                    .flatten()
                    .map(|f| f.sample(x, y, part))
                    .max()
                    .unwrap_or(0)
            };
            Rgb([
                at(FineSemantic::LeftUpArm).max(at(FineSemantic::RightUpArm)),
                at(FineSemantic::Torso),
                at(FineSemantic::UpperCloth),
            ])
        });
        mask.save(out.join(format!("{id}_upperarm_torso_clothes.png")))?;
    }
    ensure!(
        [&full, &half, &replay, &reset]
            .iter()
            .all(|v| v.dimensions() == (w, h)),
        "祛副乳画幅变化"
    );
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let guards: Vec<_> = scene.guards.iter().copied().map(scale).collect();
    let folds: Vec<_> = scene.folds.iter().copied().map(scale).collect();
    let mut peaks = vec![0u8; guards.len()];
    let mut active = vec![0usize; folds.len()];
    let mut energy = vec![[0u64; 2]; folds.len()];
    let (mut peak, mut alpha, mut spill, mut changed) = (0u8, 0usize, [0usize; 5], 0usize);
    let mut board = RgbImage::new(w * 4, h);
    for (x, y, p) in base.enumerate_pixels() {
        let (q, m) = (full[(x, y)], half[(x, y)]);
        for (i, px) in [*p, m, q].into_iter().enumerate() {
            board.put_pixel(x + i as u32 * w, y, Rgb([px[0], px[1], px[2]]));
        }
        board.put_pixel(
            x + 3 * w,
            y,
            Rgb([0, 1, 2].map(|c| p[c].abs_diff(q[c]).saturating_mul(8))),
        );
        if *p == q && *p == m {
            continue;
        }
        alpha += usize::from(p[3] != q[3] || p[3] != m[3]);
        let [a, b] = [m, q].map(|v| (0..3).map(|k| v[k].abs_diff(p[k])).max().unwrap());
        peak = peak.max(b);
        for (i, &r) in guards.iter().enumerate() {
            if inside(r, x, y) {
                peaks[i] = peaks[i].max(a).max(b);
            }
        }
        for (i, &r) in folds.iter().enumerate() {
            if inside(r, x, y) {
                active[i] += usize::from(b >= 3);
                energy[i][0] += u64::from(a);
                energy[i][1] += u64::from(b);
            }
        }
        if a.max(b) < 3 {
            continue;
        }
        changed += 1;
        let u = (2 * x + 1) * analysis.proxy_width / (2 * w);
        let v = (2 * y + 1) * analysis.proxy_height / (2 * h);
        let i = (v * analysis.proxy_width + u) as usize;
        let at = |ch: Sem| {
            (0..bank.slots())
                .map(|slot| bank.slot(i, slot)[ch as usize])
                .max()
                .unwrap_or_default()
        };
        let hand = analysis.fine_masks.iter().flatten().any(|f| {
            [
                FineSemantic::LeftHand,
                FineSemantic::RightHand,
                FineSemantic::LeftLowArm,
                FineSemantic::RightLowArm,
            ]
            .iter()
            .any(|&part| f.sample(u, v, part) >= 128)
        });
        for (n, hit) in spill.iter_mut().zip([
            at(Sem::BodySkin) < 128,
            at(Sem::Clothes) >= 128,
            at(Sem::Hair) >= 128,
            at(Sem::AllFace) >= 128,
            hand,
        ]) {
            *n += usize::from(hit);
        }
    }
    let proof = format!("{id}_0_50_100_x8.png");
    board.save(out.join(&proof))?;
    qa::record(
        out,
        &format!("{id}.isolation"),
        "保护面部、服装、头发、手臂遮挡、胸骨与背景",
        alpha == 0 && spill == [0; 5] && peaks.iter().all(|&p| p < 3),
        json!({"guards":guards,"guard_peaks":peaks,"alpha":alpha,"outside_skin_clothes_hair_face_hand_ge3":spill,
            "changed_ge3":changed,"peak":peak,"proof":proof,"size":[w,h],"source":[analysis.source_width,analysis.source_height],
            "faces":analysis.context.faces.iter().map(|f| json!({"bbox":f.bbox, "nose_chin":f.landmarks_194.as_ref().filter(|lm|lm.len()>=126).map(|lm| (lm[54][0]-lm[125][0]).hypot(lm[54][1]-lm[125][1]))})).collect::<Vec<_>>(),
            "poses":analysis.context.poses.iter().map(|p| &p.keypoints[5..=12]).collect::<Vec<_>>()}),
    )?;
    if !folds.is_empty() {
        let lift: Vec<_> = folds
            .iter()
            .map(|&r| shadow_lift(r, &base, &half, &full))
            .collect();
        qa::record(
            out,
            &format!("{id}.strength"),
            "可见腋下褶皱在中档和满档逐级响应",
            active.iter().all(|&n| n >= 20)
                && energy.iter().all(|[a, b]| *a > 0 && a < b)
                && lift.iter().all(|[a, b]| *a > 0. && a < b),
            json!({"folds":folds,"active_ge3":active,"sum_delta_50_100":energy,
                "shadow_lift_50_100_u8":lift,
                "diagnosis":if active.iter().any(|&n| n<20) {"指定褶皱响应不足，复核姿态和露肤范围"} else {""}}),
        )?;
    }
    qa::record(
        out,
        &format!("{id}.replay"),
        "首次编辑、满档重放与清零还原",
        cold && replay == full && reset == base,
        json!({"cold":cold,"same_100":replay==full,"same_0":reset==base}),
    )?;
    if matches!(id, "armpit_clavicle_01" | "DSC06401") {
        orientation(out, &mut s, id, &base, &full)?;
    }
    if id == "armpit_clavicle_01" {
        let cutoff = qa::preview(&mut s, &recipe(0.1), EDGE)?;
        qa::record(
            out,
            "armpit.cutoff",
            "归一化强度 0.001 的端点零响应",
            cutoff == base,
            json!({"at_cutoff_equal":cutoff==base}),
        )?;
        let native = qa::preview(&mut s, &recipe(100.), 1280)?;
        let path = out.join("export.png");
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
            "armpit.export",
            "原尺寸预览与 PNG 导出逐像素一致",
            png == native,
            json!({"preview":native.dimensions(),"export":png.dimensions(),
                "different_pixels":png.pixels().zip(native.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn armpit() -> Result<()> {
    qa::run("armpit", |out| {
        for scene in [
            // Bare biceps or a low neckline alone do not expose the axilla.
            Scene {
                id: "armpit_clavicle_29",
                folds: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "armpit_clavicle_46",
                folds: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "armpit_clavicle_24",
                folds: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "armpit_clavicle_04",
                folds: &[[215, 480, 307, 610], [686, 477, 788, 610]],
                guards: &[
                    [0, 0, 1000, 389],
                    [402, 389, 605, 1000],
                    [0, 720, 1000, 1000],
                ],
            },
            Scene {
                id: "armpit_clavicle_01",
                folds: &[[226, 490, 340, 605], [674, 490, 790, 605]],
                guards: &[
                    [0, 0, 1000, 414],
                    [386, 414, 623, 685],
                    [0, 702, 1000, 1000],
                    [0, 414, 159, 702],
                    [833, 414, 1000, 702],
                ],
            },
            Scene {
                id: "armpit_clavicle_02",
                folds: &[[187, 540, 277, 684], [736, 544, 825, 687]],
                guards: &[
                    [0, 0, 1000, 421],
                    [368, 422, 632, 1000],
                    [291, 476, 302, 546],
                    [722, 472, 731, 521],
                    [0, 752, 1000, 1000],
                ],
            },
            Scene {
                id: "DSC06401",
                folds: &[[709, 575, 808, 700]],
                guards: &[
                    [0, 0, 1000, 470],
                    [0, 470, 378, 1000],
                    [0, 711, 1000, 1000],
                    [870, 470, 1000, 711],
                    // The far upper arm is partly hidden behind the chest.
                    // The thin diagonal straps are missed by the garment mask.
                    [470, 496, 667, 700],
                ],
            },
            Scene {
                id: "DSC02617",
                folds: &[[435, 436, 535, 533]],
                guards: &[
                    [0, 0, 1000, 360],
                    [0, 360, 334, 1000],
                    [0, 611, 1000, 1000],
                    [566, 399, 725, 589],
                ],
            },
            Scene {
                id: "DSC06729",
                folds: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "DSC04494",
                folds: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "DSC07526",
                folds: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
            Scene {
                id: "DSC08394",
                folds: &[],
                guards: &[[0, 0, 1000, 1000]],
            },
        ] {
            inspect(out, scene)?;
        }
        Ok(())
    })
}
