//! Local production SDK checks for the hand and forearm vein control.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;
type Rect = [u32; 4];

struct Scene {
    id: &'static str,
    // Manually annotated half-open rectangles, in thousandths of each image axis.
    veins: &'static [Rect],
    protected: &'static [Rect],
}

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_hand_veins = amount;
    r
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

// Average five rows across the vein. Remove the broad lighting
// slope using the outer three columns, then measure local peak-to-trough.
fn relief(image: &RgbaImage, (x, y): (u32, u32)) -> f64 {
    let line: [f64; 21] = std::array::from_fn(|i| {
        (y - 2..=y + 2)
            .map(|row| {
                let [r, g, b, _] = image[(x - 10 + i as u32, row)].0.map(f64::from);
                0.2126 * r + 0.7152 * g + 0.0722 * b
            })
            .sum::<f64>()
            / 5.
    });
    let left = line[..3].iter().sum::<f64>() / 3.;
    let right = line[18..].iter().sum::<f64>() / 3.;
    let residual = (2..19).map(|i| line[i] - left - (right - left) * i as f64 / 20.);
    residual.clone().fold(f64::NEG_INFINITY, f64::max) - residual.fold(f64::INFINITY, f64::min)
}

// Undo each discrete transform on both frames. Neutral-frame resampling
// can differ by one level, so compare signed effects in the source frame.
fn orientations(
    out: &Path,
    id: &str,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (label, turns, flip) in [
        ("rotate90", 1, false),
        ("flip_h", 0, true),
        ("transpose", 1, true),
    ] {
        let mut render = |degree| -> Result<_> {
            let mut r = recipe(degree);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = flip;
            let mut image = qa::preview(s, &r, EDGE)?;
            if flip {
                imageops::flip_horizontal_in_place(&mut image);
            }
            Ok(if turns == 1 {
                imageops::rotate270(&image)
            } else {
                image
            })
        };
        let zero = render(0.)?;
        let adjusted = render(100.)?;
        ensure!(
            zero.dimensions() == base.dimensions() && adjusted.dimensions() == base.dimensions(),
            "{id} 方向还原后尺寸不符"
        );
        let (mut xx, mut yy, mut xy, mut max_error, mut count) =
            (0_f64, 0_f64, 0_f64, 0_i16, 0_usize);
        for ((a, b), (c, d)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(zero.as_raw().iter().zip(adjusted.as_raw()))
        {
            let x = i16::from(*b) - i16::from(*a);
            let y = i16::from(*d) - i16::from(*c);
            xx += f64::from(x).powi(2);
            yy += f64::from(y).powi(2);
            xy += f64::from(x) * f64::from(y);
            max_error = max_error.max((x - y).abs());
            count += usize::from(x != y);
        }
        let ratio = (yy / xx.max(1.)).sqrt();
        let cos = xy / (xx * yy).sqrt().max(1.);
        qa::record(
            out,
            &format!("{id}.{label}"),
            "方向还原后手部修复位置和幅度一致",
            max_error <= 1 && cos >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"max_delta_error_u8":max_error,"different_channels":count,"effect_ratio":ratio,"cos":cos}),
        )?;
    }
    Ok(())
}

// The preview-size correction and the export can use different ROI caches.
// Check a 1:1 region with nonzero origin after navigating away and back.
fn native(out: &Path, session: &mut Session, w: u32, h: u32) -> Result<()> {
    let (x, y) = (w * 420 / 1000, h * 715 / 1000);
    let (rw, rh) = (w * 230 / 1000, h * 175 / 1000);
    let mut region = |degree| -> Result<RgbaImage> {
        let p = session.render_region(&recipe(degree), x, y, rw, rh, false)?;
        ensure!(
            (
                p.full_width,
                p.full_height,
                p.origin_x,
                p.origin_y,
                p.pixel_width,
                p.pixel_height
            ) == (w, h, x, y, rw, rh),
            "手部原像素预览位置或尺寸异常"
        );
        RgbaImage::from_raw(rw, rh, p.rgba).context("手部原像素预览长度异常")
    };
    let adjusted = region(100.)?;
    let zero = region(0.)?;
    let path = out.join("DSC08947_export.png");
    session.export(
        &recipe(100.),
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let export = image::open(path)?.into_rgba8();
    ensure!(
        export.dimensions() == (w, h),
        "手部祛青筋导出尺寸与原片不同"
    );
    let png = imageops::crop_imm(&export, x, y, rw, rh).to_image();
    let mut mismatch = 0;
    let mut active = 0;
    let mut board = RgbImage::new(4 * rw, rh);
    for (i, j, p) in zero.enumerate_pixels() {
        let (a, b) = (adjusted[(i, j)], png[(i, j)]);
        mismatch += usize::from(a != b);
        active += usize::from((0..3).any(|c| p[c].abs_diff(a[c]) >= 3));
        for (k, v) in [*p, a, b].into_iter().enumerate() {
            board.put_pixel(i + rw * k as u32, j, Rgb([v[0], v[1], v[2]]));
        }
        board.put_pixel(
            i + rw * 3,
            j,
            Rgb([0, 1, 2].map(|c| p[c].abs_diff(a[c]).saturating_mul(8))),
        );
    }
    board.save(out.join("DSC08947_native_0_100_export_x8.png"))?;
    qa::record(
        out,
        "DSC08947.native",
        "实拍手腕原像素局部有效，预览与全图导出一致",
        active >= 20 && mismatch == 0,
        json!({"source":[w,h],"region_xywh":[x,y,rw,rh],"different_pixels":mismatch,"changed_ge3":active}),
    )
}

fn scene(out: &Path, scene: Scene) -> Result<()> {
    let id = scene.id;
    let input = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("hand_veins_50/images/{id}.png"))
    };
    let mut session = qa::session(&input)?;
    let cold = session.analysis_snapshot().is_none();
    let full = qa::preview(&mut session, &recipe(100.), EDGE)?;
    let analysis = session
        .analysis_snapshot()
        .context("首次编辑缺少手部分析")?;
    let bank = analysis.bank().context("缺少人物分区")?;
    let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
    let cutoff = qa::preview(&mut session, &recipe(1.), EDGE)?;
    let half = qa::preview(&mut session, &recipe(50.), EDGE)?;
    let replay = qa::preview(&mut session, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut session, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&cutoff, &full, &half, &replay, &reset]
            .iter()
            .all(|im| im.dimensions() == (w, h)),
        "{id} 画幅变化"
    );
    qa::record(
        out,
        &format!("{id}.replay"),
        "1% 截止、满档回放和清零",
        cutoff == base && replay == full && reset == base,
        json!({"no_preloaded_analysis":cold,"poses":analysis.context.poses.len(),"cutoff_equal":cutoff==base,"reset_equal":reset==base,"replay_equal":replay==full}),
    )?;
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let veins: Vec<_> = scene.veins.iter().copied().map(scale).collect();
    let protected: Vec<_> = scene.protected.iter().copied().map(scale).collect();
    let mut peaks = vec![0u8; protected.len()];
    let mut active = vec![0_usize; veins.len()];
    let mut energy = vec![[0_u64; 2]; veins.len()];
    let (mut peak, mut changed, mut alpha, mut outside) = (0_u8, 0_usize, 0_usize, 0_usize);
    let mut first_spills = Vec::new();
    let mut board = RgbImage::new(w * 4, h);
    let masks: Vec<_> = analysis.fine_masks.iter().flatten().collect();
    let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
    let limb = |u, v| {
        use FineSemantic::{LeftHand, LeftLowArm, RightHand, RightLowArm};
        masks
            .iter()
            .map(|m| {
                [LeftHand, LeftLowArm, RightHand, RightLowArm]
                    .into_iter()
                    .fold(0_u8, |s, k| s.saturating_add(m.sample(u, v, k)))
            })
            .max()
            .unwrap_or_default()
    };
    for (x, y, p) in base.enumerate_pixels() {
        let (m, q) = (half[(x, y)], full[(x, y)]);
        for (i, v) in [*p, m, q].into_iter().enumerate() {
            board.put_pixel(x + i as u32 * w, y, Rgb([v[0], v[1], v[2]]));
        }
        if *p == m && *p == q {
            continue;
        }
        board.put_pixel(
            x + 3 * w,
            y,
            Rgb([0, 1, 2].map(|k| p[k].abs_diff(q[k]).saturating_mul(8))),
        );
        alpha += usize::from(m[3] != p[3] || q[3] != p[3]);
        let [a, b] = [m, q].map(|v| (0..3).map(|k| p[k].abs_diff(v[k])).max().unwrap());
        peak = peak.max(b);
        for (i, &r) in protected.iter().enumerate() {
            if contains(r, x, y) {
                peaks[i] = peaks[i].max(a).max(b);
            }
        }
        for (i, &r) in veins.iter().enumerate() {
            if contains(r, x, y) {
                active[i] += usize::from(b >= 3);
                energy[i][0] += u64::from(a);
                energy[i][1] += u64::from(b);
            }
        }
        if a.max(b) < 3 {
            continue;
        }
        changed += 1;
        let u = (2 * x + 1) * pw / (2 * w);
        let v = (2 * y + 1) * ph / (2 * h);
        let support = limb(u, v);
        let at = |ch: Sem| {
            (0..bank.slots())
                .map(|s| bank.slot((v * pw + u) as usize, s)[ch as usize])
                .max()
                .unwrap_or_default()
        };
        let occluder = at(Sem::Clothes).max(at(Sem::AllFace)).max(at(Sem::Hair));
        if support < 13 || occluder >= 128 {
            outside += 1;
            if first_spills.len() < 12 {
                first_spills.push([x, y, b.into(), support.into(), occluder.into()]);
            }
        }
    }
    let proof = format!("{id}_0_50_100_x8.png");
    board.save(out.join(&proof))?;
    if id == "hand_veins_01" {
        ensure!((w, h) == (960, 1200), "手部标记点的参考尺寸不符");
        let centers = [(160, 961), (467, 1018), (198, 916)];
        let values = centers.map(|center| [&base, &half, &full].map(|im| relief(im, center)));
        qa::record(
            out,
            "hand_veins_01.relief",
            "两侧手背及前臂的条索明暗起伏减弱",
            values
                .iter()
                .all(|[zero, mid, max]| mid < zero && max < zero),
            json!({"centers":centers,"luma_span_0_50_100":values}),
        )?;
    }
    if id == "DSC08947" {
        // Bare leg inside the wrist box, between the hem and the stocking.
        let rect = scale([555, 750, 611, 768]);
        let changes = base
            .enumerate_pixels()
            .filter(|&(x, y, p)| contains(rect, x, y) && (p != &half[(x, y)] || p != &full[(x, y)]))
            .count();
        qa::record(
            out,
            "DSC08947.leg",
            "手腕旁的腿部皮肤保持原样",
            changes == 0,
            json!({"rect":rect,"changed_pixels":changes}),
        )?;
    }
    qa::record(
        out,
        &format!("{id}.protection"),
        "五官、衣物、饰品、背景及透明度保持",
        alpha == 0 && peaks.iter().all(|&v| v < 3) && outside == 0,
        json!({"size":[w,h],"guards":protected,"guard_peak_u8":peaks,"alpha_changes":alpha,"max_u8":peak,
            "changed_ge3":changed,"outside_ge3":outside,"first_x_y_delta_limb_occluder":first_spills,"board":proof}),
    )?;
    if !veins.is_empty() {
        qa::record(
            out,
            &format!("{id}.strength"),
            "手背和前臂两档响应",
            active.iter().all(|&n| n >= 20) && energy.iter().all(|[a, b]| *a > 0 && b > a),
            json!({"target":veins,"changed_ge3":active,"sum_max_abs_50_100":energy,
                "diagnosis":if active.contains(&0) {"标记手部无可见变化，需检查手腕取框、人物分区和模型输出"}else{""}}),
        )?;
    } else {
        let mut visible = 0usize;
        for y in 0..h {
            for x in 0..w {
                visible +=
                    usize::from(limb((2 * x + 1) * pw / (2 * w), (2 * y + 1) * ph / (2 * h)) >= 13);
            }
        }
        qa::record(
            out,
            &format!("{id}.quiet"),
            "平滑皮肤和佩饰样本的局部误改率",
            visible > 0 && changed * 1000 <= 15 * visible,
            json!({"hand_forearm_support":visible,"changed_ge3":changed,"fp_pct":100.*changed as f64/visible.max(1) as f64}),
        )?;
    }
    if matches!(id, "hand_veins_01" | "hand_veins_21" | "DSC08947") {
        orientations(out, id, &mut session, &base, &full)?;
    }
    if id == "DSC08947" {
        native(
            out,
            &mut session,
            analysis.source_width,
            analysis.source_height,
        )?;
    }
    if matches!(id, "hand_veins_01" | "hand_veins_48") {
        let native = qa::preview(
            &mut session,
            &recipe(100.),
            analysis.source_width.max(analysis.source_height),
        )?;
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
            "原尺寸预览和 PNG 导出逐像素一致",
            native == png && native.dimensions() == (analysis.source_width, analysis.source_height),
            json!({"preview":native.dimensions(),"export":png.dimensions(),"different_pixels":native.pixels().zip(png.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hand_veins() -> Result<()> {
    qa::run("hand_veins", |out| {
        for sample in [
            Scene {
                id: "hand_veins_01",
                veins: &[
                    [105, 772, 242, 862],
                    [350, 784, 598, 902],
                    [166, 721, 252, 770],
                ],
                protected: &[
                    [0, 0, 1000, 600],
                    [300, 650, 510, 760],
                    [0, 940, 1000, 1000],
                ],
            },
            Scene {
                id: "hand_veins_12",
                veins: &[[205, 534, 381, 765], [578, 525, 729, 734]],
                protected: &[
                    [0, 0, 1000, 350],
                    [474, 410, 519, 583],
                    [457, 417, 504, 573],
                    [440, 710, 555, 1000],
                ],
            },
            Scene {
                id: "hand_veins_21",
                veins: &[[314, 284, 479, 554], [563, 297, 710, 535]],
                protected: &[[0, 0, 1000, 135], [422, 553, 565, 1000], [0, 0, 175, 400]],
            },
            Scene {
                id: "hand_veins_41",
                veins: &[],
                protected: &[[0, 0, 1000, 651], [322, 572, 703, 740]],
            },
            Scene {
                // The largest peak and the largest changed area among
                // the ten labeled negatives occur on different portraits.
                id: "hand_veins_46",
                veins: &[],
                protected: &[[0, 0, 1000, 650], [0, 940, 1000, 1000]],
            },
            Scene {
                id: "hand_veins_47",
                veins: &[],
                protected: &[[0, 0, 1000, 640], [0, 972, 1000, 1000]],
            },
            Scene {
                id: "hand_veins_48",
                veins: &[],
                protected: &[
                    [0, 0, 1000, 377],
                    [385, 686, 505, 809],
                    [209, 844, 295, 918],
                    [472, 718, 620, 818],
                    [217, 805, 369, 894],
                ],
            },
            Scene {
                id: "hand_veins_49",
                veins: &[],
                protected: &[
                    [0, 0, 1000, 498],
                    [546, 656, 579, 723],
                    [780, 660, 905, 951],
                ],
            },
            Scene {
                id: "DSC08947",
                veins: &[[461, 779, 592, 874]],
                protected: &[
                    [0, 0, 444, 349],
                    [384, 262, 507, 327],
                    [0, 410, 1000, 681],
                    [634, 310, 733, 368],
                    [0, 889, 1000, 1000],
                ],
            },
            Scene {
                id: "DSC07328",
                veins: &[[864, 469, 948, 540]],
                protected: &[
                    [0, 0, 1000, 359],
                    [0, 704, 1000, 1000],
                    [372, 406, 546, 597],
                ],
            },
            Scene {
                id: "DSC07526",
                veins: &[[349, 437, 464, 543]],
                protected: &[
                    [0, 0, 1000, 375],
                    [570, 393, 968, 602],
                    [0, 711, 1000, 1000],
                ],
            },
            Scene {
                id: "DSC02694",
                veins: &[],
                protected: &[
                    [0, 0, 1000, 283],
                    [312, 361, 388, 418],
                    [758, 434, 981, 522],
                    [714, 350, 900, 450],
                    [500, 245, 643, 348],
                    [0, 705, 1000, 1000],
                ],
            },
        ] {
            scene(out, sample)?;
        }
        Ok(())
    })
}
