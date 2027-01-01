//! Hand-neutral edits on exposed skin, with nearby protected objects and overlapping hands.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::FineSemantic::{LeftHand, RightHand};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::{Path, PathBuf};

// Fixed annotations in thousandths of the upright image, independent of the analyzer.
type Rect = [u32; 4];
struct Scene {
    id: &'static str,
    hands: &'static [Rect],
    protected: &'static [Rect],
}

const EDGE: u32 = 960;

fn recipe(value: f32) -> Recipe {
    let mut recipe = Recipe::default();
    recipe.params.retouch_hand_neutral = value;
    recipe
}

fn direction(
    out: &Path,
    id: &str,
    session: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for mirror in [false, true] {
        let mut render = |strength| -> Result<_> {
            let mut r = recipe(strength);
            r.params.crop.quarter_turns = u8::from(!mirror);
            r.params.crop.flip_h = mirror;
            let frame = qa::preview(session, &r, EDGE)?;
            Ok(if mirror {
                imageops::flip_horizontal(&frame)
            } else {
                imageops::rotate270(&frame)
            })
        };
        let neutral = render(0.)?;
        let active = render(100.)?;
        ensure!(
            neutral.dimensions() == base.dimensions() && active.dimensions() == base.dimensions(),
            "{id} 还原画布方向后尺寸不符"
        );
        let (mut x2, mut y2, mut xy, mut peak) = (0_f64, 0_f64, 0_f64, 0_f64);
        for ((&a, &b), (&c, &d)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(neutral.as_raw().iter().zip(active.as_raw()))
        {
            let x = f64::from(b) - f64::from(a);
            let y = f64::from(d) - f64::from(c);
            x2 += x * x;
            y2 += y * y;
            xy += x * y;
            peak = peak.max((x - y).abs());
        }
        let cos = xy / (x2 * y2).sqrt().max(1.);
        let ratio = (y2 / x2.max(1.)).sqrt();
        let name = if mirror { "flip_h" } else { "rotate90" };
        qa::record(
            out,
            &format!("{id}.{name}"),
            "方向还原后手部变化一致",
            peak <= 1. && cos >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"peak_error_u8":peak, "cos":cos, "ratio":ratio, "same_base":neutral == *base}),
        )?;
    }
    Ok(())
}

fn input(id: &str) -> Result<PathBuf> {
    if id.starts_with("DSC") {
        return qa::photo(&format!("{id}.jpg"));
    }
    Ok(qa::suites().join(format!("hand_neutral_50/images/{id}.png")))
}

fn scene(out: &Path, test: Scene) -> Result<()> {
    let id = test.id;
    let mut session = qa::session(&input(id)?)?;
    // No manual analysis. Trigger the first hand edit in a fresh session.
    let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
    let full = qa::preview(&mut session, &recipe(100.), EDGE)?;
    let analysis = session
        .analysis_snapshot()
        .context("首次手部中性灰编辑缺少人物分析")?;
    let half = qa::preview(&mut session, &recipe(50.), EDGE)?;
    let cutoff = qa::preview(&mut session, &recipe(1.), EDGE)?;
    let replay = qa::preview(&mut session, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut session, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&half, &full, &replay, &reset]
            .iter()
            .all(|im| im.dimensions() == (w, h)),
        "{id} 调整手部中性灰时画幅变化"
    );
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let hands: Vec<_> = test.hands.iter().copied().map(scale).collect();
    let protected: Vec<_> = test.protected.iter().copied().map(scale).collect();
    let mut sums = vec![[0u64; 2]; hands.len()];
    let mut hits = vec![0usize; hands.len()];
    let mut peaks = vec![0u8; protected.len()];
    let mut board = RgbImage::new(w * 4, h);
    let mut alpha = 0;
    let mut ge3 = 0;
    let mut outside = 0;
    let mut parsed = 0;
    let masks: Vec<_> = analysis.fine_masks.iter().flatten().collect();
    for (x, y, p) in base.enumerate_pixels() {
        let m = half[(x, y)];
        let q = full[(x, y)];
        for (i, pixel) in [*p, m, q].into_iter().enumerate() {
            board.put_pixel(x + i as u32 * w, y, Rgb([pixel[0], pixel[1], pixel[2]]));
        }
        board.put_pixel(
            x + w * 3,
            y,
            Rgb([0, 1, 2].map(|c| p[c].abs_diff(q[c]).saturating_mul(8))),
        );
        let [d50, d100] = [m, q].map(|a| (0..3).map(|c| p[c].abs_diff(a[c])).max().unwrap());
        alpha += usize::from(p[3] != m[3] || p[3] != q[3]);
        if d100 >= 3 || hands.is_empty() {
            let px = (2 * x + 1) * analysis.proxy_width / (2 * w);
            let py = (2 * y + 1) * analysis.proxy_height / (2 * h);
            let hand = masks.iter().any(|f| {
                f.sample(px, py, LeftHand)
                    .saturating_add(f.sample(px, py, RightHand))
                    >= 128
            });
            if hand && hands.is_empty() {
                parsed += 1;
            }
            if d100 >= 3 {
                ge3 += 1;
                outside += usize::from(!hand);
            }
        }
        let inside = |[l, t, r, b]: Rect| (l..r).contains(&x) && (t..b).contains(&y);
        for (i, &rect) in protected.iter().enumerate() {
            if inside(rect) {
                peaks[i] = peaks[i].max(d50).max(d100);
            }
        }
        for (i, &rect) in hands.iter().enumerate() {
            if inside(rect) {
                sums[i][0] += u64::from(d50);
                sums[i][1] += u64::from(d100);
                hits[i] += usize::from(d100 >= 3);
            }
        }
    }
    let panel = format!("{id}_0_50_100_diff8.png");
    board.save(out.join(&panel))?;
    qa::record(
        out,
        &format!("{id}.protection"),
        "手部中性灰保护脸部、服饰、道具和背景",
        peaks.iter().all(|&v| v == 0) && alpha == 0,
        json!({"size":[w,h],"guard_rects":protected,"guard_peaks_u8":peaks,"alpha_changed":alpha,
               "ge3":ge3,"ge3_off_hand_nearest_proxy":outside,"panel":panel}),
    )?;
    if hands.is_empty() {
        qa::record(
            out,
            &format!("{id}.quiet"),
            "原本平滑的手部不过度处理",
            parsed > 0 && ge3 * 1000 <= parsed * 15,
            json!({"ge3":ge3,"parsed_hand_pixels":parsed, "diagnosis":if parsed==0 {"未识别到手部，无法核验静默区"}else{""}}),
        )?;
    } else {
        qa::record(
            out,
            &format!("{id}.response"),
            "各手部区域半档生效且满档增强",
            hits.iter().all(|&n| n >= 20) && sums.iter().all(|[a, b]| *a > 0 && a < b),
            json!({"hands":hands,"ge3":hits,"energy_50_100":sums, "poses":analysis.context.poses.len(),
                "diagnosis":if hits.iter().any(|&n|n<20) {"目标手部响应不足，检查腕点置信度、遮挡及手背纹理"}else{""}}),
        )?;
    }
    qa::record(
        out,
        &format!("{id}.replay"),
        "手部中性灰满档重放、启用边界和清零还原",
        replay == full && cutoff == base && reset == base,
        json!({"same_100":replay == full,"same_1":cutoff==base,"same_0":reset==base}),
    )?;
    if matches!(id, "hand_neutral_01" | "hand_neutral_21" | "DSC08947") {
        direction(out, id, &mut session, &base, &full)?;
    }
    if matches!(id, "hand_neutral_01" | "hand_neutral_37") {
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
            "手部中性灰原尺寸预览与 PNG 导出一致",
            native == png,
            json!({"preview":native.dimensions(),"export":png.dimensions(),
                "different_pixels":native.pixels().zip(png.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hand_neutral() -> Result<()> {
    qa::run("hand_neutral", |out| {
        // This frame exposed a one-code change at the exact activation boundary.
        let mut session = qa::session(&input("hand_neutral_48")?)?;
        let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
        let boundary = qa::preview(&mut session, &recipe(1.), EDGE)?;
        qa::record(
            out,
            "hand_neutral_48.cutoff",
            "手部中性灰启用边界精确旁路",
            base == boundary,
            json!({"changed_at_1":base.pixels().zip(boundary.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
        drop(session);
        for test in [
            Scene {
                id: "hand_neutral_01",
                hands: &[[90, 830, 227, 926], [320, 852, 485, 913]],
                protected: &[
                    [0, 0, 1000, 775],
                    [610, 775, 1000, 1000],
                    [0, 980, 1000, 1000],
                ],
            },
            Scene {
                id: "hand_neutral_21",
                hands: &[[117, 350, 267, 504], [400, 472, 528, 587]],
                protected: &[
                    [317, 0, 880, 348],
                    [0, 754, 1000, 1000],
                    [655, 348, 1000, 745],
                ],
            },
            // The cup lies directly between the fingers.
            Scene {
                id: "hand_neutral_16",
                hands: &[[274, 582, 409, 666], [536, 586, 717, 664]],
                protected: &[
                    [0, 0, 1000, 470],
                    [444, 518, 511, 581],
                    [0, 793, 1000, 1000],
                ],
            },
            Scene {
                id: "hand_neutral_37",
                hands: &[[480, 620, 690, 740]],
                protected: &[[0, 0, 1000, 545], [0, 555, 344, 1000], [0, 862, 1000, 1000]],
            },
            Scene {
                id: "hand_neutral_41",
                hands: &[],
                protected: &[
                    [0, 0, 1000, 505],
                    [0, 770, 1000, 1000],
                    [478, 620, 548, 727],
                ],
            },
            // Near the eye and the knee, each hand is next to a bright pink cuff.
            Scene {
                id: "DSC08947",
                hands: &[[534, 303, 638, 359], [490, 786, 568, 847]],
                protected: &[
                    [315, 125, 469, 393],
                    [665, 345, 687, 369],
                    [485, 739, 506, 755],
                    [0, 875, 1000, 1000],
                ],
            },
            // Neck, microphone, note card, beaded sleeve and dress.
            Scene {
                id: "DSC01881",
                hands: &[[410, 489, 503, 569], [650, 570, 750, 640]],
                protected: &[
                    [0, 0, 1000, 455],
                    [528, 522, 590, 576],
                    [842, 536, 995, 708],
                    [0, 720, 1000, 1000],
                ],
            },
            // Hand over the forehead. Protect the eye makeup and watch.
            Scene {
                id: "DSC00476",
                hands: &[[721, 63, 824, 162]],
                protected: &[
                    [415, 250, 675, 448],
                    [852, 487, 1000, 536],
                    [0, 573, 1000, 1000],
                ],
            },
        ] {
            scene(out, test)?;
        }
        Ok(())
    })
}
