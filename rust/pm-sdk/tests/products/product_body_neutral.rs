//! Body neutral gray. Fixed annotations are in the 1200 px camera previews.
//! Use the dual portrait as a native-size PNG for exact orientation and export checks.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1200;

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_body_neutral_gray = amount;
    r
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

// Sample the bare skin inside each arm and leg, away from garment edges.
// A constant exposure shift would leave this standard deviation unchanged.
fn luma_spread(im: &RgbaImage, [l, t, r, b]: Rect) -> f64 {
    let (mut sum, mut squares) = (0., 0.);
    for y in t..b {
        for x in l..r {
            let [r, g, b, _] = im[(x, y)].0.map(f64::from);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            sum += luma;
            squares += luma * luma;
        }
    }
    let n = f64::from((r - l) * (b - t));
    (squares / n - (sum / n).powi(2)).max(0.).sqrt()
}

fn board(out: &Path, name: &str, frames: [&RgbaImage; 3]) -> Result<()> {
    let (w, h) = frames[0].dimensions();
    RgbImage::from_fn(4 * w, h, |x, y| {
        let k = (x / w) as usize;
        let p = (x % w, y);
        Rgb([0, 1, 2].map(|c| {
            if k < 3 {
                frames[k][p][c]
            } else {
                frames[0][p][c].abs_diff(frames[2][p][c]).saturating_mul(8)
            }
        }))
    })
    .save(out.join(format!("{name}_0_50_100_x8.png")))?;
    Ok(())
}

// Compare signed corrections rather than raw images, each against its own zero setting.
fn response(
    base: &RgbaImage,
    full: &RgbaImage,
    zero: &RgbaImage,
    on: &RgbaImage,
) -> (f64, f64, i16) {
    let (mut xx, mut xy, mut yy, mut peak) = (0., 0., 0., 0i16);
    for ((a, b), (c, d)) in base
        .as_raw()
        .iter()
        .zip(full.as_raw())
        .zip(zero.as_raw().iter().zip(on.as_raw()))
    {
        let x = i16::from(*b) - i16::from(*a);
        let y = i16::from(*d) - i16::from(*c);
        xx += f64::from(x).powi(2);
        xy += f64::from(x) * f64::from(y);
        yy += f64::from(y).powi(2);
        peak = peak.max((x - y).abs());
    }
    (
        (yy / xx.max(1.)).sqrt(),
        xy / (xx * yy).sqrt().max(1.),
        peak,
    )
}

fn orientations(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    for (id, turns, flip, vertical) in [
        ("rotate90", 1, false, false),
        ("rotate180", 2, false, false),
        ("rotate270", 3, false, false),
        ("flip_h", 0, true, false),
        ("flip_v", 0, false, true),
        ("transpose", 1, true, false),
        ("transverse", 3, true, false),
    ] {
        let mut render = |amount| -> Result<_> {
            let mut r = recipe(amount);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = flip;
            r.params.crop.flip_v = vertical;
            let mut frame = qa::preview(s, &r, EDGE)?;
            if flip {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if vertical {
                imageops::flip_vertical_in_place(&mut frame);
            }
            Ok(match turns {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            })
        };
        let zero = render(0.)?;
        let on = render(100.)?;
        ensure!(
            base.dimensions() == on.dimensions() && base.dimensions() == zero.dimensions(),
            "{id} 还原方向后尺寸有误"
        );
        let (ratio, cos, peak) = response(base, full, &zero, &on);
        qa::record(
            out,
            id,
            "还原画布后身体中性灰位置、方向与幅度一致",
            &zero == base && peak <= 1 && cos >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"neutral_equal":&zero==base,"ratio":ratio,"cos":cos,"max_error_u8":peak}),
        )?;
    }
    Ok(())
}

fn portrait(out: &Path, id: &str, targets: &[Rect], guards: &[Rect], native: bool) -> Result<()> {
    let source = qa::photo(&format!("{id}.jpg"))?;
    let mut s = if native {
        let png = out.join(format!("{id}.png"));
        image::open(source)?
            .resize(EDGE, EDGE, imageops::FilterType::Triangle)
            .to_rgb8()
            .save(&png)?;
        qa::session(&png)?
    } else {
        qa::session(&source)?
    };
    let cold = s.analysis_snapshot().is_none();
    if native {
        // The first active values can round to zero at display precision.
        let at = s.prepare_render_analysis_job(&recipe(1.), false)?.is_some();
        let above = s
            .prepare_render_analysis_job(&recipe(1.001), false)?
            .is_some();
        qa::record(
            out,
            "activation",
            "强度超过 1% 才调度首次人像分析",
            !at && above && s.analysis_snapshot().is_none(),
            json!({"requested_1":at,"requested_1_001":above}),
        )?;
    }
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s
        .analysis_snapshot()
        .context("身体中性灰首次编辑缺少画面分析")?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let one = qa::preview(&mut s, &recipe(1.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let replay = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
    ensure!(
        [&full, &half, &one, &replay, &reset]
            .iter()
            .all(|f| f.dimensions() == base.dimensions()),
        "{id} 非预期画幅变化"
    );
    let (w, h) = base.dimensions();
    let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
    let bank = analysis.bank().context("身体中性灰缺少人物分区")?;
    ensure!(
        targets
            .iter()
            .chain(guards)
            .all(|&[l, t, r, b]| l < r && t < b && r <= w && b <= h),
        "{id} 标注超出画幅"
    );
    let mut peaks = vec![0u8; guards.len()];
    let mut stats = vec![[0u32; 3]; targets.len()];
    let mut energy = vec![[0u64; 2]; targets.len()];
    let mut alpha = 0;
    let mut changed = 0;
    let mut peak = 0;
    let mut one_changed = 0;
    let mut spill = [0usize; 4];
    let mut spill_peaks = [0u8; 4];
    let mut hand_pixels = 0usize;
    let mut hand_peak = 0;
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let m = half[(x, y)];
        one_changed += usize::from(one[(x, y)] != *p);
        alpha += usize::from(m[3] != p[3] || q[3] != p[3]);
        if q == *p && m == *p {
            continue;
        }
        changed += 1;
        let [mid, max] = [m, q].map(|b| (0..3).map(|c| p[c].abs_diff(b[c])).max().unwrap());
        let [px, py] =
            [(x, w, pw), (y, h, ph)].map(|(v, size, proxy)| (2 * v + 1) * proxy / (2 * size));
        let index = (py * pw + px) as usize;
        let mask = |sem: Sem| {
            (0..bank.slots())
                .map(|slot| bank.slot(index, slot)[sem as usize])
                .max()
                .unwrap_or(0)
        };
        let delta = mid.max(max);
        for (k, protected) in [
            mask(Sem::BodySkin) == 0,
            mask(Sem::AllFace) >= 204,
            mask(Sem::Hair) >= 204,
            mask(Sem::Clothes) >= 204,
        ]
        .into_iter()
        .enumerate()
        {
            if protected {
                spill[k] += usize::from(delta >= 3);
                spill_peaks[k] = spill_peaks[k].max(delta);
            }
        }
        // The body skin domain includes palms and fingers. Track them separately
        // from gloves, bracelets and other protected objects.
        if analysis.fine_masks.iter().flatten().any(|f| {
            [FineSemantic::LeftHand, FineSemantic::RightHand]
                .into_iter()
                .any(|k| f.sample(px, py, k) >= 128)
        }) {
            hand_pixels += 1;
            hand_peak = hand_peak.max(delta);
        }
        peak = peak.max(max);
        for (i, &r) in guards.iter().enumerate() {
            if inside(r, x, y) {
                peaks[i] = peaks[i].max(mid).max(max);
            }
        }
        let dy = [299, 587, 114]
            .iter()
            .enumerate()
            .map(|(c, k)| k * (i32::from(q[c]) - i32::from(p[c])))
            .sum::<i32>();
        for (i, &r) in targets.iter().enumerate() {
            if inside(r, x, y) {
                stats[i][0] += u32::from(max >= 3);
                stats[i][1] += u32::from(dy >= 1000);
                stats[i][2] += u32::from(dy <= -1000);
                energy[i][0] += u64::from(mid);
                energy[i][1] += u64::from(max);
            }
        }
    }
    board(out, id, [&base, &half, &full])?;
    qa::record(
        out,
        &format!("{id}.protection"),
        "五官、头发、衣物、饰品与背景保护",
        alpha == 0 && peaks.iter().all(|&p| p == 0) && spill == [0; 4],
        json!({"guards":guards,"guard_peaks":peaks,"alpha_changed":alpha,"peak":peak,"changed":changed,"size":[w,h],
            "outside_body_face_hair_clothes_ge3":spill,"outside_peaks":spill_peaks,
            "hand_changes":hand_pixels,"hand_peak":hand_peak,"proxy":[pw,ph]}),
    )?;
    qa::record(
        out,
        &format!("{id}.threshold"),
        "1% 启用边界精确直通",
        one_changed == 0,
        json!({"changed":one_changed}),
    )?;
    qa::record(
        out,
        &format!("{id}.reset"),
        "满档重放与清零逐像素还原",
        full == replay && base == reset,
        json!({"same_100":full==replay,"same_0":base==reset}),
    )?;
    if !targets.is_empty() {
        let (ratio, cos, _) = response(&base, &full, &base, &half);
        let patches: &[Rect] = if native {
            &[
                [133, 503, 161, 577],
                [636, 500, 663, 589],
                [237, 798, 271, 862],
            ]
        } else {
            &[[588, 491, 664, 531], [329, 748, 358, 793]]
        };
        let spreads: Vec<_> = patches
            .iter()
            .map(|&r| [&base, &half, &full].map(|im| luma_spread(im, r)))
            .collect();
        qa::record(
            out,
            &format!("{id}.flatness"),
            "裸肤局部亮度标准差随强度递减",
            spreads.iter().all(|[a, b, c]| a > b && b > c),
            json!({"patches":patches, "luma_std_0_50_100":spreads}),
        )?;
        qa::record(
            out,
            &format!("{id}.strength"),
            "首次编辑身体皮肤局部提亮和压暗，半档与满档同向",
            cold && (0.45..=0.55).contains(&ratio)
                && cos >= 0.9
                && stats
                    .iter()
                    .all(|&[ge3, light, dark]| ge3 >= 20 && light >= 20 && dark >= 20)
                && energy.iter().all(|[m, q]| *m > 0 && q > m),
            json!({"cold":cold,"faces":analysis.context.faces.len(),"targets":targets,"ge3_light_dark":stats,"energy_50_100":energy,"ratio":ratio,"cos":cos,
          "diagnosis":if stats.iter().any(|s|s[0]<20) {"身体皮肤明显变化不足，复核解析覆盖与明暗纹理"} else {""}}),
        )?;
    }
    if native {
        ensure!(analysis.context.faces.len() == 2, "双人照未识别到两人");
        for (i, face) in analysis.context.faces.iter().enumerate() {
            let mut edit = recipe(100.);
            edit.params.active_face = i as f32;
            let single = qa::preview(&mut s, &edit, EDGE)?;
            ensure!(single.dimensions() == (w, h), "单人切换改变画幅");
            let side = usize::from(face.bbox[0] + face.bbox[2] > analysis.source_width as f32);
            let mut delta = [0usize; 2];
            for (x, y, p) in base.enumerate_pixels() {
                if *p != single[(x, y)] {
                    for (j, &r) in targets[..2].iter().enumerate() {
                        delta[j] += usize::from(inside(r, x, y));
                    }
                }
            }
            qa::record(
                out,
                &format!("{id}.owner.{i}"),
                "切换人物后只修饰选中者的手臂",
                delta[side] >= 20 && delta[1 - side] == 0,
                json!({"selected_side":side,"left_right_arm_changes":delta}),
            )?;
        }
        orientations(out, &mut s, &base, &full)?;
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
        let actual = image::open(path)?.to_rgba8();
        qa::record(
            out,
            &format!("{id}.export"),
            "同尺寸预览与 PNG 导出一致",
            full == actual,
            json!({"preview":full.dimensions(),"export":actual.dimensions(),"changed":actual.pixels().zip(full.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
        // This nonzero-origin viewport crosses both people and the boundary
        // between the left subject's hand, leg and the right subject's gown.
        let [x, y, rw, rh] = [236, 655, 324, 213];
        let region = s.render_region(&recipe(100.), x, y, rw, rh, false)?;
        let expected = imageops::crop_imm(&actual, x, y, rw, rh).to_image();
        qa::record(
            out,
            &format!("{id}.region"),
            "跨人物局部预览与导出裁片逐像素一致",
            (
                region.origin_x,
                region.origin_y,
                region.pixel_width,
                region.pixel_height,
            ) == (x, y, rw, rh)
                && &region.rgba == expected.as_raw(),
            json!({"xywh":[x,y,rw,rh],"changed_channels":region.rgba.iter().zip(expected.as_raw()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

// The standard SDK sweep renders two dedicated outliers. Complete that list
// and the five camera outliers here. Coordinates are fractions of the source
// in thousandths. The camera crops can be clothed or show only a small hand.
fn outlier(out: &Path, id: &str, guards: &[Rect], target: Option<Rect>) -> Result<()> {
    let input = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("body_neutral_gray_50/images/{id}.png"))
    };
    let mut s = qa::session(&input)?;
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(full.dimensions() == (w, h), "{id} 离群样片画幅不一致");
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let guards: Vec<_> = guards.iter().copied().map(scale).collect();
    let target = target.map(scale);
    let mut peaks = vec![0u8; guards.len()];
    let (mut peak, mut active, mut alpha, mut inside_target) = (0, 0, 0, 0);
    let mut board = RgbImage::new(w * 3, h);
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let delta = [0, 1, 2].map(|k| p[k].abs_diff(q[k]));
        board[(x, y)] = Rgb([p[0], p[1], p[2]]);
        board[(x + w, y)] = Rgb([q[0], q[1], q[2]]);
        board[(x + 2 * w, y)] = Rgb(delta.map(|v| v.saturating_mul(8)));
        if *p == q {
            continue;
        }
        let d = delta.into_iter().max().unwrap();
        for (k, &rect) in guards.iter().enumerate() {
            if inside(rect, x, y) {
                peaks[k] = peaks[k].max(d);
            }
        }
        peak = peak.max(d);
        alpha += usize::from(p[3] != q[3]);
        active += usize::from(d >= 3);
        inside_target += usize::from(d >= 3 && target.is_some_and(|rect| inside(rect, x, y)));
    }
    let proof = format!("{id}_0_100_x8.png");
    board.save(out.join(&proof))?;
    qa::record(
        out,
        &format!("outlier.{id}"),
        "离群实拍及专项图的皮肤响应和服饰背景保护",
        alpha == 0 && peaks.iter().all(|&v| v < 3) && (target.is_none() || inside_target >= 20),
        json!({"guards":guards,"guard_peaks":peaks,"alpha":alpha,"peak":peak,"ge3":active,"target":target,"target_ge3":inside_target,"board":proof}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn body_neutral() -> Result<()> {
    qa::run("body_neutral", |out| {
        portrait(
            out,
            "383A0158",
            &[
                [112, 485, 165, 584],
                [622, 483, 664, 618],
                [183, 795, 272, 920],
            ],
            &[
                [0, 0, 800, 212],
                [171, 290, 278, 410],
                [458, 281, 556, 398],
                [220, 530, 277, 634],
                [458, 540, 595, 622],
                [361, 760, 799, 1199],
                [266, 440, 302, 518],
                // Pearl rows, bracelet stones, red glove and shoe strap.
                [197, 435, 209, 445],
                [220, 456, 255, 469],
                [597, 658, 602, 661],
                [607, 672, 612, 677],
                [229, 673, 272, 713],
                [169, 1095, 174, 1101],
            ],
            true,
        )?;
        portrait(
            out,
            "DSC08947",
            &[[578, 439, 695, 545], [285, 673, 398, 853]],
            &[
                [0, 0, 800, 209],
                [291, 312, 389, 434],
                [375, 532, 451, 723],
                [247, 419, 277, 500],
                [372, 879, 405, 906],
                [544, 804, 800, 1200],
            ],
            false,
        )?;
        // Two hands emerge from wide sleeves. Check the painted face, stage,
        // dress, cuffs and headdress independently of exposed skin.
        portrait(
            out,
            "DSC00173",
            &[],
            &[
                [0, 0, 800, 397],
                [352, 397, 489, 443],
                [0, 397, 281, 800],
                [325, 397, 350, 461],
                [0, 502, 700, 1200],
                [700, 733, 800, 1200],
            ],
            false,
        )?;
        portrait(out, "DSC08793", &[], &[[0, 0, 1200, 800]], false)?;
        outlier(
            out,
            "body_neutral_gray_27",
            &[
                [382, 128, 616, 354],
                [481, 643, 619, 940],
                [0, 0, 175, 1000],
            ],
            Some([302, 551, 402, 843]),
        )?;
        outlier(
            out,
            "body_neutral_gray_14",
            &[[390, 55, 603, 316], [485, 575, 536, 880], [0, 0, 200, 467]],
            Some([143, 582, 342, 786]),
        )?;
        outlier(
            out,
            "body_neutral_gray_36",
            &[[0, 0, 1000, 107], [0, 300, 109, 969], [877, 310, 1000, 988]],
            Some([200, 301, 451, 594]),
        )?;
        outlier(
            out,
            "DSC04516",
            &[
                [0, 635, 1000, 1000],
                [395, 240, 515, 349],
                [0, 0, 212, 1000],
            ],
            None,
        )?;
        outlier(
            out,
            "DSC05649",
            &[
                [483, 275, 583, 387],
                [504, 613, 573, 649],
                [0, 626, 170, 933],
            ],
            None,
        )?;
        outlier(
            out,
            "DSC08791",
            &[
                [0, 0, 1000, 367],
                [0, 700, 1000, 1000],
                [471, 317, 527, 361],
            ],
            None,
        )?;
        outlier(
            out,
            "DSC00664",
            &[[0, 0, 1000, 299], [0, 658, 1000, 1000]],
            None,
        )?;
        outlier(
            out,
            "DSC01019",
            &[[0, 0, 1000, 373], [0, 679, 1000, 1000]],
            None,
        )
    })
}
