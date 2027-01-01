//! Joint garment correction. Protection rectangles are in source thousandths.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, RgbaImage};
use pm_render_contract::semantics::{FineSemantic as Fine, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1536;

fn bands(top: [f32; 3], bottom: [f32; 3]) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_clothes_v2 = Some([top[0], top[1], top[2], bottom[0], bottom[1], bottom[2]]);
    r
}

fn linked(c: f32, d: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_clothes_coarse = c;
    r.params.retouch_clothes_detail = d;
    r
}

fn compare(
    out: &Path,
    id: &str,
    s: &Session,
    base: &RgbaImage,
    full: &RgbaImage,
    guards: &[[u32; 4]],
) -> Result<()> {
    let a = s.analysis_snapshot().context("首次衣服去褶未加载分析")?;
    let bank = a.bank().context("缺少人体分割")?;
    let (w, h) = base.dimensions();
    ensure!(full.dimensions() == (w, h), "衣服去褶改变了画幅");
    let mut spill = [0u32; 5];
    let mut guard_peak = vec![0u8; guards.len()];
    let mut guard_maxima = vec![None; guards.len()];
    let mut changed = 0;
    let mut peak = 0u8;
    let mut diff = RgbaImage::new(w, h);
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let d = [0, 1, 2].map(|k| p[k].abs_diff(q[k]));
        let [r, g, b] = d.map(|v| v.saturating_mul(8));
        diff[(x, y)] = image::Rgba([r, g, b, 255]);
        spill[0] += u32::from(p[3] != q[3]);
        let m = d.into_iter().max().unwrap();
        if m == 0 {
            continue;
        }
        peak = peak.max(m);
        changed += usize::from(m >= 3);
        let u = (2 * x + 1) * a.proxy_width / (2 * w);
        let v = (2 * y + 1) * a.proxy_height / (2 * h);
        let i = (v * a.proxy_width + u) as usize;
        for (n, &[l, t, r, b]) in guards.iter().enumerate() {
            if m > guard_peak[n]
                && (l * w..r * w).contains(&(1000 * x))
                && (t * h..b * h).contains(&(1000 * y))
            {
                guard_peak[n] = m;
                guard_maxima[n] = Some(json!({"xy":[x,y], "off":p.0, "on":q.0}));
            }
        }
        let at = |part: Sem| (0..bank.slots()).any(|slot| bank.slot(i, slot)[part as usize] >= 51);
        let fine = |part, cutoff| {
            a.fine_masks
                .iter()
                .flatten()
                .any(|f| f.sample(u, v, part) >= cutoff)
        };
        spill[1] += u32::from(!fine(Fine::UpperCloth, 31) && !fine(Fine::LowerCloth, 31));
        spill[2] += u32::from(
            [
                Sem::AllSkin,
                Sem::BodySkin,
                Sem::NeckSkin,
                Sem::AllFace,
                Sem::Hair,
            ]
            .into_iter()
            .any(at),
        );
        spill[3] += u32::from(
            [
                Fine::LeftHand,
                Fine::RightHand,
                Fine::LeftLowArm,
                Fine::RightLowArm,
                Fine::EyeGlasses,
            ]
            .into_iter()
            .any(|part| fine(part, 51)),
        );
        spill[4] += u32::from(a.hat_mask.as_ref().is_some_and(|hat| hat[i] >= 128));
    }
    let board = format!("{id}_0_100_x8.png");
    let mut row = RgbaImage::new(3 * w, h);
    for (i, im) in [base, full, &diff].into_iter().enumerate() {
        imageops::replace(&mut row, im, i as i64 * i64::from(w), 0);
    }
    row.save(out.join(&board))?;
    qa::record(
        out,
        &format!("clothes.{id}.protection"),
        "衣物有响应，皮肤、人脸、头发、手、帽子及背景受保护",
        changed >= 100 && spill == [0; 5] && guard_peak.iter().all(|&v| v == 0),
        json!({"size":[w,h],"slots":bank.slots(),"changed_ge3":changed,"peak":peak,"guards":guards,"guard_peak":guard_peak,
            "alpha_outside_skin_limbsOrGlasses_hat":spill,"board":board,"unexpected_guard_maxima":guard_maxima,
            "faces":a.context.faces.len(),"source_size":[a.source_width,a.source_height],
            "diagnosis":if changed<100 {"衣物有效像素不足，检查分割和双阶段模型响应"} else {""}}),
    )
}

// Four-neighbour contrast in the fabric interior, measured on the original bytes.
fn contrast(im: &RgbaImage, x: u32, y: u32, d: u32) -> u64 {
    let neighbors = [(x - d, y), (x + d, y), (x, y - d), (x, y + d)];
    (0..3)
        .map(|c| {
            let sum = neighbors
                .iter()
                .map(|&xy| i32::from(im[xy][c]))
                .sum::<i32>();
            u64::from((4 * i32::from(im[(x, y)][c]) - sum).unsigned_abs())
        })
        .sum()
}

fn monochrome(out: &Path, source: &RgbaImage) -> Result<()> {
    let path = out.join("gray.png");
    imageops::grayscale(source).save(&path)?;
    let mut s = qa::session(&path)?;
    let full = qa::preview(&mut s, &linked(100., 100.), EDGE)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let mut peak = [0u8; 2];
    let mut tinted = [0usize; 2];
    for (i, image) in [&base, &full].into_iter().enumerate() {
        for p in image.pixels() {
            let span = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            peak[i] = peak[i].max(span);
            tinted[i] += usize::from(span > 0);
        }
    }
    let changed = base
        .pixels()
        .zip(full.pixels())
        .filter(|(p, q)| p != q)
        .count();
    qa::record(
        out,
        "clothes.gray",
        "灰度衣物去褶不引入彩边",
        changed >= 100 && peak == [0; 2],
        json!({"changed":changed, "channel_range_max":peak, "non_gray":tinted}),
    )?;
    Ok(())
}

fn select_person(s: &mut Session, out: &Path, base: &RgbaImage, both: &RgbaImage) -> Result<()> {
    let analysis = s.analysis_snapshot().context("缺少双人人物分析")?;
    let faces = &analysis.context.faces;
    ensure!(
        faces.len() == 2,
        "DSC05710 应检出两张人脸，实际为 {}",
        faces.len()
    );
    let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
    for selected in 0..2 {
        let mut r = linked(100., 100.);
        r.params.active_face = selected as f32;
        let one = qa::preview(s, &r, 1200)?;
        ensure!(one.dimensions() == base.dimensions());
        let (mut changed, mut other, mut mismatch) = (0usize, 0usize, 0usize);
        for (x, y, p) in base.enumerate_pixels() {
            // Disjoint garment interiors, excluding the overlapping hands in the middle.
            let side = if 100 * x < 42 * base.width() {
                left
            } else if 100 * x > 60 * base.width() {
                1 - left
            } else {
                continue;
            };
            let q = one[(x, y)];
            if selected == side {
                changed += usize::from((0..3).any(|c| p[c].abs_diff(q[c]) >= 3));
                mismatch += usize::from(q != both[(x, y)]);
            } else {
                other += usize::from(*p != q);
            }
        }
        qa::record(
            out,
            &format!("clothes.person.{selected}"),
            "单选保持所选人物的去褶效果，另一人不变",
            changed >= 100 && other == 0 && mismatch == 0,
            json!({"left_index":left,"changed_ge3":changed,"other_changed":other,"differs_from_both":mismatch}),
        )?;
    }
    Ok(())
}

fn orientation(
    s: &mut Session,
    out: &Path,
    base: &RgbaImage,
    mixed: &Recipe,
    reference: &RgbaImage,
) -> Result<()> {
    for (turn, flip) in [
        (1, false),
        (0, true),
        (1, true),
        (2, false),
        (3, false),
        (2, true),
        (3, true),
    ] {
        let mut render = |mut recipe: Recipe| -> Result<_> {
            recipe.params.crop.quarter_turns = turn;
            recipe.params.crop.flip_h = flip;
            let mut frame = qa::preview(s, &recipe, EDGE)?;
            if flip {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            Ok(match turn {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            })
        };
        let (off, on) = (render(Recipe::default())?, render(mixed.clone())?);
        ensure!(off.dimensions() == base.dimensions() && on.dimensions() == base.dimensions());
        let (mut xx, mut yy, mut xy, mut peak) = (0., 0., 0., 0f64);
        for (((&p, &q), &r), &t) in base
            .iter()
            .zip(reference.iter())
            .zip(off.iter())
            .zip(on.iter())
        {
            let x = f64::from(q) - f64::from(p);
            let y = f64::from(t) - f64::from(r);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            peak = peak.max((x - y).abs());
        }
        let cos = xy / (xx * yy).sqrt().max(1.);
        let ratio = (yy / xx.max(1.)).sqrt();
        qa::record(
            out,
            &format!("clothes.turn{turn}.flip{flip}"),
            "上下装异档旋转镜像后残差对齐",
            cos >= 0.99 && (0.95..=1.05).contains(&ratio) && peak <= 1.,
            json!({"cos":cos,"ratio":ratio,"peak_error_u8":peak,"same_base":off==*base}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn clothes() -> Result<()> {
    qa::run("clothes", |out| {
        let path = qa::suites().join("clothes_wrinkle_50/images/clothes_wrinkle_22.png");
        let mut s = qa::session(&path)?;
        let cold = s.analysis_snapshot().is_none();
        let all = [100.; 3];
        let full = qa::preview(&mut s, &bands(all, all), EDGE)?;
        let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        ensure!(base.dimensions() == (1024, 1536));
        compare(
            out,
            "shirt",
            &s,
            &base,
            &full,
            &[
                [0, 0, 1000, 240],
                [0, 240, 130, 1000],
                [882, 240, 1000, 1000],
                [207, 685, 247, 880],
                [765, 680, 804, 886],
            ],
        )?;
        let half = qa::preview(&mut s, &bands([50., 100., 100.], [50., 100., 100.]), EDGE)?;
        let coarse = qa::preview(&mut s, &linked(100., 0.), EDGE)?;
        let detail = qa::preview(&mut s, &linked(0., 100.), EDGE)?;
        let mut residual = [0i32; 2];
        for ((((&p, &q), &m), &c), &d) in base
            .iter()
            .zip(full.iter())
            .zip(half.iter())
            .zip(coarse.iter())
            .zip(detail.iter())
        {
            let [p, q, m, c, d] = [p, q, m, c, d].map(i32::from);
            if [p, q, m, c, d].iter().all(|v| (1..255).contains(v)) {
                residual[0] = residual[0].max((2 * m - p - q).abs());
                residual[1] = residual[1].max((c + d - p - q).abs());
            }
        }
        let replay = qa::preview(&mut s, &linked(100., 100.), EDGE)?;
        let reset = qa::preview(&mut s, &bands([0., 100., 100.], [0., 100., 100.]), EDGE)?;
        qa::record(
            out,
            "clothes.bands",
            "首次生效、粗细分频叠加、半档线性、旧版联动与归零",
            cold && replay == full && reset == base && residual[0] <= 2 && residual[1] <= 1,
            json!({"cold":cold,"same_full":replay==full,"zero":reset==base,"max_unclipped_2half_error":residual[0],"max_unclipped_band_error":residual[1]}),
        )?;
        let none = [0., 100., 100.];
        for (id, band) in [("coarse", [100., 100., 0.]), ("detail", [100., 0., 100.])] {
            let top = qa::preview(&mut s, &bands(band, none), EDGE)?;
            let bottom = qa::preview(&mut s, &bands(none, band), EDGE)?;
            // Avoid the transition at the belt. Both garment cores contain visible folds.
            let mut active = [[0usize; 2]; 2];
            let mut leak = [0usize; 2];
            let mut contrast_sum = [[0u64; 2]; 2];
            let radius = if id == "coarse" { 16 } else { 3 };
            for (x, y, p) in base.enumerate_pixels() {
                let zone = if (585..995).contains(&y) && (333..684).contains(&x) {
                    0
                } else if (1160..1490).contains(&y) && (334..680).contains(&x) {
                    1
                } else {
                    continue;
                };
                for (i, im) in [&top, &bottom].iter().enumerate() {
                    let m = (0..3).map(|k| p[k].abs_diff(im[(x, y)][k])).max().unwrap();
                    active[i][zone] += usize::from(m >= 3);
                    leak[i] += usize::from(i != zone && m != 0);
                    if i == zone {
                        contrast_sum[i][0] += contrast(&base, x, y, radius);
                        contrast_sum[i][1] += contrast(im, x, y, radius);
                    }
                }
            }
            let ratios = contrast_sum.map(|[a, b]| b as f64 / a.max(1) as f64);
            qa::record(
                out,
                &format!("clothes.{id}.region"),
                "单独调上下装时目标衣物生效，对侧保持原样",
                active[0][0] >= 100
                    && active[1][1] >= 100
                    && leak == [0; 2]
                    && ratios.iter().all(|&r| r > 0. && r < 1.),
                json!({"active_ge3_by_slider_and_zone":active,"other_zone_changed":leak,"contrast_radius":radius,"contrast_ratio":ratios}),
            )?;
        }
        let mixed = bands([100., 100., 15.], [80., 35., 90.]);
        let mixed_frame = qa::preview(&mut s, &mixed, EDGE)?;
        let mut legacy = Recipe::default();
        legacy.params.retouch_clothes_top_coarse = 100.;
        legacy.params.retouch_clothes_top_detail = 15.;
        legacy.params.retouch_clothes_bottom_coarse = 28.;
        legacy.params.retouch_clothes_bottom_detail = 72.;
        let effective = qa::preview(&mut s, &legacy, EDGE)?;
        qa::record(
            out,
            "clothes.regional_gain",
            "上下装分别按主强度乘以粗细档位",
            effective == mixed_frame,
            json!({"legacy":[100,15,28,72],"v2":[100,100,15,80,35,90]}),
        )?;
        let path = out.join("export.png");
        s.export(
            &mixed,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let png = image::open(path)?.to_rgba8();
        let region = s.render_region(&mixed, 247, 511, 521, 763, false)?;
        let zoom = RgbaImage::from_raw(region.pixel_width, region.pixel_height, region.rgba)
            .context("局部预览缺少像素")?;
        let reference = imageops::crop_imm(&png, 247, 511, 521, 763).to_image();
        qa::record(
            out,
            "clothes.export",
            "上下装异档全尺寸预览与 PNG 导出一致",
            png == mixed_frame && png != base && zoom == reference,
            json!({"size":png.dimensions(),"different":png.pixels().zip(mixed_frame.pixels()).filter(|(a,b)|a!=b).count(),
                   "zoom_xywh":[247,511,521,763],"zoom_matches":zoom==reference}),
        )?;
        orientation(&mut s, out, &base, &mixed, &mixed_frame)?;
        drop(s);
        monochrome(out, &base)?;
        let mut s = qa::session(&qa::photo("DSC05710.jpg")?)?;
        let full = qa::preview(&mut s, &linked(100., 100.), 1200)?;
        let base = qa::preview(&mut s, &Recipe::default(), 1200)?;
        compare(
            out,
            "DSC05710",
            &s,
            &base,
            &full,
            &[
                [0, 0, 1000, 208],
                [243, 320, 354, 390],
                [610, 320, 694, 385],
                [525, 550, 542, 568],
                [161, 545, 185, 555],
                [463, 598, 485, 608],
            ],
        )?;
        select_person(&mut s, out, &base, &full)?;
        drop(s);
        let mut s = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        let full = qa::preview(&mut s, &linked(100., 100.), EDGE)?;
        qa::record(
            out,
            "clothes.no_person",
            "无人物时保持原图",
            full == base,
            json!({"size":base.dimensions(),"unchanged":base==full}),
        )?;
        Ok(())
    })
}
