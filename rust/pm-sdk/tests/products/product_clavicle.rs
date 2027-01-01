//! Clavicle enhancement. All annotated rectangles are in source thousandths.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic as Fine, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1280;

fn recipe(strength: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_clavicle = strength;
    r
}

fn orientation(
    out: &Path,
    s: &mut Session,
    id: &str,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (turns, h, v, name) in [
        (1, false, false, "rotate90"),
        (0, true, false, "flip_h"),
        (3, true, false, "rotate270_flip_h"),
        (0, false, true, "flip_v"),
        (2, false, false, "rotate180"),
        (3, false, false, "rotate270"),
        (1, true, false, "rotate90_flip_h"),
    ] {
        if id.starts_with("DSC") && matches!(name, "rotate180" | "rotate270" | "rotate90_flip_h") {
            continue;
        }
        let mut render = |value| -> Result<_> {
            let mut r = recipe(value);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut img = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut img);
            }
            if v {
                imageops::flip_vertical_in_place(&mut img);
            }
            Ok(match turns {
                1 => imageops::rotate270(&img),
                2 => imageops::rotate180(&img),
                3 => imageops::rotate90(&img),
                _ => img,
            })
        };
        let (a, b) = (render(0.)?, render(100.)?);
        ensure!(
            a.dimensions() == base.dimensions() && b.dimensions() == base.dimensions(),
            "旋转后画幅异常"
        );
        let (mut xx, mut xy, mut yy, mut peak) = (0., 0., 0., 0f64);
        for (((&p, &q), &m), &n) in base.iter().zip(full.iter()).zip(a.iter()).zip(b.iter()) {
            let x = f64::from(q) - f64::from(p);
            let y = f64::from(n) - f64::from(m);
            xx += x * x;
            xy += x * y;
            yy += y * y;
            peak = peak.max((x - y).abs());
        }
        let gain = (yy / xx.max(1.)).sqrt();
        let cos = xy / (xx * yy).sqrt().max(1.);
        qa::record(
            out,
            &format!("{id}.{name}"),
            "旋转翻转后锁骨差分与源方向一致",
            peak <= 1. && cos >= 0.99 && (0.95..=1.05).contains(&gain),
            json!({"gain":gain,"cos":cos,"max_err_u8":peak,"base_equal":a==*base}),
        )?;
    }
    Ok(())
}

fn dedicated(id: &str) -> std::path::PathBuf {
    qa::suites().join(format!("clavicle_enhance_50/images/{id}.png"))
}

fn selection(out: &Path) -> Result<()> {
    let mut pair = RgbImage::new(1024, 640);
    for (i, id) in ["clavicle_enhance_01", "clavicle_enhance_09"]
        .into_iter()
        .enumerate()
    {
        let image = image::open(dedicated(id))?.thumbnail(512, 640).to_rgb8();
        imageops::replace(&mut pair, &image, 512 * i as i64, 0);
    }
    let path = out.join("pair.png");
    pair.save(&path)?;
    let mut s = qa::session(&path)?;
    let all = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let analysis = s.analysis_snapshot().context("双人分析未生成")?;
    let faces = &analysis.context.faces;
    let left = faces
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.bbox[0].total_cmp(&b.bbox[0]))
        .context("未检出左侧人物")?
        .0;
    let mut r = recipe(100.);
    r.params.active_face = left as f32;
    let selected = qa::preview(&mut s, &r, EDGE)?;
    let mut active = [0usize; 2];
    let mut mismatch = [0usize; 2];
    ensure!(
        all.dimensions() == base.dimensions() && selected.dimensions() == base.dimensions(),
        "选人改变画幅"
    );
    for (x, y, p) in all.enumerate_pixels() {
        let side = usize::from(x >= all.width() / 2);
        let src = base[(x, y)];
        active[side] += usize::from((0..3).any(|i| p[i].abs_diff(src[i]) >= 3));
        let expected = if side == 0 { *p } else { src };
        mismatch[side] += usize::from(selected[(x, y)] != expected);
    }
    qa::record(
        out,
        "clavicle.selection",
        "双人同时生效，选中左侧后右侧还原，左侧不变",
        faces.len() == 2 && active.iter().all(|&n| n >= 20) && mismatch == [0; 2],
        json!({"faces":faces.len(),"left_face_id":left,"active_ge3":active,"mismatch":mismatch}),
    )
}

fn inspect(out: &Path, id: &str, target: &[Rect], protected: &[Rect]) -> Result<()> {
    let path = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        dedicated(id)
    };
    let mut s = qa::session(&path)?;
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s.analysis_snapshot().context("首次锁骨调整未加载分析")?;
    let bank = analysis.bank().context("缺身体分割")?;
    let layers = RgbImage::from_fn(analysis.proxy_width, analysis.proxy_height, |x, y| {
        let i = (y * analysis.proxy_width + x) as usize;
        let mut colors = [0u8; 3];
        for slot in 0..bank.slots() {
            let px = bank.slot(i, slot);
            colors[0] = colors[0].max(px[Sem::BodySkin as usize]);
            colors[1] = colors[1].max(px[Sem::NeckSkin as usize]);
            if let Some(fine) = &analysis.fine_masks[slot] {
                colors[2] = colors[2].max(fine.sample(x, y, Fine::Torso));
            }
        }
        Rgb(colors)
    });
    layers.save(out.join(format!("{id}_skin_neck_torso.png")))?;
    if id == "clavicle_enhance_46" {
        let hair = RgbImage::from_fn(analysis.proxy_width, analysis.proxy_height, |x, y| {
            let i = (y * analysis.proxy_width + x) as usize;
            let px = bank.slot(i, 0);
            let raw = analysis.fine_masks[0]
                .as_ref()
                .map_or(0, |f| f.sample(x, y, Fine::BodyHairOwner));
            Rgb([px[Sem::Hair as usize], raw, px[Sem::NeckSkin as usize]])
        });
        hair.save(out.join(format!("{id}_hair_owner_neck.png")))?;
    }
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let replay = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(
        [&full, &half, &replay, &reset]
            .iter()
            .all(|im| im.dimensions() == (w, h)),
        "锁骨调整改变画幅"
    );
    let scale = |[l, t, r, b]: Rect| [l * w / 1000, t * h / 1000, r * w / 1000, b * h / 1000];
    let guards: Vec<_> = protected.iter().copied().map(scale).collect();
    let boxes: Vec<_> = target.iter().copied().map(scale).collect();
    let mut peaks = vec![0u8; guards.len()];
    let mut active = vec![0usize; boxes.len()];
    let mut energy = vec![[0u64; 2]; boxes.len()];
    let mut signs = vec![[0usize; 2]; boxes.len()];
    let (mut alpha, mut spill, mut changed, mut peak) = (0usize, [0usize; 6], 0usize, 0u8);
    let mut board = RgbImage::new(4 * w, h);
    for (x, y, p) in base.enumerate_pixels() {
        let (m, q) = (half[(x, y)], full[(x, y)]);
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
        let [a, b] = [m, q].map(|v| (0..3).map(|c| v[c].abs_diff(p[c])).max().unwrap());
        peak = peak.max(b);
        let inside = |[l, t, r, b]: Rect| (l..r).contains(&x) && (t..b).contains(&y);
        for (i, &r) in guards.iter().enumerate() {
            if inside(r) {
                peaks[i] = peaks[i].max(a).max(b);
            }
        }
        for (i, &r) in boxes.iter().enumerate() {
            if inside(r) {
                active[i] += usize::from(b >= 3);
                energy[i][0] += u64::from(a);
                energy[i][1] += u64::from(b);
                let d = (0..3)
                    .map(|k| i32::from(q[k]) - i32::from(p[k]))
                    .sum::<i32>();
                signs[i][0] += usize::from(d <= -9);
                signs[i][1] += usize::from(d >= 9);
            }
        }
        if a.max(b) < 3 {
            continue;
        }
        changed += 1;
        let u = (2 * x + 1) * analysis.proxy_width / (2 * w);
        let v = (2 * y + 1) * analysis.proxy_height / (2 * h);
        let i = (v * analysis.proxy_width + u) as usize;
        let at = |part: Sem| {
            (0..bank.slots())
                .map(|slot| bank.slot(i, slot)[part as usize])
                .max()
                .unwrap_or_default()
        };
        let covered = |parts: &[Fine]| {
            analysis
                .fine_masks
                .iter()
                .flatten()
                .any(|f| parts.iter().any(|&part| f.sample(u, v, part) >= 128))
        };
        for (n, hit) in spill.iter_mut().zip([
            at(Sem::BodySkin) < 128,
            at(Sem::Clothes) >= 128,
            at(Sem::Hair) >= 128,
            at(Sem::AllFace) >= 128,
            covered(&[
                Fine::LeftHand,
                Fine::RightHand,
                Fine::LeftLowArm,
                Fine::RightLowArm,
            ]),
            covered(&[Fine::LeftUpArm, Fine::RightUpArm]),
        ]) {
            *n += usize::from(hit);
        }
    }
    let proof = format!("{id}_0_50_100_x8.png");
    board.save(out.join(&proof))?;
    qa::record(
        out,
        &format!("{id}.isolation"),
        "背景、面部、衣饰、头发及手臂保护",
        alpha == 0 && spill == [0; 6] && peaks.iter().all(|&p| p < 3),
        json!({"guard_peaks":peaks,"protected":guards,"alpha_changes":alpha,
            "outside_skin_clothes_hair_face_hand_upperarm_ge3":spill,"changed_ge3":changed,"peak":peak,
            "proof":proof,"size":[w,h],"source":[analysis.source_width,analysis.source_height],
            "faces":analysis.context.faces.len(),"shoulders":analysis.context.poses.iter().map(|p|&p.keypoints[5..=6]).collect::<Vec<_>>()}),
    )?;
    if !boxes.is_empty() {
        qa::record(
            out,
            &format!("{id}.strength"),
            "可见锁骨的明暗变化随强度递增",
            active.iter().all(|&n| n >= 20)
                && signs.iter().all(|[dark, light]| *dark > 0 && *light > 0)
                && energy
                    .iter()
                    .all(|[a, b]| *a > 0 && (0.4..=0.6).contains(&(*a as f64 / *b as f64))),
            json!({"targets":boxes,"active_ge3":active,"energy_50_100":energy,"dark_light_ge3":signs,
              "diagnosis":if active.iter().any(|&n|n<20) {"露肤区响应不足，核对肩点、裁片及掩码"} else {""}}),
        )?;
    }
    qa::record(
        out,
        &format!("{id}.replay"),
        "首次编辑、满档重放与归零",
        cold && replay == full && reset == base,
        json!({"cold":cold,"same_100":replay==full,"same_0":reset==base}),
    )?;
    if matches!(id, "clavicle_enhance_01" | "DSC03342") {
        orientation(out, &mut s, id, &base, &full)?;
    }
    if id == "clavicle_enhance_01" {
        let cutoff = qa::preview(&mut s, &recipe(0.1), EDGE)?;
        qa::record(
            out,
            "clavicle.cutoff",
            "归一化强度 0.001 零响应",
            cutoff == base,
            json!({"equal":cutoff==base}),
        )?;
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
            "clavicle.export",
            "原尺寸预览与 PNG 导出逐像素一致",
            png == full,
            json!({"preview":full.dimensions(),"export":png.dimensions(),"different_pixels":png.pixels().zip(full.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn clavicle() -> Result<()> {
    qa::run("clavicle", |out| {
        inspect(
            out,
            "clavicle_enhance_01",
            &[[264, 498, 487, 573], [511, 484, 742, 562]],
            &[[0, 0, 1000, 426], [0, 679, 1000, 1000]],
        )?;
        inspect(
            out,
            "clavicle_enhance_09",
            &[[229, 513, 454, 600], [471, 501, 765, 581]],
            &[[0, 0, 1000, 427], [0, 717, 1000, 1000]],
        )?;
        inspect(
            out,
            "clavicle_enhance_32",
            &[[312, 567, 500, 663], [555, 571, 760, 654]],
            &[
                [0, 0, 1000, 472],
                [256, 590, 280, 647],
                [808, 590, 818, 614],
                [0, 804, 1000, 1000],
            ],
        )?;
        inspect(out, "clavicle_enhance_41", &[], &[[0, 0, 1000, 1000]])?;
        inspect(
            out,
            "clavicle_enhance_45",
            &[],
            &[[402, 600, 609, 637], [505, 756, 531, 788]],
        )?;
        inspect(
            out,
            "clavicle_enhance_46",
            &[],
            &[
                [265, 550, 363, 1000],
                [610, 555, 710, 1000],
                [561, 747, 568, 758],
            ],
        )?;
        inspect(
            out,
            "DSC03342",
            &[[487, 395, 696, 443]],
            &[
                [0, 0, 1000, 346],
                [512, 372, 615, 383],
                [412, 409, 439, 525],
                [0, 602, 1000, 1000],
            ],
        )?;
        inspect(
            out,
            "DSC04303",
            &[[620, 347, 705, 392]],
            &[
                [0, 0, 1000, 302],
                [496, 339, 588, 365],
                [0, 478, 1000, 1000],
            ],
        )?;
        inspect(out, "DSC07526", &[], &[[0, 0, 1000, 1000]])?;
        selection(out)
    })
}
