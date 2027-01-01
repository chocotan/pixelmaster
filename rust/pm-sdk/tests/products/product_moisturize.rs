//! Face moisturizing must smooth chroma and keep the original high-frequency skin detail.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.face_moisturize = amount;
    r
}

fn board(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    on: &RgbaImage,
    [l, t, r, b]: Rect,
) -> Result<()> {
    let w = r - l;
    RgbImage::from_fn(3 * w, b - t, |x, y| {
        let xy = (l + x % w, t + y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => base[xy][c],
            1 => on[xy][c],
            _ => base[xy][c].abs_diff(on[xy][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{name}_x8.png")))?;
    Ok(())
}

// Standard deviation of the 3x3 luma Laplacian on a hand-marked cheek patch.
fn detail(im: &RgbaImage, [l, t, r, b]: Rect) -> f64 {
    let y_at = |x, y| {
        let p = im[(x, y)];
        0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
    };
    let (mut sum, mut square) = (0., 0.);
    for y in t..b {
        for x in l..r {
            let k =
                y_at(x - 1, y - 1) + y_at(x + 1, y - 1) + y_at(x - 1, y + 1) + y_at(x + 1, y + 1)
                    - 4. * y_at(x, y);
            sum += k;
            square += k * k;
        }
    }
    let n = f64::from((r - l) * (b - t));
    (square / n - (sum / n).powi(2)).max(0.).sqrt()
}

fn portrait(out: &Path, id: &str, area: Rect, skin: &[Rect], guards: &[Rect]) -> Result<()> {
    let input = qa::photo(&format!("{id}.jpg"))?;
    let mut s = qa::session(&input)?;
    let device = s.probe_backend()?.device_name;
    let base = qa::preview(&mut s, &Recipe::default(), 1500)?;
    ensure!(
        base.width().abs_diff(1000) <= 1 && base.height() == 1500,
        "实拍标注画幅不符"
    );
    base.save(out.join(format!("{id}-base.png")))?;
    let first = qa::preview(&mut s, &recipe(50.), 1500)?;
    let faces = s.analysis_snapshot().map_or(0, |a| a.context.faces.len());
    qa::record(
        out,
        &format!("{id}.first"),
        "首次单开脸部水润自动分析",
        faces >= skin.len() && base != first,
        json!({"faces":faces,"device":device,"changed":base!=first}),
    )?;
    if faces == 0 {
        s.analyze(false)?;
    }
    let mut prior = vec![0u64; skin.len()];
    for amount in [50, 100, 0] {
        let on = qa::preview(&mut s, &recipe(amount as f32), 1500)?;
        ensure!(base.dimensions() == on.dimensions(), "水润改变画幅");
        let mut energy = vec![0u64; skin.len()];
        let mut visible = vec![0usize; skin.len()];
        let mut peak = vec![0u8; skin.len()];
        let mut chroma = 0;
        let mut protected = vec![0u8; guards.len()];
        let (mut alpha, mut outside, mut changed) = (0, 0, 0);
        let mut outside_peak = 0u8;
        for ((x, y, a), b) in base.enumerate_pixels().zip(on.pixels()) {
            if a == b {
                continue;
            }
            changed += 1;
            alpha += usize::from(a[3] != b[3]);
            let d = [0, 1, 2].map(|c| i16::from(b[c]) - i16::from(a[c]));
            let m = *d.iter().min().unwrap();
            let n = *d.iter().max().unwrap();
            let abs = n.max(-m) as u8;
            if !contains(area, x, y) {
                outside += usize::from(abs >= 3);
                outside_peak = outside_peak.max(abs);
            }
            for (k, &rect) in guards.iter().enumerate() {
                if contains(rect, x, y) {
                    protected[k] = protected[k].max(abs);
                }
            }
            for (k, &rect) in skin.iter().enumerate() {
                if contains(rect, x, y) {
                    energy[k] += d
                        .into_iter()
                        .map(|v| u64::from(v.unsigned_abs()))
                        .sum::<u64>();
                    visible[k] += usize::from(abs >= 3);
                    peak[k] = peak[k].max(abs);
                    // Pure proportional luma gain cannot move two RGB channels in opposite directions.
                    chroma += usize::from(m < 0 && n > 0 && n - m >= 3);
                }
            }
        }
        let effect = match amount {
            0 => changed == 0,
            50 => visible.iter().all(|&n| n > 0),
            _ => {
                energy.iter().zip(&prior).all(|(a, b)| a > b)
                    && peak.iter().all(|&n| n >= 8)
                    && chroma > 0
            }
        };
        let key = format!("{id}.{amount}");
        if amount > 0 {
            board(out, &key, &base, &on, area)?;
        }
        qa::record(
            out,
            &key,
            "脸部水润力度、色度与非皮肤保护",
            effect && alpha == 0 && outside_peak == 0 && protected.iter().all(|&n| n == 0),
            json!({"amount":amount,"skin":skin,"guards":guards,"guard_peaks":protected,"changed":changed,"peak":peak,
                "rgb_abs_sum":energy,"changed_ge3":visible,"opposed_rgb":chroma,"outside_ge3":outside,"outside_peak":outside_peak,
                "alpha":alpha,"board":(amount>0).then(||format!("{key}_x8.png"))}),
        )?;
        if amount == 100 && id == "DSC01881" {
            let retain = detail(&on, skin[0]) / detail(&base, skin[0]).max(1e-6);
            qa::record(
                out,
                "cheek.detail",
                "脸颊保留皮肤高频细节",
                retain >= 0.94,
                json!({"hf_lap_retention":retain,"patch":skin[0]}),
            )?;
            // Compare HLF + Moisture to HLF itself so the incremental change is isolated.
            let mut r = recipe(0.);
            r.params.face_hl_smooth = 65.;
            r.params.face_hl_high = 50.;
            r.params.face_hl_low = 50.;
            let hlf = qa::preview(&mut s, &r, 1500)?;
            r.params.face_moisturize = 100.;
            let both = qa::preview(&mut s, &r, 1500)?;
            let mut active = 0;
            let mut spill = 0;
            for (x, y, p) in hlf.enumerate_pixels() {
                let q = both[(x, y)];
                if *p == q {
                    continue;
                }
                let peak = (0..3).map(|k| p[k].abs_diff(q[k])).max().unwrap();
                active += usize::from(contains(skin[0], x, y) && peak >= 3);
                spill += usize::from(
                    !contains(area, x, y)
                        || p[3] != q[3]
                        || guards.iter().any(|&rect| contains(rect, x, y)),
                );
            }
            board(out, "hlf", &hlf, &both, area)?;
            qa::record(
                out,
                "hlf.plus",
                "高低频叠加水润仍保护眼唇、发丝和麦克风",
                hlf != base && active > 0 && spill == 0,
                json!({"additional_ge3":active,"spill":spill,"board":"hlf_x8.png"}),
            )?;
        }
        if amount == 100 && id == "DSC00498" {
            let a = s.analysis_snapshot().context("双人实拍未取得分析")?;
            for (index, face) in a.context.faces.iter().enumerate() {
                let right = face.bbox[0] > a.source_width as f32 * 0.5;
                let mut r = recipe(100.);
                r.params.active_face = index as f32;
                let selected = qa::preview(&mut s, &r, 1500)?;
                let (mut hit, mut leak) = (0, 0);
                for (x, y, p) in selected.enumerate_pixels() {
                    if *p == base[(x, y)] {
                        continue;
                    }
                    let intended = (x > 450) == right && contains(area, x, y);
                    hit += usize::from(intended);
                    leak += usize::from(!intended);
                }
                qa::record(
                    out,
                    &format!("pair.{index}"),
                    "指定人脸后另一人和背景保持原样",
                    hit > 0 && leak == 0,
                    json!({"selected":index,"right":right,"hit":hit,"leak":leak}),
                )?;
            }
        }
        prior = energy;
    }
    if id == "DSC00498" {
        // Both viewports cover the same dark-stage face at 1:1 scale in a 32.9 MP frame.
        let (x, y, w, h) = (1135, 2593, 900, 900);
        let mut render = |r: &Recipe| -> Result<RgbaImage> {
            let f = s.render_region(r, x, y, w, h, false)?;
            ensure!(
                (f.pixel_width, f.pixel_height) == (w, h),
                "放大窗口像素尺寸不符"
            );
            RgbaImage::from_raw(w, h, f.rgba).context("放大窗口数据不完整")
        };
        let base = render(&recipe(0.))?;
        let on = render(&recipe(100.))?;
        board(out, "zoom", &base, &on, [0, 0, w, h])?;
        let path = out.join("DSC00498-export.png");
        s.export(
            &recipe(100.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let export = image::open(path)
            .context("读取水润全尺寸导出图")?
            .into_rgba8();
        ensure!(
            export.dimensions() == image::image_dimensions(input)?,
            "导出尺寸变化"
        );
        let crop = imageops::crop_imm(&export, x, y, w, h).to_image();
        let peak = |a: &RgbaImage, b: &RgbaImage| {
            a.as_raw()
                .iter()
                .zip(b.as_raw())
                .map(|(p, q)| p.abs_diff(*q))
                .max()
                .unwrap()
        };
        let (change, error) = (peak(&base, &on), peak(&on, &crop));
        qa::record(
            out,
            "zoom.export",
            "非对齐放大窗口与原尺寸导出",
            change >= 12 && error <= 2,
            json!({"change":change,"max_error":error,"roi":[x,y,w,h],"board":"zoom_x8.png"}),
        )?;
    }
    Ok(())
}

// The printed face touches the top border. At this preview size SCRFD can
// identify it as a second person, but the background map must still veto it.
fn poster(out: &Path) -> Result<()> {
    let source = image::open(qa::photo("DSC06729.jpg")?)?;
    let path = out.join("poster-source.png");
    source
        .resize(1200, 1200, imageops::FilterType::Triangle)
        .save(&path)?;
    let mut s = qa::session(&path)?;
    let base = qa::preview(&mut s, &recipe(0.), 1200)?;
    let on = qa::preview(&mut s, &recipe(100.), 1200)?;
    ensure!(
        base.dimensions() == (800, 1200) && on.dimensions() == base.dimensions(),
        "海报背景样本尺寸变化"
    );
    let mut face = 0;
    let mut background = 0;
    for (x, y, p) in base.enumerate_pixels() {
        let q = on[(x, y)];
        if *p == q {
            continue;
        }
        let visible = (0..3).any(|k| p[k].abs_diff(q[k]) >= 3);
        face += usize::from(visible && contains([314, 350, 530, 605], x, y));
        background += usize::from(contains([530, 0, 800, 230], x, y));
    }
    let detections = s.analysis_snapshot().map_or(0, |a| a.context.faces.len());
    board(out, "poster", &base, &on, [300, 0, 800, 630])?;
    qa::record(
        out,
        "poster",
        "前景人脸生效且背景海报人脸不变",
        face > 0 && background == 0,
        json!({"faces":detections,"face_ge3":face,"poster_changed":background,"board":"poster_x8.png"}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn moisturize() -> Result<()> {
    qa::run("moisturize", |out| {
        // Independent annotations in 1500 px previews. Eyes, brow, lips, microphone, hair and hand.
        portrait(
            out,
            "DSC01881",
            [315, 205, 680, 725],
            &[[385, 420, 460, 470]],
            &[
                [425, 385, 457, 395],
                [544, 390, 573, 402],
                [415, 343, 441, 347],
                [463, 520, 521, 545],
                [455, 638, 528, 678],
                [417, 160, 558, 196],
                [395, 754, 467, 812],
            ],
        )?;
        // Two small faces, left and right of the frame, surrounded by elaborate headwear.
        portrait(
            out,
            "DSC00498",
            [285, 594, 630, 749],
            &[[308, 619, 378, 686], [545, 657, 597, 722]],
            &[
                [316, 565, 385, 600],
                [400, 641, 522, 672],
                [559, 630, 598, 643],
                [565, 762, 602, 812],
            ],
        )?;
        poster(out)?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut s, &recipe(0.), 1500)?;
        let on = qa::preview(&mut s, &recipe(100.), 1500)?;
        qa::record(
            out,
            "negative",
            "无人像色卡逐像素不变",
            base == on,
            json!({"changed":base!=on}),
        )
    })
}
