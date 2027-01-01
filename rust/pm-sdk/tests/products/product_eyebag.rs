//! Eye bag repair and the dependent aegyosal control on fixed 1200 px photo previews.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

struct Scene {
    name: &'static str,
    band: Rect,
    bags: [Rect; 2],
    irises: [Rect; 2],
    lashes: Rect,
    guard: &'static [Rect],
    guard_name: &'static str,
    max_guard: i32,
}

// Half-open rectangles read on the source photos, independent of the detected eye mask.
const SCENES: &[Scene] = &[
    Scene {
        name: "DSC05202",
        band: [290, 315, 463, 436],
        bags: [[345, 379, 376, 393], [402, 366, 421, 379]],
        irises: [[359, 370, 365, 375], [408, 358, 412, 362]],
        lashes: [358, 373, 366, 375],
        guard: &[[330, 348, 355, 354], [385, 327, 408, 333]],
        guard_name: "眉毛",
        max_guard: 0,
    },
    Scene {
        name: "DSC06729",
        band: [283, 389, 543, 541],
        bags: [[345, 475, 388, 494], [443, 465, 479, 482]],
        irises: [[367, 459, 374, 466], [454, 447, 461, 454]],
        lashes: [450, 458, 463, 460],
        guard: &[
            [398, 477, 401, 491],
            [422, 454, 426, 467],
            [353, 523, 365, 525],
            [460, 501, 475, 503],
        ],
        guard_name: "透明镜片的内侧及下沿镜框",
        max_guard: 1,
    },
    Scene {
        name: "DSC00476",
        band: [257, 255, 648, 495],
        bags: [[354, 368, 398, 391], [480, 374, 529, 393]],
        irises: [[374, 341, 384, 350], [498, 347, 508, 356]],
        lashes: [484, 366, 512, 370],
        guard: &[[582, 346, 611, 364], [598, 366, 631, 391]],
        guard_name: "眼旁手指",
        max_guard: 0,
    },
];

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn delivery(
    out: &Path,
    session: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    band: Rect,
) -> Result<()> {
    let mut recipe = Recipe::default();
    recipe.params.retouch_eye_bag = 100.;
    recipe.params.retouch_aegyosal_keep = 0.;
    let path = out.join("native.png");
    session.export(
        &recipe,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let native = image::open(path)?.to_rgba8();
    let scale = |v| v * native.height() / base.height();
    let [x, y, r, b] = band.map(scale);
    let (w, h) = (r - x, b - y);
    let reference = imageops::crop_imm(&native, x, y, w, h).to_image();
    let patch = session.render_region(&recipe, x, y, w, h, false)?;
    let off = session.render_region(&Recipe::default(), x, y, w, h, false)?;
    let peak = patch
        .rgba
        .iter()
        .zip(reference.as_raw())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(255);
    let changed = patch
        .rgba
        .iter()
        .zip(&off.rgba)
        .filter(|(a, b)| a.abs_diff(**b) >= 3)
        .count();
    qa::record(
        out,
        "eyebag.native",
        "祛眼袋原尺寸局部预览与 PNG 导出",
        patch.rgba.len() == reference.as_raw().len()
            && off.rgba.len() == patch.rgba.len()
            && peak <= 1
            && changed > 0,
        json!({"native_size":native.dimensions(),"xywh":[x,y,w,h],"max_abs_u8":peak,"active_channels":changed}),
    )?;
    for flip in [false, true] {
        recipe.params.crop.flip_h = flip;
        recipe.params.crop.quarter_turns = u8::from(!flip);
        // Native integer coordinates provide a byte-exact neutral control.
        // A fit preview independently resamples the source on each orientation.
        let [ox, oy, rw, rh] = if flip {
            [native.width() - r, y, w, h]
        } else {
            [native.height() - b, x, h, w]
        };
        recipe.params.retouch_eye_bag = 0.;
        let patch_off = session.render_region(&recipe, ox, oy, rw, rh, false)?;
        let patch_off = RgbaImage::from_raw(rw, rh, patch_off.rgba)
            .ok_or_else(|| anyhow::anyhow!("祛眼袋方向原尺寸局部像素缺失"))?;
        let patch_off = if flip {
            imageops::flip_horizontal(&patch_off)
        } else {
            imageops::rotate270(&patch_off)
        };
        let native_neutral = patch_off.as_raw() == &off.rgba;
        let mut get = |amount| -> Result<_> {
            recipe.params.retouch_eye_bag = amount;
            let frame = qa::preview(session, &recipe, 1200)?;
            Ok(if flip {
                imageops::flip_horizontal(&frame)
            } else {
                imageops::rotate270(&frame)
            })
        };
        let neutral = get(0.)?;
        let edited = get(100.)?;
        ensure!(
            neutral.dimensions() == base.dimensions() && edited.dimensions() == base.dimensions(),
            "祛眼袋方向尺寸错位"
        );
        let (mut norm, mut actual, mut dot) = (0., 0., 0.);
        for ((&p, &q), (&a, &b)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(neutral.as_raw().iter().zip(edited.as_raw()))
        {
            let u = f64::from(q) - f64::from(p);
            let v = f64::from(b) - f64::from(a);
            norm += u * u;
            actual += v * v;
            dot += u * v;
        }
        let neutral_peak = neutral
            .as_raw()
            .iter()
            .zip(base.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(255);
        let neutral_changes = neutral
            .as_raw()
            .iter()
            .zip(base.as_raw())
            .filter(|(a, b)| a != b)
            .count();
        let ratio = (actual / norm.max(1.)).sqrt();
        let cos = dot / (actual * norm).sqrt().max(1.);
        qa::record(
            out,
            if flip { "eyebag.flip" } else { "eyebag.rotate" },
            if flip {
                "水平镜像后祛眼袋对齐"
            } else {
                "旋转 90° 后祛眼袋对齐"
            },
            native_neutral && neutral_peak <= 1 && (0.95..=1.05).contains(&ratio) && cos >= 0.99,
            json!({"native_neutral_identical":native_neutral,"neutral_identical":neutral==*base,"neutral_peak":neutral_peak,"neutral_changes":neutral_changes,"ratio":ratio,"cosine":cos}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, s: &Scene) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{}.jpg", s.name))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1200)?;
    ensure!(
        base.dimensions() == (800, 1200),
        "{} unexpected dimensions",
        s.name
    );
    let mut render = |q, keep| {
        let mut recipe = Recipe::default();
        recipe.params.retouch_eye_bag = q;
        if let Some(k) = keep {
            recipe.params.retouch_aegyosal_keep = k;
        }
        recipe.validate()?;
        qa::preview(&mut session, &recipe, 1200)
    };
    let half = render(50., Some(0.))?;
    let full = render(100., Some(0.))?;
    let keep_half = render(100., Some(50.))?;
    let default = render(100., None)?;
    let keep = render(100., Some(100.))?;
    let off = render(0., Some(50.))?;
    let low = render(0.1, Some(0.))?;
    let frames = [&half, &full, &keep_half, &default, &keep, &off, &low];
    ensure!(
        frames.iter().all(|f| f.dimensions() == base.dimensions()),
        "eye bag dimensions changed"
    );
    let [l, t, r, b] = s.band;
    let (w, h) = (r - l, b - t);
    let mut board = RgbImage::new(4 * w, 2 * h);
    let mut active = [0usize; 2];
    let mut energy = [0.; 3];
    let mut dot = 0.;
    let mut child = 0;
    let mut child_half_l2 = 0.;
    let mut lash_peak = 0;
    let mut lash_sum = [0u64; 4];
    let mut lash_pixels = 0;
    let mut guard_peak = 0;
    let mut outside = 0;
    let mut iris = 0;
    let mut alpha = 0;
    let mut harm = [0u64; 3];
    let mut guard_pixels = 0;
    for (x, y, src) in base.enumerate_pixels() {
        let delta =
            |frame: &RgbaImage| [0, 1, 2].map(|c| i32::from(frame[(x, y)][c]) - i32::from(src[c]));
        let ds = [delta(&half), delta(&full), delta(&keep), delta(&keep_half)];
        let peak = ds.iter().flatten().map(|v| v.abs()).max().unwrap();
        alpha += usize::from(frames.iter().any(|f| f[(x, y)][3] != src[3]));
        if !inside(s.band, x, y) {
            outside += usize::from(peak > 0);
            continue;
        }
        if s.irises.iter().any(|&a| inside(a, x, y)) {
            iris = iris.max(peak);
        }
        if inside(s.lashes, x, y) {
            lash_peak = lash_peak.max(peak);
            lash_pixels += 1;
            for (sum, d) in lash_sum.iter_mut().zip(ds) {
                *sum += d.iter().map(|v| u64::from(v.unsigned_abs())).sum::<u64>();
            }
        }
        if s.guard.iter().any(|&a| inside(a, x, y)) {
            guard_peak = guard_peak.max(peak);
            guard_pixels += 1;
            for i in 0..3 {
                harm[i] += ds[i]
                    .iter()
                    .map(|d| u64::from(d.unsigned_abs()))
                    .sum::<u64>();
            }
        }
        if let Some(side) = s.bags.iter().position(|&a| inside(a, x, y)) {
            active[side] += usize::from(ds[1].iter().any(|d| d.abs() >= 3));
            child += usize::from(ds[1] != ds[2]);
            for c in 0..3 {
                for i in 0..3 {
                    energy[i] += f64::from(ds[i][c]).powi(2);
                }
                child_half_l2 += f64::from(ds[3][c]).powi(2);
                dot += f64::from(ds[0][c] * ds[1][c]);
            }
        }
        for (row, frame) in [&full, &keep].into_iter().enumerate() {
            let py = y - t + row as u32 * h;
            for (col, f) in [&base, &half, frame].into_iter().enumerate() {
                board[(x - l + col as u32 * w, py)] = Rgb([0, 1, 2].map(|c| f[(x, y)][c]));
            }
            board[(x - l + 3 * w, py)] =
                Rgb([0, 1, 2].map(|c| src[c].abs_diff(frame[(x, y)][c]).saturating_mul(8)));
        }
    }
    let name = s.name;
    let board_name = format!("{name}_x8.png");
    board.save(out.join(&board_name))?;
    let l2 = energy.map(f64::sqrt);
    let ratio = l2[0] / l2[1].max(1.);
    let cos = dot / (l2[0] * l2[1]).max(1.);
    let lash_mae = lash_sum.map(|sum| sum as f64 / (lash_pixels * 3) as f64);
    let guard_mae = harm.map(|sum| sum as f64 / (guard_pixels * 3) as f64);
    qa::record(
        out,
        &format!("{name}.strength"),
        "祛眼袋双侧响应与半档方向",
        active.iter().all(|&n| n >= 4) && (0.4..=0.65).contains(&ratio) && cos >= 0.9,
        json!({"eye_windows":s.bags, "active_ge3":active, "half_ratio":ratio, "cosine":cos, "l2_half_full_keep":l2, "board":board_name}),
    )?;
    qa::record(
        out,
        &format!("{name}.keep"),
        "保留卧蚕默认满档且主项归零后无残留",
        default == keep
            && off == base
            && low == base
            && child > 0
            && l2[2] > 0.
            && l2[2] < child_half_l2.sqrt()
            && child_half_l2.sqrt() < l2[1],
        json!({"default_eq_100":default == keep,"off_eq_base":off == base,"threshold_eq_base":low == base,"keep_half_ratio":child_half_l2.sqrt()/l2[1].max(1.),"changed_in_bags":child,"keep_ratio":l2[2]/l2[1].max(1.)}),
    )?;
    qa::record(
        out,
        &format!("{name}.lashes"),
        "下睫毛与眼线保护",
        lash_mae.iter().all(|&v| v <= 0.35),
        json!({"lash_window":s.lashes,"lash_mae_half_full_keep_keep50":lash_mae,"peak":lash_peak,"lash_pixels":lash_pixels}),
    )?;
    qa::record(
        out,
        &format!("{name}.protection"),
        "祛眼袋虹膜、遮挡及眼周以外保护",
        iris == 0
            && alpha == 0
            && outside == 0
            && guard_peak <= s.max_guard
            && guard_mae.iter().all(|&v| v <= 0.5),
        json!({"iris_peak":iris,"alpha_changed":alpha,"outside_changed":outside,"guard":s.guard_name,"guard_peak":guard_peak,
            "guard_windows":s.guard,"guard_mae_half_full_keep":guard_mae,"guard_pixels":guard_pixels,"band":s.band}),
    )?;
    if s.name == SCENES[0].name {
        delivery(out, &mut session, &base, &full, s.band)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn eyebag() -> Result<()> {
    qa::run("eyebag", |out| {
        for s in SCENES {
            scene(out, s)?;
        }
        Ok(())
    })
}
