//! Optics panel acceptance. The reference is a measured, uncorrected preview of
//! the same chart. No renderer LUT or coordinate mapper is used as an oracle.
use crate::qa;

use anyhow::{ensure, Result};
use image::{codecs::png::PngEncoder, ImageEncoder, Rgb, RgbImage, RgbaImage};
use pm_engine::project::PhotoEntry;
use pm_sdk::{ExportOptions, PreviewOptions, Recipe, Session};
use serde_json::json;
use std::{fs::File, path::Path};

const W: u32 = 960;
const H: u32 = 640;
// The bundled Takumar profile has barrel distortion and opposite red and blue
// lateral errors. The Laowa profile has pincushion distortion and needs a crop.
const BARREL: &str = "Pentax SMC Takumar 50mm f/1.4";
const PINCUSHION: &str = "Laowa 60mm f/2.8 2X Ultra-Macro";

fn chart(out: &Path) -> Result<()> {
    let image = RgbImage::from_fn(W, H, |x, y| {
        if (120..360).contains(&x) && (64..224).contains(&y) {
            // Alternating blurred R/B and sharp G edges simulate axial colour.
            // Two adjacent reference strips carry warm skin and neutral edges.
            let g: u8 = if x % 16 < 8 { 74 } else { 190 };
            let rb = match x % 16 {
                0 | 7 => 110,
                8 | 15 => 164,
                _ => g,
            };
            return Rgb(match y {
                64..=127 => [rb, g, rb],
                128..=175 => [g + 40, g, g - 30],
                _ => [g; 3],
            });
        }
        let dx = x.abs_diff(W / 2);
        let dy = y.abs_diff(H / 2);
        let marker = (dx.abs_diff(336) <= 6 && dy <= 48)
            || (dy.abs_diff(224) <= 6 && dx <= 48)
            || (dx <= 4 && dy <= 4);
        Rgb([if marker { 194 } else { 72 }; 3])
    });
    image.save(out.join("plain.png"))?;
    // Minimal little-endian TIFF. IFD0 points to the Exif IFD at byte 26.
    // FNumber (0x829d) is the shot aperture, not the lens's quoted maximum.
    // LensModel (0xa434) points to the ASCII name after the rational.
    let mut exif =
        b"II*\0\x08\0\0\0\x01\0\x69\x87\x04\0\x01\0\0\0\x1a\0\0\0\0\0\0\0\x02\0".to_vec();
    exif.extend_from_slice(b"\x9d\x82\x05\0\x01\0\0\0");
    exif.extend_from_slice(&56u32.to_le_bytes());
    exif.extend_from_slice(b"\x34\xa4\x02\0");
    exif.extend_from_slice(&(BARREL.len() as u32 + 1).to_le_bytes());
    exif.extend_from_slice(&64u32.to_le_bytes());
    exif.extend_from_slice(&0u32.to_le_bytes());
    exif.extend_from_slice(&14u32.to_le_bytes());
    exif.extend_from_slice(&10u32.to_le_bytes());
    exif.extend_from_slice(BARREL.as_bytes());
    exif.push(0);
    let mut png = PngEncoder::new(File::create(out.join("tagged.png"))?);
    png.set_exif_metadata(exif)?;
    png.write_image(&image, W, H, image::ExtendedColorType::Rgb8)?;
    Ok(())
}

fn profile(mode: u8, name: Option<&str>, d: f32, t: f32, v: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.lens_profile_mode = mode.into();
    r.lens_profile_override = name.map(str::to_owned);
    r.params.lens_auto_crop = 0.;
    r.params.lens_distortion_amount = d;
    r.params.lens_tca_amount = t;
    r.params.lens_vignette_amount = v;
    r
}

fn preview(session: &mut Session, recipe: &Recipe) -> Result<RgbaImage> {
    let frame = qa::preview(session, recipe, 0)?;
    ensure!(
        frame.dimensions() == (W, H),
        "unexpected preview dimensions"
    );
    Ok(frame)
}

fn evidence(out: &Path, id: &str, base: &RgbaImage, image: &RgbaImage) -> Result<()> {
    image.save(out.join(format!("{id}.png")))?;
    let diff = RgbImage::from_fn(base.width(), base.height(), |x, y| {
        Rgb(std::array::from_fn(|c| {
            base[(x, y)][c].abs_diff(image[(x, y)][c]).saturating_mul(8)
        }))
    });
    diff.save(out.join(format!("{id}_diff_x8.png")))?;
    Ok(())
}

fn same(out: &Path, id: &str, label: &str, a: &RgbaImage, b: &RgbaImage) -> Result<()> {
    let changed = a.pixels().zip(b.pixels()).filter(|(p, q)| p != q).count();
    qa::record(
        out,
        id,
        label,
        a == b,
        json!({"changed_pixels":changed,"size":b.dimensions()}),
    )
}

fn export(s: &mut Session, recipe: &Recipe, path: &Path) -> Result<RgbaImage> {
    s.export(
        recipe,
        ExportOptions {
            path: path.into(),
            format: "png".into(),
            ..Default::default()
        },
    )?;
    Ok(image::open(path)?.to_rgba8())
}

// For each marker and channel, locate the centroid above the local flat field.
// Positive displacement always means away from the optical centre.
fn radii(im: &RgbaImage) -> [[f64; 3]; 4] {
    std::array::from_fn(|i| {
        let vertical = i >= 2;
        let sign = if i % 2 == 0 { -1 } else { 1 };
        let radius = if vertical { 224 } else { 336 };
        std::array::from_fn(|c| {
            let mut weight = 0.;
            let mut moment = 0.;
            for across in -12..=12 {
                for r in radius - 28..=radius + 28 {
                    let (dx, dy) = if vertical {
                        (across, sign * r)
                    } else {
                        (sign * r, across)
                    };
                    let v =
                        f64::from(im[((480 + dx) as u32, (320 + dy) as u32)][c].saturating_sub(72));
                    weight += v;
                    moment += f64::from(r) * v;
                }
            }
            moment / weight.max(1.)
        })
    })
}

fn movement(base: &RgbaImage, image: &RgbaImage) -> [[f64; 3]; 4] {
    let (a, b) = (radii(base), radii(image));
    std::array::from_fn(|i| std::array::from_fn(|c| b[i][c] - a[i][c]))
}

fn center_peak(a: &RgbaImage, b: &RgbaImage) -> u8 {
    // Sample the central flat patch, excluding the two-pixel Catmull-Rom
    // footprint around its edges. A legitimate zoom moves those edges.
    let mut peak = 0;
    for y in 318..=322 {
        for x in 478..=482 {
            for c in 0..3 {
                peak = peak.max(a[(x, y)][c].abs_diff(b[(x, y)][c]));
            }
        }
    }
    peak
}

fn geometry(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let mut last = [[0.; 3]; 4];
    for amount in [50, 100, 200] {
        let frame = preview(s, &profile(3, None, amount as f32, 0., 0.))?;
        let delta = movement(base, &frame);
        let peak = center_peak(base, &frame);
        let ok = delta.iter().zip(last).all(|(p, q)| {
            p[1] > q[1] + 0.08 && (p[0] - p[1]).abs() < 0.02 && (p[2] - p[1]).abs() < 0.02
        });
        let id = format!("distortion.{amount}");
        qa::record(
            out,
            &id,
            &format!("桶形畸变矫正 {amount}% 向外递增，三色同位"),
            ok && peak <= 1,
            json!({"outward_px_lrtb_rgb":delta,"center_peak":peak}),
        )?;
        if amount == 200 || !ok {
            evidence(out, &id, base, &frame)?;
        }
        last = delta;
    }

    let mut r = profile(3, Some(PINCUSHION), 100., 0., 0.);
    let uncropped = preview(s, &r)?;
    let delta = movement(base, &uncropped);
    let black = |im: &RgbaImage| im.pixels().filter(|p| p[1] < 8).count();
    qa::record(
        out,
        "distortion.override",
        "更换枕形镜头后标记向内收缩",
        delta.iter().all(|p| p[1] < -1.),
        json!({"outward_px_lrtb_rgb":delta,"profile":PINCUSHION}),
    )?;
    r.params.lens_auto_crop = 1.;
    let cropped = preview(s, &r)?;
    evidence(out, "uncropped", base, &uncropped)?;
    evidence(out, "cropped", base, &cropped)?;
    let zoom = movement(&uncropped, &cropped);
    qa::record(
        out,
        "auto_crop",
        "自动裁切去黑边并放大，保留中心与画幅",
        black(&uncropped) > 100
            && black(&cropped) == 0
            && zoom.iter().all(|p| p[1] > 1.)
            && center_peak(base, &cropped) <= 2,
        json!({"black_before":black(&uncropped),"black_after":black(&cropped),"outward_px_lrtb_rgb":zoom,"center_peak":center_peak(base,&cropped)}),
    )?;
    r.params.lens_auto_crop = 0.;
    same(
        out,
        "auto_crop.off",
        "关闭自动裁切恢复原视场",
        &uncropped,
        &preview(s, &r)?,
    )
}

fn transverse(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    for (name, direction, amounts) in [
        ("profile_tca", 1., [50, 100, 200]),
        ("ca_positive", 1., [25, 50, 100]),
        ("ca_negative", -1., [25, 50, 100]),
    ] {
        let mut last = [[0.; 3]; 4];
        for amount in amounts {
            let mut r = Recipe::default();
            let label = if name == "profile_tca" {
                r = profile(3, None, 0., amount as f32, 0.);
                format!("镜头色差矫正 {amount}% 红内蓝外逐级增强，绿通道不动")
            } else {
                r.params.chromatic_aberration = (direction * f64::from(amount)) as f32;
                format!(
                    "横向色差校正 {:+} 红蓝反向递增，绿通道不动",
                    r.params.chromatic_aberration
                )
            };
            let frame = preview(s, &r)?;
            let delta = movement(base, &frame);
            let green = frame
                .pixels()
                .zip(base.pixels())
                .map(|(p, q)| p[1].abs_diff(q[1]))
                .max();
            let ok = delta.iter().zip(last).all(|(p, q)| {
                (q[0] - p[0]) * direction > 0.005 && (p[2] - q[2]) * direction > 0.005
            }) && green == Some(0);
            let id = format!("{name}.{amount}");
            qa::record(
                out,
                &id,
                &label,
                ok,
                json!({"outward_px_lrtb_rgb":delta,"green_peak":green}),
            )?;
            if !ok || amount == amounts[2] {
                evidence(out, &id, base, &frame)?;
            }
            last = delta;
        }
    }
    Ok(())
}

fn vignette(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let mut last = 0;
    for amount in [50, 100, 200] {
        let frame = preview(s, &profile(3, None, 0., 0., amount as f32))?;
        let sample = |x, y| i16::from(frame[(x, y)][1]) - i16::from(base[(x, y)][1]);
        let corners = [
            sample(38, 38),
            sample(921, 38),
            sample(38, 601),
            sample(921, 601),
        ];
        let mid = sample(700, 320);
        let low = *corners.iter().min().unwrap();
        let high = *corners.iter().max().unwrap();
        let peak = center_peak(base, &frame);
        let ok = peak <= 1 && low > last + 3 && high - low <= 1 && low > mid + 5 && mid >= 0;
        let id = format!("vignette.{amount}");
        qa::record(
            out,
            &id,
            &format!("暗角矫正 {amount}% 四角均匀提亮，光心不变"),
            ok,
            json!({"corner_gain_u8":corners,"middle_gain_u8":mid,"center_peak":peak}),
        )?;
        if amount == 100 || !ok {
            evidence(out, &id, base, &frame)?;
        }
        last = low;
    }
    Ok(())
}

fn axial(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let fringe = |im: &RgbaImage| {
        let mut totals = [0.; 2];
        for x in 128..352 {
            let p = im[(x, 96)];
            let chroma = (f64::from(p[0]) + f64::from(p[2])) / 2. - f64::from(p[1]);
            totals[0] += chroma.max(0.);
            totals[1] += (-chroma).max(0.);
        }
        totals.map(|v| v / 224.)
    };
    let mut previous = fringe(base);
    for amount in [50, 100] {
        let mut r = Recipe::default();
        r.params.defringe_amount = amount as f32;
        let frame = preview(s, &r)?;
        let current = fringe(&frame);
        let mut peak = 0;
        for y in 132..220 {
            for x in 128..352 {
                for c in 0..3 {
                    peak = peak.max(frame[(x, y)][c].abs_diff(base[(x, y)][c]));
                }
            }
        }
        let id = format!("defringe.{amount}");
        let active = current.iter().zip(previous).all(|(a, b)| *a < b * 0.8);
        qa::record(
            out,
            &id,
            &format!("祛紫绿边 {amount} 同时减轻紫边与绿边"),
            active,
            json!({"purple_green_before":previous,"purple_green_after":current,"identical":frame==*base}),
        )?;
        qa::record(
            out,
            &format!("{id}.protect"),
            &format!("祛紫绿边 {amount} 保护肤色和中性边缘"),
            active && peak <= 1,
            json!({"warm_neutral_peak_u8":peak,"active":active}),
        )?;
        evidence(out, &id, base, &frame)?;
        if amount == 100 {
            let png = export(s, &r, &out.join("defringe_export.png"))?;
            same(
                out,
                "defringe.export",
                "单独祛紫绿边导出与预览逐像素一致",
                &frame,
                &png,
            )?;
        }
        previous = current;
    }
    // The RAW default already enables the denoising pass. Hold it fixed on
    // both sides to isolate defringe when this pass is running.
    let mut r = Recipe::default();
    r.params.color_noise = 25.;
    let before = preview(s, &r)?;
    r.params.defringe_amount = 100.;
    let after = preview(s, &r)?;
    let (a, b) = (fringe(&before), fringe(&after));
    qa::record(
        out,
        "defringe.with_denoise",
        "固定颜色降噪后祛紫绿边仍须单独生效",
        b.iter().zip(a).all(|(b, a)| *b < a * 0.8),
        json!({"purple_green_before":a,"purple_green_after":b,"identical":before==after}),
    )
}

fn modes(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    for (id, label, r) in [
        (
            "off",
            "关闭镜头配置后手动覆写无效",
            profile(0, Some(PINCUSHION), 200., 200., 200.),
        ),
        (
            "embedded.raster",
            "PNG 无内嵌 RAW 配置时保持原图",
            profile(2, None, 100., 100., 100.),
        ),
        (
            "strength.zero",
            "三项强度归零后无校正",
            profile(3, None, 0., 0., 0.),
        ),
    ] {
        same(out, id, label, base, &preview(s, &r)?)?;
    }
    let mut r = profile(3, None, 100., 100., 100.);
    let combined = preview(s, &r)?;
    let delta = movement(base, &combined);
    qa::record(
        out,
        "lensfun",
        "强制 Lensfun 按 EXIF 匹配并校正",
        delta.iter().all(|p| p[1] > 0.1) && combined[(38, 38)][1] > base[(38, 38)][1] + 10,
        json!({"profile":BARREL,"outward_px_lrtb_rgb":delta,"corner":[base[(38,38)][1],combined[(38,38)][1]]}),
    )?;
    r.params.lens_profile_mode = 1.;
    r.lens_profile_override = Some(BARREL.into());
    same(
        out,
        "auto.override",
        "自动模式下手动选镜头与 Lensfun 一致",
        &combined,
        &preview(s, &r)?,
    )?;
    let before = s.render_preview(
        &r,
        PreviewOptions {
            max_width: 0,
            max_height: 0,
            neutral_compare: true,
        },
    )?;
    qa::record(
        out,
        "compare",
        "原图对比保留镜头配置以维持画面配准",
        before.rgba == *combined.as_raw(),
        json!({"size":[before.width,before.height]}),
    )?;
    r.params.defringe_amount = 75.;
    r.params.chromatic_aberration = -50.;
    let image = preview(s, &r)?;
    same(
        out,
        "export",
        "镜头配置与手动校正组合导出和预览一致",
        &image,
        &export(s, &r, &out.join("combined_export.png"))?,
    )?;
    r.lens_profile_override = None;
    r.params.defringe_amount = 0.;
    r.params.chromatic_aberration = 0.;
    same(
        out,
        "auto.clear",
        "清除镜头覆写后自动模式对 PNG 保持原图",
        base,
        &preview(s, &r)?,
    )?;
    same(
        out,
        "reset",
        "面板恢复默认参数后逐像素还原",
        base,
        &preview(s, &Recipe::default())?,
    )
}

fn raw(out: &Path, s: &mut Session, path: &Path) -> Result<()> {
    let info = s.open(path)?;
    let has_embedded = info.optical.as_ref().is_some_and(|o| o.has_embedded);
    qa::record(
        out,
        "raw.metadata",
        "原片带内嵌光学校正资料",
        info.is_raw && has_embedded,
        json!({"camera":info.camera_model,"lens":info.lens,"sha256":info.source_sha256,"has_embedded":has_embedded}),
    )?;
    let defaults = Recipe {
        params: PhotoEntry::new(path.into()).params,
        ..Recipe::default()
    };
    let mut r = defaults.clone();
    r.params.lens_profile_mode = 0.;
    let base = qa::preview(s, &r, 960)?;
    base.save(out.join("raw_off.png"))?;
    let alpha_errors = base.pixels().filter(|p| p[3] != 255).count();
    let (low, high) = base
        .pixels()
        .fold((255u8, 0u8), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
    qa::record(
        out,
        "raw.input",
        "原片校正前预览不透明且有有效影调",
        alpha_errors == 0 && high.saturating_sub(low) > 32,
        json!({"alpha_errors":alpha_errors,"green_range":[low,high],"size":base.dimensions()}),
    )?;
    r.params.lens_profile_mode = 2.;
    let embedded = qa::preview(s, &r, 960)?;
    evidence(out, "raw_embedded", &base, &embedded)?;
    let mean_delta = |im: &RgbaImage| {
        let sum: u64 = im
            .pixels()
            .zip(base.pixels())
            .map(|(p, q)| u64::from(p[1].abs_diff(q[1])))
            .sum();
        sum as f64 / (base.width() * base.height()) as f64
    };
    qa::record(
        out,
        "raw.embedded",
        "强制 RAW 内嵌矫正实际生效",
        mean_delta(&embedded) > 0.5,
        json!({"green_mae":mean_delta(&embedded)}),
    )?;
    same(
        out,
        "raw.auto",
        "自动模式优先使用原片内嵌校正",
        &embedded,
        &qa::preview(s, &defaults, 960)?,
    )?;
    r.params.lens_distortion_amount = 0.;
    r.params.lens_tca_amount = 0.;
    let vignette = qa::preview(s, &r, 960)?;
    let (mut center, mut edge) = (0., 0.);
    let (mut n, mut m) = (0, 0);
    for (x, y, p) in vignette.enumerate_pixels() {
        let dx = (f64::from(x) / f64::from(base.width()) - 0.5).abs();
        let dy = (f64::from(y) / f64::from(base.height()) - 0.5).abs();
        let d = f64::from(p[1]) - f64::from(base[(x, y)][1]);
        if dx.max(dy) < 0.05 {
            center += d.abs();
            n += 1;
        }
        if dx.min(dy) > 0.39 {
            edge += d;
            m += 1;
        }
    }
    center /= f64::from(n);
    edge /= f64::from(m);
    qa::record(
        out,
        "raw.vignette",
        "内嵌暗角校正提亮实拍四角并保护中心",
        edge > 1. && center < 0.5,
        json!({"green_edge_delta":edge,"green_center_mae":center}),
    )?;
    r.params.lens_vignette_amount = 0.;
    same(
        out,
        "raw.zero",
        "内嵌校正归零恢复关闭态",
        &base,
        &qa::preview(s, &r, 960)?,
    )
}

#[test]
#[ignore = "requires wgpu"]
fn lens() -> Result<()> {
    qa::run("lens", |out| {
        chart(out)?;
        let mut session = qa::session(&out.join("tagged.png"))?;
        let base = preview(&mut session, &Recipe::default())?;
        base.save(out.join("base.png"))?;
        geometry(out, &mut session, &base)?;
        transverse(out, &mut session, &base)?;
        vignette(out, &mut session, &base)?;
        axial(out, &mut session, &base)?;
        modes(out, &mut session, &base)?;
        session.open(out.join("plain.png"))?;
        let plain = preview(&mut session, &Recipe::default())?;
        same(
            out,
            "auto.raster",
            "普通 PNG 和带镜头资料的 PNG 均默认不矫正",
            &base,
            &plain,
        )?;
        let mut r = profile(3, Some(BARREL), 100., 0., 0.);
        let manual = preview(&mut session, &r)?;
        let delta = movement(&plain, &manual);
        evidence(out, "no_exif_override", &plain, &manual)?;
        qa::record(
            out,
            "override.no_exif",
            "无 EXIF 的 PNG 手动选择 Lensfun 镜头后畸变矫正生效",
            delta.iter().all(|p| p[1] > 0.1),
            json!({"profile":BARREL,"outward_px_lrtb_rgb":delta,"identical":manual==plain}),
        )?;
        same(
            out,
            "override.export",
            "手选定焦镜头导出与预览一致",
            &manual,
            &export(&mut session, &r, &out.join("manual_export.png"))?,
        )?;
        r.params.lens_profile_mode = 1.;
        r.params.lens_vignette_amount = 200.;
        same(
            out,
            "override.no_aperture",
            "自动模式手选镜头保留畸变校正，缺光圈不猜暗角",
            &manual,
            &preview(&mut session, &r)?,
        )?;
        r.params.lens_tca_amount = 100.;
        let corrected = preview(&mut session, &r)?;
        let shift = movement(&manual, &corrected);
        qa::record(
            out,
            "override.tca",
            "无 EXIF 定焦镜头色差矫正保持红内蓝外",
            shift
                .iter()
                .all(|p| p[0] < -0.01 && p[1].abs() < 0.01 && p[2] > 0.01),
            json!({"outward_px_lrtb_rgb":shift}),
        )?;
        r.lens_profile_override = Some("Canon EF 24-70mm f/2.8L II USM".into());
        same(
            out,
            "override.no_focal",
            "缺少焦距时不套用变焦镜头广角端",
            &plain,
            &preview(&mut session, &r)?,
        )?;
        r.lens_profile_override = None;
        same(
            out,
            "override.clear",
            "无 EXIF 清除镜头覆写恢复原图",
            &plain,
            &preview(&mut session, &r)?,
        )?;
        if let Some(path) = std::env::var_os("PM_QA_LENS_RAW") {
            raw(out, &mut session, Path::new(&path))?;
        }
        Ok(())
    })
}
