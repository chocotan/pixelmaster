//! Discrete orientation must only permute preview pixels, even across a source mip boundary.
use crate::qa;

use anyhow::Result;
use image::{imageops, ImageBuffer, Rgb, RgbImage, Rgba, RgbaImage};
use pm_engine::crop::CropRect;
use pm_sdk::{Recipe, Session};
use serde_json::json;
use std::path::Path;

fn check(
    out: &Path,
    session: &mut Session,
    id: &str,
    rect: CropRect,
    edge: u32,
    size: (u32, u32),
) -> Result<RgbaImage> {
    let mut recipe = Recipe::default();
    recipe.params.crop.rect = rect;
    let base = qa::preview(session, &recipe, edge)?;
    base.save(out.join(format!("{id}.png")))?;
    let mut cases = Vec::new();
    let mut ok = base.dimensions() == size && base.pixels().all(|p| p[3] == 255);
    for turns in 0..4 {
        let rotated = match turns {
            0 => base.clone(),
            1 => imageops::rotate90(&base),
            2 => imageops::rotate180(&base),
            _ => imageops::rotate270(&base),
        };
        for (h, v) in [(false, false), (true, false), (false, true), (true, true)] {
            if turns == 0 && !h && !v {
                continue;
            }
            recipe.params.crop.quarter_turns = turns;
            recipe.params.crop.flip_h = h;
            recipe.params.crop.flip_v = v;
            let got = qa::preview(session, &recipe, edge)?;
            let mut expected = rotated.clone();
            if h {
                imageops::flip_horizontal_in_place(&mut expected);
            }
            if v {
                imageops::flip_vertical_in_place(&mut expected);
            }
            let mut peak = 0;
            let mut changed = 0;
            for (a, b) in got.as_raw().iter().zip(expected.as_raw()) {
                peak = peak.max(a.abs_diff(*b));
                changed += usize::from(a != b);
            }
            if got != expected {
                if ok {
                    got.save(out.join(format!("{id}_actual.png")))?;
                    expected.save(out.join(format!("{id}_expected.png")))?;
                }
                ok = false;
            }
            cases.push(
                json!({"turns":turns,"flip_h":h,"flip_v":v,"size":got.dimensions(),
                              "peak":peak,"changed_channels":changed}),
            );
        }
    }
    qa::record(
        out,
        id,
        "缩放后旋转与镜像逐通道一致",
        ok,
        json!({"base":base.dimensions(),"expected_size":size,"edge":edge,"rect":rect,"cases":cases}),
    )?;
    Ok(base)
}

fn phase(image: &RgbaImage) -> [u8; 3] {
    let mid = image[(image.width() / 2, image.height() / 2)];
    let last = image[(image.width() - 1, image.height() - 1)];
    [mid[0], mid[1], last[0]]
}

// Match the linear RGB at the chart's mip1 center without using its texture,
// odd dimensions or mip reduction. The exact 2:1 control stays on mip0.
fn midpoint_reference(out: &Path, session: &mut Session, chart: RgbImage) -> Result<[u8; 2]> {
    let path = out.join("flat.png");
    // sRGB16 48192 decodes to linear f16 0.5. The two adjacent blue
    // inputs decode to 0x31d4 and 0x31d6, whose midpoint is 0x31d5.
    // Matching blue matters because the SDR luminance pass uses all RGB.
    ImageBuffer::from_fn(16, 16, |x, _| {
        Rgb([48192u16, 48192, if x % 2 == 0 { 30400 } else { 30416 }])
    })
    .save(&path)?;
    session.open(path)?;
    let flat = qa::preview(session, &Recipe::default(), 8)?;
    flat.save(out.join("flat_preview.png"))?;
    let pixel = flat[(0, 0)];
    // The first representable half below 0.5 crosses the 8-bit sRGB
    // rounding boundary. Bound the reference itself, then compare the
    // actual chart to its single measured code with no tolerance.
    let half_codes = [0.5_f64, 0.5 - 1.0 / 4096.0]
        .map(|v| ((1.055 * v.powf(1.0 / 2.4) - 0.055) * 255.).round() as u8);
    qa::record(
        out,
        "mip1.flat",
        "半精度中点与同色平场独立标定",
        flat.dimensions() == (8, 8)
            && flat.pixels().all(|p| *p == pixel)
            && pixel == Rgba([pixel[0], pixel[0], 118, 255])
            && half_codes.contains(&pixel[0]),
        json!({"flat_rgba":pixel.0,"half_codes":half_codes}),
    )?;

    // A nonopaque corner selects the wide path. Neither measured position
    // touches that corner. Keep the absolute sRGB result on the same chart.
    let mut wide = image::DynamicImage::ImageRgb8(chart).into_rgba8();
    wide[(0, 0)][3] = 127;
    let path = out.join("wide.png");
    wide.save(&path)?;
    session.open(path)?;
    let preview = qa::preview(session, &Recipe::default(), 192)?;
    preview.save(out.join("wide_preview.png"))?;
    let expected = [188, 188, 6];
    qa::record(
        out,
        "mip1.wide",
        "高精度通道保留中点和边缘绝对值",
        preview.dimensions() == (128, 192) && phase(&preview) == expected,
        json!({"center_rg_last_r":phase(&preview),"expected":expected}),
    )?;
    Ok([pixel[0], pixel[1]])
}

#[test]
#[ignore = "requires wgpu"]
fn resampling() -> Result<()> {
    qa::run("resampling", |out| {
        let chart = out.join("texture.png");
        let texture = RgbImage::from_fn(257, 384, |x, y| {
            Rgb([
                (x % 2 * 255) as u8,
                (y % 2 * 255) as u8,
                ((x * 83 + y * 57 + x * y) % 256) as u8,
            ])
        });
        texture.save(&chart)?;
        let mut session = qa::session(&chart)?;
        let [red, green] = midpoint_reference(out, &mut session, texture)?;
        session.open(&chart)?;
        // Alternating black/white lines give linear 1/2 (sRGB 188) after a
        // box reduction. The 129x193 center instead samples (128,191.5).
        // The last column of odd mips is repeated black. Its neighbor's
        // linear contribution there is respectively 1/512 and 1/256.
        for (id, edge, size, expected) in [
            ("mip0", 193, (129, 193), [0, 188, 187]),
            ("mip1", 192, (128, 192), [red, green, 6]),
            ("mip2", 96, (64, 96), [188, 188, 13]),
        ] {
            let base = check(out, &mut session, id, CropRect::default(), edge, size)?;
            let observed = phase(&base);
            qa::record(
                out,
                &format!("{id}.phase"),
                "独立黑白条纹检查采样中心与线性缩略层",
                observed == expected,
                json!({"center_rg_last_r":observed,"expected":expected}),
            )?;
        }
        let rect = CropRect {
            x: 0.137,
            y: 0.183,
            width: 0.72,
            height: 0.59,
        };
        check(out, &mut session, "fractional", rect, 155, (126, 155))?;
        // The low boundary of this crop does not round-trip through
        // (high as f32 - width as f32). Exercise both directions.
        let narrow = CropRect {
            x: 0.183,
            y: 0.137,
            width: 0.59,
            height: 0.72,
        };
        check(out, &mut session, "off_center", narrow, 155, (85, 155))?;
        Ok(())
    })
}
