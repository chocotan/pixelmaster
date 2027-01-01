//! Production GlassesGlare. Hand-labelled windows use upright, long-edge 768 fixtures.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 768;
type Rect = [u32; 4];

fn recipe(value: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_glasses_glare = value;
    r
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn compare(a: &RgbaImage, b: &RgbaImage, c: &RgbaImage, d: &RgbaImage) -> (f64, f64, u8) {
    let (mut xx, mut xy, mut yy, mut peak) = (0., 0., 0., 0);
    for ((&p, &q), (&r, &s)) in a
        .as_raw()
        .iter()
        .zip(b.as_raw())
        .zip(c.as_raw().iter().zip(d.as_raw()))
    {
        let x = f64::from(q) - f64::from(p);
        let y = f64::from(s) - f64::from(r);
        xx += x * x;
        xy += x * y;
        yy += y * y;
        peak = peak.max(q.abs_diff(s));
    }
    (
        xy / (xx * yy).sqrt().max(1.),
        (yy / xx.max(1.)).sqrt(),
        peak,
    )
}

fn orientation(
    out: &Path,
    name: &str,
    session: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (label, turns, h, v) in [
        ("rotate", 1, false, false),
        ("flip_h", 0, true, false),
        ("flip_v", 0, false, true),
        ("transpose", 1, false, true),
    ] {
        let mut render = |value| -> Result<RgbaImage> {
            let mut r = recipe(value);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut im = qa::preview(session, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut im);
            }
            if v {
                imageops::flip_vertical_in_place(&mut im);
            }
            Ok(if turns == 1 {
                imageops::rotate270(&im)
            } else {
                im
            })
        };
        let off = render(0.)?;
        let on = render(100.)?;
        ensure!(
            off.dimensions() == base.dimensions() && on.dimensions() == base.dimensions(),
            "{name} {label} 还原方向后画幅不符"
        );
        let (cos, ratio, peak) = compare(base, full, &off, &on);
        on.save(out.join(format!("{name}_{label}.png")))?;
        qa::record(
            out,
            &format!("glasses.{name}.{label}"),
            "还原旋转镜像后眼镜反光位置和幅值一致",
            off == *base && cos >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"zero_equal":off==*base,"cosine":cos,"ratio":ratio,"peak":peak}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, name: &str, crop: Option<Rect>, band: Rect, guards: &[Rect]) -> Result<()> {
    let source = if name.starts_with("DSC") {
        image::open(qa::photo(&format!("{name}.jpg"))?)?
    } else {
        image::open(
            qa::suites()
                .join("glasses_glare_50/images")
                .join(format!("{name}.png")),
        )?
    };
    let source = if let Some([x, y, w, h]) = crop {
        source.crop_imm(x, y, w, h)
    } else {
        source
    };
    let photo = source
        .resize(EDGE, EDGE, imageops::FilterType::Lanczos3)
        .to_rgb8();
    let path = out.join(format!("{name}.png"));
    photo.save(&path)?;
    let mut s = qa::session(&path)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let faces = s.analysis_snapshot().map_or(0, |a| a.context.faces.len());
    ensure!(
        base.dimensions() == photo.dimensions() && full.dimensions() == base.dimensions(),
        "{name} 画幅不符"
    );
    if name == "DSC00393" {
        return qa::record(
            out,
            "glasses.bare",
            "实拍裸脸无需祛反光，满档逐像素不变",
            faces > 0 && base == full,
            json!({"faces":faces,"changed":base.pixels().zip(full.pixels()).filter(|(a,b)|a!=b).count()}),
        );
    }
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let replay = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (cos, ratio, _) = compare(&base, &full, &base, &half);
    let (mut changed, mut outside, mut alpha, mut peak) = (0, 0, 0, 0u8);
    base.save(out.join(format!("{name}_off.png")))?;
    full.save(out.join(format!("{name}_full.png")))?;
    let mut guard_peak = vec![0u8; guards.len()];
    let mut counts = [0i64; 2];
    let mut reduction = [[0i64; 2]; 2];
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let max = [0, 1, 2]
            .map(|c| p[c].abs_diff(q[c]))
            .into_iter()
            .max()
            .unwrap();
        peak = peak.max(max);
        changed += usize::from(max >= 3);
        outside += usize::from(max > 0 && !contains(band, x, y));
        alpha += usize::from(p[3] != q[3]);
        for (i, &rect) in guards.iter().enumerate() {
            if contains(rect, x, y) {
                guard_peak[i] = guard_peak[i].max(max);
            }
        }
        let signal = |v: &image::Rgba<u8>| {
            if name == "glasses_glare_01" {
                i64::from(v[1]) - i64::from(v[0].max(v[2]))
            } else if name == "glasses_glare_02" {
                i64::from(v[2]) - i64::from(v[0].max(v[1]))
            } else {
                i64::from(v[0].min(v[1]).min(v[2]))
            }
        };
        let sample = match name {
            "glasses_glare_01" => contains([160, 232, 605, 370], x, y) && signal(p) >= 48,
            "glasses_glare_02" => contains([135, 310, 484, 406], x, y) && signal(p) >= 48,
            "glasses_glare_15" => contains([225, 246, 535, 277], x, y) && signal(p) >= 235,
            _ => false,
        };
        if sample {
            let side = usize::from(x >= base.width() / 2);
            counts[side] += 1;
            reduction[side][0] += signal(p) - signal(&half[(x, y)]);
            reduction[side][1] += signal(p) - signal(&q);
        }
    }
    let [l, t, r, b] = band;
    let w = r - l;
    let board = format!("{name}_x8.png");
    RgbImage::from_fn(4 * w, b - t, |x, y| {
        let pos = (l + x % w, t + y);
        let pixel = |im: &RgbaImage| [0, 1, 2].map(|i| im[pos][i]);
        Rgb(match x / w {
            0 => pixel(&base),
            1 => pixel(&half),
            2 => pixel(&full),
            _ => [0, 1, 2].map(|c| base[pos][c].abs_diff(full[pos][c]).saturating_mul(8)),
        })
    })
    .save(out.join(&board))?;
    qa::record(
        out,
        &format!("glasses.{name}.guards"),
        "镜框、瞳孔、非眼区与透明度保护",
        faces == 1 && outside == 0 && alpha == 0 && guard_peak.iter().all(|&p| p < 3),
        json!({"faces":faces,"band":band,"outside":outside,"alpha":alpha,"guards":guards,"peaks":guard_peak,"board":board}),
    )?;
    qa::record(
        out,
        &format!("glasses.{name}.replay"),
        "滑块归零恢复，满档重复一致",
        base == reset && full == replay,
        json!({"reset_exact":base==reset,"repeat_exact":full==replay}),
    )?;
    if name == "glasses_glare_41" {
        let fp = changed as f64 / ((r - l) * (b - t)) as f64;
        qa::record(
            out,
            "glasses.clear",
            "清透镜片无明显反光，检查整段眼带误改",
            fp <= 0.015,
            json!({"changed_ge3":changed,"peak":peak,"fraction":fp}),
        )?;
    } else {
        qa::record(
            out,
            &format!("glasses.{name}.level"),
            "满档有效，半档同向且幅值减半",
            changed >= 20 && cos >= 0.90 && (0.4..=0.6).contains(&ratio),
            json!({"changed_ge3":changed,"peak":peak,"cosine":cos,"ratio":ratio}),
        )?;
    }
    if matches!(
        name,
        "glasses_glare_01" | "glasses_glare_02" | "glasses_glare_15"
    ) {
        qa::record(
            out,
            &format!("glasses.{name}.reflection"),
            "双侧镀膜反光或白色灯光随强度递减",
            (0..2).all(|i| {
                counts[i] >= 20
                    && reduction[i][0] > 0
                    && reduction[i][1] > reduction[i][0]
                    && reduction[i][1] >= counts[i] * 5
            }),
            json!({"pixels":counts,"reduction_50_100":reduction}),
        )?;
    }
    if matches!(name, "DSC06729" | "glasses_glare_01") {
        let [x, y, r, b] = band;
        let (width, height) = ((r - x) / 2, b - y);
        let tile = s.render_region(&recipe(100.), x, y, width, height, false)?;
        let patch = imageops::crop_imm(&full, x, y, width, height).to_image();
        let peak = tile
            .rgba
            .iter()
            .zip(patch.as_raw())
            .map(|(u, v)| u.abs_diff(*v))
            .max()
            .unwrap_or(255);
        qa::record(
            out,
            &format!("glasses.{name}.tile"),
            "局部高分辨率回写与整图一致",
            tile.rgba.len() == patch.as_raw().len()
                && peak <= 1
                && patch != imageops::crop_imm(&base, x, y, width, height).to_image(),
            json!({"xywh":[x,y,width,height],"peak":peak}),
        )?;
        let path = out.join(format!("{name}_export.png"));
        s.export(
            &recipe(100.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let exported = image::open(path)?.to_rgba8();
        qa::record(
            out,
            &format!("glasses.{name}.export"),
            "眼镜祛反光原尺寸预览与 PNG 导出一致",
            full == exported && base != full,
            json!({"size":full.dimensions(),"different":full.pixels().zip(exported.pixels()).filter(|(p,q)|p!=q).count()}),
        )?;
        orientation(out, name, &mut s, &base, &full)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn glasses() -> Result<()> {
    qa::run("glasses", |out| {
        scene(
            out,
            "DSC06729",
            Some([1500, 1650, 1800, 2000]),
            [75, 240, 605, 570],
            &[
                [246, 396, 263, 410],
                [436, 371, 457, 386],
                [225, 537, 250, 543],
                [460, 488, 476, 496],
            ],
        )?;
        scene(
            out,
            "glasses_glare_01",
            None,
            [104, 160, 656, 413],
            &[
                [268, 279, 276, 286],
                [483, 279, 494, 289],
                [361, 270, 399, 282],
                [215, 378, 262, 388],
            ],
        )?;
        scene(
            out,
            "DSC08241",
            Some([2920, 1620, 600, 730]),
            [80, 205, 550, 455],
            &[
                [255, 310, 269, 322],
                [425, 310, 437, 322],
                [349, 300, 380, 312],
                [251, 412, 296, 420],
            ],
        )?;
        scene(
            out,
            "DSC08247",
            Some([3210, 1980, 600, 730]),
            [92, 250, 562, 463],
            &[
                [260, 336, 275, 352],
                [424, 331, 436, 345],
                [337, 334, 370, 347],
                [244, 442, 270, 449],
            ],
        )?;
        // The purple lens coating overlaps both irises. Test its removal
        // across the pupils separately from the unreflective black frame.
        scene(
            out,
            "glasses_glare_02",
            None,
            [80, 250, 542, 460],
            &[
                [294, 330, 324, 342],
                [186, 415, 226, 420],
                [397, 415, 437, 420],
                [487, 326, 499, 334],
            ],
        )?;
        scene(
            out,
            "glasses_glare_15",
            None,
            [110, 190, 658, 424],
            &[
                [275, 282, 287, 295],
                [474, 281, 487, 295],
                [357, 285, 409, 297],
                [251, 383, 291, 390],
            ],
        )?;
        scene(
            out,
            "glasses_glare_41",
            None,
            [130, 245, 632, 437],
            &[
                [265, 316, 283, 334],
                [484, 315, 500, 333],
                [353, 315, 416, 330],
                [245, 418, 272, 425],
            ],
        )?;
        scene(out, "DSC00393", None, [0; 4], &[])
    })
}
