//! Hair Smooth through the SDK. Human annotations use the uncropped photo
//! with its long edge at 600. Use a 2x raster for pixel and PNG comparisons.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;
type Rect = [u32; 4];

struct Scene {
    id: &'static str,
    head: Rect,
    strands: Rect,
    guards: [Rect; 3],
}

const SCENES: &[Scene] = &[
    Scene {
        id: "20250614_0034",
        head: [180, 45, 420, 242],
        strands: [224, 134, 244, 202],
        guards: [
            [259, 124, 321, 194],
            [205, 226, 295, 267],
            [194, 95, 211, 146],
        ],
    },
    Scene {
        id: "DSC04955",
        head: [95, 130, 295, 359],
        strands: [157, 168, 199, 202],
        guards: [
            [157, 212, 205, 252],
            [146, 285, 172, 312],
            [224, 132, 266, 200],
        ],
    },
    Scene {
        id: "DSC01881",
        head: [110, 40, 282, 287],
        strands: [170, 70, 217, 92],
        guards: [
            [160, 140, 234, 225],
            [176, 255, 213, 288],
            [136, 291, 289, 470],
        ],
    },
    Scene {
        id: "20250614_0056",
        head: [236, 50, 388, 175],
        strands: [287, 74, 342, 94],
        guards: [
            [277, 127, 335, 176],
            [253, 205, 285, 233],
            [374, 130, 410, 173],
        ],
    },
    Scene {
        id: "DSC09589",
        head: [145, 59, 304, 236],
        strands: [226, 101, 255, 141],
        guards: [
            [186, 146, 218, 181],
            [88, 198, 150, 254],
            [325, 85, 360, 274],
        ],
    },
    Scene {
        id: "DSC02385",
        head: [110, 33, 316, 248],
        strands: [257, 137, 282, 207],
        guards: [
            [181, 155, 231, 208],
            [149, 70, 169, 87],
            [167, 115, 177, 128],
        ],
    },
];

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_hair_smooth = amount;
    r
}

fn orientation(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    for (name, turns, h, v) in [
        ("rotate", 1, false, false),
        ("rotate_180", 2, false, false),
        ("rotate_270", 3, false, false),
        ("rotate_90_mirror", 1, true, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
        ("rotate_mirror", 3, true, false),
    ] {
        let mut render = |degree| -> Result<RgbaImage> {
            let mut r = recipe(degree);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut frame = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if v {
                imageops::flip_vertical_in_place(&mut frame);
            }
            Ok(match turns {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            })
        };
        let neutral = render(0.)?;
        let edited = render(100.)?;
        ensure!(
            neutral.dimensions() == base.dimensions() && edited.dimensions() == base.dimensions(),
            "头发柔顺方向还原后画幅不符"
        );
        let (mut aa, mut ab, mut bb, mut peak, mut changed) = (0., 0., 0., 0u8, 0usize);
        for (((&a, &b), &c), &d) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(neutral.as_raw())
            .zip(edited.as_raw())
        {
            let x = f64::from(b) - f64::from(a);
            let y = f64::from(d) - f64::from(c);
            aa += x * x;
            ab += x * y;
            bb += y * y;
            peak = peak.max(b.abs_diff(d));
            changed += usize::from(b != d);
        }
        let ratio = (bb / aa.max(1.)).sqrt();
        let cosine = ab / (aa * bb).sqrt().max(1.);
        qa::record(
            out,
            &format!("hair_smooth.{name}"),
            "还原画布方向后发丝、保护区及幅度一致",
            neutral == *base && peak == 0 && cosine >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"base_equal":neutral == *base,"cosine":cosine,"effect_ratio":ratio,"peak":peak,"different_channels":changed}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, a: &Scene) -> Result<()> {
    let id = a.id;
    let path = out.join(format!("{id}.png"));
    image::open(qa::photo(&format!("{id}.jpg"))?)?
        .resize(EDGE, EDGE, imageops::FilterType::Triangle)
        .to_rgb8()
        .save(&path)?;
    let mut s = qa::session(&path)?;
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let an = s.analysis_snapshot().context("首次头发柔顺没有人物分析")?;
    let faces = an.context.faces.len();
    let bank = an.bank().context("头发柔顺缺少人物分割")?;
    let (pw, ph) = (an.proxy_width, an.proxy_height);
    let mut unowned = 0usize;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let first = qa::preview(&mut s, &recipe(1.), EDGE)?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let dim = base.dimensions();
    ensure!(
        dim.0.max(dim.1) == EDGE && [&first, &half, &full].iter().all(|f| f.dimensions() == dim),
        "{id} 无法按源图坐标核验头发"
    );
    let scale = |r: Rect| r.map(|v| 2 * v);
    let [l, t, r, b] = scale(a.head);
    let [x0, y0, x1, y1] = scale(a.strands);
    let guards = a.guards.map(scale);
    let (mut spill, mut alpha, mut peaks) = (0u8, 0u8, [0u8; 3]);
    let (mut affected, mut details, mut strand_hits, mut peak) = (0usize, 0usize, 0usize, 0u8);
    let (mut activity, mut crossing, mut gradient) = (0usize, 0usize, [0f64; 2]);
    for (x, y, p) in base.enumerate_pixels() {
        let at = (x, y);
        let diff = |f: &RgbaImage| (0..3).map(|c| p[c].abs_diff(f[at][c])).max().unwrap();
        let d = diff(&full);
        let any = d.max(diff(&half)).max(diff(&first));
        if any > 0 {
            let i = ((y * ph / dim.1) * pw + x * pw / dim.0) as usize;
            let hair = (0..bank.slots()).any(|slot| {
                let v = bank.slot(i, slot);
                v[Sem::Hair as usize] & v[Sem::WholePerson as usize] >= 204
                    && v[Sem::Clothes as usize] < 128
                    && v[Sem::AllSkin as usize] < 128
            });
            let hat = an.hat_mask.as_ref().is_some_and(|m| m[i] >= 128);
            unowned += usize::from(!hair || hat);
        }
        for f in [&first, &half, &full] {
            alpha = alpha.max(p[3].abs_diff(f[at][3]));
        }
        for (k, &[u, v, w, h]) in guards.iter().enumerate() {
            if (u..w).contains(&x) && (v..h).contains(&y) {
                peaks[k] = peaks[k].max(any);
            }
        }
        if !(l..r).contains(&x) || !(t..b).contains(&y) {
            spill = spill.max(any);
            continue;
        }
        affected += usize::from(d >= 3);
        peak = peak.max(d);
        details += usize::from(first[at] != full[at]);
        if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
            strand_hits += usize::from(d >= 3);
            for (k, f) in [&base, &full].iter().enumerate() {
                for neighbor in [(x + 1, y), (x, y + 1)] {
                    for c in 0..3 {
                        gradient[k] += f64::from(f[at][c].abs_diff(f[neighbor][c]));
                    }
                }
            }
        }
        // F remains at full strength for every positive degree. Only M1's
        // common signed detail varies, linearly until byte saturation.
        for c in 0..3 {
            let (a, b, m) = (first[at][c], full[at][c], half[at][c]);
            if a != b && a.min(b) > 0 && a.max(b) < 255 {
                activity += 1;
                let expected = f64::from(a) + (f64::from(b) - f64::from(a)) * 49. / 99.;
                crossing += usize::from((f64::from(m) - expected).abs() > 1.01);
            }
        }
    }
    let retention = gradient[1] / gradient[0].max(1.);
    qa::record(
        out,
        &format!("hair_smooth.{id}.effect"),
        "首次编辑与非零档位细节响应，细发保留",
        cold && faces > 0
            && affected >= 20
            && details >= 20
            && strand_hits >= 5
            && retention > 0.5
            && activity > 0
            && crossing == 0,
        json!({"cold":cold,"faces":faces,"dimensions":dim,"hair_ge3":affected,"peak":peak,
            "changed_1_to_100":details,"strand_rect":[x0,y0,x1,y1],"strand_ge3":strand_hits,
            "gradient_ratio":retention,"linear_channels":activity,"outliers":crossing}),
    )?;
    qa::record(
        out,
        &format!("hair_smooth.{id}.guard"),
        "五官、遮挡物、背景和透明度保护",
        peaks == [0; 3] && spill == 0 && alpha == 0 && unowned == 0,
        json!({"guard_rects":guards,"guard_peaks":peaks,"spill_peak":spill,"alpha_peak":alpha,"non_hair_changes":unowned}),
    )?;
    if id == "DSC01881" {
        // A narrow microphone below the chin must not veto the dark hair
        // beside it. These strands were fully lost with a center-only veto.
        let [x0, y0, x1, y1] = scale([137, 260, 146, 268]);
        let mut adjacent = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                adjacent +=
                    usize::from((0..3).any(|c| base[(x, y)][c].abs_diff(full[(x, y)][c]) >= 3));
            }
        }
        qa::record(
            out,
            "hair_smooth.mic_strands",
            "话筒旁的暗发保留修整效果",
            adjacent >= ((x1 - x0) * (y1 - y0) / 2) as usize,
            json!({"rect":[x0,y0,x1,y1],"ge3":adjacent,"pixels":(x1-x0)*(y1-y0)}),
        )?;
    }
    let w = r - l;
    RgbImage::from_fn(4 * w, b - t, |x, y| {
        let xy = (l + x % w, t + y);
        let p = |f: &RgbaImage| [0, 1, 2].map(|c| f[xy][c]);
        Rgb(match x / w {
            0 => p(&base),
            1 => p(&half),
            2 => p(&full),
            _ => [0, 1, 2].map(|c| base[xy][c].abs_diff(full[xy][c]).saturating_mul(8)),
        })
    })
    .save(out.join(format!("{id}_0_50_100_x8.png")))?;
    if id == "20250614_0034" {
        orientation(out, &mut s, &base, &full)?;
        let path = out.join("full.png");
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
        let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
        qa::record(
            out,
            "hair_smooth.export",
            "同尺寸 PNG 和预览逐像素相同，归零恢复",
            exported == full && reset == base,
            json!({"dimensions":exported.dimensions(),"export_equal":exported == full,"reset_equal":reset == base}),
        )?;
    }
    Ok(())
}

// Integrate the signed correction on the native patch. Comparing colors of
// two differently downsampled unedited photos would measure the base filter.
fn check_scale(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    edit: &RgbaImage,
    [x, y, pw, ph]: Rect,
    (w, h): (u32, u32),
) -> Result<()> {
    let off = qa::preview(s, &recipe(0.), EDGE)?;
    let on = qa::preview(s, &recipe(100.), EDGE)?;
    ensure!(off.dimensions() == on.dimensions(), "缩放预览画幅变化");
    let (sx, sy) = (w as f64 / on.width() as f64, h as f64 / on.height() as f64);
    let (mut aa, mut ab, mut bb, mut peak) = (0., 0., 0., 0f64);
    let mut worst = json!(null);
    let mut clamped_peak = 0f64;
    for j in (y as f64 / sy).ceil() as u32..((y + ph) as f64 / sy).floor() as u32 {
        let top = j as f64 * sy - y as f64;
        let bottom = top + sy;
        for i in (x as f64 / sx).ceil() as u32..((x + pw) as f64 / sx).floor() as u32 {
            let left = i as f64 * sx - x as f64;
            let right = left + sx;
            let mut sum = [0.; 3];
            for v in top as u32..(bottom.ceil() as u32).min(ph) {
                let wy = bottom.min((v + 1) as f64) - top.max(v as f64);
                for u in left as u32..(right.ceil() as u32).min(pw) {
                    let wx = right.min((u + 1) as f64) - left.max(u as f64);
                    for c in 0..3 {
                        sum[c] +=
                            (f64::from(edit[(u, v)][c]) - f64::from(base[(u, v)][c])) * wx * wy;
                    }
                }
            }
            for c in 0..3 {
                let a = sum[c] / (sx * sy);
                let b = f64::from(on[(i, j)][c]) - f64::from(off[(i, j)][c]);
                aa += a * a;
                ab += a * b;
                bb += b * b;
                let before = f64::from(off[(i, j)][c]);
                let expected = (before + a).clamp(0., 255.);
                clamped_peak = clamped_peak.max((expected - f64::from(on[(i, j)][c])).abs());
                if (a - b).abs() > peak {
                    worst = json!({"xyc":[i,j,c],"off":before,"on":on[(i,j)][c],"native_mean":a});
                    peak = (a - b).abs();
                }
            }
        }
    }
    if peak > 1. {
        off.save(out.join("scaled_off.png"))?;
        on.save(out.join("scaled_on.png"))?;
    }
    let cos = ab / (aa * bb).sqrt().max(1.);
    let ratio = (bb / aa.max(1.)).sqrt();
    qa::record(
        out,
        "hair_smooth.scale",
        "缩放预览与原尺寸发丝修正方向、幅度一致",
        cos >= 0.98 && (0.95..=1.05).contains(&ratio) && peak <= 1.,
        json!({"xywh":[x,y,pw,ph],"cosine":cos,"effect_ratio":ratio,"peak":peak,"peak_after_clip":clamped_peak,"worst":worst,"preview":on.dimensions()}),
    )
}

// The original JPEG exercises the >2048 analysis proxy and the second
// downsample before M0. The left strand patch extends across the music stand.
fn native(out: &Path) -> Result<()> {
    let path = qa::photo("20250614_0034.jpg")?;
    let (w, h) = image::image_dimensions(&path)?;
    let mut s = qa::session(&path)?;
    let scale = |v| v * w / 600u32;
    let (x, y, pw, ph) = (scale(210), scale(120), scale(60), scale(130));
    let mut render = |degree, rotated| -> Result<RgbaImage> {
        let mut r = recipe(degree);
        r.params.crop.quarter_turns = u8::from(rotated);
        let (u, v, rw, rh) = if rotated {
            (h - y - ph, x, ph, pw)
        } else {
            (x, y, pw, ph)
        };
        let patch = s.render_region(&r, u, v, rw, rh, false)?;
        let pixels = RgbaImage::from_raw(rw, rh, patch.rgba).context("无法回读原片发区")?;
        Ok(if rotated {
            imageops::rotate270(&pixels)
        } else {
            pixels
        })
    };
    let edited = render(100., false)?;
    let base = render(0., false)?;
    let rotated = render(100., true)?;
    let neutral = render(0., true)?;
    let (mut hits, mut stand_peak, mut drift) = (0usize, 0u8, 0u8);
    for (u, v, p) in base.enumerate_pixels() {
        let d = (0..3)
            .map(|c| p[c].abs_diff(edited[(u, v)][c]))
            .max()
            .unwrap();
        if y + v >= scale(228) {
            stand_peak = stand_peak.max(d);
        } else {
            hits += usize::from(d >= 3);
        }
        for c in 0..4 {
            drift = drift.max(edited[(u, v)][c].abs_diff(rotated[(u, v)][c]));
        }
    }
    let dest = out.join("native.png");
    s.export(
        &recipe(100.),
        ExportOptions {
            path: dest.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let export = image::open(dest)?.into_rgba8();
    ensure!(export.dimensions() == (w, h), "原片导出尺寸变化");
    let same = imageops::crop_imm(&export, x, y, pw, ph).to_image() == edited;
    check_scale(out, &mut s, &base, &edited, [x, y, pw, ph], (w, h))?;
    if drift > 0 {
        rotated.save(out.join("native_restored.png"))?;
    }
    qa::record(
        out,
        "hair_smooth.native",
        "原片头发、谱架、90° 旋转和 PNG 导出裁片逐像素核对",
        hits >= 100 && stand_peak == 0 && base == neutral && drift == 0 && same,
        json!({"source":[w,h],"xywh":[x,y,pw,ph],"changed_ge3":hits,"stand_peak":stand_peak,
             "base_equal":base==neutral,"rotation_peak":drift,"export_equal":same}),
    )?;
    RgbImage::from_fn(3 * pw, ph, |u, v| {
        let xy = (u % pw, v);
        Rgb([0, 1, 2].map(|c| match u / pw {
            0 => base[xy][c],
            1 => edited[xy][c],
            _ => base[xy][c].abs_diff(edited[xy][c]).saturating_mul(8),
        }))
    })
    .save(out.join("native_0_100_x8.png"))?;
    Ok(())
}

fn pair(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let both = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let an = s.analysis_snapshot().context("双人合照未生成人物分析")?;
    let faces = &an.context.faces;
    ensure!(
        faces.len() == 2 && base.dimensions() == (800, 1200),
        "双人合照画幅或检出数量不符"
    );
    let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
    for idx in 0..2 {
        let mut r = recipe(100.);
        r.params.active_face = idx as f32;
        let on = qa::preview(&mut s, &r, EDGE)?;
        ensure!(
            on.dimensions() == base.dimensions(),
            "双人照片选人后画幅变化"
        );
        let (mut hit, mut other, mut mismatch) = (0usize, 0usize, 0usize);
        for (x, y, p) in base.enumerate_pixels() {
            let q = on[(x, y)];
            if (x < 380) == (idx == left) {
                hit += usize::from((0..3).any(|c| p[c].abs_diff(q[c]) >= 3));
                mismatch += usize::from(q != both[(x, y)]);
            } else {
                other += usize::from(q != *p);
            }
        }
        qa::record(
            out,
            &format!("hair_smooth.person_{idx}"),
            "双人只改变所选一人，与全选时该人物一致",
            hit >= 20 && other == 0 && mismatch == 0,
            json!({"selected":idx,"left_index":left,"selected_ge3":hit,"other_changes":other,"all_vs_one":mismatch}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_smooth() -> Result<()> {
    qa::run("hair_smooth", |out| {
        native(out)?;
        for a in SCENES {
            scene(out, a).with_context(|| format!("头发柔顺 {}", a.id))?;
        }
        pair(out)
    })
}
