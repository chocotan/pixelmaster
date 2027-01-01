//! The legacy eyeRed field controls sclera whitening, independently of eye redness removal.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{Backend, ExportOptions, Recipe, SdkConfig, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;
type Rect = [u32; 4];

// Manually read from the neutral SDK preview so the parser cannot grade its own output.
struct Scene {
    name: &'static str,
    eyes: [Rect; 2],
    iris: [Rect; 2],
    guard: &'static str,
}

const SCENES: &[Scene] = &[
    Scene {
        name: "DSC00476",
        eyes: [[336, 326, 419, 370], [460, 331, 546, 376]],
        iris: [[374, 341, 384, 350], [498, 347, 508, 356]],
        guard: "红色戏妆和眼旁手指",
    },
    Scene {
        name: "DSC06729",
        eyes: [[342, 449, 396, 481], [428, 437, 486, 469]],
        iris: [[367, 459, 374, 466], [454, 447, 461, 454]],
        guard: "红色美瞳和镜框",
    },
    Scene {
        name: "DSC01881",
        eyes: [[318, 292, 380, 328], [419, 300, 484, 335]],
        iris: [[349, 307, 357, 315], [442, 313, 450, 321]],
        guard: "深色虹膜、眉毛与眼外皮肤",
    },
];

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn recipe(strength: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.eye_red = strength;
    r
}

fn whiten_increment(
    out: &Path,
    session: &mut Session,
    scene: &Scene,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    let mut both = recipe(100.);
    both.params.retouch_eye_redness = 100.;
    // Change the geometry on one scene to force a cold joint inference as well
    // as checking the other scenes' reuse of the already computed white endpoint.
    both.params.crop.flip_h = scene.name == "DSC01881";
    let mut render = |r: &Recipe| -> Result<RgbaImage> {
        let mut frame = qa::preview(session, r, EDGE)?;
        if r.params.crop.flip_h {
            imageops::flip_horizontal_in_place(&mut frame);
        }
        Ok(frame)
    };
    let joint = render(&both)?;
    both.params.eye_red = 0.;
    let cleaned = render(&both)?;
    ensure!(
        base.dimensions() == cleaned.dimensions() && base.dimensions() == joint.dimensions(),
        "eye cleaning changed dimensions"
    );
    let mut error = [0usize; 2];
    let mut peak = [0; 2];
    let mut cleaned_pixels = [0usize; 2];
    for (k, &[l, t, r, b]) in scene.eyes.iter().enumerate() {
        for y in t..b {
            for x in l..r {
                let p = (x, y);
                cleaned_pixels[k] += usize::from(base[p] != cleaned[p]);
                for c in 0..3 {
                    let a = i32::from(full[p][c]) - i32::from(base[p][c]);
                    let d = i32::from(joint[p][c]) - i32::from(cleaned[p][c]);
                    peak[k] = peak[k].max(a.abs_diff(d));
                    error[k] += usize::from(a.abs_diff(d) > 2);
                }
            }
        }
    }
    qa::record(
        out,
        &format!("{}.joint", scene.name),
        "开启祛红血丝后眼白净化增量一致",
        cleaned_pixels.iter().all(|&n| n > 0) && error == [0; 2],
        json!({"peak_error":peak,"channels_gt2":error,"redness_active":cleaned_pixels,
            "mirror_before_joint":both.params.crop.flip_h}),
    )
}

fn orientations(
    out: &Path,
    session: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    resized: bool,
) -> Result<()> {
    for (key, turns, flip_h, flip_v) in [
        ("rotate", 1, false, false),
        ("turn180", 2, false, false),
        ("turn270", 3, false, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
        ("diagonal", 1, true, false),
        ("antidiagonal", 1, false, true),
    ] {
        let mut render = |strength| -> Result<RgbaImage> {
            let mut r = recipe(strength);
            r.params.crop.flip_h = flip_h;
            r.params.crop.flip_v = flip_v;
            r.params.crop.quarter_turns = turns;
            let mut f = qa::preview(session, &r, EDGE)?;
            if flip_h {
                imageops::flip_horizontal_in_place(&mut f);
            }
            if flip_v {
                imageops::flip_vertical_in_place(&mut f);
            }
            Ok(match turns {
                1 => imageops::rotate270(&f),
                2 => imageops::rotate180(&f),
                3 => imageops::rotate90(&f),
                _ => f,
            })
        };
        let off = render(0.)?;
        let on = render(100.)?;
        ensure!(
            on.dimensions() == base.dimensions() && off.dimensions() == base.dimensions(),
            "orientation changed dimensions"
        );
        let (mut x2, mut y2, mut dot, mut peak) = (0., 0., 0., 0);
        let (mut neutral_peak, mut neutral_channels) = (0, 0usize);
        for ((a, b), (c, d)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(off.as_raw().iter().zip(on.as_raw()))
        {
            let x = f64::from(*b) - f64::from(*a);
            let y = f64::from(*d) - f64::from(*c);
            neutral_peak = neutral_peak.max(a.abs_diff(*c));
            neutral_channels += usize::from(a != c);
            peak = peak.max((x - y).abs() as u32);
            x2 += x * x;
            y2 += y * y;
            dot += x * y;
        }
        let ratio = (y2 / x2.max(1.)).sqrt();
        let cos = dot / (x2 * y2).sqrt().max(1.);
        qa::record(
            out,
            key,
            "眼白净化在旋转和翻转后的方向及幅度",
            neutral_peak <= u8::from(resized)
                && peak <= 2
                && (0.95..=1.05).contains(&ratio)
                && cos >= 0.99,
            json!({"turns":turns,"flip_h":flip_h,"flip_v":flip_v,"ratio":ratio,
                "cosine":cos,"peak_diff":peak,"neutral_equal":base==&off,
                "resized":resized,"neutral_peak":neutral_peak,"neutral_channels":neutral_channels}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, s: &Scene, gpu_only: bool) -> Result<()> {
    let path = qa::photo(&format!("{}.jpg", s.name))?;
    // A different acceptance group may have already analyzed this photo.
    let mut config = SdkConfig {
        backend: Backend::Cpu,
        cache_dir: Some(out.join(if gpu_only { "gpu" } else { "cold" })),
        ..SdkConfig::from_environment()?
    };
    if gpu_only {
        config.retouch_models_dir = None;
    }
    let mut session = Session::new(config)?;
    session.open(&path)?;
    let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
    ensure!(
        base.dimensions() == (800, EDGE),
        "unexpected preview dimensions"
    );
    let fresh = session.analysis_snapshot().is_none();
    let half = qa::preview(&mut session, &recipe(50.), EDGE)?;
    let full = qa::preview(&mut session, &recipe(100.), EDGE)?;
    let models = session
        .revision_snapshot()?
        .map(|v| v.sdk.retouch.models)
        .unwrap_or_default();
    let reset = qa::preview(&mut session, &recipe(0.), EDGE)?;
    ensure!(
        [&half, &full, &reset]
            .iter()
            .all(|v| v.dimensions() == base.dimensions()),
        "preview size changed"
    );
    let name = if gpu_only {
        format!("{}.gpu", s.name)
    } else {
        s.name.to_owned()
    };
    let routed = if gpu_only {
        models.is_empty()
    } else {
        models
            .iter()
            .any(|m| m.id.contains("whiten") && m.session_loaded)
    };
    qa::record(
        out,
        &format!("{name}.first_edit"),
        if gpu_only {
            "未配置精修目录时使用眼白 GPU 算法"
        } else {
            "首次编辑按需分析并加载净化模型"
        },
        fresh && session.analysis_snapshot().is_some() && routed,
        json!({"initially_unanalyzed":fresh,"gpu_only":gpu_only,"models":models}),
    )?;
    let mut energy = [[0f64; 2]; 2];
    let mut count = [0usize; 2];
    let mut dot = [0f64; 2];
    let mut rgb = [[0i64; 3]; 2];
    let mut chroma = [0i64; 2];
    let (mut outside, mut iris, mut alpha) = (0, 0, 0);
    let x0 = s.eyes[0][0] - 20;
    let y0 = s.eyes[0][1].min(s.eyes[1][1]) - 20;
    let w = s.eyes[1][2] + 20 - x0;
    let h = s.eyes[0][3].max(s.eyes[1][3]) + 20 - y0;
    let mut board = RgbImage::new(4 * w, h);
    for (x, y, a) in base.enumerate_pixels() {
        let b = half[(x, y)];
        let c = full[(x, y)];
        if (x0..x0 + w).contains(&x) && (y0..y0 + h).contains(&y) {
            for (col, p) in [a, &b, &c].into_iter().enumerate() {
                board[(x - x0 + w * col as u32, y - y0)] = Rgb([p[0], p[1], p[2]]);
            }
            board[(x - x0 + 3 * w, y - y0)] =
                Rgb([0, 1, 2].map(|i| a[i].abs_diff(c[i]).saturating_mul(8)));
        }
        if *a == b && *a == c {
            continue;
        }
        alpha += usize::from(a[3] != b[3] || a[3] != c[3]);
        let d = [0, 1, 2].map(|i| {
            [
                i32::from(b[i]) - i32::from(a[i]),
                i32::from(c[i]) - i32::from(a[i]),
            ]
        });
        let peak = d.iter().flatten().map(|v| v.abs()).max().unwrap();
        if s.iris.iter().any(|&r| inside(r, x, y)) {
            iris = iris.max(peak);
        }
        let Some(k) = s.eyes.iter().position(|&r| inside(r, x, y)) else {
            outside += 1;
            continue;
        };
        count[k] += usize::from(d.iter().any(|v| v[1].abs() >= 3));
        // A cool sclera can already have B > R. Measure neutralization without
        // assuming red is always the largest channel or enforcing a fixed hue.
        let spread =
            |p: &image::Rgba<u8>| i64::from(p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]));
        chroma[k] += spread(&c) - spread(a);
        for (i, [u, v]) in d.into_iter().enumerate() {
            rgb[k][i] += i64::from(v);
            energy[k][0] += f64::from(u * u);
            energy[k][1] += f64::from(v * v);
            dot[k] += f64::from(u * v);
        }
    }
    let ratio = energy.map(|[a, b]| (a / b.max(1.)).sqrt());
    let cos = [0, 1].map(|k| dot[k] / (energy[k][0] * energy[k][1]).sqrt().max(1.));
    let luma = rgb.map(|[r, g, b]| (299 * r + 587 * g + 114 * b) as f64 / 1000.);
    let board_name = format!("{name}_x8.png");
    board.save(out.join(&board_name))?;
    qa::record(
        out,
        &format!("{name}.strength"),
        "眼白净化双眼半档到满档连续同向",
        (0..2).all(|k| {
            count[k] >= 4
                && (0.40..=0.65).contains(&ratio[k])
                && cos[k] >= 0.90
                && chroma[k] < 0
                && rgb[k][1] > rgb[k][0]
                && if gpu_only {
                    rgb[k][0] < 0
                } else {
                    luma[k] > 0.
                }
        }),
        json!({"windows":s.eyes,"active_ge3":count,"half_ratio":ratio,"half_cosine":cos,"rgb_signed_sum":rgb,
            "delta_chroma_sum":chroma,"delta_luma_sum":luma,"board":board_name}),
    )?;
    qa::record(
        out,
        &format!("{name}.guard"),
        "虹膜、眼外及透明度保护，归零无残留",
        iris == 0 && alpha == 0 && outside == 0 && reset == base,
        json!({"iris":s.iris,"iris_peak":iris,"guard":s.guard,"outside_changed":outside,"alpha_changed":alpha,"reset_equal":reset==base}),
    )?;
    if !gpu_only {
        whiten_increment(out, &mut session, s, &base, &full)?;
    }
    if name == "DSC00476" {
        let (width, height) = image::image_dimensions(&path)?;
        orientations(
            out,
            &mut session,
            &base,
            &full,
            (width, height) != base.dimensions(),
        )?;
    }
    // The full-width preview contract is 4096 px. Use a native portrait whose
    // long side still fits after turning it into a landscape.
    if name == "DSC01881" || gpu_only {
        let (width, height) = image::image_dimensions(&path)?;
        let mut edit = recipe(100.);
        edit.params.crop.quarter_turns = u8::from(!gpu_only);
        let dims = if gpu_only {
            (width, height)
        } else {
            (height, width)
        };
        let mut neutral = edit.clone();
        neutral.params.eye_red = 0.;
        let off = qa::preview(&mut session, &neutral, width.max(height))?;
        let preview = qa::preview(&mut session, &edit, width.max(height))?;
        let path = out.join(if gpu_only { "gpu.png" } else { "turned.png" });
        session.export(
            &edit,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let png = image::open(path)?.into_rgba8();
        let peak = preview
            .as_raw()
            .iter()
            .zip(png.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or_default();
        if preview != png {
            preview.save(out.join(format!("{name}.preview.png")))?;
            off.save(out.join(format!("{name}.neutral.png")))?;
        }
        qa::record(
            out,
            if gpu_only { "gpu_export" } else { "export" },
            if gpu_only {
                "兼容 GPU 去红原尺寸预览与 PNG 导出一致"
            } else {
                "旋转后原尺寸眼白净化预览与 PNG 导出一致"
            },
            png.dimensions() == dims && preview == png && preview != off,
            json!({"size":png.dimensions(),"peak":peak,"changed":preview.pixels().zip(off.pixels()).filter(|(a,b)|a!=b).count(),
                "mismatch":preview.pixels().zip(png.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn red_eye() -> Result<()> {
    qa::run("red_eye", |out| {
        let accepted = [-1., 101., f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .map(|v| recipe(v).validate().is_ok());
        qa::record(
            out,
            "range",
            "净化强度只接受有限的 0 到 100",
            !accepted.contains(&true),
            json!({"invalid_accepted":accepted}),
        )?;
        for s in SCENES {
            scene(out, s, false)?;
        }
        scene(out, &SCENES[0], true)?;
        let mut session = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
        let full = qa::preview(&mut session, &recipe(100.), EDGE)?;
        let models = session
            .revision_snapshot()?
            .map(|v| v.sdk.retouch.models)
            .unwrap_or_default();
        qa::record(
            out,
            "faceless",
            "无人脸时不运行眼白净化且像素不变",
            base == full && models.is_empty(),
            json!({"equal":base==full,"models":models}),
        )
    })
}
