//! AI 双眼皮. Manually annotated eye bands and protected areas on 768 px portraits.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
struct Scene {
    name: &'static str,
    crop: Option<Rect>,
    band: Rect,
    protected: &'static [Rect],
    // Some(false) is an eye that must stay unchanged, None allows an occluded eye to be skipped.
    eyes: [Option<bool>; 2],
}

fn recipe(degree: f32, style: u8) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_eyelid = degree;
    r.params.retouch_eyelid_style = style.into();
    r
}

fn diff(a: &RgbaImage, b: &RgbaImage, scene: &Scene) -> Result<([u32; 2], u8, u32, u8)> {
    ensure!(a.dimensions() == b.dimensions(), "双眼皮改变画布尺寸");
    let mut active = [0, 0];
    let (mut guard, mut outside, mut peak) = (0, 0, 0);
    let [l, t, r, d] = scene.band;
    for (x, y, p) in a.enumerate_pixels() {
        let q = b[(x, y)];
        if *p == q {
            continue;
        }
        let delta = (0..3).map(|i| p[i].abs_diff(q[i])).max().unwrap();
        peak = peak.max(delta);
        if p[3] != q[3] || !(l..r).contains(&x) || !(t..d).contains(&y) {
            outside += 1;
        }
        if scene
            .protected
            .iter()
            .any(|&[x0, y0, x1, y1]| (x0..x1).contains(&x) && (y0..y1).contains(&y))
        {
            guard = guard.max(delta);
        }
        active[usize::from(x >= (l + r) / 2)] += u32::from(delta >= 3);
    }
    Ok((active, guard, outside, peak))
}

fn board(
    out: &Path,
    name: &str,
    [l, t, r, b]: Rect,
    base: &RgbaImage,
    rows: &[RgbaImage],
) -> Result<()> {
    let (w, h) = (r - l, b - t);
    RgbImage::from_fn(w * 3, h * rows.len() as u32, |x, y| {
        let pt = (l + x % w, t + y % h);
        let a = base[pt];
        let c = rows[(y / h) as usize][pt];
        Rgb([0, 1, 2].map(|i| match x / w {
            0 => a[i],
            1 => c[i],
            _ => a[i].abs_diff(c[i]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{name}_x8.png")))?;
    Ok(())
}

fn controls(
    out: &Path,
    s: &mut Session,
    scene: &Scene,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    let id = scene.name;
    let mut rows = vec![full.clone()];
    let mut states = Vec::new();
    let mut ok = true;
    for style in 1..=5 {
        let frame = qa::preview(s, &recipe(100., style), 768)?;
        let (active, guard, outside, peak) = diff(base, &frame, scene)?;
        let distinct = rows.iter().all(|f| f != &frame);
        ok &= distinct && guard == 0 && outside == 0 && active.iter().all(|&n| n > 0);
        states.push(json!({"style":style,"active_ge3":active,"guard":guard,"outside":outside,"peak":peak,"distinct":distinct}));
        rows.push(frame);
    }
    board(out, &format!("{id}_styles"), scene.band, base, &rows)?;
    qa::record(
        out,
        &format!("{id}.styles"),
        "双眼皮六种样式双眼响应与保护",
        ok,
        json!(states),
    )?;

    let mut adjustments = Vec::new();
    for (i, label) in [
        "宽度",
        "长度",
        "眼头高度",
        "眼尾高度",
        "眼头长度",
        "眼尾长度",
    ]
    .iter()
    .enumerate()
    {
        // In the stage-makeup portrait, the outer ends of the default line
        // sit entirely inside the protected lash mask. Keep that negative
        // check, then measure the length on visible skin at the wider setting.
        let covered = i == 5 && id == "DSC01881";
        let mut frames = Vec::new();
        let mut metrics = Vec::new();
        let mut ok = true;
        for v in [0., 100.] {
            let mut r = recipe(100., 0);
            let p = &mut r.params;
            match i {
                0 => p.retouch_eyelid_width = v,
                1 => p.retouch_eyelid_length = v,
                2 => p.retouch_eyelid_medial_height = v,
                3 => p.retouch_eyelid_lateral_height = v,
                4 => p.retouch_eyelid_medial_length = v,
                _ => p.retouch_eyelid_lateral_length = v,
            }
            let f = qa::preview(s, &r, 768)?;
            let (active, _, _, peak) = diff(full, &f, scene)?;
            let (_, guard, outside, _) = diff(base, &f, scene)?;
            ok &= guard == 0 && outside == 0 && (covered || active.iter().all(|&n| n > 0));
            metrics.push(json!({"value":v,"vs_default_ge3":active,"peak":peak,"guard":guard,"outside":outside}));
            frames.push(f);
        }
        if covered {
            let mut visible = Vec::new();
            for length in [50., 0., 100.] {
                let mut r = recipe(100., 0);
                r.params.retouch_eyelid_width = 100.;
                r.params.retouch_eyelid_lateral_length = length;
                visible.push(qa::preview(s, &r, 768)?);
            }
            let mut response = Vec::new();
            for f in &visible[1..] {
                let (n, _, _, peak) = diff(&visible[0], f, scene)?;
                let (_, guard, outside, _) = diff(base, f, scene)?;
                ok &= n.iter().all(|&v| v > 0) && guard == 0 && outside == 0;
                response
                    .push(json!({"vs_default_ge3":n,"peak":peak,"guard":guard,"outside":outside}));
            }
            ok &= visible[1] != visible[2];
            board(
                out,
                &format!("{id}_tail"),
                scene.band,
                &visible[0],
                &visible[1..],
            )?;
            metrics.push(
                json!({"occluded_at_width":50,"visible_at_width":100,"visible_endpoints":response}),
            );
        }
        qa::record(
            out,
            &format!("{id}.geometry.{i}"),
            &format!("双眼皮{label}三档及保护"),
            ok && frames[0] != frames[1],
            json!(metrics),
        )?;
        adjustments.extend(frames);
    }
    board(
        out,
        &format!("{id}_geometry"),
        scene.band,
        full,
        &adjustments,
    )?;
    let mut disabled = recipe(0., 3);
    disabled.params.retouch_eyelid_width = 100.;
    let reset = qa::preview(s, &disabled, 768)?;
    let again = qa::preview(s, &recipe(100., 0), 768)?;
    qa::record(
        out,
        &format!("{id}.reset"),
        "双眼皮归零、样式独立性与缓存重放",
        reset == *base && again == *full,
        json!({"reset":reset==*base,"replay":again==*full}),
    )?;
    Ok(())
}

fn orientations(
    out: &Path,
    s: &mut Session,
    scene: &Scene,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    let mut frames = Vec::new();
    for (mode, turn, h, v) in [
        ("turn", 1, false, false),
        ("halfturn", 2, false, false),
        ("reverse", 3, false, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
        ("transpose", 1, true, false),
        ("antitranspose", 1, false, true),
    ] {
        let mut render = |degree| -> Result<RgbaImage> {
            let mut r = recipe(degree, 0);
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut f = qa::preview(s, &r, 768)?;
            if h {
                imageops::flip_horizontal_in_place(&mut f);
            }
            if v {
                imageops::flip_vertical_in_place(&mut f);
            }
            Ok(match turn {
                1 => imageops::rotate270(&f),
                2 => imageops::rotate180(&f),
                3 => imageops::rotate90(&f),
                _ => f,
            })
        };
        let zero = render(0.)?;
        let edit = render(100.)?;
        let (active, guard, outside, peak) = diff(&zero, &edit, scene)?;
        let (mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64);
        for ((&a, &b), (&c, &d)) in base
            .iter()
            .zip(full.iter())
            .zip(zero.iter().zip(edit.iter()))
        {
            let x = f64::from(b) - f64::from(a);
            let y = f64::from(d) - f64::from(c);
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        let cos = ab / (aa * bb).sqrt().max(1.);
        let ratio = (bb / aa.max(1.)).sqrt();
        qa::record(
            out,
            &format!("{}.{}", scene.name, mode),
            "双眼皮旋转镜像后折痕位置与幅度",
            zero == *base
                && cos >= 0.99
                && (0.95..=1.05).contains(&ratio)
                && guard == 0
                && outside == 0,
            json!({"cos":cos,"ratio":ratio,"active_ge3":active,"guard":guard,"outside":outside,"peak":peak,"neutral":zero==*base}),
        )?;
        frames.push(edit);
    }
    board(
        out,
        &format!("{}_orientation", scene.name),
        scene.band,
        base,
        &frames,
    )?;

    // A non-central crop with straightening also changes the scale and origin.
    // Check the source annotations after projection without comparing to an
    // unresampled original or treating resampling noise as an edit.
    let mut r = recipe(0., 0);
    r.params.crop.rect = pm_engine::crop::CropRect {
        x: 0.12,
        y: 0.15,
        width: 0.73,
        height: 0.68,
    };
    r.params.crop.straighten = 9.;
    r.params.crop.quarter_turns = 3;
    r.params.crop.flip_h = true;
    let frame = r
        .params
        .crop
        .frame(pm_engine::crop::SourceSize {
            width: base.width(),
            height: base.height(),
        })
        .map_err(anyhow::Error::msg)?;
    let zero = qa::preview(s, &r, 768)?;
    r.params.retouch_eyelid = 100.;
    let edit = qa::preview(s, &r, 768)?;
    let (w, h) = zero.dimensions();
    ensure!(edit.dimensions() == (w, h), "双眼皮影响裁剪画幅");
    let [l, t, right, b] = scene.band;
    let mut active = [0, 0];
    let mut harm = 0;
    for (x, y, p) in zero.enumerate_pixels() {
        let q = edit[(x, y)];
        if *p == q {
            continue;
        }
        let [u, v] = frame
            .pixel_to_source(x.into(), y.into(), w, h)
            .map_err(anyhow::Error::msg)?;
        let (sx, sy) = (u as u32, v as u32);
        let inside = |[x0, y0, x1, y1]: Rect| (x0..x1).contains(&sx) && (y0..y1).contains(&sy);
        if p[3] != q[3] || !inside([l, t, right, b]) || scene.protected.iter().copied().any(inside)
        {
            harm += 1;
        }
        active[usize::from(sx >= (l + right) / 2)] +=
            i32::from((0..3).any(|i| p[i].abs_diff(q[i]) >= 3));
    }
    board(out, "crop", [0, 0, w, h], &zero, &[edit])?;
    qa::record(
        out,
        "eyelid.crop",
        "双眼皮裁剪、拉直叠加旋转和镜像",
        harm == 0 && active.iter().all(|&n| n >= 20),
        json!({"active_ge3":active,"protected_or_outside":harm,"size":[w,h]}),
    )
}

fn check(out: &Path, scene: Scene) -> Result<()> {
    let id = scene.name;
    let img = if let Some([x, y, w, h]) = scene.crop {
        image::open(qa::photo(&format!("{id}.jpg"))?)?.crop_imm(x, y, w, h)
    } else {
        let root = qa::suites();
        image::open(root.join(format!("eyelid_gen_50/images/{id}.png")))?
    };
    let input = out.join(format!("{id}.png"));
    img.resize(768, 768, imageops::FilterType::Lanczos3)
        .to_rgb8()
        .save(&input)?;
    let mut s = qa::session(&input)?;
    let full = qa::preview(&mut s, &recipe(100., 0), 768)?;
    let faces = s.analysis_snapshot().map_or(0, |a| a.context.faces.len());
    let base = qa::preview(&mut s, &recipe(0., 0), 768)?;
    let half = qa::preview(&mut s, &recipe(50., 0), 768)?;
    let (active, guard, outside, peak) = diff(&base, &full, &scene)?;
    let (mid, mid_guard, mid_outside, mid_peak) = diff(&base, &half, &scene)?;
    let ok = scene
        .eyes
        .iter()
        .enumerate()
        .all(|(i, expect)| match expect {
            Some(true) => active[i] >= 20 && mid[i] > 0 && full != half,
            Some(false) => active[i] == 0 && mid[i] == 0,
            None => true,
        });
    let negative = scene.eyes == [Some(false); 2];
    qa::record(
        out,
        &format!("{id}.strength"),
        "双眼皮首次编辑、双眼分区响应与闭眼保护",
        faces == 1
            && ok
            && guard.max(mid_guard) == 0
            && outside + mid_outside == 0
            && (!negative || peak.max(mid_peak) == 0),
        json!({"faces":faces,"active_ge3":active,"mid_ge3":mid,"peak":peak,"mid_peak":mid_peak,"guard":guard.max(mid_guard),"outside":outside+mid_outside}),
    )?;
    board(out, id, scene.band, &base, &[half, full.clone()])?;
    if matches!(id, "DSC01881" | "eyelid_gen_01") {
        controls(out, &mut s, &scene, &base, &full)?;
    }
    if id == "DSC01881" {
        let path = out.join("export.png");
        s.export(
            &recipe(100., 0),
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
            "eyelid.export",
            "双眼皮同尺寸预览与 PNG 导出一致",
            full == exported && base != full,
            json!({"size":full.dimensions(),"mismatches":full.pixels().zip(exported.pixels()).filter(|(a,b)|a!=b).count()}),
        )?;
        orientations(out, &mut s, &scene, &base, &full)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn eyelid() -> Result<()> {
    qa::run("eyelid", |out| {
        for scene in [
            Scene {
                name: "DSC01881",
                crop: Some([720, 520, 960, 1070]),
                band: [112, 165, 592, 413],
                protected: &[
                    [241, 298, 266, 313],
                    [445, 310, 470, 326],
                    [209, 224, 276, 239],
                    [433, 243, 485, 255],
                    [197, 298, 210, 304],
                    [492, 310, 505, 315],
                ],
                eyes: [Some(true); 2],
            },
            Scene {
                name: "DSC08750",
                crop: Some([1420, 1900, 1740, 1900]),
                band: [55, 151, 650, 464],
                protected: &[
                    [204, 321, 241, 344],
                    [467, 343, 498, 364],
                    [303, 225, 411, 262],
                ],
                eyes: [Some(true); 2],
            },
            Scene {
                name: "DSC05368",
                crop: Some([1890, 1790, 760, 950]),
                band: [55, 100, 550, 450],
                protected: &[[107, 271, 247, 378], [414, 247, 436, 261]],
                eyes: [Some(false), Some(true)],
            },
            Scene {
                name: "eyelid_gen_01",
                crop: None,
                band: [177, 202, 591, 409],
                protected: &[
                    [282, 318, 302, 332],
                    [466, 318, 486, 332],
                    [257, 262, 321, 270],
                    [449, 261, 509, 270],
                ],
                eyes: [Some(true); 2],
            },
            Scene {
                name: "eyelid_gen_41",
                crop: None,
                band: [195, 201, 581, 438],
                protected: &[],
                eyes: [Some(false); 2],
            },
            Scene {
                name: "eyelid_gen_42",
                crop: None,
                band: [109, 195, 506, 417],
                protected: &[],
                eyes: [Some(false); 2],
            },
            Scene {
                name: "eyelid_gen_47",
                crop: None,
                band: [142, 212, 632, 428],
                protected: &[
                    [278, 316, 299, 327],
                    [474, 316, 494, 327],
                    [205, 283, 260, 288],
                    [483, 277, 540, 282],
                    [364, 309, 406, 320],
                ],
                eyes: [None; 2],
            },
            Scene {
                name: "eyelid_gen_50",
                crop: None,
                band: [356, 175, 665, 410],
                protected: &[],
                eyes: [Some(false); 2],
            },
        ] {
            check(out, scene)?;
        }
        Ok(())
    })
}
