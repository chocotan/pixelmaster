//! Native dark-circle correction. The probes are annotated directly on the source photos.
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops::FilterType, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

struct Scene {
    name: &'static str,
    // Native source x, y, width, height. The remaining rectangles are half-open preview bounds.
    crop: Option<Rect>,
    eyes: [Rect; 2],
    protected: &'static [Rect],
    thin_rim: &'static [Rect],
    band: Rect,
}

fn recipe(degree: f32, keep: f32) -> Recipe {
    let mut recipe = Recipe::default();
    recipe.params.dark_circle = degree;
    recipe.params.retouch_aegyosal_keep = keep;
    recipe
}

fn check(out: &Path, scene: Scene) -> Result<()> {
    let name = scene.name;
    let source = if let Some([x, y, w, h]) = scene.crop {
        image::open(qa::photo(&format!("{name}.jpg"))?)?.crop_imm(x, y, w, h)
    } else {
        // A thin metal rim crossing the dark-circle band. Supplementary occlusion check only.
        let path = qa::suites()
            .join("glasses_glare_50/images")
            .join(format!("{name}.png"));
        image::open(path)?
    };
    let input = out.join(format!("{name}.png"));
    let photo = source.resize(768, 768, FilterType::Lanczos3).to_rgb8();
    photo.save(&input)?;
    let mut session = qa::session(&input)?;
    let base = qa::preview(&mut session, &Recipe::default(), 768)?;
    let half = qa::preview(&mut session, &recipe(50., 100.), 768)?;
    let full = qa::preview(&mut session, &recipe(100., 100.), 768)?;
    let faces = session
        .analysis_snapshot()
        .map_or(0, |a| a.context.faces.len());
    let no_keep = qa::preview(&mut session, &recipe(100., 0.), 768)?;
    let mut protected = recipe(100., 100.);
    protected.params.makeup_protect = 100.;
    let makeup = qa::preview(&mut session, &protected, 768)?;
    let threshold = qa::preview(&mut session, &recipe(0.1, 0.), 768)?;
    let reset = qa::preview(&mut session, &recipe(0., 0.), 768)?;
    ensure!(
        [&base, &half, &full, &no_keep, &makeup, &reset]
            .iter()
            .all(|f| f.dimensions() == photo.dimensions()),
        "{name} 画幅不符"
    );
    let mut visible = [0usize; 2];
    let mut luma = [[0i64; 2]; 3];
    let mut outside = 0usize;
    let mut alpha = 0usize;
    let mut guard = vec![0u8; scene.protected.len()];
    let mut frame = vec![0u8; scene.thin_rim.len()];
    for (x, y, p) in base.enumerate_pixels() {
        for (level, on) in [&half, &full, &makeup].into_iter().enumerate() {
            let q = on[(x, y)];
            if *p == q {
                continue;
            }
            alpha += usize::from(p[3] != q[3]);
            outside += usize::from(!contains(scene.band, x, y));
            let d = [0, 1, 2].map(|i| i64::from(q[i]) - i64::from(p[i]));
            let peak = d.map(i64::unsigned_abs).into_iter().max().unwrap() as u8;
            for (i, &bounds) in scene.protected.iter().enumerate() {
                if contains(bounds, x, y) {
                    guard[i] = guard[i].max(peak);
                }
            }
            if let Some(i) = scene.eyes.iter().position(|&r| contains(r, x, y)) {
                luma[level][i] += 299 * d[0] + 587 * d[1] + 114 * d[2];
                visible[i] += usize::from(level == 1 && peak >= 3);
            }
            for (i, &r) in scene.thin_rim.iter().enumerate() {
                if contains(r, x, y) {
                    frame[i] = frame[i].max(peak);
                }
            }
        }
    }
    let [l, t, r, b] = scene.band;
    let w = r - l;
    let board = format!("{name}_x8.png");
    RgbImage::from_fn(w * 4, b - t, |x, y| {
        let xy = (l + x % w, t + y);
        let px = |f: &RgbaImage| [0, 1, 2].map(|c| f[xy][c]);
        Rgb(match x / w {
            0 => px(&base),
            1 => px(&half),
            2 => px(&full),
            _ => [0, 1, 2].map(|c| base[xy][c].abs_diff(full[xy][c]).saturating_mul(8)),
        })
    })
    .save(out.join(&board))?;
    qa::record(
        out,
        &format!("{name}.strength"),
        "祛黑眼圈双眼提亮与中间档",
        faces == 1 && (0..2).all(|i| visible[i] >= 20 && luma[0][i] > 0 && luma[1][i] > luma[0][i]),
        json!({"faces":faces,"windows":scene.eyes,"luma_sum_x1000_50_100":&luma[..2],"visible_ge3":visible,"board":board}),
    )?;
    qa::record(
        out,
        &format!("{name}.makeup"),
        "开启妆容保护后双眼仍能提亮",
        (0..2).all(|i| luma[2][i] > 0 && luma[2][i] >= luma[0][i]),
        json!({"luma_sum_x1000_protected":luma[2],"luma_sum_x1000_full":luma[1]}),
    )?;
    qa::record(
        out,
        &format!("{name}.isolation"),
        "归零恢复且保留卧蚕不影响祛黑眼圈",
        base == reset && base == threshold && no_keep == full,
        json!({"inactive_at_0p1":base==threshold,"reset_exact":base==reset,"keep_independent":no_keep==full}),
    )?;
    qa::record(
        out,
        &format!("{name}.protected"),
        "虹膜、眼睑、镜框及眼周以外保护",
        outside == 0 && alpha == 0 && guard.iter().all(|&v| v == 0) && frame.iter().all(|&v| v < 3),
        json!({"band":scene.band,"windows":scene.protected,"guard_peaks":guard,"outside":outside,"alpha":alpha,
            "thin_rim_windows":scene.thin_rim,"thin_rim_peaks":frame}),
    )?;
    if name == "DSC01881" {
        // A visible overlap with crow's feet distinguishes ordered inference
        // from two independent residuals computed against the same input.
        let mut prior = recipe(0., 100.);
        prior.params.retouch_crow_feet = 100.;
        let wrinkles = qa::preview(&mut session, &prior, 768)?;
        prior.params.dark_circle = 100.;
        let pair = qa::preview(&mut session, &prior, 768)?;
        let replay = qa::preview(&mut session, &recipe(100., 100.), 768)?;
        ensure!(
            [wrinkles.dimensions(), pair.dimensions()] == [base.dimensions(); 2],
            "组合调整画幅不符"
        );
        let mut overlap = 0usize;
        let mut recomputed = 0usize;
        let mut outside = 0usize;
        for (x, y, p) in base.enumerate_pixels() {
            let a = wrinkles[(x, y)];
            let b = full[(x, y)];
            let c = pair[(x, y)];
            outside += usize::from(!contains(scene.band, x, y) && c != a);
            if (0..3).any(|i| p[i].abs_diff(a[i]) >= 3) && (0..3).any(|i| p[i].abs_diff(b[i]) >= 3)
            {
                overlap += 1;
                recomputed += usize::from((0..3).any(|i| {
                    let independent = i16::from(a[i]) + i16::from(b[i]) - i16::from(p[i]);
                    c[i].abs_diff(independent.clamp(0, 255) as u8) >= 2
                }));
            }
        }
        qa::record(
            out,
            "darkcircle.ordered",
            "眼周纹先处理，祛黑眼圈读取前级结果，撤回前级后精确恢复",
            overlap > 0 && recomputed > 0 && pair != wrinkles && outside == 0 && replay == full,
            json!({"overlap_ge3":overlap,"different_from_independent_ge2":recomputed,
                   "outside":outside,"replay_exact":replay==full}),
        )?;
        let path = out.join("export.png");
        session.export(
            &recipe(100., 100.),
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
            "darkcircle.export",
            "祛黑眼圈原尺寸预览与 PNG 导出一致",
            full == exported && full != base,
            json!({"size":full.dimensions(),"mismatches":full.pixels().zip(exported.pixels()).filter(|(p,q)|p!=q).count()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn darkcircle() -> Result<()> {
    qa::run("darkcircle", |out| {
        for s in [
            Scene {
                name: "DSC01881",
                thin_rim: &[],
                crop: Some([720, 520, 960, 1070]),
                band: [158, 230, 548, 446],
                eyes: [[205, 335, 322, 410], [390, 341, 503, 414]],
                protected: &[
                    [240, 296, 267, 315],
                    [446, 308, 473, 324],
                    [216, 232, 281, 263],
                    [430, 245, 502, 277],
                ],
            },
            Scene {
                name: "DSC05368",
                thin_rim: &[],
                crop: Some([1890, 1790, 760, 950]),
                band: [80, 201, 553, 451],
                eyes: [[120, 347, 267, 414], [388, 284, 505, 363]],
                protected: &[[150, 331, 169, 336], [408, 247, 439, 268]],
            },
            Scene {
                name: "DSC08241",
                thin_rim: &[],
                crop: Some([2920, 1620, 600, 730]),
                band: [150, 230, 482, 417],
                eyes: [[217, 329, 317, 393], [394, 336, 468, 397]],
                protected: &[
                    [248, 310, 274, 318],
                    [410, 316, 435, 324],
                    [336, 330, 346, 352],
                    [381, 326, 387, 342],
                ],
            },
            Scene {
                name: "glasses_glare_36",
                crop: None,
                thin_rim: &[
                    [198, 392, 209, 393],
                    [216, 391, 222, 392],
                    [396, 388, 416, 389],
                    [419, 388, 430, 389],
                ],
                band: [98, 232, 519, 441],
                eyes: [[156, 347, 260, 384], [353, 345, 464, 383]],
                protected: &[[204, 315, 224, 329], [395, 316, 416, 329]],
            },
        ] {
            check(out, s)?;
        }
        Ok(())
    })
}
