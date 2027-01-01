//! Legacy faceSkinUniform recipe playback. The AI face unifier has a separate model contract.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4];

fn recipe(degree: f32, face: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.face_skin_uniform = degree;
    r.params.active_face = face;
    r
}

fn sheet(out: &Path, name: &str, a: &RgbaImage, b: &RgbaImage, [l, t, r, d]: Rect) -> Result<()> {
    let w = r - l;
    let result = RgbImage::from_fn(w * 3, d - t, |x, y| {
        let p = a[(l + x % w, t + y)];
        let q = b[(l + x % w, t + y)];
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => p[c],
            1 => q[c],
            _ => p[c].abs_diff(q[c]).saturating_mul(8),
        }))
    });
    result.save(out.join(format!("{name}.png")))?;
    Ok(())
}

fn delta(a: &RgbaImage, b: &RgbaImage, [l, t, r, d]: Rect) -> (u8, u64) {
    let mut peak = 0;
    let mut total = 0;
    for y in t..d {
        for x in l..r {
            for c in 0..3 {
                let v = a[(x, y)][c].abs_diff(b[(x, y)][c]);
                peak = peak.max(v);
                total += u64::from(v);
            }
        }
    }
    (peak, total)
}

// Measure dispersion of the luma-normalized colors actually blended by S3.
// Fixed cheek and forehead patches are independent of the current AI mask.
const PATCHES: [Rect; 3] = [
    [395, 426, 448, 461],
    [530, 432, 578, 458],
    [463, 289, 527, 325],
];
fn skin(im: &RgbaImage) -> (f64, f64) {
    let (mut n, mut lum, mut r, mut b, mut sq) = (0., 0., 0., 0., 0.);
    for [l, t, right, bottom] in PATCHES {
        for y in t..bottom {
            for x in l..right {
                let [red, green, blue, _] = im[(x, y)].0.map(f64::from);
                let light = 0.299 * red + 0.587 * green + 0.114 * blue;
                let (u, v) = (red / light.max(15.3), blue / light.max(15.3));
                n += 1.;
                lum += light;
                r += u;
                b += v;
                sq += u * u + v * v;
            }
        }
    }
    ((sq / n - (r * r + b * b) / (n * n)).max(0.).sqrt(), lum / n)
}

fn solo(out: &Path) -> Result<()> {
    let path = qa::photo("DSC01881.jpg")?;
    let mut s = qa::session(&path)?;
    let device = s.probe_backend()?.device_name;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(base.dimensions() == (1000, 1500), "单人样本构图已变");
    let (start, light) = skin(&base);
    let mut previous = (start, 0);
    let guards = [
        [425, 385, 457, 395],
        [544, 390, 573, 402],
        [480, 550, 508, 556],
        [489, 536, 504, 540],
        [483, 650, 499, 670],
        [417, 160, 558, 196],
        [14, 135, 100, 258],
        [410, 705, 435, 741],
        [421, 640, 433, 652],
        [554, 647, 560, 661],
    ];
    for degree in [50, 100] {
        let on = qa::preview(&mut s, &recipe(degree as f32, -1.), EDGE)?;
        ensure!(on.dimensions() == base.dimensions(), "单人样本尺寸变化");
        let analyzed = s.analysis_snapshot().is_some();
        let (spread, mean) = skin(&on);
        let response = PATCHES.map(|area| delta(&base, &on, area));
        let sum = response.iter().map(|v| v.1).sum::<u64>();
        let protected = guards.map(|area| delta(&base, &on, area).0);
        let alpha = on
            .pixels()
            .zip(base.pixels())
            .filter(|(a, b)| a[3] != b[3])
            .count();
        let key = format!("single{degree}");
        sheet(out, &key, &base, &on, [310, 195, 675, 692])?;
        qa::record(
            out,
            &key,
            "旧工程面部肤色统一降低色差并保护五官",
            analyzed
                && spread < previous.0
                && sum > previous.1
                && response.iter().any(|v| v.0 >= 3)
                && (light - mean).abs() < 6.
                && protected.iter().all(|v| *v == 0)
                && alpha == 0,
            json!({"degree":degree,"device":device,"analyzed":analyzed,"skin_dispersion":[start,spread],
                "mean_luma":[light,mean],"cheeks_forehead_peak_sum":response,
                "eyes_lip_tooth_mic_hair_wall_shirt_neck_peaks":protected,"alpha_changed":alpha,
                "guard_rects":guards,
                "sheet":format!("{key}.png"),"difference_gain":8}),
        )?;
        previous = (spread, sum);
    }
    // Both operators share the source-space face guard but have different
    // strength controls. Confirm the second pass keeps the first one's edits.
    let uniform = qa::preview(&mut s, &recipe(100., -1.), EDGE)?;
    let mut mixed = recipe(0., -1.);
    mixed.params.face_moisturize = 100.;
    let moisture = qa::preview(&mut s, &mixed, EDGE)?;
    mixed.params.face_skin_uniform = 100.;
    let combined = qa::preview(&mut s, &mixed, EDGE)?;
    ensure!(
        combined.dimensions() == base.dimensions() && moisture.dimensions() == base.dimensions(),
        "肤色与水润联动改变画幅"
    );
    let from_each = [&uniform, &moisture].map(|image| {
        PATCHES
            .map(|a| delta(image, &combined, a).1)
            .into_iter()
            .sum::<u64>()
    });
    let protected = guards.map(|area| delta(&base, &combined, area).0);
    sheet(out, "combined", &base, &combined, [310, 195, 675, 692])?;
    qa::record(
        out,
        "combined",
        "肤色统一和面部水润联动保留各自效果与保护区",
        from_each.iter().all(|&sum| sum > 0) && protected.iter().all(|&peak| peak == 0),
        json!({"difference_from_uniform_and_moisture":from_each,"guard_peaks":protected,
            "sheet":"combined.png","difference_gain":8}),
    )?;
    let off = qa::preview(&mut s, &recipe(0., -1.), EDGE)?;
    qa::record(
        out,
        "reset",
        "肤色统一归零恢复",
        base == off,
        json!({"size":off.dimensions()}),
    )?;
    let (w, h) = image::image_dimensions(&path)?;
    let r = recipe(100., -1.);
    let neutral = qa::preview(&mut s, &Recipe::default(), w.max(h))?;
    let preview = qa::preview(&mut s, &r, w.max(h))?;
    let file = out.join("export.png");
    s.export(
        &r,
        ExportOptions {
            path: file.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let export = image::open(file)?.into_rgba8();
    let changed = neutral
        .pixels()
        .zip(preview.pixels())
        .filter(|(x, y)| x != y)
        .count();
    let unequal = preview
        .pixels()
        .zip(export.pixels())
        .filter(|(x, y)| x != y)
        .count();
    qa::record(
        out,
        "export",
        "原尺寸预览与 PNG 导出一致",
        preview.dimensions() == (w, h) && changed > 0 && preview == export,
        json!({"size":preview.dimensions(),"changed":changed,"unequal":unequal}),
    )
}

fn pair(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(
        base.width().abs_diff(1000) <= 1 && base.height() == EDGE,
        "双人样本构图已变"
    );
    let faces = [[227, 353, 367, 513], [548, 325, 692, 500]];
    for i in [0, 1] {
        let on = qa::preview(&mut s, &recipe(100., i as f32), EDGE)?;
        ensure!(on.dimensions() == base.dimensions(), "双人样本尺寸变化");
        let analysis = s.analysis_snapshot().context("双人肤色统一缺失分析")?;
        ensure!(
            analysis.context.faces.len() == 2,
            "双人样本检出 {} 张脸",
            analysis.context.faces.len()
        );
        let side =
            usize::from(analysis.context.faces[i].bbox[0] > analysis.source_width as f32 * 0.45);
        let selected = delta(&base, &on, faces[side]);
        let protected = [faces[1 - side], [400, 337, 493, 522], [596, 677, 677, 742]]
            .map(|a| delta(&base, &on, a).0);
        let key = format!("pair{i}");
        sheet(out, &key, &base, &on, [195, 296, 735, 535])?;
        qa::record(
            out,
            &key,
            "选择单人时旁人、墙面和衣服保持原样",
            selected.0 >= 3 && protected == [0; 3],
            json!({"side":side,"selected_peak_sum":selected,"other_wall_dress_peak":protected,
                "sheet":format!("{key}.png"),"difference_gain":8}),
        )?;
    }
    Ok(())
}

fn accessories(out: &Path) -> Result<()> {
    let mut session = qa::session(&qa::photo("DSC06729.jpg")?)?;
    let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    let on = qa::preview(&mut session, &recipe(100., -1.), EDGE)?;
    ensure!(
        base.dimensions() == (1000, 1500) && on.dimensions() == base.dimensions(),
        "眼镜与贴脸手部样本构图已变"
    );
    let cheek = delta(&base, &on, [548, 640, 589, 659]);
    let protected = [
        [451, 574, 471, 583],
        [566, 561, 586, 570],
        [510, 685, 540, 691],
        [352, 510, 389, 517],
        [515, 565, 524, 568],
        [379, 666, 420, 714],
    ]
    .map(|area| delta(&base, &on, area).0);
    sheet(out, "glasses", &base, &on, [330, 412, 702, 801])?;
    qa::record(
        out,
        "glasses",
        "保留眼镜、发夹和贴脸手指",
        cheek.0 >= 3 && protected == [0; 6],
        json!({"cheek_peak_sum":cheek,"eyes_lip_pin_glasses_hand_peaks":protected,
            "sheet":"glasses.png","difference_gain":8}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn skinuniform() -> Result<()> {
    qa::run("skinuniform", |out| {
        solo(out)?;
        pair(out)?;
        accessories(out)?;
        let mut session = qa::session(&qa::chart(out)?)?;
        let off = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        let on = qa::preview(&mut session, &recipe(100., -1.), EDGE)?;
        qa::record(
            out,
            "no-face",
            "无人脸色图原样保留",
            off == on,
            json!({"size":on.dimensions(),"detected":session.analysis_snapshot().map(|a|a.context.faces.len())}),
        )
    })
}
