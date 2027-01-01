//! Real-photo checks for facial symmetry, including poses that must stay unchanged.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

type Point = [f32; 2];

// Estimate anatomical asymmetry independently of the warp. Use the line between the
// inner eye midpoint and lip centre, with bilateral pairs spanning brows to chin.
fn residual(points: &[Point]) -> f32 {
    let mid = |i: usize, j: usize| {
        [
            (points[i][0] + points[j][0]) * 0.5,
            (points[i][1] + points[j][1]) * 0.5,
        ]
    };
    let [x, y] = mid(22, 40);
    let [mx, my] = mid(78, 89);
    let (sx, sy) = (mx - x, my - y);
    let len = sx.hypot(sy);
    let pairs = [
        (0, 9),
        (5, 14),
        (18, 36),
        (20, 38),
        (24, 42),
        (35, 53),
        (63, 70),
        (73, 83),
        (111, 139),
        (115, 135),
        (118, 132),
        (121, 129),
    ];
    let mut sum = 0.;
    for (a, b) in pairs {
        let [u, v] = mid(a, b);
        let normal = 2. * ((u - x) * sy - (v - y) * sx) / len;
        let tangential =
            ((points[a][0] - points[b][0]) * sx + (points[a][1] - points[b][1]) * sy) / len;
        sum += normal * normal + tangential * tangential;
    }
    (sum / pairs.len() as f32).sqrt()
}

fn forward(p: Point, field: &DenseWarpField) -> Point {
    let mut q = p;
    for _ in 0..12 {
        let (dx, dy) = field.sample_at_source(q[0], q[1]);
        q = [p[0] - dx, p[1] - dy];
    }
    q
}

fn scene(out: &Path, name: &str, applies: bool) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let neutral = Recipe::default();
    let base = qa::preview(&mut session, &neutral, 1500)?;
    let (w, h) = base.dimensions();
    let mut previous = f32::INFINITY;
    for &amount in if applies {
        &[50., 100.][..]
    } else {
        &[100.][..]
    } {
        let mut recipe = Recipe::default();
        recipe.params.sym_liquify = amount;
        let on = qa::preview(&mut session, &recipe, 1500)?;
        ensure!(
            base.dimensions() == on.dimensions(),
            "{name} changed preview dimensions"
        );
        let analysis = session
            .analysis_snapshot()
            .context("missing face analysis")?;
        ensure!(
            analysis.context.faces.len() == 1,
            "{name} requires exactly one detected face"
        );
        let face = &analysis.context.faces[0];
        let points = face
            .landmarks_194
            .as_ref()
            .context("missing native face landmarks")?;
        ensure!(points.len() == 194, "{name} incomplete landmark topology");
        let field = build_dense_warp_field(
            &analysis,
            &LiquifyParams {
                sym_liquify: amount,
                ..Default::default()
            },
            None,
        )?;
        let peak = field
            .xy
            .chunks_exact(2)
            .map(|v| v[0].hypot(v[1]))
            .fold(0., f32::max);
        let moved: Vec<_> = points.iter().map(|&p| forward(p, &field)).collect();
        let before = residual(points);
        let after = residual(&moved);
        let key = format!("{name}.{amount}");
        let sx = w as f32 / analysis.source_width as f32;
        let sy = h as f32 / analysis.source_height as f32;
        let [l, t, r, b] = face.bbox;
        let rect = [
            (l * sx) as u32,
            (t * sy) as u32,
            ((r * sx) as u32).min(w),
            ((b * sy) as u32).min(h),
        ];
        let [x0, y0, x1, y1] = rect;
        ensure!(x1 > x0 && y1 > y0, "{name} empty face bounds");
        let mut changed = 0;
        let mut outside = 0;
        let mut mic = 0;
        for (x, y, p) in base.enumerate_pixels() {
            let q = on.get_pixel(x, y);
            let delta = (0..3).map(|i| p[i].abs_diff(q[i])).max().unwrap();
            if delta < 3 {
                continue;
            }
            if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                changed += 1;
            }
            if x < w / 20 || x >= w - w / 20 || y > h * 9 / 10 {
                outside += 1;
            }
            if name == "DSC01881" && (480..501).contains(&x) && (629..637).contains(&y) {
                mic += 1;
            }
        }
        if amount == 100. {
            let cw = x1 - x0;
            // Extend below the jaw to include the microphone and nearby hand.
            let bottom = (y1 + (y1 - y0) / 5).min(h);
            let crop = RgbaImage::from_fn(cw * 3, bottom - y0, |x, y| {
                let a = base.get_pixel(x0 + x % cw, y + y0);
                let b = on.get_pixel(x0 + x % cw, y + y0);
                match x / cw {
                    0 => *a,
                    1 => *b,
                    _ => {
                        let [r, g, b] = [0, 1, 2].map(|i| a[i].abs_diff(b[i]).saturating_mul(8));
                        Rgba([r, g, b, 255])
                    }
                }
            });
            crop.save(out.join(format!("{name}-diff8.png")))?;
        }
        let ok = if applies {
            changed > 100 && peak > 1. && after < before && after < previous
        } else {
            field.is_identity() && on == base
        };
        qa::record(
            out,
            &key,
            "正脸左右镜像残差逐档下降，偏转过大的脸逐像素不动",
            ok && field.xy.iter().all(|v| v.is_finite()),
            json!({"eligible":applies,"pose":face.pose_euler,"face_rect":rect,"peak_source_px":peak,
              "residual_before_px":before,"residual_after_px":after,"face_rgb_ge3":changed,
              "identical":on==base,"board":format!("{name}-diff8.png")}),
        )?;
        qa::record(
            out,
            &format!("{key}.protected"),
            "远背景与话筒网罩保护",
            outside == 0 && mic == 0,
            json!({"far_edges_rgb_ge3":outside,"mic_rgb_ge3":mic}),
        )?;
        previous = after;
    }
    let reset = qa::preview(&mut session, &neutral, 1500)?;
    qa::record(
        out,
        &format!("{name}.reset"),
        "关停后逐像素恢复",
        reset == base,
        json!({"preview":[w,h]}),
    )
}

fn close_faces(out: &Path) -> Result<()> {
    let mut session = qa::session(&qa::photo("DSC09588.jpg")?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    let mut recipe = Recipe::default();
    recipe.params.sym_liquify = 100.;
    let all = qa::preview(&mut session, &recipe, 1500)?;
    let analysis = session
        .analysis_snapshot()
        .context("missing group analysis")?;
    let faces = &analysis.context.faces;
    // Match the two adjacent performers by position, independently of face ordering.
    let index = |x: f32| {
        faces.iter().position(|face| {
            let cx = 0.5 * (face.bbox[0] + face.bbox[2]) / analysis.source_width as f32;
            (x - cx).abs() < 0.012
        })
    };
    let a = index(0.353).context("missing right performer")?;
    let b = index(0.315).context("missing left performer")?;
    let pixels = |i: usize, image: &RgbaImage| {
        let [l, t, r, bottom] = faces[i].bbox;
        let sx = image.width() as f32 / analysis.source_width as f32;
        let sy = image.height() as f32 / analysis.source_height as f32;
        let mut changed = 0;
        for y in (t * sy) as u32..(bottom * sy) as u32 {
            for x in (l * sx) as u32..(r * sx) as u32 {
                if (0..3).any(|c| base[(x, y)][c].abs_diff(image[(x, y)][c]) >= 3) {
                    changed += 1;
                }
            }
        }
        changed
    };
    for (selected, other) in [(a, b), (b, a)] {
        recipe.params.active_face = selected as f32;
        let on = qa::preview(&mut session, &recipe, 1500)?;
        let target = pixels(selected, &on);
        let adjacent = pixels(other, &on);
        let both = pixels(selected, &all);
        qa::record(
            out,
            &format!("DSC09588.select.{selected}"),
            "相邻演员分别调整，未选人脸保持不动",
            target > 0 && adjacent == 0 && both > 0,
            json!({"faces":faces.len(),"selected":selected,"other":other,
                  "target_rgb_ge3":target,"adjacent_rgb_ge3":adjacent,"all_target_rgb_ge3":both}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn face_symmetry() -> Result<()> {
    qa::run("face_symmetry", |out| {
        scene(out, "DSC01881", true)?;
        scene(out, "DSC00316", true)?;
        scene(out, "DSC00697", false)?;
        scene(out, "DSC07526", false)?;
        close_faces(out)
    })
}
