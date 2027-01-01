//! Check the visible corner movement, its sign, the face selection and protected pixels.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

type Point = [f32; 2];

fn forward_delta(field: &DenseWarpField, p: Point) -> Result<Point> {
    // The render field stores destination-to-source coordinates.
    let mut d = [0.; 2];
    for _ in 0..48 {
        let (dx, dy) = field.sample_at_source(p[0] + d[0], p[1] + d[1]);
        let residual = [d[0] + dx, d[1] + dy];
        if residual[0].hypot(residual[1]) < 0.001 {
            return Ok(d);
        }
        d = [d[0] - 0.6 * residual[0], d[1] - 0.6 * residual[1]];
    }
    anyhow::bail!("non-convergent smile at {p:?}")
}

fn scene(out: &Path, name: &str, paired: bool, excluded: bool) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    let mut rows = Vec::new();
    let mut ramp = Vec::new();
    let mut single = Vec::new();
    let levels: &[(f32, f32)] = if name == "DSC01881" {
        &[
            (0.1, 0.),
            (25., 0.),
            (50., 0.),
            (75., 0.),
            (100., 0.),
            (0., 100.),
            (100., 100.),
        ]
    } else {
        &[(100., 0.), (0., 100.)]
    };
    for &(smile, smile_3d) in levels {
        let selected = paired.then_some(0);
        let mut recipe = Recipe::default();
        recipe.params.smile = smile;
        recipe.params.smile_3d = smile_3d;
        recipe.params.active_face = if paired { 0. } else { -1. };
        let on = qa::preview(&mut session, &recipe, 1500)?;
        ensure!(on.dimensions() == base.dimensions(), "framing changed");
        let analysis = session
            .analysis_snapshot()
            .context("missing face analysis")?;
        let faces = &analysis.context.faces;
        ensure!(
            faces.len() == if paired { 2 } else { 1 },
            "{name}: unexpected face count {}",
            faces.len()
        );
        let f = &faces[0];
        let lm = f
            .landmarks_194
            .as_deref()
            .context("missing native landmarks")?;
        let p = LiquifyParams {
            smile,
            smile_3d,
            ..Default::default()
        };
        let field = build_dense_warp_field(&analysis, &p, selected)?;
        let scale = on.width() as f32 / analysis.source_width as f32;
        let axis = [0, 1].map(|i| lm[83][i] - lm[73][i]);
        let width = axis[0].hypot(axis[1]);
        let [c, s] = axis.map(|v| v / width);
        let motion = |i: usize| -> Result<Point> {
            let [dx, dy] = forward_delta(&field, lm[i])?;
            Ok([dx * c + dy * s, dx * s - dy * c])
        };
        let [left, right] = [motion(73)?, motion(83)?];
        let lifts = [left[1], right[1]];
        let center = [0, 1].map(|k| 0.5 * (lm[98][k] + lm[104][k]));
        let ctr = forward_delta(&field, center)?;
        let radius = (width * scale * 1.35).ceil().max(40.) as u32;
        let cx = (0.5 * (lm[73][0] + lm[83][0]) * scale).round() as u32;
        let cy = (0.5 * (lm[73][1] + lm[83][1]) * scale).round() as u32;
        let x0 = cx.saturating_sub(radius);
        let y0 = cy.saturating_sub(radius);
        let w = (2 * radius).min(base.width() - x0);
        let h = (2 * radius).min(base.height() - y0);
        let inside = |x: u32, y: u32, b: [f32; 4]| {
            let [l, t, r, b] = b.map(|v| v * scale);
            (l..r).contains(&(x as f32)) && (t..b).contains(&(y as f32))
        };
        let mut hits = 0;
        let mut outside = 0;
        let mut other = 0;
        let mut locks = [0usize; 4];
        for (x, y, a) in base.enumerate_pixels() {
            let b = on.get_pixel(x, y);
            if !(0..3).any(|i| a[i].abs_diff(b[i]) >= 3) {
                continue;
            }
            if (x0..x0 + w).contains(&x) && (y0..y0 + h).contains(&y) {
                hits += 1
            } else {
                outside += 1
            }
            if paired && inside(x, y, faces[1].bbox) {
                other += 1
            }
            for (i, [u, v]) in [lm[21], lm[39], lm[57], center].into_iter().enumerate() {
                let r = if i == 3 { 0.04 } else { 0.11 } * width;
                if inside(x, y, [u - r, v - r, u + r, v + r]) {
                    locks[i] += 1
                }
            }
        }
        let sheet = RgbaImage::from_fn(w * 3, h, |x, y| {
            let a = base.get_pixel(x0 + x % w, y0 + y);
            let b = on.get_pixel(x0 + x % w, y0 + y);
            match x / w {
                0 => *a,
                1 => *b,
                _ => {
                    let [r, g, b] = [0, 1, 2].map(|i| a[i].abs_diff(b[i]).saturating_mul(8));
                    Rgba([r, g, b, 255])
                }
            }
        });
        let skip = excluded || smile.max(smile_3d) <= 0.1;
        let direction = if name == "DSC05181" {
            lifts[1] > 0. && right[0] > 0. && lifts[0].abs() < 0.05
        } else {
            lifts.iter().all(|&v| v > 0.) && left[0] < 0. && right[0] > 0.
        };
        let responds = if skip {
            base == on && field.is_identity()
        } else {
            direction && hits > 0
        };
        // Both controls must contribute to a common bounded target. At full
        // strength the static mesh's largest travel is ~14% of mouth width.
        let travel = [left, right].map(|[x, y]| x.hypot(y) / width);
        let mut independent = true;
        if smile == 100. && smile_3d == 100. {
            independent = single
                .iter()
                .all(|prev: &[f32; 2]| travel[0] > prev[0] && travel[1] > prev[1]);
        } else if !skip && (smile == 100. || smile_3d == 100.) {
            independent = !single.contains(&travel);
            single.push(travel);
        }
        if smile_3d == 0. && !skip {
            ramp.push(lifts);
        }
        qa::record(
            out,
            &format!("{name}.{smile}.{smile_3d}"),
            "微笑嘴角、侧脸、保护区和组合幅度",
            responds
                && independent
                && travel.iter().all(|v| *v <= 0.14)
                && locks == [0; 4]
                && outside == 0
                && other == 0
                && field.xy.iter().all(|v| v.is_finite()),
            json!({"pose":f.pose_euler,"expected_skip":skip,"independent":independent,"travel_per_width":travel,"scale":scale,
            "forward_source_px":{"left":left,"right":right,"center":ctr,"width":width},
            "changed_ge3":hits,"outside_ge3":outside,"other_face_ge3":other,"eyes_nose_center_ge3":locks,
            "sheet":format!("{name}.png"),"sheet_row":rows.len(),"roi":[x0,y0,w,h]}),
        )?;
        rows.push(sheet);
    }
    if ramp.len() > 1 {
        qa::record(
            out,
            &format!("{name}.ramp"),
            "逐档双侧上提",
            ramp.windows(2)
                .all(|pair| pair[0][0] < pair[1][0] && pair[0][1] < pair[1][1]),
            json!({"lift":ramp}),
        )?;
    }
    let (w, h) = rows[0].dimensions();
    RgbaImage::from_fn(w, h * rows.len() as u32, |x, y| {
        *rows[(y / h) as usize].get_pixel(x, y % h)
    })
    .save(out.join(format!("{name}.png")))?;
    let reset = qa::preview(&mut session, &Recipe::default(), 1500)?;
    qa::record(
        out,
        &format!("{name}.reset"),
        "归零逐像素还原",
        reset == base,
        json!({"size":base.dimensions()}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn smile() -> Result<()> {
    qa::run("smile", |out| {
        scene(out, "DSC01881", false, false)?;
        scene(out, "DSC07526", false, false)?;
        scene(out, "383A0158", true, false)?;
        scene(out, "DSC05181", false, false)?;
        scene(out, "DSC00946", true, true)
    })
}
