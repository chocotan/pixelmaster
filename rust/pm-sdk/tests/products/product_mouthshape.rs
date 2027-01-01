//! Mouth controls in production preview. Coordinates are measured on the original image.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

type Pt = [f32; 2];
type Rect = [u32; 4];

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

fn norm([x, y]: Pt) -> f32 {
    x.hypot(y)
}

// Invert the backward sampling map at each anatomical landmark. Damping avoids
// alternating across cells near the edge of the dental lock.
fn forward(field: &DenseWarpField, src: Pt) -> Result<Pt> {
    let mut q = src;
    for _ in 0..48 {
        let (dx, dy) = field.sample_at_source(q[0], q[1]);
        let e = sub([q[0] + dx, q[1] + dy], src);
        if norm(e) < 0.001 {
            return Ok(q);
        }
        q = sub(q, e.map(|v| v * 0.6));
    }
    anyhow::bail!("nonconvergent forward mouth mapping at {src:?}")
}

fn changed(base: &RgbaImage, on: &RgbaImage, [x0, y0, x1, y1]: Rect) -> usize {
    (y0..y1)
        .map(|y| {
            (x0..x1)
                .filter(|&x| {
                    let a = base.get_pixel(x, y);
                    let b = on.get_pixel(x, y);
                    (0..3).any(|c| a[c].abs_diff(b[c]) >= 3)
                })
                .count()
        })
        .sum()
}

fn scene(out: &Path, name: &str, crop: Rect, protected: &[Rect]) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let neutral = Recipe::default();
    let base = qa::preview(&mut session, &neutral, 1500)?;
    let [left, top, right, bottom] = crop;
    let (w, h) = (right - left, bottom - top);
    let controls = [
        "mouth_size",
        "mouth_width",
        "mouth_pos",
        "mouth_shift",
        "mouth_tilt",
        "upper_lip",
        "lower_lip",
        "mouth_m",
    ];
    let mut rows = Vec::new();
    let pair = name == "383A0158";
    let selected = pair.then_some(0);
    let levels = if name == "DSC01881" {
        &[-100, -50, 50, 100][..]
    } else {
        &[-100, 100][..]
    };
    for key in controls {
        if name != "DSC01881"
            && !matches!(key, "mouth_m" | "mouth_width" | "upper_lip" | "lower_lip")
        {
            continue;
        }
        let mut series = Vec::new();
        for &amount in levels {
            let id = format!("{name}.{key}.{amount}");
            let mut recipe = Recipe::default();
            let mut params = LiquifyParams::default();
            recipe.params.active_face = if pair { 0.0 } else { -1.0 };
            macro_rules! control {
                ($($k:ident),*) => {
                    match key {
                        $(stringify!($k) => {
                            recipe.params.$k = amount as f32;
                            params.$k = amount as f32;
                        },)*
                        _ => unreachable!()
                    }
                };
            }
            control!(
                mouth_size,
                mouth_width,
                mouth_pos,
                mouth_shift,
                mouth_tilt,
                upper_lip,
                lower_lip,
                mouth_m
            );
            let on = qa::preview(&mut session, &recipe, 1500)?;
            ensure!(on.dimensions() == base.dimensions(), "changed framing");
            let analysis = session
                .analysis_snapshot()
                .context("missing native analysis")?;
            let faces = &analysis.context.faces;
            ensure!(
                faces.len() == if pair { 2 } else { 1 },
                "unexpected detection count on {name}"
            );
            let lm = faces[0]
                .landmarks_194
                .as_deref()
                .context("need native lip landmarks")?;
            let field = build_dense_warp_field(&analysis, &params, selected)?;
            let scale = on.width() as f32 / analysis.source_width as f32;
            let corners = sub(lm[83], lm[73]);
            let ex = corners.map(|v| v / norm(corners));
            let mut motion = [[0.0; 2]; 34];
            for i in 73..107 {
                let [x, y] = sub(forward(&field, lm[i])?, lm[i]);
                motion[i - 73] = [x * ex[0] + y * ex[1], y * ex[0] - x * ex[1]];
            }
            let u = |i: usize| motion[i - 73][0];
            let v = |i: usize| motion[i - 73][1];
            let width = u(83) - u(73);
            let height = v(89) - v(78);
            let upper = v(98) - v(78);
            let lower = v(89) - v(104);
            let cupid = v(78) - 0.5 * (v(77) + v(79));
            let tilt = v(83) - v(73);
            let center = [0.5 * (u(98) + u(104)), 0.5 * (v(98) + v(104))];
            let response = match key {
                "mouth_size" | "mouth_width" => width,
                "mouth_pos" => -center[1],
                "mouth_shift" => center[0],
                "mouth_tilt" => tilt,
                "upper_lip" => upper,
                "lower_lip" => lower,
                "mouth_m" => cupid,
                _ => unreachable!(),
            };
            series.push(response);
            let touched = changed(&base, &on, crop);
            let mut locks = protected.to_vec();
            if pair {
                let other = faces[1].bbox.map(|v| (v * scale).round() as u32);
                locks.push(other);
            }
            let leaks: Vec<_> = locks.iter().map(|&r| changed(&base, &on, r)).collect();
            let signed = amount as f32;
            let independent = match key {
                "upper_lip" => v(89).abs() < 0.05,
                "lower_lip" => v(78).abs() < 0.05,
                "mouth_size" => signed * height > 0.0 && u(73) * signed < 0. && u(83) * signed > 0.,
                "mouth_width" => u(73) * signed < 0. && u(83) * signed > 0.,
                "mouth_pos" => v(78) * signed < 0. && v(89) * signed < 0.,
                "mouth_shift" => u(73) * signed > 0. && u(83) * signed > 0.,
                "mouth_tilt" => v(73) * signed < 0. && v(83) * signed > 0.,
                _ => true,
            };
            let correct = response * signed > 0.0 && independent;
            let row = RgbaImage::from_fn(3 * w, h, |x, y| {
                let a = base.get_pixel(left + x % w, top + y);
                let b = on.get_pixel(left + x % w, top + y);
                match x / w {
                    0 => *a,
                    1 => *b,
                    _ => {
                        let [r, g, b] = [0, 1, 2].map(|c| a[c].abs_diff(b[c]).saturating_mul(8));
                        Rgba([r, g, b, 255])
                    }
                }
            });
            qa::record(
                out,
                &id,
                "嘴形方向、唇缘独立、实渲生效和保护区",
                correct
                    && touched > 0
                    && leaks.iter().all(|v| *v == 0)
                    && field.xy.iter().all(|v| v.is_finite()),
                json!({"source_px":{"width":width,"height":height,"center":center,"turn":tilt,
                    "upper_thickness":upper,"lower_thickness":lower,"cupid":cupid,"outer_lip_y":[v(78),v(89)]},
                    "motion_forward_px":motion.to_vec(),"preview_px_per_source":scale,"independent":independent,
                    "selected":selected,"roi":crop,"diff_ge3":touched,"locks":locks,"leaks_ge3":leaks,
                    "sheet_row":rows.len(),"sheet":format!("{name}.png")}),
            )?;
            rows.push(row);
        }
        qa::record(
            out,
            &format!("{name}.{key}.ramp"),
            "滑杆逐档单调",
            series.windows(2).all(|p| p[0] < p[1]),
            json!({"levels":levels,"source_px":series}),
        )?;
    }
    let board = RgbaImage::from_fn(w * 3, h * rows.len() as u32, |x, y| {
        *rows[(y / h) as usize].get_pixel(x, y % h)
    });
    board.save(out.join(format!("{name}.png")))?;
    let reset = qa::preview(&mut session, &neutral, 1500)?;
    qa::record(
        out,
        &format!("{name}.reset"),
        "归零恢复原图",
        base == reset,
        json!({"size":base.dimensions()}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn mouthshape() -> Result<()> {
    qa::run("mouthshape", |out| {
        scene(
            out,
            "DSC01881",
            [385, 456, 605, 607],
            &[
                [10, 120, 980, 210],
                [409, 377, 460, 408],
                [537, 382, 588, 411],
                [465, 445, 529, 483],
                [480, 629, 501, 637],
            ],
        )?;
        scene(
            out,
            "DSC07526",
            [405, 521, 560, 610],
            &[
                [438, 589, 443, 595],
                [428, 464, 555, 489],
                // Interiors of the two incisors, clear of gingiva and lip edges.
                [472, 565, 477, 568],
                [481, 566, 487, 569],
            ],
        )?;
        scene(
            out,
            "383A0158",
            [267, 432, 674, 505],
            &[[412, 275, 503, 555]],
        )
    })
}
