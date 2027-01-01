//! The signed motion must occur on a visible edge of a real portrait. Compare the
//! actual SDK image with samples in both directions of the full-quality field.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4];

struct Control {
    key: &'static str,
    label: &'static str,
    areas: [Rect; 2],
    axis: [[f32; 2]; 2],
    apply: fn(&mut Recipe, &mut LiquifyParams, [f32; 3]),
}

const WIDER: [[f32; 2]; 2] = [[-1., 0.], [1., 0.]];
macro_rules! sided {
    ($name:literal, $all:ident, $left:ident, $right:ident, $areas:expr, $axis:expr) => {
        Control {
            key: stringify!($all),
            label: $name,
            areas: $areas,
            axis: $axis,
            apply: |r, p, [all, left, right]| {
                r.params.$all = all;
                r.params.$left = left;
                r.params.$right = right;
                p.$all = all;
                p.$left = left;
                p.$right = right;
            },
        }
    };
}

// Hand-checked DSC01881 image-space regions, independent of current landmarks.
const CONTROLS: &[Control] = &[
    sided!(
        "太阳穴",
        temple,
        temple_left,
        temple_right,
        [[347, 322, 395, 390], [601, 332, 649, 400]],
        WIDER
    ),
    sided!(
        "颧骨",
        quangu,
        quangu_left,
        quangu_right,
        [[346, 406, 388, 463], [607, 414, 650, 473]],
        WIDER
    ),
    sided!(
        "下颌",
        hegu,
        hegu_left,
        hegu_right,
        [[362, 501, 410, 553], [581, 511, 630, 564]],
        WIDER
    ),
    sided!(
        "脸宽",
        face_width,
        face_width_left,
        face_width_right,
        [[346, 373, 391, 490], [605, 385, 650, 503]],
        WIDER
    ),
    sided!(
        "尖下巴",
        chin_sharp,
        chin_sharp_left,
        chin_sharp_right,
        [[422, 580, 477, 625], [514, 580, 565, 625]],
        [[0.24, -0.97], [-0.24, -0.97]]
    ),
    Control {
        key: "chin_len",
        label: "下巴长短",
        areas: [[465, 600, 493, 638], [493, 600, 521, 638]],
        axis: [[0., 1.]; 2],
        apply: |r, p, [v, _, _]| {
            r.params.chin_len = v;
            p.chin_len = v;
        },
    },
];

fn delta(a: &Rgba<u8>, b: &Rgba<u8>) -> u8 {
    (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap()
}

fn changed(a: &RgbaImage, b: &RgbaImage, [l, t, r, bottom]: Rect) -> usize {
    (t..bottom)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&(x, y)| delta(a.get_pixel(x, y), b.get_pixel(x, y)) >= 3)
        .count()
}

fn board(
    out: &Path,
    name: &str,
    a: &RgbaImage,
    b: &RgbaImage,
    [l, t, r, bottom]: Rect,
) -> Result<()> {
    let w = r - l;
    RgbaImage::from_fn(3 * w, bottom - t, |x, y| {
        let orig = a.get_pixel(l + x % w, t + y);
        let on = b.get_pixel(l + x % w, t + y);
        match x / w {
            0 => *orig,
            1 => *on,
            _ => {
                let [r, g, b] = [0, 1, 2].map(|i| orig[i].abs_diff(on[i]).saturating_mul(8));
                Rgba([r, g, b, 255])
            }
        }
    })
    .save(out.join(format!("{name}.png")))?;
    Ok(())
}

fn min_det(f: &DenseWarpField) -> f32 {
    let (w, h) = (f.width as usize, f.height as usize);
    let sx = f.width as f32 / f.source_width as f32;
    let sy = f.height as f32 / f.source_height as f32;
    let p = &f.xy;
    let mut low = 1f32;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = 2 * (w * y + x);
            for u in [i, i + 2 * w] {
                for v in [i, i + 2] {
                    let xx = 1.0 + (p[u + 2] - p[u]) * sx;
                    let yx = (p[u + 3] - p[u + 1]) * sx;
                    let xy = (p[v + 2 * w] - p[v]) * sy;
                    let yy = 1.0 + (p[v + 2 * w + 1] - p[v + 1]) * sy;
                    let d = xx * yy - xy * yx;
                    if !d.is_finite() {
                        return f32::NAN;
                    }
                    low = low.min(d);
                }
            }
        }
    }
    low
}

fn motion(
    a: &RgbaImage,
    b: &RgbaImage,
    f: &DenseWarpField,
    [l, t, r, bottom]: Rect,
    axis: [f32; 2],
    expected: f32,
) -> (bool, serde_json::Value) {
    let sx = f.source_width as f32 / a.width() as f32;
    let sy = f.source_height as f32 / a.height() as f32;
    let mut peak = 0f32;
    let mut residual = [0u64; 2];
    for y in t..bottom {
        for x in l..r {
            let px = (x as f32 + 0.5) * sx - 0.5;
            let py = (y as f32 + 0.5) * sy - 0.5;
            let (dx, dy) = f.sample_at_source(px, py);
            let (u, v) = (dx / sx, dy / sy);
            let along = -u * axis[0] - v * axis[1];
            if along.abs() > peak.abs() {
                peak = along;
            }
            for (sum, sign) in residual.iter_mut().zip([1., -1.]) {
                let ix = (x as f32 + sign * u)
                    .round()
                    .clamp(0., a.width() as f32 - 1.) as u32;
                let iy = (y as f32 + sign * v)
                    .round()
                    .clamp(0., a.height() as f32 - 1.) as u32;
                *sum += u64::from(delta(a.get_pixel(ix, iy), b.get_pixel(x, y)));
            }
        }
    }
    let visible = changed(a, b, [l, t, r, bottom]);
    let ok = if expected == 0. {
        peak.abs() <= 0.05 && visible == 0
    } else {
        peak * expected.signum() > 0.5 && visible > 10 && residual[0] < residual[1]
    };
    (
        ok,
        json!({"peak_signed_px":peak,"rgb_ge3":visible,"residual_expected_reversed":residual,"rect":[l,t,r,bottom],"expected":expected}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn facial_rbf() -> Result<()> {
    qa::run("facialrbf", |out| {
        let mut session = qa::session(&qa::photo("DSC01881.jpg")?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        ensure!(
            base.dimensions() == (1000, EDGE),
            "DSC01881 geometry changed"
        );
        for c in CONTROLS {
            let steps = [
                ("neg", [-100., 0., 0.]),
                ("mid", [50., 0., 0.]),
                ("pos", [100., 0., 0.]),
                ("left", [0., 100., 0.]),
                ("right", [0., 0., 100.]),
            ];
            let mut peak = [0.; 2];
            for (name, values) in steps {
                if c.key == "chin_len" && values[0] == 0. {
                    continue;
                }
                let mut recipe = Recipe::default();
                let mut params = LiquifyParams::default();
                (c.apply)(&mut recipe, &mut params, values);
                let frame = qa::preview(&mut session, &recipe, EDGE)?;
                let id = format!("{}.{}", c.key, name);
                board(out, &id, &base, &frame, [303, 230, 687, 687])?;
                let a = session
                    .analysis_snapshot()
                    .context("DSC01881 analysis unavailable")?;
                ensure!(
                    a.context.faces.len() == 1
                        && a.context.faces[0]
                            .landmarks_194
                            .as_ref()
                            .is_some_and(|p| p.len() == 194),
                    "DSC01881 requires one 194-point face"
                );
                let field = build_dense_warp_field(&a, &params, None)?;
                let det = min_det(&field);
                let sides = [0, 1].map(|k| {
                    motion(
                        &base,
                        &frame,
                        &field,
                        c.areas[k],
                        c.axis[k],
                        values[0] + values[k + 1],
                    )
                });
                let protected = [
                    [10, 120, 990, 210],
                    [419, 381, 459, 403],
                    [541, 387, 581, 405],
                    [467, 449, 527, 479],
                    [457, 524, 528, 542],
                    [480, 629, 501, 637],
                ]
                .map(|rect| changed(&base, &frame, rect));
                let mut ok = sides.iter().all(|s| s.0) && protected == [0; 6] && det > 0.05;
                if name == "mid" || name == "pos" {
                    for k in 0..2 {
                        let p = sides[k].1["peak_signed_px"]
                            .as_f64()
                            .context("invalid peak")?;
                        ok &= p > peak[k];
                        peak[k] = p;
                    }
                }
                qa::record(
                    out,
                    &id,
                    c.label,
                    ok,
                    json!({"image":"DSC01881.jpg","values":values,"left":sides[0].1,"right":sides[1].1,"min_det":det,"rgb_ge3_bg_eyes_nose_lips_mic":protected,"board_x8":format!("{id}.png")}),
                )?;
            }
        }
        let reset = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        qa::record(
            out,
            "facialrbf.reset",
            "轮廓归零逐像素还原",
            reset == base,
            json!({"size":base.dimensions()}),
        )?;
        drop(session);
        let mut session = qa::session(&qa::photo("383A0158.jpg")?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        for c in CONTROLS {
            let mut recipe = Recipe::default();
            (c.apply)(&mut recipe, &mut LiquifyParams::default(), [-100., 0., 0.]);
            recipe.params.active_face = 0.;
            let frame = qa::preview(&mut session, &recipe, EDGE)?;
            let a = session
                .analysis_snapshot()
                .context("383A0158 analysis unavailable")?;
            ensure!(a.context.faces.len() == 2, "383A0158 requires two people");
            let x = a.context.faces[0].bbox[0] * base.width() as f32 / a.source_width as f32;
            let mut areas = [[205, 300, 395, 550], [520, 300, 746, 550]];
            if x > 500. {
                areas.swap(0, 1);
            }
            let counts = areas.map(|r| changed(&base, &frame, r));
            let id = format!("{}.pair", c.key);
            board(out, &id, &base, &frame, [200, 310, 755, 550])?;
            qa::record(
                out,
                &id,
                c.label,
                counts[0] > 10 && counts[1] == 0,
                json!({"image":"383A0158.jpg","rgb_ge3_selected_unselected":counts,"rects":areas,"board_x8":format!("{id}.png")}),
            )?;
        }
        Ok(())
    })
}
