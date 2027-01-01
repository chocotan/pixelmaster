//! Real portrait, absolute side overrides, and protected areas for forehead geometry.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4];

fn controls(height: bool, master: f32, sides: [Option<f32>; 2]) -> (Recipe, LiquifyParams) {
    let mut r = Recipe::default();
    let mut p = LiquifyParams::default();
    r.params.reshape_sides_version = sides.iter().any(Option::is_some).then_some(1);
    if height {
        r.params.forehead_height = master;
        p.forehead_height = master;
        [
            r.params.forehead_height_left,
            r.params.forehead_height_right,
        ] = sides;
        [p.forehead_height_left, p.forehead_height_right] = sides;
    } else {
        r.params.forehead_width = master;
        p.forehead_width = master;
        [r.params.forehead_width_left, r.params.forehead_width_right] = sides;
        [p.forehead_width_left, p.forehead_width_right] = sides;
    }
    (r, p)
}

fn delta(a: &Rgba<u8>, b: &Rgba<u8>) -> u8 {
    (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap()
}

fn changed(a: &RgbaImage, b: &RgbaImage, [l, t, r, bottom]: Rect) -> usize {
    (t..bottom)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&(x, y)| delta(a.get_pixel(x, y), b.get_pixel(x, y)) >= 3)
        .count()
}

fn corner_minimum(f: &DenseWarpField) -> f32 {
    let w = f.width as usize;
    let sx = f.width as f32 / f.source_width as f32;
    let sy = f.height as f32 / f.source_height as f32;
    let mut minimum = 1.0_f32;
    for rows in f.xy.windows(4 * w).step_by(2 * w) {
        let (upper, lower) = rows.split_at(2 * w);
        for (top, bottom) in upper.windows(4).step_by(2).zip(lower.windows(4).step_by(2)) {
            for row in [top, bottom] {
                let dx = 1. + sx * (row[2] - row[0]);
                let dy = sx * (row[3] - row[1]);
                for i in [0, 2] {
                    let ux = sy * (bottom[i] - top[i]);
                    let uy = 1. + sy * (bottom[i + 1] - top[i + 1]);
                    let det = dx * uy - dy * ux;
                    if !det.is_finite() {
                        return f32::NAN;
                    }
                    minimum = minimum.min(det);
                }
            }
        }
    }
    minimum
}

fn board(
    out: &Path,
    id: &str,
    a: &RgbaImage,
    b: &RgbaImage,
    [l, t, r, bottom]: Rect,
) -> Result<()> {
    let w = r - l;
    RgbaImage::from_fn(w * 3, bottom - t, |x, y| {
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
    .save(out.join(format!("{id}.png")))?;
    Ok(())
}

// Use fixed, visually identified hairline patches. The inverse map alone cannot
// establish that the preview moved visible pixels in the requested direction.
fn response(
    a: &RgbaImage,
    b: &RgbaImage,
    field: &DenseWarpField,
    rect: Rect,
    axis: [f32; 2],
    expected: f32,
) -> (bool, serde_json::Value) {
    let sx = field.source_width as f32 / a.width() as f32;
    let sy = field.source_height as f32 / a.height() as f32;
    let [l, t, r, bottom] = rect;
    let mut peak = 0f32;
    let mut opposite = 0f32;
    let mut errors = [0u64; 2];
    for y in t..bottom {
        for x in l..r {
            let (dx, dy) =
                field.sample_at_source((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5);
            let (u, v) = (dx / sx, dy / sy);
            let signed = -(u * axis[0] + v * axis[1]);
            if signed.abs() > peak.abs() {
                peak = signed;
            }
            opposite = opposite.max(dx.hypot(dy));
            for (e, sign) in errors.iter_mut().zip([1., -1.]) {
                let px = (x as f32 + sign * u)
                    .round()
                    .clamp(0., a.width() as f32 - 1.) as u32;
                let py = (y as f32 + sign * v)
                    .round()
                    .clamp(0., a.height() as f32 - 1.) as u32;
                *e += u64::from(delta(a.get_pixel(px, py), b.get_pixel(x, y)));
            }
        }
    }
    let visible = changed(a, b, rect);
    let ok = if expected == 0. {
        opposite <= 0.05 && visible == 0
    } else {
        peak * expected.signum() > 0.5 && visible > 10 && errors[0] < errors[1]
    };
    (
        ok,
        json!({"expected":expected,"roi":rect,"signed_px":peak,"max_source_px":opposite,"rgb_ge3":visible,"expected_reversed_mae_sum":errors}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn forehead() -> Result<()> {
    qa::run("forehead", |out| {
        let mut session = qa::session(&qa::photo("DSC01881.jpg")?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        ensure!(
            base.dimensions() == (1000, EDGE),
            "DSC01881 preview changed size"
        );
        for (height, key, label, rects, axes) in [
            (
                false,
                "forehead_width",
                "额头宽度",
                [[360, 261, 420, 325], [589, 265, 642, 328]],
                [[-1., 0.], [1., 0.]],
            ),
            (
                true,
                "forehead_height",
                "额头高度",
                [[429, 214, 474, 278], [544, 214, 589, 278]],
                [[0., -1.]; 2],
            ),
        ] {
            let mut mid = [0f64; 2];
            let mut full = 0f32;
            for (name, master, sides) in [
                ("neg", -100., [None, None]),
                ("mid", 50., [None, None]),
                ("pos", 100., [None, None]),
                ("left", 100., [None, Some(0.)]),
                ("right", 100., [Some(0.), None]),
                ("left_neg", 0., [Some(-100.), None]),
                ("right_neg", 0., [None, Some(-100.)]),
                ("opposed", 0., [Some(100.), Some(-100.)]),
            ] {
                let id = format!("{key}.{name}");
                let (r, p) = controls(height, master, sides);
                let frame = qa::preview(&mut session, &r, EDGE)?;
                board(out, &id, &base, &frame, [302, 155, 700, 443])?;
                let analysis = session
                    .analysis_snapshot()
                    .context("missing face analysis")?;
                ensure!(analysis.context.faces.len() == 1, "DSC01881 needs one face");
                let points = analysis.context.faces[0]
                    .landmarks_194
                    .as_deref()
                    .filter(|p| p.len() == 194)
                    .context("missing 194 points")?;
                let f = build_dense_warp_field(&analysis, &p, None)?;
                let checks = [0, 1].map(|i| {
                    response(
                        &base,
                        &frame,
                        &f,
                        rects[i],
                        axes[i],
                        sides[i].unwrap_or(master),
                    )
                });
                let protected = [
                    [5, 120, 270, 429],
                    [728, 120, 995, 429],
                    [416, 377, 461, 405],
                    [542, 386, 583, 408],
                    [465, 450, 527, 479],
                    [456, 523, 539, 558],
                    [463, 635, 523, 680],
                ]
                .map(|r| changed(&base, &frame, r));
                let (dx, dy) = f.sample_at_source(points[153][0], points[153][1]);
                let center = dx.hypot(dy);
                let min_det = corner_minimum(&f);
                let mut ok = checks.iter().all(|s| s.0) && protected == [0; 7] && min_det >= 0.20;
                let peaks = checks
                    .each_ref()
                    .map(|s| s.1["signed_px"].as_f64().unwrap());
                if name == "mid" {
                    mid = peaks;
                }
                if name == "pos" {
                    full = center;
                    ok &= (0..2).all(|i| peaks[i] > mid[i]);
                }
                if height && matches!(name, "left" | "right") {
                    ok &= full > 0. && (0.35..0.65).contains(&(center / full));
                }
                qa::record(
                    out,
                    &id,
                    label,
                    ok,
                    json!({"image":"DSC01881.jpg","master":master,"sides":sides,"left":checks[0].1,"right":checks[1].1,"apex_source_px":center,"min_det":min_det,"rgb_ge3_bg_eyes_nose_lips_mic":protected,"board_x8":format!("{id}.png")}),
                )?;
            }
        }
        let reset = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        qa::record(
            out,
            "forehead.reset",
            "额头归零逐像素还原",
            reset == base,
            json!({"size":base.dimensions()}),
        )?;
        drop(session);
        let mut session = qa::session(&qa::photo("383A0158.jpg")?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        for height in [false, true] {
            let id = if height {
                "forehead_height.pair"
            } else {
                "forehead_width.pair"
            };
            let (mut r, _) = controls(height, -100., [None, None]);
            r.params.active_face = 0.;
            let frame = qa::preview(&mut session, &r, EDGE)?;
            let a = session
                .analysis_snapshot()
                .context("missing pair analysis")?;
            ensure!(a.context.faces.len() == 2, "383A0158 needs two faces");
            let mut rects = [[193, 302, 391, 535], [517, 273, 749, 537]];
            if a.context.faces[0].bbox[0] > a.source_width as f32 * 0.5 {
                rects.swap(0, 1);
            }
            let counts = rects.map(|r| changed(&base, &frame, r));
            board(out, id, &base, &frame, [194, 270, 750, 544])?;
            qa::record(
                out,
                id,
                "额头只调整选中人脸",
                counts[0] > 10 && counts[1] == 0,
                json!({"image":"383A0158.jpg","rgb_ge3_selected_unselected":counts,"rects":rects,"board_x8":format!("{id}.png")}),
            )?;
        }
        drop(session);
        // A historical straight-tile regression fixture, independent of the
        // selected real portraits and of any model acceptance suite.
        let root = qa::suites();
        let path = root.join("comfy_accept_v1/face_50/images/face_48.png");
        ensure!(path.is_file(), "missing tiled-wall forehead fixture");
        let mut session = qa::session(&path)?;
        let base = qa::preview(&mut session, &Recipe::default(), 1024)?;
        ensure!(base.dimensions() == (1024, 1024), "face_48 fixture changed");
        for height in [false, true] {
            let id = if height {
                "forehead_height.tiles"
            } else {
                "forehead_width.tiles"
            };
            let (r, _) = controls(height, -80., [None, None]);
            let frame = qa::preview(&mut session, &r, 1024)?;
            let protected = [
                [0, 0, 208, 540],
                [829, 0, 1024, 540],
                [0, 0, 1024, 42],
                [376, 402, 445, 427],
                [574, 401, 630, 419],
            ]
            .map(|rect| changed(&base, &frame, rect));
            let active = changed(&base, &frame, [302, 115, 722, 336]);
            board(out, id, &base, &frame, [120, 0, 899, 454])?;
            qa::record(
                out,
                id,
                "额头调整保护瓷砖直线与双眼",
                active > 10 && protected == [0; 5],
                json!({"image":"face_48.png","rgb_ge3_background_and_eyes":protected,"active":active,"board_x8":format!("{id}.png")}),
            )?;
        }
        drop(session);
        // An earlier detector reported an extra face on the embroidered bow.
        // The real fringe can move. The white lace on the bow must stay still.
        let mut session = qa::session(&qa::photo("DSC08829.jpg")?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        ensure!(
            base.dimensions() == (1000, EDGE),
            "DSC08829 preview changed size"
        );
        let (mut r, _) = controls(true, 100., [None, None]);
        r.params.forehead_width = 100.;
        let frame = qa::preview(&mut session, &r, EDGE)?;
        let id = "forehead.bow";
        // The eyes are at different heights. One rectangle spanning both
        // includes the hanging fringe to the left of the image-left eye.
        let protected = [
            [627, 211, 795, 348],
            [384, 474, 460, 514],
            [495, 464, 576, 510],
            [356, 777, 663, 1043],
        ]
        .map(|rect| changed(&base, &frame, rect));
        let active = changed(&base, &frame, [368, 304, 576, 419]);
        let a = session
            .analysis_snapshot()
            .context("missing bow analysis")?;
        let faces = a.context.faces.len();
        let mut cord_max = 0;
        let cord = [[562, 330], [577, 360], [589, 390], [600, 420], [608, 440]].map(|[x, y]| {
            let color = delta(base.get_pixel(x, y), frame.get_pixel(x, y));
            cord_max = cord_max.max(color);
            let u = x * a.proxy_width / base.width();
            let v = y * a.proxy_height / base.height();
            let hat = a
                .hat_mask
                .as_ref()
                .map(|m| m[(v * a.proxy_width + u) as usize]);
            json!({"xy":[x,y],"delta":color,"hat":hat})
        });
        board(out, id, &base, &frame, [289, 178, 811, 543])?;
        qa::record(
            out,
            id,
            "额头双项连用保护头饰、双眼与手部",
            active > 10 && protected == [0; 4] && cord_max < 3,
            json!({"image":"DSC08829.jpg","faces":faces,"rgb_ge3_bow_eyes_hands":protected,"active":active,"cord":cord,"board_x8":format!("{id}.png")}),
        )?;
        Ok(())
    })
}
