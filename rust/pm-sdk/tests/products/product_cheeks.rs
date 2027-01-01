//! Whole-jaw shape regression for face_slim. Measurements are relative to the
//! original face. Symmetry and a particular ideal jaw shape are not assumed.
use crate::qa;
use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
const STOPS: [u32; 5] = [0, 25, 50, 75, 100];
type Pt = [f32; 2];
type Jaw = [Pt; 33]; // ordered LM194 109..=141, image left to right, tip at 16

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}
fn len(a: Pt) -> f32 {
    a[0].hypot(a[1])
}
fn cross(a: Pt, b: Pt) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}
fn turn(a: Pt, b: Pt, c: Pt) -> f32 {
    let u = sub(b, a);
    let v = sub(c, b);
    // Convex jaw turns towards the top of the image in y-down coordinates.
    (-cross(u, v)).atan2(u[0] * v[0] + u[1] * v[1]).to_degrees()
}

// Solve dst + d(dst) = src. The sign-reversed displacement at src is not
// the forward map, particularly near a steep edge or a pinned occluder.
fn forward(field: &DenseWarpField, src: Pt) -> Result<Pt> {
    let residual = |[x, y]: Pt| {
        let (dx, dy) = field.sample_at_source(x, y);
        [x + dx - src[0], y + dy - src[1]]
    };
    let mut dst = src;
    for _ in 0..16 {
        let e = residual(dst);
        if len(e) < 0.001 {
            break;
        }
        let [x, y] = dst;
        let a = sub(residual([x + 1., y]), residual([x - 1., y]));
        let b = sub(residual([x, y + 1.]), residual([x, y - 1.]));
        let det = cross(a, b);
        ensure!(det > 0., "singular or reversed jaw mapping at {dst:?}");
        let mut update = [2. * cross(e, b) / det, 2. * cross(a, e) / det];
        for _ in 0..6 {
            if len(residual(sub(dst, update))) < len(e) {
                break;
            }
            update = update.map(|v| v * 0.5);
        }
        dst = sub(dst, update);
    }
    ensure!(
        len(residual(dst)) < 0.01,
        "jaw inversion residual at {src:?}"
    );
    Ok(dst)
}

fn mean_width(jaw: &Jaw) -> f32 {
    (6..=11).map(|i| len(sub(jaw[i], jaw[32 - i]))).sum::<f32>() / 6.
}

// A single broad inward lobe has zero excess travel. Extra dips and peaks
// add twice the height of each reversal to the total variation.
fn backtrack(side: &[f32]) -> f32 {
    let sum = side.windows(2).map(|p| (p[1] - p[0]).abs()).sum::<f32>();
    let max = side.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (0.5 * (sum + side[0] + side[side.len() - 1]) - max).max(0.)
}

fn shape(out: &Path, id: &str, src: &Jaw, dst: &Jaw) -> Result<f32> {
    let scale = len(sub(src[32], src[0]));
    ensure!(scale > 32., "too small to assess jaw shape");
    let mut radial = [0.; 33];
    let mut changes = [0.; 33];
    for i in 1..32 {
        let t = sub(src[i + 1], src[i - 1]);
        ensure!(len(t) > 0.01, "invalid jaw tangent");
        radial[i] = 100. * cross(sub(dst[i], src[i]), t) / len(t) / scale;
        changes[i] = turn(dst[i - 1], dst[i], dst[i + 1]) - turn(src[i - 1], src[i], src[i + 1]);
    }
    let worst = (4..=28)
        .max_by(|&a, &b| changes[a].abs().total_cmp(&changes[b].abs()))
        .unwrap();
    let jump = |i: usize| (changes[i + 1] - changes[i]).abs();
    let pair = (4..28)
        .max_by(|&a, &b| jump(a).total_cmp(&jump(b)))
        .unwrap();
    // Local heading changes larger than one 12-degree bend or adjacent
    // +8/-8 degree bends are substantial at the spacing of 33 jaw markers.
    qa::record(
        out,
        &format!("{id}.corners"),
        "脸颊至下巴没有突然拐角或相邻反向折线",
        changes[worst].abs() <= 12. && jump(pair) <= 16.,
        json!({
            "peak_index":worst,"signed_peak_deg":changes[worst],"peak_limit_deg":12,
            "pair_index":pair,"jump_deg":jump(pair),"jump_limit_deg":16,"turn_changes_deg":&changes[1..32]
        }),
    )?;
    let chin = |q: &Jaw| turn(q[13], q[16], q[19]);
    let old = chin(src);
    let new = chin(dst);
    // A predominantly horizontal slim should preserve the broad chin arc.
    // 16% horizontal contraction can magnify a shallow angle by up to 19%.
    let limit = (old.abs() * 0.20).max(6.);
    qa::record(
        out,
        &format!("{id}.chin"),
        "保留下巴圆弧，避免尖 V 和局部扁平",
        (new - old).abs() <= limit,
        json!({"base_turn_deg":old,"turn_deg":new,"limit_delta_deg":limit}),
    )?;
    let reversal = [backtrack(&radial[3..=16]), backtrack(&radial[16..=29])];
    let skew = (5..=14)
        .map(|i| (radial[i] - radial[32 - i]).abs())
        .fold(0., f32::max);
    qa::record(
        out,
        &format!("{id}.profile"),
        "两侧内收平滑，无明显双峰或单侧塌陷",
        reversal.iter().all(|&r| r <= 1.5) && skew <= 3.5,
        json!({
            "inward_pct_width":&radial[1..32],"excess_travel_pct":reversal,"excess_limit_pct":1.5,
            "opposite_delta_pct":skew,"opposite_limit_pct":3.5
        }),
    )?;
    Ok(100. * (1. - mean_width(dst) / mean_width(src)))
}

// Direct measurements on DSC07526. The dark hair/skin edge above the finger
// and the lower face/neck transition are visible across all five renders.
fn cheek_edge(frame: &RgbaImage, y: u32) -> Result<f32> {
    let red = |x| frame.get_pixel(x, y)[0] as f32;
    let x = (400..450)
        .rev()
        .find(|&x| red(x) < 140.)
        .context("missing cheek edge")?;
    ensure!(x < 449 && red(x + 1) > red(x), "invalid cheek crossing");
    Ok(x as f32 + (140. - red(x)) / (red(x + 1) - red(x)))
}

fn chin_edge(frame: &RgbaImage, x: u32) -> Result<f32> {
    // Suppress texture with a 5-column mean. Fit a parabola to the strongest
    // downward RGB intensity transition for subpixel vertical localization.
    let level = |y| {
        (x - 2..=x + 2)
            .flat_map(|u| frame.get_pixel(u, y).0[..3].iter().copied())
            .map(f32::from)
            .sum::<f32>()
            / 15.
    };
    let drop = |y: u32| level(y - 1) - level(y + 1);
    let y = (604..636)
        .max_by(|&a, &b| drop(a).total_cmp(&drop(b)))
        .unwrap();
    let (l, m, r) = (drop(y - 1), drop(y), drop(y + 1));
    ensure!(
        m > 8. && 2. * m - l - r > 0.,
        "missing face/neck edge at {x}"
    );
    Ok(y as f32 + 0.5 * (l - r) / (l + r - 2. * m))
}

fn photo_shape(out: &Path, frames: &[RgbaImage]) -> Result<()> {
    let mut base_run = 0.;
    let mut base_chin = [0.; 2];
    for (amt, frame) in STOPS.into_iter().zip(frames) {
        ensure!(
            frame.dimensions() == (999, 1500),
            "invalid DSC07526 preview"
        );
        let mut run = 0.;
        for y in 562..565 {
            run += (cheek_edge(frame, y + 18)? - cheek_edge(frame, y)?) / 3.;
        }
        let mut chin = [0.; 2];
        let mid = [483., chin_edge(frame, 483)?];
        for (i, dx) in [18, 23].into_iter().enumerate() {
            let (a, b) = (483 - dx, 483 + dx);
            chin[i] = turn(
                [a as f32, chin_edge(frame, a)?],
                mid,
                [b as f32, chin_edge(frame, b)?],
            );
        }
        if amt == 0 {
            ensure!(
                run > 4. && chin[0] > 10. && chin[1] > 15.,
                "invalid DSC07526 edge reference"
            );
            base_run = run;
            base_chin = chin;
            continue;
        }
        qa::record(
            out,
            &format!("DSC07526.{amt}.cheek_edge"),
            "实渲左颊向指尖自然过渡，无竖直停滞或反向",
            (0.4..=1.6).contains(&(run / base_run)),
            json!({
                "base_run_px":base_run,"run_px":run,"y":[563,581],"relative_limits":[0.4,1.6]
            }),
        )?;
        qa::record(
            out,
            &format!("DSC07526.{amt}.chin_edge"),
            "实渲下巴两种跨度均保留原有弧度",
            (0..2).all(|i| (chin[i] - base_chin[i]).abs() <= 6.0_f32.max(base_chin[i] * 0.25)),
            json!({
                "base_turn_deg":base_chin,"turn_deg":chin,"centre_x":483,"half_span_px":[18,23],
                "limit_deg":base_chin.map(|v|6.0_f32.max(v*0.25))
            }),
        )?;
    }
    Ok(())
}

fn line(board: &mut RgbaImage, a: Pt, b: Pt, color: Rgba<u8>) {
    let d = sub(b, a);
    let n = len(d).ceil().max(1.) as u32;
    for i in 0..=n {
        let t = i as f32 / n as f32;
        let (x, y) = ((a[0] + d[0] * t).round(), (a[1] + d[1] * t).round());
        if x >= 0. && y >= 0. && x < board.width() as f32 && y < board.height() as f32 {
            board.put_pixel(x as u32, y as u32, color);
        }
    }
}

type Rect = [u32; 4];
// Hand-verified subjects in the 1500 px preview. Include distant jawlines,
// spectacle rims, a hand under the chin and subjects behind a fan. A single
// image-wide change count cannot identify a bent jaw among several people.
const FIXTURES: &[(&str, &[Rect])] = &[
    ("DSC07526", &[[368, 421, 636, 680]]),
    ("DSC01881", &[[307, 320, 688, 676]]),
    ("383A0158", &[[195, 357, 394, 550], [528, 345, 738, 535]]),
    ("DSC08829", &[[312, 421, 654, 744]]),
    ("DSC02385", &[[362, 319, 682, 605]]),
    ("DSC00393", &[[552, 296, 1043, 715]]),
    ("DSC06729", &[[335, 371, 701, 842]]),
    ("DSC02732", &[[635, 27, 1007, 535]]),
    ("DSC00350", &[[392, 450, 533, 621]]),
    ("DSC09176", &[[710, 297, 841, 434], [1121, 275, 1264, 442]]),
    ("DSC09588", &[[567, 282, 680, 428], [841, 286, 970, 433]]),
];

// The two fans hide most of the lower jaw. The landmark predictor completes
// that curve behind the fan. Measure the exposed skin-to-hair silhouette in
// the source photograph and check the rigid fan separately. These annotated
// strips are relative to the two fixed image windows above.
fn exposed_cheeks(
    out: &Path,
    id: &str,
    frames: &[RgbaImage],
    window: Rect,
    index: usize,
) -> Result<Vec<f32>> {
    let [l, t, _, _] = window;
    let (rows, center, rim, columns) = match index {
        0 => (82..90, 55, 85..108, 42..69),
        1 => (78..85, 60, 82..100, 49..76),
        _ => anyhow::bail!("missing visible cheek annotation"),
    };
    let width_at = |im: &RgbaImage, y: u32| -> Result<f32> {
        let red = |x: u32| im.get_pixel(l + x, t + y)[0] as f32;
        let edge = |left: bool| -> Result<f32> {
            let mut previous = red(center);
            ensure!(previous > 122., "missing cheek at {id} row {y}");
            for d in 1..=44 {
                let v = red(if left { center - d } else { center + d });
                if v <= 122. {
                    return Ok((d - 1) as f32 + (previous - 122.) / (previous - v));
                }
                previous = v;
            }
            anyhow::bail!("missing cheek boundary at {id} row {y}")
        };
        Ok(edge(true)? + edge(false)?)
    };
    let mut widths = Vec::new();
    let mut max_drift = 0;
    let mut peak = 0;
    for frame in frames {
        let width: f32 = rows
            .clone()
            .map(|y| width_at(frame, y))
            .sum::<Result<_>>()?;
        widths.push(width / rows.len() as f32);
        for x in columns.clone() {
            let edge = |im: &RgbaImage| {
                rim.clone()
                    .min_by_key(|&y| {
                        im.get_pixel(l + x, t + y).0[..3]
                            .iter()
                            .map(|&c| u16::from(c))
                            .sum::<u16>()
                    })
                    .unwrap()
            };
            max_drift = max_drift.max(edge(&frames[0]).abs_diff(edge(frame)));
        }
        for y in 111..134 {
            for x in 24..93 {
                let p = frames[0].get_pixel(l + x, t + y);
                let q = frame.get_pixel(l + x, t + y);
                for c in 0..3 {
                    peak = peak.max(p[c].abs_diff(q[c]));
                }
            }
        }
    }
    qa::record(
        out,
        &format!("{id}.fan"),
        "前景扇沿不移动，扇面内部无明显改色",
        max_drift == 0 && peak < 3,
        json!({"rim_max_px":max_drift,"pattern_peak":peak,"visible_widths":widths}),
    )?;
    Ok(widths.iter().map(|w| 100. * (1. - w / widths[0])).collect())
}

fn scene(out: &Path, name: &str, boxes: &[Rect]) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let mut frames = Vec::new();
    for amt in STOPS {
        let mut r = Recipe::default();
        r.params.face_slim = amt as f32;
        frames.push(qa::preview(&mut session, &r, EDGE)?);
    }
    let base = &frames[0];
    ensure!(
        frames.iter().all(|f| f.dimensions() == base.dimensions()),
        "preview dimensions changed"
    );
    if name == "DSC07526" {
        photo_shape(out, &frames)?;
    }
    let a = session
        .analysis_snapshot()
        .context("missing production face analysis")?;
    if name == "DSC08829" {
        qa::record(
            out,
            "DSC08829.lace",
            "白蕾丝不产生第二张脸或重复骨架",
            a.context.faces.len() == 1 && a.context.poses.len() == 1,
            json!({"faces":a.context.faces.len(),"poses":a.context.poses.len()}),
        )?;
    }
    let project = |[x, y]: Pt| {
        [
            (x + 0.5) * base.width() as f32 / a.source_width as f32 - 0.5,
            (y + 0.5) * base.height() as f32 / a.source_height as f32 - 0.5,
        ]
    };
    let fields = STOPS
        .map(|amt| {
            build_dense_warp_field(
                &a,
                &LiquifyParams {
                    face_slim: amt as f32,
                    ..Default::default()
                },
                None,
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    for (j, &[l, t, r, b]) in boxes.iter().enumerate() {
        ensure!(
            r <= base.width() && b <= base.height(),
            "missing expected reference region"
        );
        let prefix = format!("{name}.{j}");
        let faces: Vec<_> = a
            .context
            .faces
            .iter()
            .filter(|face| {
                let [x, y] = project(face.kps[2]);
                (l as f32..r as f32).contains(&x) && (t as f32..b as f32).contains(&y)
            })
            .collect();
        qa::record(
            out,
            &format!("{prefix}.subject"),
            "测量框内恰有一张可用脸",
            faces.len() == 1 && faces[0].landmarks.len() == 106,
            json!({"preview":base.dimensions(),"roi":[l,t,r,b],"count":faces.len(),"all_detections":a.context.faces.len()}),
        )?;
        if faces.len() != 1 || faces[0].landmarks.len() != 106 {
            continue;
        }
        let src = pm_ai::anatomy::lm106::JAW_33.map(|i| faces[0].landmarks[i]);
        let mut shrink = [0.; 5];
        let (w, h) = (r - l, b - t);
        let mut board = RgbaImage::from_fn(w * 5, h * 2, |x, y| {
            *frames[(x / w) as usize].get_pixel(l + x % w, t + y % h)
        });
        let mut changed = [0; 5];
        for (k, (field, frame)) in fields.iter().zip(&frames).enumerate() {
            let mut dst = src;
            for p in &mut dst {
                *p = forward(field, *p)?;
            }
            if k > 0 {
                shrink[k] = shape(out, &format!("{prefix}.{}", STOPS[k]), &src, &dst)?;
            }
            for (pts, color) in [
                (&src, Rgba([255, 166, 57, 255])),
                (&dst, Rgba([28, 245, 228, 255])),
            ] {
                let screen = |p| {
                    let [x, y] = project(p);
                    [
                        x - l as f32 + (k as u32 * w) as f32,
                        y - t as f32 + h as f32,
                    ]
                };
                for seg in pts.windows(2) {
                    line(&mut board, screen(seg[0]), screen(seg[1]), color);
                }
            }
            // Confirm the requested edit reaches the actual image around the jaw,
            // independent of the field. Count affected landmarks, not arbitrary canvas pixels.
            for p in &src[4..29] {
                let [x, y] = project(*p).map(|v| v.round() as u32);
                ensure!(
                    x >= l + 3 && x + 3 < r && y >= t + 3 && y + 3 < b,
                    "misaligned jaw landmarks"
                );
                let hit = (y - 3..=y + 3).any(|v| {
                    (x - 3..=x + 3).any(|u| {
                        (0..3).any(|c| {
                            frame.get_pixel(u, v)[c].abs_diff(base.get_pixel(u, v)[c]) >= 3
                        })
                    })
                });
                changed[k] += usize::from(hit);
            }
        }
        let file = format!("{prefix}.png");
        board.save(out.join(&file))?;
        let visible = if name == "DSC09588" {
            exposed_cheeks(out, &prefix, &frames, [l, t, r, b], j)?
        } else {
            shrink.to_vec()
        };
        qa::record(
            out,
            &format!("{prefix}.strength"),
            "实渲有响应，可见轮廓逐档收窄，满档至少 4%",
            shrink.windows(2).all(|p| p[1] > p[0])
                && visible.windows(2).all(|p| p[1] > p[0])
                && visible[4] >= 4.
                && changed[1..].iter().all(|&n| n >= 8),
            json!({"amount":STOPS,"shrink_pct":shrink,"visible_shrink_pct":visible,"min_full_pct":4,"live_anchors_of_25":changed,
                "min_anchors":8,"board":file}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn cheeks() -> Result<()> {
    qa::run("cheeks", |out| {
        for &(name, boxes) in FIXTURES {
            scene(out, name, boxes).with_context(|| name)?;
        }
        Ok(())
    })
}
