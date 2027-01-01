//! Chin width, distinct from chin length, chin sharpness and whole-face slimming.
use crate::qa;
use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::{Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
const STEPS: [i32; 5] = [-100, -50, 0, 50, 100];
type Rect = [u32; 4];
type Point = [f32; 2];

struct Scene {
    name: &'static str,
    crop: Rect,
    // Unedited preview pixels. Each 13 x 13 patch spans a visible lower-jaw contour.
    edges: [[i32; 2]; 2],
    // Eye, nose, mouth, background, and a second independent protected object.
    guards: [Rect; 5],
}

const SCENES: &[Scene] = &[
    Scene {
        name: "DSC07526",
        crop: [373, 445, 622, 671],
        edges: [[427, 566], [561, 594]],
        guards: [
            [438, 468, 475, 493],
            [469, 504, 507, 537],
            [456, 561, 501, 575],
            [595, 557, 658, 605],
            [405, 637, 422, 655],
        ],
    },
    Scene {
        name: "DSC01881",
        crop: [317, 343, 679, 668],
        edges: [[396, 553], [587, 563]],
        guards: [
            [419, 381, 459, 403],
            [467, 449, 527, 479],
            [457, 524, 528, 542],
            [691, 475, 770, 605],
            [480, 629, 501, 637],
        ],
    },
    Scene {
        name: "DSC02385",
        crop: [368, 336, 665, 595],
        edges: [[426, 510], [581, 530]],
        guards: [
            [444, 364, 486, 391],
            [492, 444, 531, 465],
            [477, 491, 525, 503],
            [242, 386, 314, 519],
            [540, 363, 582, 395],
        ],
    },
    Scene {
        name: "DSC00393",
        crop: [561, 323, 1028, 704],
        edges: [[663, 567], [917, 567]],
        guards: [
            [761, 372, 801, 406],
            [825, 460, 857, 491],
            [803, 532, 854, 549],
            [1033, 415, 1136, 558],
            [906, 377, 948, 403],
        ],
    },
    // The baseline field creates sharp counter-turns where two fingers,
    // a powder puff or a bright wig cross the expected contour.
    Scene {
        name: "DSC00239",
        crop: [360, 395, 765, 801],
        edges: [[459, 662], [685, 664]],
        guards: [
            [472, 494, 504, 514],
            [517, 581, 560, 606],
            [519, 645, 569, 672],
            [124, 470, 227, 570],
            [600, 491, 642, 515],
        ],
    },
    Scene {
        name: "DSC00307",
        crop: [185, 489, 687, 946],
        edges: [[276, 791], [548, 792]],
        guards: [
            [331, 580, 385, 609],
            [405, 686, 469, 718],
            [395, 763, 457, 780],
            [65, 703, 128, 882],
            [485, 579, 528, 609],
        ],
    },
    Scene {
        name: "DSC03920",
        crop: [379, 424, 779, 804],
        edges: [[452, 661], [658, 690]],
        guards: [
            [469, 491, 502, 516],
            [503, 598, 550, 625],
            [492, 651, 549, 681],
            [90, 510, 210, 669],
            [593, 503, 634, 529],
        ],
    },
];

fn changed(a: &RgbaImage, b: &RgbaImage, [l, t, r, bottom]: Rect) -> usize {
    (t..bottom)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&(x, y)| (0..3).any(|i| a.get_pixel(x, y)[i].abs_diff(b.get_pixel(x, y)[i]) >= 3))
        .count()
}

// Template match the visible edge directly in the rendered photograph, without
// using the production field as an oracle. Consider both directions equally.
fn patch_motion(a: &RgbaImage, b: &RgbaImage, [x, y]: [i32; 2]) -> ([i32; 2], f32) {
    let cost = |dx: i32, dy: i32| {
        let mut sum = 0u32;
        for j in y - 6..=y + 6 {
            for i in x - 6..=x + 6 {
                let p = a.get_pixel(i as u32, j as u32);
                let q = b.get_pixel((i + dx) as u32, (j + dy) as u32);
                sum += (0..3).map(|c| u32::from(p[c].abs_diff(q[c]))).sum::<u32>();
            }
        }
        sum
    };
    let rest = cost(0, 0);
    let mut best = (rest, [0, 0]);
    for dx in -18..=18 {
        for dy in -3..=3 {
            let v = cost(dx, dy);
            if v < best.0 {
                best = (v, [dx, dy]);
            }
        }
    }
    (best.1, best.0 as f32 / rest.max(1) as f32)
}

fn diff(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
fn length([x, y]: Point) -> f32 {
    x.hypot(y)
}
fn turn(a: Point, b: Point, c: Point) -> f32 {
    let ([x, y], [u, v]) = (diff(b, a), diff(c, b));
    (y * u - x * v).atan2(x * u + y * v).to_degrees()
}

// Recover visible positions from the *inverse* map at the current estimate.
fn project(field: &DenseWarpField, p: Point) -> Result<Point> {
    let residual = |q: Point| {
        let (x, y) = field.sample_at_source(q[0], q[1]);
        diff([q[0] + x, q[1] + y], p)
    };
    let mut q = p;
    for _ in 0..48 {
        let d = residual(q);
        if length(d) < 0.005 {
            return Ok(q);
        }
        // A steep but invertible contact edge can oscillate under a fixed step.
        let mut step = 0.8;
        loop {
            let next = diff(q, d.map(|v| v * step));
            if length(residual(next)) < length(d) {
                q = next;
                break;
            }
            step *= 0.5;
            ensure!(step > 0.001, "chin trajectory stalled at {p:?}");
        }
    }
    anyhow::bail!("unresolved chin trajectory at {p:?}")
}

fn contour(
    out: &Path,
    key: &str,
    field: &DenseWarpField,
    src: &[Point],
    amount: i32,
) -> Result<f32> {
    let dst = src
        .iter()
        .map(|&p| project(field, p))
        .collect::<Result<Vec<_>>>()?;
    let scale = length(diff(src[0], src[32]));
    ensure!(scale >= 32., "insufficient jaw resolution");
    let widths = |a: &[Point]| (9..=13).map(|i| length(diff(a[i], a[32 - i]))).sum::<f32>() / 5.;
    let pct = (1. - widths(&dst) / widths(src)) * 100.;
    let tip = length(diff(src[16], dst[16])) / scale * 100.;
    let arc = |p: &[Point]| turn(p[13], p[16], p[19]);
    let delta = |p: &[Point]| turn(p[0], p[1], p[2]);
    let turns = src[3..30]
        .windows(3)
        .zip(dst[3..30].windows(3))
        .map(|(p, q)| delta(q) - delta(p))
        .collect::<Vec<_>>();
    let bend = turns.iter().map(|v| v.abs()).fold(0., f32::max);
    let jump = turns
        .windows(2)
        .map(|v| (v[0] - v[1]).abs())
        .fold(0., f32::max);
    let arc_delta = arc(&dst) - arc(src);
    let tip_limit = (arc(src).abs() * 0.2).max(6.);
    qa::record(
        out,
        &format!("{key}.curve"),
        "颏尖基本不移，下颌两侧无突折或尖角",
        bend <= 12. && jump <= 16. && arc_delta.abs() <= tip_limit && tip <= 0.5,
        json!({"turn_change_deg":turns,"peak_deg":bend,"jump_deg":jump,"arch_delta_deg":arc_delta,
            "arch_limit_deg":tip_limit,"tip_motion_pct_face":tip,"chin_width_pct_reduction":pct,"amount":amount}),
    )?;
    Ok(pct)
}

fn contact(out: &Path, key: &str, field: &DenseWarpField, base: &RgbaImage) -> Result<()> {
    let sx = field.source_width as f32 / base.width() as f32;
    let sy = field.source_height as f32 / base.height() as f32;
    let position = |u: f32, v: f32| -> Result<Point> {
        let x = 439.5 + (2. * u - v) / 5f32.sqrt();
        let y = 592. + (u + 2. * v) / 5f32.sqrt();
        let [a, b] = project(field, [(x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5])?;
        Ok([(a + 0.5) / sx - 0.5, (b + 0.5) / sy - 0.5])
    };
    let (a, b, c, d) = (
        position(-3., -6.)?,
        position(3., -6.)?,
        position(-3., 6.)?,
        position(3., 6.)?,
    );
    let ratios = [
        length(diff(a, b)) / 6.,
        length(diff(c, d)) / 6.,
        length(diff(a, c)) / 12.,
        length(diff(b, d)) / 12.,
    ];
    let skew = (turn(b, a, c).abs() - 90.).abs();
    qa::record(
        out,
        &format!("{key}.contact"),
        "允许贴腮手指随动，保持接触面的宽高和夹角",
        ratios.iter().all(|&v| (0.95..=1.05).contains(&v)) && skew <= 2.87,
        json!({"ratios":ratios,"skew_deg":skew,"translation":diff(position(0.,0.)?,[439.5,592.])}),
    )
}

// A weak width edit must not release other controls' hand constraints.
fn mixed(out: &Path, c: &Scene, session: &mut Session) -> Result<()> {
    let mut recipe = Recipe::default();
    recipe.params.chin_tuck = 60.;
    let before = qa::preview(session, &recipe, EDGE)?;
    recipe.params.shouxiaba = 0.5;
    let after = qa::preview(session, &recipe, EDGE)?;
    ensure!(before.dimensions() == after.dimensions());
    let analysis = session.analysis_snapshot().context("missing analysis")?;
    let field = |shouxiaba| {
        build_dense_warp_field(
            &analysis,
            &LiquifyParams {
                chin_tuck: 60.,
                shouxiaba,
                ..Default::default()
            },
            None,
        )
    };
    let (a, b) = (field(0.)?, field(0.5)?);
    ensure!((a.width, a.height) == (b.width, b.height));
    let peak =
        a.xy.chunks_exact(2)
            .zip(b.xy.chunks_exact(2))
            .map(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]))
            .fold(0., f32::max);
    let shift = c.edges.map(|p| patch_motion(&before, &after, p).0);
    qa::record(
        out,
        "mixed.contact",
        "收下巴叠加瘦下巴 0.5 档不使粉扑和脸部跳位",
        peak > 0. && peak < 1. && shift == [[0; 2]; 2],
        json!({"max_source_jump_px":peak,"preview_patches":shift,"sample":c.name}),
    )
}

fn render(out: &Path, c: &Scene, session: &mut Session) -> Result<()> {
    let zero = Recipe::default();
    let base = qa::preview(session, &zero, EDGE)?;
    let [l, t, r, b] = c.crop;
    let (w, h) = (r - l, b - t);
    ensure!(
        c.guards
            .iter()
            .chain([&c.crop])
            .all(|rect| rect[2] <= base.width() && rect[3] <= base.height()),
        "invalid source dimensions"
    );
    let mut widths = [0.; 5];
    let mut board = RgbImage::new(w * 5, h * 2);
    for (idx, amount) in STEPS.into_iter().enumerate() {
        let mut recipe = Recipe::default();
        recipe.params.shouxiaba = amount as f32;
        let on = qa::preview(session, &recipe, EDGE)?;
        ensure!(base.dimensions() == on.dimensions(), "extent changed");
        for y in 0..h {
            for x in 0..w {
                let p = base.get_pixel(l + x, t + y);
                let q = on.get_pixel(l + x, t + y);
                board.put_pixel(w * idx as u32 + x, y, Rgb([q[0], q[1], q[2]]));
                board.put_pixel(
                    w * idx as u32 + x,
                    h + y,
                    Rgb([0, 1, 2].map(|i| p[i].abs_diff(q[i]).saturating_mul(8))),
                );
            }
        }
        let id = format!("{}.{amount}", c.name);
        if amount == 0 {
            qa::record(out, &id, "由负档回到零档逐像素恢复", on == base, json!({}))?;
            continue;
        }
        let analysis = session
            .analysis_snapshot()
            .context("missing first-edit analysis")?;
        ensure!(analysis.context.faces.len() == 1, "expected one face");
        let lm = analysis.context.faces[0]
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() == 194)
            .context("missing 194 landmarks")?;
        let field = build_dense_warp_field(
            &analysis,
            &LiquifyParams {
                shouxiaba: amount as f32,
                ..Default::default()
            },
            None,
        )?;
        match contour(out, &id, &field, &lm[pm_ai::anatomy::lm194::JAW], amount) {
            Ok(pct) => widths[idx] = pct,
            Err(err) => qa::record(
                out,
                &format!("{id}.trajectory"),
                "下颌位移可逆",
                false,
                json!({"reason":err.to_string()}),
            )?,
        }
        let shifts = c.edges.map(|p| patch_motion(&base, &on, p));
        let moving = shifts
            .iter()
            .zip([1, -1])
            .all(|(([dx, _], residual), sign)| {
                dx * sign * amount.signum() > 0 && dx.abs() < 18 && *residual < 0.9
            });
        qa::record(
            out,
            &format!("{id}.motion"),
            "实拍两侧下颌朝指定方向移动",
            moving,
            json!({"centers":c.edges,"dx_dy_residual_ratio":shifts}),
        )?;
        let changed = c.guards.map(|rect| changed(&base, &on, rect));
        qa::record(
            out,
            &format!("{id}.guards"),
            "眼鼻口、背景及独立保护区不受影响",
            changed == [0; 5] && base.pixels().zip(on.pixels()).all(|(p, q)| p[3] == q[3]),
            json!({"rects":c.guards,"rgb_ge3":changed}),
        )?;
        if c.name == "DSC07526" {
            contact(out, &id, &field, &base)?;
        }
    }
    let file = format!("{}-x8.png", c.name);
    board.save(out.join(&file))?;
    if c.name == "DSC00307" {
        mixed(out, c, session)?;
    }
    let reset = qa::preview(session, &zero, EDGE)?;
    qa::record(
        out,
        &format!("{}.width", c.name),
        "正负档幅度递增，正档收窄且负档放宽",
        widths.windows(2).all(|p| p[1] - p[0] > 0.5) && widths[0] <= -1.5 && widths[4] >= 1.5,
        json!({"amount":STEPS,"chin_width_pct_reduction":widths,"board":file,"difference_gain":8}),
    )?;
    qa::record(
        out,
        &format!("{}.reset", c.name),
        "由满档归零，逐像素恢复",
        reset == base,
        json!({}),
    )
}

#[test]
#[ignore = "requires private photos, local models and wgpu"]
fn shouxiaba() -> Result<()> {
    qa::run("shouxiaba", |out| {
        let mut s = qa::session(&qa::photo(&format!("{}.jpg", SCENES[0].name))?)?;
        for (i, c) in SCENES.iter().enumerate() {
            if i != 0 {
                s.open(&qa::photo(&format!("{}.jpg", c.name))?)?;
            }
            render(out, c, &mut s).with_context(|| c.name)?;
        }
        s.open(&qa::photo("383A0158.jpg")?)?;
        let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        for index in 0..2 {
            let mut recipe = Recipe::default();
            recipe.params.shouxiaba = 100.;
            recipe.params.active_face = index as f32;
            let on = qa::preview(&mut s, &recipe, EDGE)?;
            let a = s
                .analysis_snapshot()
                .context("missing two-person analysis")?;
            ensure!(a.context.faces.len() == 2 && on.dimensions() == base.dimensions());
            let mut boxes = [[205, 300, 395, 550], [520, 300, 746, 550]];
            if a.context.faces[index].bbox[0] * base.width() as f32 / a.source_width as f32 > 500. {
                boxes.swap(0, 1);
            }
            let counts = boxes.map(|r| changed(&base, &on, r));
            qa::record(
                out,
                &format!("pair.{index}"),
                "选脸后旁人不动",
                counts[0] > 10 && counts[1] == 0,
                json!({"rects":boxes,"rgb_ge3":counts}),
            )?;
        }
        Ok(())
    })
}
