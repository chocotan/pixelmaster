//! Leg length is a full-width strip transform. Measure anatomical distances on
//! the rendered pixels, independently of pose detection and the SDK warp field.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{BodySupportStatus, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;

fn render(
    s: &mut Session,
    [parent, thigh, calf]: [i32; 3],
    face: i32,
    out: &Path,
    id: &str,
    applicable: bool,
) -> Result<RgbaImage> {
    let recipe: Recipe = serde_json::from_value(json!({"version": 2, "params": {
        "longLegs": parent, "longLegsThigh": thigh, "longLegsCalf": calf, "activeFace": face,
    }}))?;
    recipe.validate()?;
    let frame = qa::preview(s, &recipe, EDGE)?;
    if parent == 0 || (thigh == -100 && calf == -100) {
        return Ok(frame);
    }

    // The interactive inverse grid is an additional check, never the source
    // of the expected positions of the features in the settled preview.
    let snapshot = s.analysis_snapshot().context("missing body analysis")?;
    let (gw, gh, grid, report) = pm_sdk::compute_warp_grid_for_analysis_with_support(
        &snapshot,
        &Recipe::default().params,
        &recipe.params,
        64,
        256,
    )?;
    let support = report
        .feature("longLegs")
        .context("missing longLegs status")?;
    let (w, h) = (gw as usize, gh as usize);
    ensure!(grid.len() == 2 * w * h, "unexpected leg grid dimensions");
    let mut max_dx = 0f32;
    let mut bend = 0f32;
    let mut min_det = f32::INFINITY;
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 2;
            max_dx = max_dx.max(grid[i].abs() * frame.width() as f32);
            bend = bend.max((grid[i + 1] - grid[2 * y * w + 1]).abs() * frame.height() as f32);
            if x + 1 < w && y + 1 < h {
                let j = i + 2 * w;
                let du = |k| (grid[k + 2] - grid[k]) * gw as f32;
                let dv = |k| (grid[j + k] - grid[i + k]) * gh as f32;
                min_det = min_det.min((1. + du(i)) * (1. + dv(1)) - du(i + 1) * dv(0));
            }
        }
    }
    let expected = if applicable {
        BodySupportStatus::Applied
    } else {
        BodySupportStatus::NotApplicable
    };
    qa::record(
        out,
        &format!("{id}.geometry"),
        "姿态适用性明确，全幅网格无横移、弯曲与折叠",
        support.status == expected
            && !support.reason.is_empty()
            && grid.iter().all(|v| v.is_finite())
            && min_det > 0.15
            && max_dx < 0.5
            && bend < 0.5,
        json!({"expected":format!("{expected:?}"),"status":format!("{:?}",support.status),
               "reason":support.reason,"min_det":min_det,"max_dx_px":max_dx,"max_row_bend_px":bend}),
    )?;
    Ok(frame)
}

fn baseline(out: &Path, name: &str) -> Result<(Session, RgbaImage)> {
    let mut s = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let analysis = s.analyze(false)?;
    eprintln!("{name}: {analysis:?}");
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    base.save(out.join(format!("{name}-off.png")))?;
    Ok((s, base))
}

// Search the full signed vertical range. A wrong sign or an unmoved anchor
// must remain observable. Then check lateral drift around the best match.
#[derive(Clone, Copy, serde::Serialize)]
struct Shift {
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
    mae: f32,
}

fn track(base: &RgbaImage, on: &RgbaImage, [x, y]: [i32; 2]) -> Shift {
    let w = base.width() as i32;
    let h = base.height() as i32;
    let error = |dx: i32, dy: i32| {
        let mut sad = 0u32;
        for row in y - 5..=y + 5 {
            let i = (4 * (w * row + x - 24)) as usize;
            let j = (4 * (w * (row + dy) + x - 24 + dx)) as usize;
            sad += base.as_raw()[i..i + 196]
                .iter()
                .zip(&on.as_raw()[j..j + 196])
                .map(|(a, b)| a.abs_diff(*b) as u32)
                .sum::<u32>();
        }
        sad
    };
    let mut best = (error(0, 0), 0, 0);
    for dy in (-160).max(5 - y)..=160.min(h - y - 6) {
        let sad = error(0, dy);
        if sad < best.0 {
            best = (sad, 0, dy);
        }
    }
    for dy in (best.2 - 2).max(5 - y)..=(best.2 + 2).min(h - y - 6) {
        for dx in -4..=4 {
            let sad = error(dx, dy);
            if sad < best.0 {
                best = (sad, dx, dy);
            }
        }
    }
    Shift {
        x,
        y,
        dx: best.1,
        dy: best.2,
        mae: best.0 as f32 / (49. * 11. * 3.),
    }
}

// Fit one common fractional residual for all upper-body patches. A half-pixel
// translation at a sharp edge can exceed 8 u8 even when the shape is unchanged.
// Keep the raw integer-match errors in the output for inspection.
fn rigid_errors(base: &RgbaImage, on: &RgbaImage, points: [Shift; 5]) -> (f32, [f32; 5]) {
    (-4..=4)
        .map(|step: i32| {
            let fraction = step as f32 / 8.;
            let errors = points.map(|p| {
                let mut sad = 0.;
                for y in p.y - 5..=p.y + 5 {
                    for x in p.x - 24..=p.x + 24 {
                        let a = base.get_pixel(x as u32, y as u32);
                        let b = base.get_pixel(x as u32, (y + step.signum()) as u32);
                        let actual = on.get_pixel((x + p.dx) as u32, (y + p.dy) as u32);
                        for c in 0..3 {
                            let source = a[c] as f32 + fraction.abs() * (b[c] as f32 - a[c] as f32);
                            sad += (source - actual[c] as f32).abs();
                        }
                    }
                }
                sad / (49. * 11. * 3.)
            });
            (fraction, errors)
        })
        .min_by(|a, b| a.1.iter().sum::<f32>().total_cmp(&b.1.iter().sum::<f32>()))
        .unwrap()
}

fn board(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    on: &RgbaImage,
    anchors: &[Shift],
) -> Result<()> {
    let (w, h) = base.dimensions();
    let mut sheet = RgbImage::new(3 * w, h);
    for (x, y, a) in base.enumerate_pixels() {
        let b = on.get_pixel(x, y);
        sheet.put_pixel(x, y, Rgb([a[0], a[1], a[2]]));
        sheet.put_pixel(x + w, y, Rgb([b[0], b[1], b[2]]));
        sheet.put_pixel(
            x + 2 * w,
            y,
            Rgb(std::array::from_fn(|i| {
                a[i].abs_diff(b[i]).saturating_mul(8)
            })),
        );
    }
    for s in anchors {
        for dx in -24..=24 {
            for dy in -5..=5 {
                if dx == -24 || dx == 24 || dy == -5 || dy == 5 {
                    sheet.put_pixel((s.x + dx) as u32, (s.y + dy) as u32, Rgb([0, 240, 240]));
                    sheet.put_pixel(
                        w + (s.x + dx + s.dx) as u32,
                        (s.y + dy + s.dy) as u32,
                        Rgb([240, 220, 0]),
                    );
                }
            }
        }
    }
    sheet.save(out.join(format!("{name}-x8.jpg")))?;
    Ok(())
}

fn identity(out: &Path, id: &str, title: &str, base: &RgbaImage, on: &RgbaImage) -> Result<()> {
    ensure!(
        base.dimensions() == on.dimensions(),
        "size changed for {id}"
    );
    let delta = base
        .as_raw()
        .iter()
        .zip(on.as_raw())
        .map(|(a, b)| a.abs_diff(*b));
    let peak = delta.clone().max().unwrap_or_default();
    if peak > 0 {
        board(out, id, base, on, &[])?;
    }
    qa::record(
        out,
        id,
        title,
        peak == 0,
        json!({"max_u8":peak,"changed_channels":delta.filter(|d|*d>0).count()}),
    )
}

fn edge_portrait(out: &Path) -> Result<()> {
    let (mut session, base) = baseline(out, "DSC08394")?;
    ensure!(
        base.dimensions() == (800, 1200),
        "unexpected DSC08394 preview"
    );
    // Hair, eyes, mouth, hand, belt, knee sticker, calf bow, ankle, strap, toe.
    // The two backdrop signs straddle the subject at the same source y.
    let points = [
        [492, 246],
        [483, 334],
        [482, 373],
        [405, 362],
        [495, 593],
        [517, 887],
        [536, 976],
        [449, 1078],
        [478, 1122],
        [476, 1190],
        [163, 747],
        [731, 747],
    ];
    let mut steps = vec![0];
    let mut contractions = vec![0];
    for (id, params) in [
        ("plus25", [25, 0, 0]),
        ("plus50", [50, 0, 0]),
        ("plus75", [75, 0, 0]),
        ("plus100", [100, 0, 0]),
        ("minus25", [-25, 0, 0]),
        ("minus50", [-50, 0, 0]),
        ("minus75", [-75, 0, 0]),
        ("minus100", [-100, 0, 0]),
        ("thigh", [50, 100, -100]),
        ("calf", [50, -100, 100]),
        ("thigh_short", [-50, 100, -100]),
        ("calf_short", [-50, -100, 100]),
        ("both_boost", [100, 100, 100]),
    ] {
        let on = render(
            &mut session,
            params,
            -1,
            out,
            &format!("long_legs.{id}"),
            true,
        )?;
        ensure!(
            base.dimensions() == on.dimensions(),
            "unexpected size for {id}"
        );
        let m = points.map(|p| track(&base, &on, p));
        let [hair, eyes, mouth, hand, belt, knee, bow, ankle, strap, toe, left, right] = m;
        let length = ankle.dy - belt.dy;
        let thigh = knee.dy - belt.dy;
        let calf = ankle.dy - bow.dy;
        let ok = match id {
            "thigh" => thigh >= 10 && calf.abs() <= 2,
            "calf" => calf >= 6 && thigh.abs() <= 2,
            "thigh_short" => thigh <= -10 && calf.abs() <= 2,
            "calf_short" => calf <= -6 && thigh.abs() <= 2,
            "both_boost" => length >= steps[4] && thigh > 0 && calf > 0,
            _ if params[0] > 0 => {
                steps.push(length);
                length >= params[0] / 3 && thigh > 0 && calf > 0
            }
            _ => {
                contractions.push(-length);
                length <= params[0] / 4 && thigh < 0 && calf < 0
            }
        };
        qa::record(
            out,
            &format!("long_legs.{id}"),
            match id {
                "thigh" => "仅拉大腿，膝上跨度增大且小腿等长",
                "calf" => "仅拉小腿，小腿跨度增大且膝上等长",
                "thigh_short" => "反向仅缩大腿，膝上跨度变小且小腿等长",
                "calf_short" => "反向仅缩小腿，小腿跨度变小且膝上等长",
                "both_boost" => "两个子项拉满时不回缩、不切脚",
                _ if params[0] > 0 => "贴底站姿腿长增加，膝上和膝下均拉长",
                _ => "贴底站姿腿长缩短，膝上和膝下均缩短",
            },
            ok && m[4..8].iter().all(|a| a.mae < 10. && a.dx.abs() <= 1),
            json!({"fixture":"DSC08394","parent_thigh_calf":params,"length_delta_px":length,
               "thigh_delta_px":thigh,"calf_delta_px":calf,"tracks":m}),
        )?;
        let upper = [hair, eyes, mouth, hand, belt];
        let (fraction, registered) = rigid_errors(&base, &on, upper);
        qa::record(
            out,
            &format!("long_legs.{id}.rigid"),
            "发顶、眼口、手和腰带等距，无横向漂移",
            upper
                .iter()
                .all(|a| (a.dy - belt.dy).abs() <= 2 && a.dx.abs() <= 1)
                && registered.iter().all(|mae| *mae < 8.)
                && belt.dy * params[0].signum() < 0
                && hair.y + hair.dy > 15,
            json!({"upper":upper,"shared_source_subpixel":fraction,"registered_mae":registered}),
        )?;
        qa::record(
            out,
            &format!("long_legs.{id}.background"),
            "背景两侧同一高度等量平移，标志无横向扭曲",
            (left.dy - right.dy).abs() <= 2
                && [left, right].iter().all(|a| a.dx.abs() <= 1 && a.mae < 10.),
            json!({"left":left,"right":right}),
        )?;
        qa::record(
            out,
            &format!("long_legs.{id}.shoe"),
            "贴底鞋面高度受保护，长腿时鞋尖不出界",
            [strap, toe].iter().all(|a| a.dx.abs() <= 1 && a.mae < 10.)
                && (strap.dy - toe.dy).abs() <= 3
                && toe.dy.abs() <= 1
                && strap.dy.abs() <= 1,
            json!({"strap":strap,"toe":toe,"visible_height_px":[toe.y-strap.y,toe.y-strap.y+toe.dy-strap.dy]}),
        )?;
        if params[0].abs() == 100 || params[1] != 0 {
            on.save(out.join(format!("DSC08394-{id}.png")))?;
            board(out, &format!("DSC08394-{id}"), &base, &on, &m)?;
        }
    }
    let smooth = |steps: &[i32]| {
        let increments: Vec<_> = steps.windows(2).map(|p| p[1] - p[0]).collect();
        increments.iter().all(|d| *d > 0)
            && increments.iter().max().unwrap() - increments.iter().min().unwrap() <= 4
    };
    qa::record(
        out,
        "long_legs.progression",
        "主滑杆正负四档腿长单调，步幅连续",
        smooth(&steps) && smooth(&contractions),
        json!({"steps":[0,25,50,75,100],"extension_px":steps,"contraction_px":contractions}),
    )?;
    for (id, title, params) in [
        (
            "long_legs.zero_parent",
            "主滑杆为零时子项单独无效",
            [0, 100, 100],
        ),
        (
            "long_legs.zero_parts",
            "大腿和小腿同时关闭时恒等",
            [100, -100, -100],
        ),
        ("long_legs.reset", "同会话恢复默认后逐像素一致", [0, 0, 0]),
    ] {
        let on = render(&mut session, params, -1, out, id, true)?;
        identity(out, id, title, &base, &on)?;
    }
    Ok(())
}

fn pair(out: &Path) -> Result<()> {
    let (mut session, base) = baseline(out, "DSC03051")?;
    ensure!(
        base.dimensions() == (800, 1200),
        "unexpected DSC03051 preview"
    );
    // Independent of the anchor choice, full-width strips protect both faces
    // and translate both pairs of shoes. This scene has room on the floor.
    for (id, parent, face) in [
        ("both", 100, -1),
        ("short", -100, -1),
        ("face0", 50, 0),
        ("face1", 50, 1),
    ] {
        let on = render(
            &mut session,
            [parent, 0, 0],
            face,
            out,
            &format!("long_legs.pair.{id}"),
            true,
        )?;
        ensure!(
            base.dimensions() == on.dimensions(),
            "unexpected DSC03051 geometry"
        );
        let m = [
            [214, 165],
            [378, 183],
            [195, 442],
            [422, 431],
            [125, 976],
            [125, 1057],
            [451, 1001],
            [451, 1037],
        ]
        .map(|p| track(&base, &on, p));
        let [eye_a, eye_b, waist_a, waist_b, ankle_a, sole_a, ankle_b, sole_b] = m;
        let spans = [sole_a.dy - waist_a.dy, sole_b.dy - waist_b.dy];
        qa::record(
            out,
            &format!("long_legs.pair.{id}"),
            "双人全幅长腿方向正确，双鞋等高且保留底部净空",
            spans
                .iter()
                .all(|d| d * parent.signum() >= parent.abs() / 3)
                && (sole_a.dy - ankle_a.dy).abs() <= 3
                && (sole_b.dy - ankle_b.dy).abs() <= 3
                && sole_a.y + sole_a.dy < 1195
                && (sole_a.dy - sole_b.dy).abs() <= 2,
            json!({"fixture":"DSC03051","parent":parent,"active_face":face,"length_delta_px":spans,"tracks":m}),
        )?;
        qa::record(
            out,
            &format!("long_legs.pair.{id}.rigid"),
            "地面留白充足时双人眼部、腰线不动",
            [eye_a, eye_b, waist_a, waist_b]
                .iter()
                .all(|a| a.dx.abs() <= 1 && a.dy.abs() <= 1 && a.mae < 5.),
            json!({"active_face":face,"upper":&m[..4]}),
        )?;
        board(out, &format!("DSC03051-{id}"), &base, &on, &m)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn long_legs() -> Result<()> {
    qa::run("long_legs", |out| {
        edge_portrait(out)?;
        pair(out)?;
        for (name, title) in [
            ("383A0158", "双人坐姿不拉腿"),
            ("DSC01121", "半身裁切不拉腿"),
        ] {
            let (mut session, base) = baseline(out, name)?;
            for parent in [-100, 100] {
                let id = format!("long_legs.{name}.{parent}");
                let on = render(&mut session, [parent, 0, 0], -1, out, &id, false)?;
                identity(out, &id, title, &base, &on)?;
            }
        }
        Ok(())
    })
}
