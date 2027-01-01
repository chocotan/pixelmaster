//! Independent photo measurements for the inward-only body contour control.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{BodySupportStatus, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;

fn fluency(value: f32) -> Recipe {
    let mut recipe = Recipe::default();
    recipe.params.body_fluency = value;
    recipe
}

fn scene(name: &str) -> Result<(Session, RgbaImage)> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    session.analyze(false)?;
    let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    ensure!(
        base.height() == EDGE && (799..=801).contains(&base.width()),
        "{name} has unexpected preview dimensions"
    );
    Ok((session, base))
}

fn region(session: &mut Session, recipe: &Recipe, [x, y, w, h]: [u32; 4]) -> Result<RgbaImage> {
    let f = session.render_region(recipe, x, y, w, h, false)?;
    ensure!(
        (f.origin_x, f.origin_y, f.pixel_width, f.pixel_height) == (x, y, w, h),
        "unexpected native crop"
    );
    RgbaImage::from_raw(w, h, f.rgba).context("invalid native crop")
}

fn board(
    out: &Path,
    name: &str,
    a: &RgbaImage,
    b: &RgbaImage,
    [x, y, w, h]: [u32; 4],
) -> Result<()> {
    let image = RgbImage::from_fn(w * 3, h, |i, j| {
        let p = a.get_pixel(x + i % w, y + j);
        let q = b.get_pixel(x + i % w, y + j);
        Rgb([0, 1, 2].map(|k| match i / w {
            0 => p[k],
            1 => q[k],
            _ => p[k].abs_diff(q[k]).saturating_mul(8),
        }))
    });
    image.save(out.join(format!("{name}-x8.png")))?;
    Ok(())
}

#[derive(Default, serde::Serialize)]
struct Pixels {
    area: u32,
    changed: u32,
    ge3: u32,
    peak: u8,
}

fn pixels(a: &RgbaImage, b: &RgbaImage, inside: impl Fn(u32, u32) -> bool) -> Pixels {
    let mut stats = Pixels::default();
    for (x, y, p) in a.enumerate_pixels() {
        if inside(x, y) {
            let q = b.get_pixel(x, y);
            let d = (0..4).map(|k| p[k].abs_diff(q[k])).max().unwrap();
            stats.area += 1;
            stats.changed += u32::from(d > 0);
            stats.ge3 += u32::from(d >= 3);
            stats.peak = stats.peak.max(d);
        }
    }
    stats
}

// The live grid contains relative output-to-source UV offsets. Test its sign
// independently from the measured edge movement in the settled GPU render.
fn grid(out: &Path, id: &str, session: &Session, recipe: &Recipe, applied: bool) -> Result<()> {
    let analysis = session
        .analysis_snapshot()
        .context("missing body analysis")?;
    let (w, h, data, report) = pm_sdk::compute_warp_grid_for_analysis_with_support(
        &analysis,
        &Recipe::default().params,
        &recipe.params,
        256,
        256,
    )?;
    let feature = report
        .feature("bodyFluency")
        .context("missing bodyFluency support")?;
    let expected = if applied {
        BodySupportStatus::Applied
    } else {
        BodySupportStatus::NotApplicable
    };
    let mut min_det = f32::INFINITY;
    let mut inward = [0.0f32; 2];
    let mut outward = 0.0f32;
    let mut peak = 0.0f32;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = (y * w + x) as usize * 2;
            let j = i + w as usize * 2;
            let dx = |k: usize| (data[i + 2 + k] - data[i + k]) * w as f32;
            let dy = |k: usize| (data[j + k] - data[i + k]) * h as f32;
            min_det = min_det.min((1.0 + dx(0)) * (1.0 + dy(1)) - dx(1) * dy(0));
            let side = usize::from(x >= w / 2);
            let u = data[i] * analysis.source_width as f32;
            let v = data[i + 1] * analysis.source_height as f32;
            let signed = if side == 0 { -u } else { u };
            inward[side] = inward[side].max(signed);
            outward = outward.max(-signed);
            peak = peak.max(u.hypot(v));
        }
    }
    let valid = data.iter().all(|n| n.is_finite())
        && min_det > 0.15
        && if applied {
            inward.iter().all(|&d| d > 1.) && outward < 0.5
        } else {
            peak < 0.5
        };
    qa::record(
        out,
        id,
        "体态流畅适用性、拖动方向与无折叠",
        valid
            && feature.status == expected
            && feature.applied == applied
            && !feature.reason.is_empty(),
        json!({"status":format!("{:?}",feature.status),"reason":feature.reason,"min_det":min_det,
               "inward_source_px":inward,"outward_source_px":outward,"peak_source_px":peak}),
    )
}

fn reset(out: &Path, name: &str, session: &mut Session, base: &RgbaImage) -> Result<()> {
    let restored = qa::preview(session, &Recipe::default(), EDGE)?;
    qa::record(
        out,
        &format!("{name}.reset"),
        "复位后原图逐像素一致",
        &restored == base,
        json!({"fixture":name,"preview":base.dimensions()}),
    )
}

// White dress against a dark curtain. Threshold the rendered green channel on
// each scanline so a global colour shift or unrelated motion cannot pass.
fn dress_edges(frame: &RgbaImage) -> Vec<[i32; 2]> {
    (910..966)
        .map(|y| {
            let white = |&x: &u32| frame.get_pixel(x, y)[1] >= 83;
            let l = (190..385).find(white).unwrap_or(385);
            let r = (410..600).rev().find(white).unwrap_or(410);
            [l as i32, r as i32]
        })
        .collect()
}

// A single pixel can cross G=83 in the opposite direction during resampling.
// Match the entire 17-pixel edge profile around each crossing, searching both
// directions equally at 1/16 px. Positive dx means motion to the right.
fn edge_shift(base: &RgbaImage, on: &RgbaImage, row: u32, from: i32, to: i32) -> f32 {
    let green = |x: i32| base.get_pixel(x as u32, row)[1] as f32;
    let mut best = (f32::INFINITY, 0.);
    for offset in -32..=32 {
        let correction = offset as f32 / 16.;
        let mut error = 0.;
        for i in -8..=8 {
            let u = (from + i) as f32 - correction;
            let x = u.floor() as i32;
            let source = green(x) + (green(x + 1) - green(x)) * u.fract();
            let delta = on.get_pixel((to + i) as u32, row)[1] as f32 - source;
            error += delta * delta;
        }
        if error < best.0 {
            best = (error, (to - from) as f32 + correction);
        }
    }
    best.1
}

fn visible_torso(out: &Path) -> Result<()> {
    let (mut session, base) = scene("DSC04124")?;
    let original = dress_edges(&base);
    let mut previous = [0.; 2];
    let mut steps = Vec::new();
    let mut smooth = true;
    for value in [25, 50, 75, 100] {
        let recipe = fluency(value as f32);
        let on = qa::preview(&mut session, &recipe, EDGE)?;
        let edges = dress_edges(&on);
        let mut shift = [0.; 2];
        let mut violations = Vec::new();
        let mut min_inward = [f32::INFINITY; 2];
        for (row, ([l, r], [x, y])) in original.iter().zip(&edges).enumerate() {
            let width = r - l;
            let line = 910 + row as u32;
            let moves = [
                edge_shift(&base, &on, line, *l, *x),
                -edge_shift(&base, &on, line, *r, *y),
            ];
            if !(240..=330).contains(&width)
                || moves
                    .iter()
                    .any(|&d| d < 0. || d > 0.06 * width as f32 + 1.)
            {
                violations.push(json!({"row":910 + row,"off":[l,r],"on":[x,y],"inward_px":moves}));
            }
            for k in 0..2 {
                shift[k] += moves[k] / original.len() as f32;
                min_inward[k] = min_inward[k].min(moves[k]);
            }
        }
        let guard = pixels(&base, &on, |x, y| {
            !(866..1040).contains(&y) || !((185..346).contains(&x) || (451..609).contains(&x))
        });
        let active = pixels(&base, &on, |x, y| {
            (910..966).contains(&y) && (210..580).contains(&x)
        });
        let step = [shift[0] - previous[0], shift[1] - previous[1]];
        smooth &= violations.is_empty() && step.iter().all(|&d| d > 0.1) && active.ge3 >= 100;
        previous = shift;
        steps.push(
            json!({"value":value,"inward_px":shift,"step_px":step,"target":active,
            "min_inward_px":min_inward,"violations":violations}),
        );
        if value != 100 {
            board(
                out,
                &format!("DSC04124-torso-{value}"),
                &base,
                &on,
                [165, 675, 470, 410],
            )?;
        }
        qa::record(
            out,
            &format!("DSC04124.protect.{value}"),
            "头脸、手臂、麦克风和远背景不变",
            guard.peak == 0,
            json!({"protected":guard}),
        )?;
        if value == 100 {
            grid(out, "DSC04124.grid", &session, &recipe, true)?;
            board(out, "DSC04124-torso", &base, &on, [165, 675, 470, 410])?;
        }
    }
    qa::record(
        out,
        "DSC04124.contour",
        "白裙双侧轮廓逐档内收且不过量",
        smooth && previous.iter().all(|&n| n >= 1.),
        json!({"steps":steps,"scan_y":[910,966],"max_per_side_fraction":0.06,"green_min":83}),
    )?;
    reset(out, "DSC04124", &mut session, &base)?;
    let mut protected = fluency(100.);
    protected.params.pregnant_protect = 1.;
    let disabled = qa::preview(&mut session, &protected, EDGE)?;
    grid(out, "DSC04124.pregnant_grid", &session, &protected, false)?;
    qa::record(
        out,
        "DSC04124.pregnant",
        "孕肚保护停用体态流畅",
        disabled == base,
        json!({"all":pixels(&base,&disabled,|_,_| true)}),
    )
}

// In the red dress portrait both arms meet the torso. Walk from a seed inside
// each arm to its two edges at native scale. This does not reuse parser masks.
fn arm_edges(frame: &RgbaImage, x: u32, y: u32) -> (i32, i32) {
    let skin = |x| frame.get_pixel(x, y)[1] >= 83;
    let mut l = x;
    let mut r = x;
    while l > 0 && skin(l - 1) {
        l -= 1;
    }
    while r + 1 < frame.width() && skin(r + 1) {
        r += 1;
    }
    (l as i32, r as i32)
}

fn arm_contact(out: &Path) -> Result<()> {
    let (mut session, base) = scene("383A0158")?;
    let recipe = fluency(100.);
    let on = qa::preview(&mut session, &recipe, EDGE)?;
    let analysis = session
        .analysis_snapshot()
        .context("missing seated portrait")?;
    qa::record(
        out,
        "383A0158.poses",
        "双人坐姿及手臂遮挡样本有效",
        analysis.context.poses.len() == 2
            && analysis.context.faces.len() == 2
            && (analysis.source_width, analysis.source_height) == (5480, 8214),
        json!({"faces":analysis.context.faces.len(),"poses":analysis.context.poses.len(),
            "source":[analysis.source_width,analysis.source_height]}),
    )?;
    grid(out, "383A0158.occluded", &session, &recipe, false)?;
    let crop = [640, 3700, 1820, 755];
    let original = region(&mut session, &Recipe::default(), crop)?;
    let actual = region(&mut session, &recipe, crop)?;
    for (side, x) in [("left", 470), ("right", 1538)] {
        let mut max_widen = 0;
        let mut max_shift = 0;
        let mut valid = 0;
        let mut widths = Vec::new();
        for y in 150..650 {
            let (l, r) = arm_edges(&original, x, y);
            let (a, b) = arm_edges(&actual, x, y);
            valid += u32::from((130..=400).contains(&(r - l)));
            widths.push(b - a - (r - l));
            max_widen = max_widen.max(b - a - (r - l));
            max_shift = max_shift.max((a - l).abs()).max((b - r).abs());
        }
        widths.sort_unstable();
        qa::record(
            out,
            &format!("383A0158.arm.{side}"),
            "红裙人物手臂与躯干交界不拉宽、不平移",
            valid == 500 && max_widen <= 2 && max_shift <= 2,
            json!({"crop":crop,"center_x":x,"y":[150,650],"valid":valid,
                "p95_widen_px":widths[474],"max_widen_px":max_widen,"max_shift_px":max_shift}),
        )?;
    }
    board(
        out,
        "383A0158-arm-left-native",
        &original,
        &actual,
        [90, 90, 660, 600],
    )?;
    board(
        out,
        "383A0158-arm-right-native",
        &original,
        &actual,
        [1170, 90, 635, 600],
    )?;
    board(out, "383A0158-contact", &base, &on, [72, 415, 640, 335])?;
    qa::record(
        out,
        "383A0158.identity",
        "无连续可见躯干外缘时预览及原尺寸手臂保持原样",
        base == on && original == actual,
        json!({"preview":pixels(&base,&on,|_,_|true),
            "native":pixels(&original,&actual,|_,_|true)}),
    )?;
    reset(out, "383A0158", &mut session, &base)
}

// The right subject's pink sleeve nearly touches the left subject's waist.
// Red-dominant pixels inside the sleeve, inset from the blue LED background,
// provide an independent guard even where the person boxes overlap.
fn sleeve(out: &Path, session: &mut Session, left: &Recipe) -> Result<()> {
    let crop = [2340, 3500, 380, 410];
    let a = region(session, &Recipe::default(), crop)?;
    let b = region(session, left, crop)?;
    let pink = |x, y| {
        let p = a.get_pixel(x, y);
        p[0] >= 180 && p[0].saturating_sub(p[2]) > 12
    };
    let guard = pixels(&a, &b, |x, y| {
        (50..255).contains(&x)
            && (15..245).contains(&y)
            && [(x, y), (x - 4, y), (x + 4, y), (x, y - 4), (x, y + 4)]
                .iter()
                .all(|&(i, j)| pink(i, j))
    });
    board(
        out,
        "DSC03043-unselected-sleeve-native",
        &a,
        &b,
        [0, 0, crop[2], crop[3]],
    )?;
    qa::record(
        out,
        "DSC03043.sleeve",
        "只选左人时邻人粉袖原尺寸保护区保持不变",
        guard.area > 10000 && guard.peak == 0,
        json!({"crop":crop,"pink_core":guard}),
    )
}

fn selection(out: &Path) -> Result<()> {
    let (mut session, base) = scene("DSC03043")?;
    let analysis = session.analysis_snapshot().context("missing duo")?;
    let mut faces: Vec<_> = analysis.context.faces.iter().enumerate().collect();
    faces.sort_by(|a, b| a.1.bbox[0].total_cmp(&b.1.bbox[0]));
    let found = faces.len() == 2 && analysis.context.poses.len() == 2;
    qa::record(
        out,
        "DSC03043.people",
        "站姿双人均检出",
        found,
        json!({"faces":faces.len(),"poses":analysis.context.poses.len()}),
    )?;
    if !found {
        return Ok(());
    }
    for (side, (idx, _)) in faces.into_iter().enumerate() {
        let mut recipe = fluency(100.);
        recipe.params.active_face = idx as f32;
        let on = qa::preview(&mut session, &recipe, EDGE)?;
        let name = ["left", "right"][side];
        let zone = if side == 0 { 204..298 } else { 543..630 };
        let target = pixels(&base, &on, |x, y| {
            zone.contains(&x) && (627..729).contains(&y)
        });
        let other = pixels(&base, &on, |x, y| {
            if side == 0 {
                x >= 455 || (x >= 410 && y < 612)
            } else {
                x < 450
            }
        });
        let background = pixels(&base, &on, |x, y| x < 148 || x > 670 || y < 449 || y > 873);
        qa::record(
            out,
            &format!("DSC03043.{name}.active"),
            "选中人物的腰胯外缘生效",
            target.ge3 >= 200,
            json!({"face":idx,"target":target}),
        )?;
        qa::record(
            out,
            &format!("DSC03043.{name}.guard"),
            "未选人物及远端舞台背景不变",
            other.peak == 0 && background.peak == 0,
            json!({"face":idx,"unselected":other,"far":background}),
        )?;
        board(
            out,
            &format!("DSC03043-{name}"),
            &base,
            &on,
            [165, 450, 500, 355],
        )?;
        if side == 0 {
            sleeve(out, &mut session, &recipe)?;
        }
    }
    reset(out, "DSC03043", &mut session, &base)
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn body_fluency() -> Result<()> {
    qa::run("body_fluency", |out| {
        arm_contact(out)?;
        visible_torso(out)?;
        selection(out)
    })
}
