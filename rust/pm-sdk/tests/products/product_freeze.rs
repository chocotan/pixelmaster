//! One-click Liquify protection. Fixed, manually located probes make mask mistakes
//! visible even if the same predicted segmentation is used by the overlay and renderer.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::LocalToneSemantic::{
    Lips, Mouth, OralCavity, Teeth, WholePerson,
};
use pm_sdk::{Recipe, Session};
use serde_json::{json, Value};
use std::path::Path;

const WIDTH: u32 = 768;
const HEIGHT: u32 = 1152;
type Points = [(u32, u32); 5];
const PARTS: [&str; 5] = ["eye", "mouth", "skin", "clothing", "background"];

// The width fitted by the SDK is floored (767 for the 4649x6974 original).
// Convert design-space pixel centers independently for every sampled plane.
fn map((x, y): (u32, u32), w: u32, h: u32) -> (u32, u32) {
    (
        (2 * x + 1) * w / (2 * WIDTH),
        (2 * y + 1) * h / (2 * HEIGHT),
    )
}

// A central transect crosses the upper lip, teeth, oral cavity, lower lip
// and surrounding skin. Preserve the source values for diagnosing soft seams.
fn mouth_profile(
    out: &Path,
    id: &str,
    session: &Session,
    overlay: &RgbaImage,
    (x, y): (u32, u32),
) -> Result<()> {
    let analysis = session.analysis_snapshot().context("missing analysis")?;
    let bank = analysis.bank().context("missing semantic masks")?;
    let (w, h) = (analysis.proxy_width, analysis.proxy_height);
    let rows: Vec<_> = (y - 24..=y + 24)
        .map(|j| {
            let (u, v) = map((x, j), w, h);
            let pixel = (0..bank.slots())
                .map(|slot| bank.slot((v * w + u) as usize, slot))
                .max_by_key(|p| (p[Mouth as usize], p[WholePerson as usize]))
                .expect("bank has at least one slot");
            let [lips, teeth, cavity, mouth, person] =
                [Lips, Teeth, OralCavity, Mouth, WholePerson].map(|s| pixel[s as usize]);
            let alpha = overlay[map((x, j), overlay.width(), overlay.height())][3];
            [lips, teeth, cavity, mouth, person, alpha]
        })
        .collect();
    let soft_edge = |side: &[[u8; 6]]| side.iter().any(|r| (16..=112).contains(&r[5]));
    // Allow the two bilinear projections a three-pixel transition band.
    let outside = rows
        .iter()
        .enumerate()
        .filter(|(i, r)| {
            r[5] > 8
                && rows[i.saturating_sub(3)..=(*i + 3).min(rows.len() - 1)]
                    .iter()
                    .all(|near| near[3] == 0)
        })
        .count();
    let upper = soft_edge(&rows[..24]);
    let lower = soft_edge(&rows[25..]);
    qa::record(
        out,
        &format!("{id}.lip_edges"),
        "上唇和下唇外侧保留软边及可编辑皮肤",
        outside == 0 && upper && lower && rows[0][5] == 0 && rows[48][5] == 0,
        json!({"x":x,"first_y":y-24,"columns":["lips","teeth","oral_cavity","mouth","person","overlay_alpha_128"],
            "profile":rows,"upper_soft":upper,"lower_soft":lower,"outside":outside,"source_size":[w,h]}),
    )
}

// A short downwards drag with PushLeft moves the texture to the right.
// Use identical brush centers, speed and pressure with and without protection.
fn drag(session: &mut Session, recipe: &Recipe, points: Points) -> Result<RgbaImage> {
    for (x, y) in points {
        let dabs: Vec<_> = (0..5)
            .map(|i| {
                json!({
                    "mode":"pushLeft", "x":(x as f32+0.5)/WIDTH as f32,
                    "y":(y as f32 + 0.5 + 2. * (i as f32-2.))/HEIGHT as f32,
                    "dx":0., "dy":2./HEIGHT as f32, "pressure":1., "density":0.5, "rate":0.8,
                    "direction":1., "pinEdges":true, "radius":20./WIDTH as f32
                })
            })
            .collect();
        session.liquify_command(
            &json!({"action":"dabs","crop":recipe.params.crop,"dabs":dabs}).to_string(),
        )?;
    }
    qa::preview(session, recipe, HEIGHT)
}

fn delta(a: &RgbaImage, b: &RgbaImage, (x, y): (u32, u32)) -> f32 {
    let mut total = 0u32;
    for j in y - 3..=y + 3 {
        for i in x - 3..=x + 3 {
            for c in 0..3 {
                total += u32::from(a[(i, j)][c].abs_diff(b[(i, j)][c]));
            }
        }
    }
    total as f32 / (49. * 3.)
}

// Report the neighboring mesh displacement too. RGB change can be large on
// a sharp edge even when a soft mask permits only subpixel motion.
fn horizontal_motion(session: &Session, points: Points, preview_width: u32) -> Result<[f32; 5]> {
    let (w, h, grid) = session
        .liquify_warp_grid(512)?
        .context("missing liquify grid")?;
    Ok(points.map(|(x, y)| {
        let (i, j) = map((x, y), w, h);
        -grid[2 * (j * w + i) as usize] * preview_width as f32
    }))
}

fn evidence(out: &Path, id: &str, base: &RgbaImage, frame: &RgbaImage) -> Result<()> {
    ensure!(
        frame.dimensions() == base.dimensions(),
        "preview size changed"
    );
    frame.save(out.join(format!("{id}.png")))?;
    RgbImage::from_fn(base.width(), base.height(), |x, y| {
        Rgb(std::array::from_fn(|c| {
            base[(x, y)][c].abs_diff(frame[(x, y)][c]).saturating_mul(8)
        }))
    })
    .save(out.join(format!("{id}_diff_x8.png")))?;
    Ok(())
}

fn portrait(out: &Path, name: &str, points: Points) -> Result<()> {
    let file = qa::photo(&format!("{name}.jpg"))?.canonicalize()?;
    let mut session = qa::session(&file)?;
    let recipe = Recipe::default();
    let base = qa::preview(&mut session, &recipe, HEIGHT)?;
    ensure!(
        base.width().abs_diff(WIDTH) <= 1 && base.height() == HEIGHT,
        "unexpected portrait geometry {:?}",
        base.dimensions()
    );
    let samples = points.map(|p| map(p, base.width(), base.height()));
    base.save(out.join(format!("{name}_base.png")))?;
    eprintln!("freeze renderer: {:?}", session.probe_backend()?);
    let unlocked = drag(&mut session, &recipe, points)?;
    let control_dx = horizontal_motion(&session, points, base.width())?;
    evidence(out, &format!("{name}_unlocked"), &base, &unlocked)?;
    let control = samples.map(|p| delta(&base, &unlocked, p));
    qa::record(
        out,
        &format!("freeze.{name}.control"),
        "关闭保护后每个取样区均有可见变化",
        control.iter().all(|&d| d >= 1.) && control_dx.iter().all(|&dx| dx >= 4.),
        json!({"size":base.dimensions(),"parts":PARTS,"xy":samples,"mean_abs_rgb_u8":control,"dx_px":control_dx}),
    )?;
    for (action, label, protect) in [
        ("freezeFace", "保护人脸", [true, true, true, false, false]),
        (
            "freezeOrgans",
            "保护五官",
            [true, true, false, false, false],
        ),
        ("freezePerson", "保护人物", [true, true, true, true, false]),
        (
            "freezeBackground",
            "保护背景",
            [false, false, false, false, true],
        ),
    ] {
        session.restore_manual_tools(recipe.params.crop, None, None)?;
        let request = json!({"action":action,"params":recipe.params,"sourcePath":file});
        let id = format!("freeze.{name}.{action}");
        let response = match session.liquify_command(&request.to_string()) {
            Ok(response) => response,
            Err(error) => {
                qa::record(
                    out,
                    &format!("{id}.mask"),
                    label,
                    false,
                    json!({"sdk_error":format!("{error:#}")}),
                )?;
                return Err(error).with_context(|| id);
            }
        };
        let status: Value = serde_json::from_str(&response)?;
        let Some(mask) = session.liquify_freeze_overlay(&file)? else {
            qa::record(
                out,
                &format!("{id}.mask"),
                label,
                false,
                json!({"missing_overlay":true,"status":status}),
            )?;
            continue;
        };
        let overlay =
            RgbaImage::from_raw(mask.width, mask.height, mask.rgba).context("invalid overlay")?;
        overlay.save(out.join(format!("{id}_overlay.png")))?;
        if action == "freezeOrgans" {
            mouth_profile(out, &id, &session, &overlay, points[1])?;
        }
        let mask_only = qa::preview(&mut session, &recipe, HEIGHT)?;
        let stable = mask_only == base;
        let frame = drag(&mut session, &recipe, points)?;
        let dx = horizontal_motion(&session, points, base.width())?;
        evidence(out, &id, &base, &frame)?;
        qa::record(
            out,
            &format!("{id}.mask"),
            &format!("{label}仅生成蒙版"),
            stable
                && status["hasFreeze"] == true
                && status["active"] == false
                && status["warning"].is_null(),
            json!({"status":status,"unchanged":stable,"overlay":format!("{id}_overlay.png")}),
        )?;
        for (i, &point) in points.iter().enumerate() {
            let alpha = overlay[map(point, mask.width, mask.height)][3];
            let after = delta(&base, &frame, samples[i]);
            let residual = delta(&unlocked, &frame, samples[i]);
            // Alpha 128 means fully frozen. Keep the two checks independent:
            // a correct mask cannot compensate for a missing or misaligned warp.
            let (ok, role) = if protect[i] {
                (
                    alpha >= 96
                        && after <= 0.30 * control[i]
                        && dx[i].abs() <= 0.30 * control_dx[i],
                    "受保护",
                )
            } else {
                (
                    alpha <= 32 && residual <= 0.30 * control[i] && dx[i] >= 0.70 * control_dx[i],
                    "仍可变形",
                )
            };
            let part = ["眼睛", "口唇和牙齿区域", "面部皮肤", "衣物", "背景"][i];
            qa::record(
                out,
                &format!("{id}.{}", PARTS[i]),
                &format!("{label}时{part}{role}"),
                ok && control[i] >= 1.,
                json!({"xy":samples[i],"expected_frozen":protect[i],"alpha_0_128":alpha,
                    "unlocked_dx_px":control_dx[i],"with_preset_dx_px":dx[i],
                    "unlocked_mae":control[i],"protected_mae":after,"difference_vs_unlocked":residual,
                    "image":format!("{id}.png"),"diff":format!("{id}_diff_x8.png")}),
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires portrait fixtures, analysis models, ORT and wgpu"]
fn product_freeze() -> Result<()> {
    qa::run("freeze", |out| {
        // Original 768x1152 coordinates, before any segmentation or liquify processing.
        portrait(
            out,
            "DSC07526",
            [(350, 369), (374, 438), (340, 398), (389, 652), (277, 220)],
        )?;
        portrait(
            out,
            "DSC06729",
            [(439, 434), (406, 528), (404, 552), (420, 705), (110, 304)],
        )
    })
}
