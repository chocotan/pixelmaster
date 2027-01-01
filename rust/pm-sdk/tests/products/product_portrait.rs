//! Exercise every available portrait control using bindings exported by the desktop.
//! This stage reports uncertain responses without promoting them to visual acceptance.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{Backend, Recipe, SdkConfig, Session};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

type Rect = [u32; 4];
const EDGE: u32 = 1200;

#[derive(Deserialize)]
struct Case {
    field: String,
    label: String,
    variant: String,
    base: Value,
    on: Value,
    target: Rect,
    protect: Rect,
    geometry: bool,
}

#[derive(Deserialize)]
struct Scene {
    sample: String,
    path: PathBuf,
    cases: Vec<Case>,
}

fn scale([x, y, r, b]: Rect, w: u32, h: u32) -> Rect {
    [x * w / 1000, y * h / 1000, r * w / 1000, b * h / 1000]
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    x >= l && x < r && y >= t && y < b
}

fn patch_image(out: &Path, off: &RgbaImage, on: &RgbaImage, region: Rect) -> Result<()> {
    let [x, y, r, b] = region;
    let (w, h) = (r - x, b - y);
    // Preserve geometry. A fixed crop is visible even if no pixels changed.
    let (tw, th) = if w.max(h) > 360 {
        (w * 360 / w.max(h), h * 360 / w.max(h))
    } else {
        (w, h)
    };
    let mut board = RgbImage::new(3 * tw, th);
    let tile = |a: &RgbaImage| {
        let source = image::imageops::crop_imm(a, x, y, w, h).to_image();
        image::imageops::resize(&source, tw, th, image::imageops::FilterType::Triangle)
    };
    let a = tile(off);
    let z = tile(on);
    for (i, j, p) in a.enumerate_pixels() {
        let q = z.get_pixel(i, j);
        board.put_pixel(i, j, Rgb([p[0], p[1], p[2]]));
        board.put_pixel(i + tw, j, Rgb([q[0], q[1], q[2]]));
        board.put_pixel(
            i + tw * 2,
            j,
            Rgb([0, 1, 2].map(|k| p[k].abs_diff(q[k]).saturating_mul(8))),
        );
    }
    board.save(out)?;
    Ok(())
}

fn render(s: &mut Session, params: &Value) -> Result<RgbaImage> {
    let recipe: Recipe = serde_json::from_value(json!({"version":2,"params":params}))?;
    recipe.validate()?;
    qa::preview(s, &recipe, EDGE)
}

fn measure(
    out: &Path,
    id: &str,
    c: &Case,
    off: &RgbaImage,
    on: &RgbaImage,
    transported: bool,
) -> Result<(bool, Value)> {
    ensure!(
        off.dimensions() == on.dimensions(),
        "unexpected extent change"
    );
    let (w, h) = off.dimensions();
    let target = scale(c.target, w, h);
    let protect = scale(c.protect, w, h);
    let (mut peak, mut inside, mut changed, mut outside, mut guard, mut shift, mut sum, mut n) =
        (0, 0, 0, 0, 0, 0i64, 0u64, 0);
    let (mut alpha, mut protected_alpha, mut alpha_peak) = (0, 0, 0);
    // Do not measure on the reduced visual report.
    for (i, (before, after)) in off
        .as_raw()
        .chunks_exact(4)
        .zip(on.as_raw().chunks_exact(4))
        .enumerate()
    {
        let u = i as u32 % w;
        let v = i as u32 / w;
        let d = before[0]
            .abs_diff(after[0])
            .max(before[1].abs_diff(after[1]))
            .max(before[2].abs_diff(after[2]));
        let da = before[3].abs_diff(after[3]);
        alpha += usize::from(da > 0);
        protected_alpha += usize::from(da > 0 && contains(protect, u, v));
        alpha_peak = alpha_peak.max(da);
        if d == 0 {
            continue;
        }
        changed += usize::from(d >= 3);
        if contains(target, u, v) {
            inside += usize::from(d >= 3);
            peak = peak.max(d);
            sum += d as u64;
            n += 1;
            shift += [0, 1, 2]
                .into_iter()
                .map(|k| after[k] as i64 - before[k] as i64)
                .sum::<i64>();
        }
        if contains(protect, u, v) {
            outside += usize::from(d >= 3);
            guard = guard.max(d);
        }
    }
    let file = format!("tiles/{id}.jpg");
    patch_image(&out.join(&file), off, on, target)?;
    let mut reasons = vec![];
    if inside < 20 {
        reasons.push(if n == 0 {
            "目标区零响应"
        } else {
            "目标区响应弱"
        });
    }
    if outside > 0 {
        reasons.push("固定保护区越界");
    }
    let alpha_ok = if transported {
        protected_alpha == 0 && on.pixels().any(|p| p[3] < 255)
    } else {
        alpha == 0
    };
    if !alpha_ok {
        reasons.push("不透明度变动");
    }
    let active = inside >= 20;
    let wrong_direction = match c.field.as_str() {
        "teeth_white" | "skin_whiten" | "skin_translucency" | "eye_bright" => active && shift <= 0,
        "face_bright" | "lip_luma" | "eye_makeup_luma" => {
            active
                && if c.variant.starts_with('-') {
                    shift >= 0
                } else {
                    shift <= 0
                }
        }
        _ => false,
    };
    if wrong_direction {
        reasons.push("亮度方向相反");
    }
    let ok = alpha_ok && outside == 0 && !wrong_direction;
    Ok((
        ok,
        json!({"field":c.field,"variant":c.variant,"board":file,"target":target,"protect":protect,
        "peak":peak,"target_changed":inside,"target_nonzero":n,"changed":changed,
        "protected_changed":outside,"protected_peak":guard,"alpha":alpha,"signed_rgb":shift,"energy":sum,
        "transported_alpha":transported,"protected_alpha":protected_alpha,"alpha_peak":alpha_peak,
        "review":!active,"reason":reasons.join("，")}),
    ))
}

/// A darkening lens can legitimately be almost silent on a dark iris.
/// Test both sides of the same blend in the final quantized preview.
fn contact_split(
    session: &mut Session,
    case: &Case,
    off: &RgbaImage,
    dark: &RgbaImage,
) -> Result<Value> {
    let mut params = case.on.clone();
    let filter = "filterType";
    params["makeupPresets"]["contact"]
        .as_object_mut()
        .context("missing lens")?
        .remove(filter);
    let normal = render(session, &params)?;
    params["makeupPresets"]["contact"][filter] = json!(13);
    let light = render(session, &params)?;
    let (w, h) = off.dimensions();
    ensure!(normal.dimensions() == (w, h) && light.dimensions() == (w, h));
    let region = scale(case.target, w, h);
    let mut changed = 0;
    let mut positive = 0;
    let mut negative = 0;
    let mut errors = 0;
    for (x, y, p) in off.enumerate_pixels() {
        let (n, l, d) = (
            normal.get_pixel(x, y),
            light.get_pixel(x, y),
            dark.get_pixel(x, y),
        );
        let mut peak = 0;
        for ch in 0..4 {
            errors += usize::from(l[ch] != p[ch].max(n[ch]) || d[ch] != p[ch].min(n[ch]));
            if ch < 3 && contains(region, x, y) {
                positive += usize::from(n[ch].saturating_sub(p[ch]) >= 3);
                negative += usize::from(p[ch].saturating_sub(n[ch]) >= 3);
                peak = peak.max(n[ch].abs_diff(p[ch]));
            }
        }
        changed += usize::from(peak >= 3);
    }
    Ok(
        json!({"mismatched_channels":errors,"normal_target_changed":changed,
        "positive_channels":positive,"negative_channels":negative,
        "verified":errors == 0 && changed >= 20 && positive > 0 && negative > 0}),
    )
}

#[test]
#[ignore = "requires private photo inventory, production models, ORT and wgpu"]
fn portrait() -> Result<()> {
    qa::run("portrait", |out| {
        let plan: Value = serde_json::from_slice(&fs::read(out.join("plan.json"))?)?;
        let scenes: Vec<Scene> = serde_json::from_value(plan["scenes"].clone())?;
        let mut observed = BTreeMap::new();
        fs::create_dir(out.join("tiles"))?;
        let mut config = SdkConfig::from_environment()?;
        config.backend = Backend::Cpu;
        // Reuse the renderer across imports, like the desktop. Creating a
        // device per photo can exhaust driver resources before the last case.
        let mut session = Session::new(config)?;
        for scene in scenes {
            session.open(&scene.path)?;
            let mut references = HashMap::new();
            references.insert("{}".to_owned(), render(&mut session, &json!({}))?);
            let translucent = references["{}"].pixels().any(|p| p[3] != 255);
            let mut verify_opaque = Vec::new();
            for c in &scene.cases {
                let id = format!("{}.{}", c.field, c.variant);
                *observed.entry(c.field.clone()).or_insert(0usize) += 1;
                let transported = c.geometry && translucent;
                if transported {
                    verify_opaque.push(c);
                }
                let record = (|| -> Result<_> {
                    let key = c.base.to_string();
                    if !references.contains_key(&key) {
                        references.insert(key.clone(), render(&mut session, &c.base)?);
                    }
                    let off = &references[&key];
                    let on = render(&mut session, &c.on)?;
                    let (mut ok, mut metrics) = measure(out, &id, c, off, &on, transported)?;
                    if c.field == "makeup_contact_preset"
                        && c.on["makeupPresets"]["contact"]["filterType"] == 18
                    {
                        let proof = contact_split(&mut session, c, off, &on)?;
                        let verified = proof["verified"] == true;
                        ok &= verified;
                        metrics["contact_split"] = proof;
                        if verified && metrics["review"] == true {
                            metrics["low_response"] = json!(true);
                            metrics["review"] = json!(false);
                            metrics["reason"] =
                                json!("弱响应，已逐通道核实变暗和变亮两档完整分解正常模式");
                        }
                    }
                    Ok((ok, metrics))
                })();
                let (ok, mut metrics) = record.unwrap_or_else(|e| {
                    (
                        false,
                        json!({
                            "field":c.field,"variant":c.variant,"reason":format!("{e:#}")
                        }),
                    )
                });
                metrics["sample"] = json!(scene.sample);
                qa::record(out, &id, &c.label, ok, metrics)?;
            }
            let reset = qa::preview(&mut session, &Recipe::default(), EDGE)?;
            if let Some(plain) = references.get("{}") {
                let drift = reset
                    .as_raw()
                    .iter()
                    .zip(plain.as_raw())
                    .filter(|(x, y)| x != y)
                    .count();
                qa::record(
                    out,
                    &format!("{}.reset", scene.sample),
                    "清零恢复原图",
                    drift == 0,
                    json!({"changed_channels":drift}),
                )?;
            }
            // On RGBA input the same inverse warp must move color and alpha.
            // Repeat every such edit on the identical RGB pixels with unit
            // alpha. Fixed-coordinate checks alone cannot detect holes.
            if !verify_opaque.is_empty() {
                drop(references);
                let path = out.join(format!("{}-opaque.png", scene.sample));
                image::open(&scene.path)?.into_rgb8().save(&path)?;
                session.open(&path)?;
                for c in verify_opaque {
                    let id = format!("{}.{}.opaque", c.field, c.variant);
                    let on = render(&mut session, &c.on)?;
                    let holes = on.pixels().filter(|p| p[3] != 255).count();
                    qa::record(
                        out,
                        &id,
                        "相同 RGB 的不透明输入变形后仍完全不透明",
                        holes == 0,
                        json!({"sample":scene.sample,"alpha_holes":holes}),
                    )?;
                }
            }
        }
        for d in plan["disabled"]
            .as_array()
            .context("missing availability")?
        {
            let field = d["field"].as_str().unwrap();
            observed.insert(field.to_owned(), 0);
            qa::record(
                out,
                &format!("{field}.unavailable"),
                d["label"].as_str().unwrap(),
                true,
                json!({"field":field,"reason":d["reason"],"unavailable":true}),
            )?;
        }
        ensure!(
            plan["entries"] == observed.len(),
            "missing portrait controls"
        );
        fs::write(
            out.join("coverage.json"),
            serde_json::to_vec_pretty(&observed)?,
        )?;
        Ok(())
    })
}
