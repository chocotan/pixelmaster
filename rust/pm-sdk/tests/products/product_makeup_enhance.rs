//! Real, independently annotated portraits. Exercise every signed and unsigned S6 enhancement.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1024;
struct Portrait {
    id: &'static str,
    face: Rect,
    eyes: Rect,
    lips: Rect,
    protected: [Rect; 3],
}

fn contains([x0, y0, x1, y1]: Rect, x: u32, y: u32) -> bool {
    (x0..x1).contains(&x) && (y0..y1).contains(&y)
}

#[derive(Default)]
struct Response {
    energy: u64,
    rgb: [i64; 3],
    changed: u32,
    peak: u8,
    outside: u32,
    outside_peak: u8,
    protected: [u32; 3],
    alpha: u32,
}

fn measure(a: &RgbaImage, b: &RgbaImage, roi: Rect, guards: [Rect; 3]) -> Result<Response> {
    ensure!(a.dimensions() == b.dimensions(), "画幅变化");
    let mut s = Response::default();
    for (i, (p, q)) in a.pixels().zip(b.pixels()).enumerate() {
        if p == q {
            continue;
        }
        let (x, y) = (i as u32 % a.width(), i as u32 / a.width());
        s.alpha += u32::from(p[3] != q[3]);
        let d = [0, 1, 2].map(|c| i64::from(q[c]) - i64::from(p[c]));
        let peak = d.map(i64::unsigned_abs).into_iter().max().unwrap() as u8;
        for (i, &r) in guards.iter().enumerate() {
            s.protected[i] += u32::from(contains(r, x, y));
        }
        if !contains(roi, x, y) {
            s.outside += 1;
            s.outside_peak = s.outside_peak.max(peak);
            continue;
        }
        for (total, v) in s.rgb.iter_mut().zip(d) {
            *total += v;
            s.energy += v.unsigned_abs();
        }
        s.changed += u32::from(peak >= 2);
        s.peak = s.peak.max(peak);
    }
    Ok(s)
}

fn board(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage, [l, t, r, d]: Rect) -> Result<()> {
    let w = r - l;
    RgbImage::from_fn(3 * w, d - t, |x, y| {
        let at = (l + x % w, t + y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => a[at][c],
            1 => b[at][c],
            _ => a[at][c].abs_diff(b[at][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_x8.png")))?;
    Ok(())
}

fn combined() -> serde_json::Value {
    json!({"lipStereo":70,"lipEnhance":65,"eyeMakeupStereo":80,"eyeMakeupLuma":-30,
        "browEnhance":-35,"stereoHighlight":28,"stereoShadow":39})
}

fn render_scene(out: &Path, scene: Portrait) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{}.jpg", scene.id))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    ensure!(
        base.height() == EDGE && base.width().abs_diff(683) <= 1,
        "实拍标注尺寸不符"
    );
    let mut first = Recipe::default();
    first.params.lip_luma = 100.;
    let cold = qa::preview(&mut session, &first, EDGE)?;
    let state = session.analysis_snapshot();
    let ready = state
        .as_ref()
        .is_some_and(|a| !a.context.faces.is_empty() && a.local_tone_bank.is_some());
    qa::record(
        out,
        &format!("{}.first", scene.id),
        "首次单开唇妆明度取得人脸与解析遮罩",
        ready && cold != base,
        json!({"analysis":ready,"changed":cold!=base}),
    )?;
    // Keep the independent, preanalysed path measurable if first-edit preparation regresses.
    if !ready {
        let job = session.prepare_local_masks(false)?;
        session.commit_prepared_analysis(pm_sdk::Session::run_prepared_analysis(job)?)?;
    }
    // Signed response per positive increment, measured in luminance or red chroma.
    for (key, label, roi, signed, chroma, sign) in [
        ("stereoHighlight", "高光立体", scene.face, false, false, 1),
        ("stereoShadow", "阴影立体", scene.face, false, false, -1),
        ("browEnhance", "眉毛增强", scene.eyes, true, false, -1),
        ("eyeMakeupEnhance", "眼妆增强", scene.eyes, true, false, -1),
        ("eyeMakeupSat", "眼妆饱和度", scene.eyes, true, true, 1),
        ("eyeMakeupLuma", "眼妆明度", scene.eyes, true, false, 1),
        ("eyeMakeupStereo", "眼妆立体", scene.eyes, false, false, -1),
        ("lipEnhance", "唇妆增强", scene.lips, true, true, 1),
        ("lipSat", "唇妆饱和度", scene.lips, true, true, 1),
        ("lipLuma", "唇妆明度", scene.lips, true, false, 1),
        ("lipStereo", "唇妆立体", scene.lips, false, false, -1),
    ] {
        for direction in if signed { &[1, -1][..] } else { &[1][..] } {
            let mut previous = 0;
            for step in [50, 100] {
                let level = step * direction;
                let recipe = Recipe {
                    params: serde_json::from_value(json!({(key):level}))?,
                    ..Default::default()
                };
                let on = qa::preview(&mut session, &recipe, EDGE)?;
                let m = measure(&base, &on, roi, scene.protected)?;
                let [r, g, b] = m.rgb;
                let response = if chroma {
                    2 * r - g - b
                } else {
                    3 * r + 6 * g + b
                };
                let id = format!("{}.{key}.{level}", scene.id);
                if step == 100 {
                    board(out, &id, &base, &on, roi)?;
                }
                // Black FT42 with A<=158/255 and opacity .8 has a peak of 31.6 codes.
                let bounded = key != "lipStereo" || m.peak <= 33;
                let ok = m.outside == 0
                    && m.protected == [0; 3]
                    && m.alpha == 0
                    && bounded
                    && m.changed > 0
                    && m.energy > previous
                    && response * i64::from(sign * direction) > 0;
                qa::record(
                    out,
                    &id,
                    label,
                    ok,
                    json!({"roi":roi,"level":level,"rgb_abs_sum":m.energy,
                    "rgb_signed_sum":m.rgb,"changed_ge2":m.changed,"peak":m.peak,"previous":previous,
                    "outside":m.outside,"outside_peak":m.outside_peak,"alpha":m.alpha,"guard_rects":scene.protected,
                    "guard_changes":m.protected,"direction":response*i64::from(sign*direction),
                    "board":(step==100).then(||format!("{id}_x8.png"))}),
                )?;
                previous = m.energy;
            }
        }
    }
    for (key, recipe, enabled) in [
        ("mixed", combined(), true),
        (
            "cutoff",
            json!({"lipEnhance":0.99,"lipSat":-0.99,"lipLuma":0.99,"lipStereo":1,"eyeMakeupStereo":1,"stereoHighlight":1,"stereoShadow":1}),
            false,
        ),
        ("reset", json!({}), false),
    ] {
        let on = qa::preview(
            &mut session,
            &Recipe {
                params: serde_json::from_value(recipe)?,
                ..Default::default()
            },
            EDGE,
        )?;
        let id = format!("{}.{key}", scene.id);
        let m = measure(&base, &on, scene.face, scene.protected)?;
        if enabled {
            board(out, &id, &base, &on, scene.face)?;
        }
        let ok = if enabled {
            m.changed > 0 && m.outside == 0 && m.protected == [0; 3] && m.alpha == 0
        } else {
            on == base
        };
        qa::record(
            out,
            &id,
            "组合、截止与复位",
            ok,
            json!({"changed_ge2":m.changed,"peak":m.peak,"rgb_abs_sum":m.energy,
            "outside":m.outside,"outside_peak":m.outside_peak,"guard_changes":m.protected,"alpha":m.alpha}),
        )?;
    }
    if scene.id == "DSC01881" {
        native(out, &mut session, &scene)?;
    }
    Ok(())
}

fn native(out: &Path, s: &mut Session, scene: &Portrait) -> Result<()> {
    let recipe = Recipe {
        params: serde_json::from_value(combined())?,
        ..Default::default()
    };
    let mut export = |recipe: &Recipe, name: &str| -> Result<RgbaImage> {
        let path = out.join(format!("{name}.png"));
        s.export(
            recipe,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        Ok(image::open(path)?.to_rgba8())
    };
    let base = export(&Recipe::default(), "native_base")?;
    let on = export(&recipe, "native_mixed")?;
    let scale = |r: Rect| r.map(|v| (v as f32 * base.height() as f32 / EDGE as f32).round() as u32);
    let face = scale(scene.face);
    let m = measure(&base, &on, face, scene.protected.map(scale))?;
    board(out, "native", &base, &on, face)?;
    qa::record(
        out,
        "native",
        "原尺寸 PNG 保留眼球、口腔与背景",
        m.changed > 0 && m.outside == 0 && m.protected == [0; 3] && m.alpha == 0,
        json!({"size":on.dimensions(),"changed_ge2":m.changed,"outside":m.outside,
            "outside_peak":m.outside_peak,"guard_changes":m.protected,"alpha":m.alpha}),
    )?;
    let [x, y, r, b] = face;
    let region = s.render_region(&recipe, x, y, r - x, b - y, false)?;
    let patch = image::imageops::crop_imm(&on, x, y, r - x, b - y).to_image();
    let peak = region
        .rgba
        .iter()
        .zip(patch.as_raw())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(255);
    qa::record(
        out,
        "region",
        "原尺寸局部预览和 PNG 对齐",
        region.rgba.len() == patch.as_raw().len() && peak <= 1,
        json!({"rect":face,"peak":peak}),
    )
}

fn selection(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let rects = [[142, 218, 261, 366], [368, 199, 491, 359]];
    for id in 0..2 {
        let mut recipe = Recipe {
            params: serde_json::from_value(combined())?,
            ..Default::default()
        };
        recipe.params.active_face = id as f32;
        let on = qa::preview(&mut s, &recipe, EDGE)?;
        let analysis = s.analysis_snapshot().context("缺少双人分析")?;
        ensure!(analysis.context.faces.len() == 2, "双人样片未检出两人");
        let owner = usize::from(
            analysis.context.faces[id].bbox[0] > analysis.context.faces[1 - id].bbox[0],
        );
        let m = measure(
            &base,
            &on,
            rects[owner],
            [rects[1 - owner], [174, 370, 215, 407], [365, 394, 433, 438]],
        )?;
        let key = format!("pair.{id}");
        board(out, &key, &base, &on, [130, 185, 503, 390])?;
        qa::record(
            out,
            &key,
            "单独选人时保护另一人、项链和衣物",
            m.changed > 0 && m.outside == 0 && m.protected == [0; 3] && m.alpha == 0,
            json!({"roi":rects[owner],"changed_ge2":m.changed,"outside":m.outside,
                "outside_peak":m.outside_peak,"guard_changes":m.protected,"alpha":m.alpha}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn makeup_enhance() -> Result<()> {
    qa::run("makeup_enhance", |out| {
        // Hand-marked half-open rectangles at 1024px. Guard both eyeballs and the oral cavity / teeth.
        render_scene(
            out,
            Portrait {
                id: "DSC01881",
                face: [205, 130, 470, 427],
                eyes: [236, 201, 445, 314],
                lips: [282, 333, 396, 401],
                protected: [
                    [290, 264, 306, 268],
                    [374, 268, 388, 273],
                    [323, 360, 350, 367],
                ],
            },
        )?;
        render_scene(
            out,
            Portrait {
                id: "DSC07510",
                face: [260, 210, 470, 444],
                eyes: [305, 258, 458, 353],
                lips: [335, 362, 427, 421],
                protected: [
                    [350, 312, 362, 317],
                    [413, 315, 421, 320],
                    [371, 386, 393, 391],
                ],
            },
        )?;
        selection(out)
    })
}
