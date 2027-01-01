//! Under-eye shading on real portraits, with independently marked eye and protection windows.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
struct Scene {
    name: &'static str,
    eyes: [Rect; 2],
    pupils: [Rect; 2],
    glasses: bool,
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

#[derive(Default)]
struct Response {
    magnitude: [u64; 2],
    lighter: [u32; 2],
    darker: [u32; 2],
    peak: [u8; 2],
    darkest: [i32; 2],
    brightest: [i32; 2],
    outside: u32,
    outside_bounds: Option<Rect>,
    outside_peak: u8,
    pupils: u32,
    new_clip: u32,
    alpha: u32,
}

fn measure(base: &RgbaImage, on: &RgbaImage, scene: &Scene) -> Result<Response> {
    ensure!(base.dimensions() == on.dimensions(), "画幅变化");
    let mut m = Response::default();
    for (i, (a, b)) in base.pixels().zip(on.pixels()).enumerate() {
        if a == b {
            continue;
        }
        m.alpha += u32::from(a[3] != b[3]);
        let (x, y) = (i as u32 % base.width(), i as u32 / base.width());
        m.pupils += u32::from(scene.pupils.iter().any(|&r| inside(r, x, y)));
        let Some(side) = scene.eyes.iter().position(|&r| inside(r, x, y)) else {
            m.outside += 1;
            m.outside_bounds = Some(match m.outside_bounds {
                Some([l, t, r, d]) => [l.min(x), t.min(y), r.max(x + 1), d.max(y + 1)],
                None => [x, y, x + 1, y + 1],
            });
            for c in 0..3 {
                m.outside_peak = m.outside_peak.max(a[c].abs_diff(b[c]));
            }
            continue;
        };
        let d = [0, 1, 2].map(|c| i32::from(b[c]) - i32::from(a[c]));
        let luma = 299 * d[0] + 587 * d[1] + 114 * d[2];
        m.brightest[side] = m.brightest[side].max(luma);
        m.darkest[side] = m.darkest[side].min(luma);
        m.lighter[side] += u32::from(luma >= 3000);
        m.darker[side] += u32::from(luma <= -3000);
        m.new_clip += u32::from((0..3).all(|c| a[c] < 254) && (0..3).any(|c| b[c] >= 254));
        for delta in d {
            m.peak[side] = m.peak[side].max(delta.unsigned_abs() as u8);
            m.magnitude[side] += u64::from(delta.unsigned_abs());
        }
    }
    Ok(m)
}

// Count parser support on the independently annotated windows in preview pixels.
// The glasses portrait is a protection check. Its background also contains a poster.
fn skin_coverage(session: &pm_sdk::Session, scene: &Scene) -> Option<[u32; 2]> {
    let a = session.analysis_snapshot()?;
    let bank = a.bank()?;
    let slot = a.slot_faces().into_iter().position(|id| id == 0)?;
    Some(scene.eyes.map(|[l, t, r, b]| {
        let mut valid = 0;
        for y in t..b {
            for x in l..r {
                let i = (y * a.proxy_height / 1500) * a.proxy_width + x * a.proxy_width / 1000;
                valid += u32::from(bank.slot(i as usize, slot)[Sem::FaceSkin.as_usize()] >= 128);
            }
        }
        valid
    }))
}

fn native(out: &Path, session: &mut pm_sdk::Session, scene: &Scene) -> Result<()> {
    let (w, h) = image::image_dimensions(qa::photo(&format!("{}.jpg", scene.name))?)?;
    let scaled = |bounds: Rect| bounds.map(|v| (v as f32 * h as f32 / 1500.).round() as u32);
    let targets = Scene {
        eyes: scene.eyes.map(scaled),
        pupils: scene.pupils.map(scaled),
        ..*scene
    };
    let base = qa::preview(session, &Recipe::default(), h)?;
    let mut recipe = Recipe::default();
    recipe.params.silkworm = 100.;
    let preview = qa::preview(session, &recipe, h)?;
    let path = out.join(format!("{}.native.png", scene.name));
    session.export(
        &recipe,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let file = image::open(path)?.into_rgba8();
    ensure!(file.dimensions() == (w, h), "原尺寸 PNG 尺寸不符");
    let m = measure(&base, &file, &targets)?;
    let mismatch = preview
        .pixels()
        .zip(file.pixels())
        .filter(|(a, b)| a != b)
        .count();
    qa::record(
        out,
        &format!("{}.native", scene.name),
        "原尺寸 PNG 和预览一致，明暗双带避开眼球及其他区域",
        preview == file
            && m.outside == 0
            && m.pupils == 0
            && m.alpha == 0
            && m.new_clip == 0
            && (0..2).all(|s| m.lighter[s] > 0 && m.darker[s] > 0),
        json!({"size":[w,h],"eyes":targets.eyes,"pupils":targets.pupils,"mismatch":mismatch,
            "lighter_ge3":m.lighter,"darker_ge3":m.darker,"outside":m.outside,
            "pupil_changes":m.pupils,"alpha_changes":m.alpha,"new_clip_ge254":m.new_clip}),
    )
}

fn render(out: &Path, scene: Scene) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{}.jpg", scene.name))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    ensure!(base.dimensions() == (1000, 1500), "实拍标注尺寸不符");
    let x0 = scene.eyes[0][0] - 25;
    let y0 = scene.eyes[0][1].min(scene.eyes[1][1]) - 25;
    let w = scene.eyes[1][2] + 25 - x0;
    let h = scene.eyes[0][3].max(scene.eyes[1][3]) + 15 - y0;
    let mut previous = [0; 2];
    let mut at_full = None;
    for level in [25, 50, 70, 100, 1, 0] {
        let mut recipe = Recipe::default();
        recipe.params.silkworm = level as f32;
        let on = qa::preview(&mut session, &recipe, 1500)?;
        let m = measure(&base, &on, &scene)?;
        let coverage = skin_coverage(&session, &scene);
        let ready = coverage.is_some_and(|skin| {
            if scene.glasses {
                skin == [0, 0]
            } else {
                skin.into_iter().all(|n| n > 0)
            }
        });
        let response = if level <= 1 || scene.glasses {
            on == base
        } else {
            (0..2).all(|s| {
                // Require both signed directions at every level. Dark skin can
                // only lose 1-2 code values at a quarter of full strength.
                let visible = if level == 25 {
                    m.darkest[s] <= -1000
                        && m.brightest[s] >= 1000
                        && m.lighter[s] + m.darker[s] > 0
                } else {
                    m.lighter[s] > 0 && m.darker[s] > 0
                };
                m.magnitude[s] > previous[s] && visible
            })
        };
        let id = format!("{}.{}", scene.name, level);
        if level == 70 || level == 100 {
            RgbImage::from_fn(w * 3, h, |x, y| {
                let at = (x0 + x % w, y0 + y);
                Rgb([0, 1, 2].map(|c| match x / w {
                    0 => base[at][c],
                    1 => on[at][c],
                    _ => base[at][c].abs_diff(on[at][c]).saturating_mul(8),
                }))
            })
            .save(out.join(format!("{id}.png")))?;
        }
        qa::record(
            out,
            &id,
            if scene.glasses {
                "卧蚕排除无皮肤覆盖的镜片和背景海报"
            } else {
                "卧蚕双眼强度、明暗方向、眼球及全图保护"
            },
            ready && response && m.outside == 0 && m.pupils == 0 && m.alpha == 0 && m.new_clip == 0,
            json!({"level":level,"window_skin_ge128":coverage,"glasses":scene.glasses,"eyes":scene.eyes,"pupils":scene.pupils,
                "luma_min_x1000":m.darkest,"luma_max_x1000":m.brightest,
                "rgb_abs_sum":m.magnitude,"previous":previous,"lighter_ge3":m.lighter,
                "darker_ge3":m.darker,"peak":m.peak,"outside":m.outside,"outside_bounds":m.outside_bounds,"outside_peak":m.outside_peak,"pupil_changes":m.pupils,
                "new_clip_ge254":m.new_clip,"alpha_changes":m.alpha,
                "board":matches!(level,70|100).then(||format!("{id}.png")),"difference_gain":8}),
        )?;
        previous = m.magnitude;
        if level == 100 {
            at_full = Some(on);
        }
    }
    // With catchlights loaded the same curves follow the mask planes in one GPU buffer.
    let mut recipe = Recipe::default();
    recipe.params.eye_bright = 60.;
    let eyes_only = qa::preview(&mut session, &recipe, 1500)?;
    recipe.params.silkworm = 100.;
    let both = qa::preview(&mut session, &recipe, 1500)?;
    let m = measure(&eyes_only, &both, &scene)?;
    let activates = eyes_only != base && at_full.as_ref() != Some(&both);
    qa::record(
        out,
        &format!("{}.bright", scene.name),
        if scene.glasses {
            "亮眼开启时镜片及背景仍受保护"
        } else {
            "叠加亮眼后卧蚕仍作用于双眼下睑"
        },
        activates
            && m.outside == 0
            && m.pupils == 0
            && m.alpha == 0
            && if scene.glasses {
                eyes_only == both
            } else {
                (0..2).all(|s| m.lighter[s] > 0 && m.darker[s] > 0)
            },
        json!({"bright_active":activates,"rgb_abs_sum":m.magnitude,"lighter_ge3":m.lighter,
            "darker_ge3":m.darker,"outside":m.outside,"outside_bounds":m.outside_bounds,"outside_peak":m.outside_peak,"pupil_changes":m.pupils,"alpha_changes":m.alpha}),
    )?;
    if scene.name == "DSC01881" {
        native(out, &mut session, &scene)?;
    }
    Ok(())
}

fn pair(out: &Path) -> Result<()> {
    let mut session = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    ensure!(
        base.height() == 1500 && base.width().abs_diff(1000) <= 1,
        "双人标注尺寸不符"
    );
    let windows = [
        (
            [[258, 425, 295, 447], [315, 416, 343, 437]],
            [[272, 429, 280, 432], [323, 420, 327, 422]],
        ),
        (
            [[581, 402, 611, 421], [633, 401, 669, 420]],
            [[594, 403, 600, 406], [646, 403, 652, 406]],
        ),
    ];
    for id in 0..2 {
        let mut recipe = Recipe::default();
        recipe.params.active_face = id as f32;
        recipe.params.silkworm = 100.;
        let on = qa::preview(&mut session, &recipe, 1500)?;
        let a = session.analysis_snapshot().context("缺少双人分析")?;
        ensure!(a.context.faces.len() == 2, "双人样片未检出两张脸");
        let side = usize::from(a.context.faces[id].bbox[0] > a.context.faces[1 - id].bbox[0]);
        let (eyes, pupils) = windows[side];
        let m = measure(
            &base,
            &on,
            &Scene {
                name: "383A0158",
                eyes,
                pupils,
                glasses: false,
            },
        )?;
        qa::record(
            out,
            &format!("383A0158.face{id}"),
            "单人选择只改变本人下睑",
            m.outside == 0
                && m.pupils == 0
                && m.alpha == 0
                && m.new_clip == 0
                && m.lighter.iter().sum::<u32>() > 0
                && m.darker.iter().sum::<u32>() > 0,
            json!({"selected":id,"screen_side":side,"eyes":eyes,"pupils":pupils,
                "rgb_abs_sum":m.magnitude,"lighter_ge3":m.lighter,"darker_ge3":m.darker,
                "outside":m.outside,"outside_bounds":m.outside_bounds,
                "pupil_changes":m.pupils,"alpha_changes":m.alpha,"new_clip_ge254":m.new_clip}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn silkworm() -> Result<()> {
    qa::run("silkworm", |out| {
        for scene in [
            Scene {
                name: "DSC01881",
                glasses: false,
                eyes: [[407, 384, 469, 417], [525, 393, 591, 423]],
                pupils: [[425, 385, 454, 395], [545, 391, 573, 402]],
            },
            Scene {
                name: "DSC06729",
                glasses: true,
                eyes: [[434, 577, 491, 603], [544, 557, 602, 588]],
                pupils: [[450, 575, 475, 583], [558, 560, 580, 568]],
            },
            Scene {
                name: "DSC06572",
                glasses: false,
                eyes: [[431, 431, 480, 456], [515, 402, 561, 433]],
                pupils: [[447, 433, 462, 439], [526, 408, 541, 414]],
            },
        ] {
            render(out, scene)?;
        }
        pair(out)
    })
}
