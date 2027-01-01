//! Signed crown and apex adjustment on real portraits, with visible silhouette checks.
use crate::qa;
use anyhow::{ensure, Context, Result};
use image::{imageops, Rgba, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1200;
type Rect = [u32; 4];

fn recipe(crown: f32, top: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.hair_crown = crown;
    r.params.hair_crown_top = top;
    r
}

fn changed(base: &RgbaImage, frame: &RgbaImage, [l, t, r, b]: Rect) -> usize {
    (t..b)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&p| (0..3).any(|c| base[p][c].abs_diff(frame[p][c]) >= 3))
        .count()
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
        let p = (l + x % w, t + y);
        match x / w {
            0 => a[p],
            1 => b[p],
            _ => {
                let [r, g, b] = [0, 1, 2].map(|c| a[p][c].abs_diff(b[p][c]).saturating_mul(8));
                Rgba([r, g, b, 255])
            }
        }
    })
    .save(out.join(format!("{id}_x8.png")))?;
    Ok(())
}

// On DSC07526 the pale sky behind the dark hair makes the edge directly measurable.
// Measure where the hair appears on screen, independently of the displacement field.
fn silhouette(image: &RgbaImage) -> Result<f32> {
    let mut total = 0;
    for x in 411..437 {
        let y = (190..310)
            .find(|&y| {
                let p = image[(x, y)];
                u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]) < 330
            })
            .context("DSC07526 lacks a visible hair/sky transition")?;
        total += y;
    }
    Ok(total as f32 / 26.)
}

fn orientation(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    reference: &RgbaImage,
    native: bool,
) -> Result<()> {
    for (id, mirrored) in [("rotate", false), ("mirror", true)] {
        let mut render = |mut r: Recipe| -> Result<RgbaImage> {
            r.params.crop.flip_h = mirrored;
            r.params.crop.quarter_turns = u8::from(!mirrored);
            let im = qa::preview(s, &r, base.width().max(base.height()))?;
            Ok(if mirrored {
                imageops::flip_horizontal(&im)
            } else {
                imageops::rotate270(&im)
            })
        };
        let neutral = render(Recipe::default())?;
        let edited = render(if native {
            recipe(70., -45.)
        } else {
            recipe(0., 100.)
        })?;
        ensure!(
            neutral.dimensions() == base.dimensions()
                && edited.dimensions() == reference.dimensions(),
            "transformed preview size mismatch"
        );
        let (mut norm, mut rotated, mut dot) = (0., 0., 0.);
        let mut base_peak = 0u8;
        let mut edit_peak = 0u8;
        for ((&p, &q), (&r, &s)) in base
            .as_raw()
            .iter()
            .zip(reference.as_raw())
            .zip(neutral.as_raw().iter().zip(edited.as_raw()))
        {
            let u = f64::from(q) - f64::from(p);
            let v = f64::from(s) - f64::from(r);
            base_peak = base_peak.max(p.abs_diff(r));
            edit_peak = edit_peak.max(q.abs_diff(s));
            norm += u * u;
            rotated += v * v;
            dot += u * v;
        }
        let cosine = dot / (norm * rotated).sqrt().max(1.);
        let ratio = (rotated / norm.max(1.)).sqrt();
        let key = if native {
            "hair_crown.native"
        } else {
            "hair_crown_top"
        };
        qa::record(
            out,
            &format!("{key}.{id}"),
            "头顶旋转或镜像后回正",
            base_peak <= u8::from(!native)
                && edit_peak <= 1
                && cosine >= 0.99
                && (0.95..=1.05).contains(&ratio),
            json!({"native":native,"mirrored":mirrored,"base_equal":neutral==*base,"base_peak":base_peak,"edit_peak":edit_peak,"effect_cos":cosine,"ratio":ratio}),
        )?;
    }
    Ok(())
}

fn sliders(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC07526.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(
        base.height() == EDGE && base.width().abs_diff(800) <= 1,
        "DSC07526 expected a 2:3 portrait, got {:?}",
        base.dimensions()
    );
    let y = silhouette(&base)?;
    let mut broad = 0.;
    for top in [false, true] {
        let key = if top { "hair_crown_top" } else { "hair_crown" };
        let mut half = 0.;
        for amount in [-100_i32, 50, 100] {
            let r = if top {
                recipe(0., amount as f32)
            } else {
                recipe(amount as f32, 0.)
            };
            let im = qa::preview(&mut s, &r, EDGE)?;
            let a = s
                .analysis_snapshot()
                .context("first edit did not load crown analysis")?;
            ensure!(
                a.context.faces.len() == 1
                    && a.context.faces[0]
                        .landmarks_194
                        .as_deref()
                        .is_some_and(|p| p.len() == 194),
                "DSC07526 requires a single 194-point face"
            );
            let lift = y - silhouette(&im)?;
            let protected = [
                [281, 115, 307, 363],
                [352, 366, 442, 410],
                [354, 436, 433, 486],
                [325, 510, 387, 598],
            ]
            .map(|rect| changed(&base, &im, rect));
            let active = changed(&base, &im, [358, 210, 465, 306]);
            let id = format!("{key}.{amount}");
            board(out, &id, &base, &im, [249, 155, 536, 420])?;
            let mut ok = active > 100 && protected == [0; 4] && lift * amount.signum() as f32 > 1.;
            if amount == 50 {
                half = lift;
            }
            if amount == 100 {
                ok &= (0.3..=0.7).contains(&(half / lift));
                if top {
                    ok &= lift > broad * 1.5;
                    orientation(out, &mut s, &base, &im, false)?;
                } else {
                    broad = lift;
                }
            }
            qa::record(
                out,
                &id,
                if top {
                    "头顶调节方向与幅值"
                } else {
                    "颅顶调节方向与幅值"
                },
                ok,
                json!({"image":"DSC07526","lift_preview_px":lift,"rgb_ge3":active,"window_eyes_lips_hand_ge3":protected,"board":format!("{id}_x8.png")}),
            )?;
        }
    }
    let reset = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    qa::record(
        out,
        "hair_crown.reset",
        "双滑块归零逐像素还原",
        base == reset,
        json!({"size":base.dimensions()}),
    )
}

fn protection(
    out: &Path,
    name: &str,
    face: Option<usize>,
    roi: Rect,
    locked: &[Rect],
    crop: Rect,
) -> Result<()> {
    let mut s = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(
        base.height() == EDGE && base.width().abs_diff(800) <= 1,
        "{name} expected a 2:3 portrait, got {:?}",
        base.dimensions()
    );
    for (key, mut r) in [
        ("hair_crown", recipe(100., 0.)),
        ("hair_crown_top", recipe(0., -100.)),
    ] {
        if let Some(i) = face {
            r.params.active_face = i as f32;
        }
        let im = qa::preview(&mut s, &r, EDGE)?;
        let a = s.analysis_snapshot().context("missing face analysis")?;
        let faces = &a.context.faces;
        ensure!(
            !faces.is_empty()
                && faces
                    .iter()
                    .all(|f| f.landmarks_194.as_deref().is_some_and(|p| p.len() == 194)),
            "{name} missing 194 points"
        );
        if let Some(i) = face {
            ensure!(
                faces.len() == 2 && faces[i].bbox[0] > faces[1 - i].bbox[0],
                "{name} requires a selected right-side subject"
            );
        }
        let id = format!("{key}.{name}");
        board(out, &id, &base, &im, crop)?;
        let changes: Vec<_> = locked
            .iter()
            .map(|&rect| changed(&base, &im, rect))
            .collect();
        let active = changed(&base, &im, roi);
        let ok = if name == "DSC03364" {
            im == base
                && a.hat_mask
                    .as_ref()
                    .is_some_and(|m| m.iter().any(|&v| v > 128))
        } else {
            active > 20 && changes.iter().all(|&n| n == 0)
        };
        qa::record(
            out,
            &id,
            "颅顶实拍遮挡、邻脸与背景保护",
            ok,
            json!({"face":face,"faces":faces.len(),"active":active,"roi":roi,"guards":locked,"rgb_ge3":changes,"board":format!("{id}_x8.png")}),
        )?;
    }
    Ok(())
}

fn native_export(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC01881.jpg")?)?;
    let r = recipe(70., -45.);
    let base = qa::preview(&mut s, &Recipe::default(), 8192)?;
    let im = qa::preview(&mut s, &r, 8192)?;
    orientation(out, &mut s, &base, &im, true)?;
    let path = out.join("mixed.png");
    s.export(
        &r,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(path)?.into_rgba8();
    let active = changed(&base, &im, [0, 0, im.width(), im.height() / 3]);
    qa::record(
        out,
        "hair_crown.native",
        "颅顶和头顶反向联动，原尺寸预览与 PNG 导出一致",
        im == exported && active > 100,
        json!({"size":im.dimensions(),"rgb_ge3":active,"equal":im==exported}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_shape() -> Result<()> {
    qa::run("hair_shape", |out| {
        sliders(out)?;
        // Close neighbours: turban and pin, then an out-of-focus face behind the hair.
        protection(
            out,
            "DSC07082",
            Some(1),
            [539, 275, 696, 397],
            &[[282, 319, 466, 416], [272, 425, 423, 520]],
            [249, 255, 746, 468],
        )?;
        protection(
            out,
            "DSC05832",
            Some(0),
            [340, 160, 471, 262],
            &[
                [169, 299, 240, 403],
                [316, 379, 480, 419],
                [347, 550, 421, 612],
            ],
            [140, 110, 623, 421],
        )?;
        // Visor and fingers, striped line and glove, then earring on a tilted head.
        protection(
            out,
            "DSC03364",
            None,
            [272, 130, 581, 300],
            &[[152, 169, 487, 394]],
            [134, 65, 620, 418],
        )?;
        // A bare temple remains visible under the palm on the head.
        protection(
            out,
            "DSC00476",
            None,
            [308, 140, 428, 267],
            &[
                [301, 44, 491, 82],
                [573, 103, 635, 179],
                [344, 315, 532, 373],
            ],
            [270, 10, 695, 385],
        )?;
        protection(
            out,
            "DSC05368",
            None,
            [321, 188, 444, 282],
            &[
                [160, 130, 302, 215],
                [238, 350, 302, 422],
                [451, 393, 490, 415],
            ],
            [154, 108, 540, 420],
        )?;
        protection(
            out,
            "DSC07287",
            None,
            [281, 124, 471, 221],
            &[
                [326, 449, 360, 532],
                [334, 355, 371, 385],
                [394, 313, 459, 345],
            ],
            [224, 102, 555, 537],
        )?;
        native_export(out)
    })
}
