//! 90115. Check the actual preview and its source-coordinate backward field.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4];

fn difference(a: &Rgba<u8>, b: &Rgba<u8>) -> [u8; 3] {
    [0, 1, 2].map(|c| a[c].abs_diff(b[c]))
}

fn changed(base: &RgbaImage, frame: &RgbaImage, [l, t, r, b]: Rect) -> usize {
    (t..b)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            difference(base.get_pixel(x, y), frame.get_pixel(x, y))
                .iter()
                .any(|&d| d >= 3)
        })
        .count()
}

// The signed area at each corner tests a bilinear map over the entire cell.
fn min_det(f: &DenseWarpField) -> f32 {
    let w = f.width as usize;
    let sx = f.width as f32 / f.source_width as f32;
    let sy = f.height as f32 / f.source_height as f32;
    let mut low = 1.0_f32;
    for y in 0..f.height as usize - 1 {
        for x in 0..w - 1 {
            let i = 2 * (y * w + x);
            let delta = |a: usize, b: usize| [f.xy[b] - f.xy[a], f.xy[b + 1] - f.xy[a + 1]];
            for h in [i, i + 2 * w] {
                let [xx, yx] = delta(h, h + 2);
                for v in [i, i + 2] {
                    let [xy, yy] = delta(v, v + 2 * w);
                    low = low.min((1. + xx * sx) * (1. + yy * sy) - xy * sy * yx * sx);
                }
            }
        }
    }
    low
}

fn photo(out: &Path, name: &str, expected: usize) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    let mut preview = |amount, selected: Option<usize>| {
        let mut recipe = Recipe::default();
        recipe.params.face_fluency = amount;
        recipe.params.active_face = selected.map_or(-1., |i| i as f32);
        qa::preview(&mut session, &recipe, EDGE)
    };
    let low = preview(25., None)?;
    let half = preview(50., None)?;
    let high = preview(75., None)?;
    let full = preview(100., None)?;
    let stops = [&low, &half, &high, &full];
    let selected = if expected == 2 {
        vec![preview(100., Some(0))?, preview(100., Some(1))?]
    } else {
        vec![]
    };
    let reset = preview(0., None)?;
    let a = session
        .analysis_snapshot()
        .context("missing production analysis")?;
    let faces = &a.context.faces;
    ensure!(
        faces.len() == expected,
        "{name} expected {expected} faces, found {}",
        faces.len()
    );
    ensure!(
        base.height() == EDGE
            && stops
                .into_iter()
                .chain([&reset])
                .chain(&selected)
                .all(|f| f.dimensions() == base.dimensions()),
        "preview geometry changed"
    );
    let field = |amount, face| {
        build_dense_warp_field(
            &a,
            &LiquifyParams {
                face_fluency: amount,
                ..Default::default()
            },
            face,
        )
    };
    let f50 = field(50., None)?;
    let f100 = field(100., None)?;
    let det = [min_det(&f50), min_det(&f100)];
    let bg = [10, 120, base.width() - 10, 200];
    let bg_hits = stops.map(|f| changed(&base, f, bg));
    qa::record(
        out,
        &format!("{name}.geometry"),
        "光流可逆，远背景不动，归零恢复原片",
        det.iter().all(|&v| v >= 0.20)
            && [&f50, &f100]
                .iter()
                .all(|f| f.xy.iter().all(|x| x.is_finite()))
            && bg_hits == [0; 4]
            && base == reset,
        json!({"amount":[25,50,75,100],"min_det_50_100":det,"background":bg,"changed_ge3":bg_hits,"reset_exact":base==reset}),
    )?;
    if name == "DSC07526" {
        for (label, rect) in [
            ("nail", [438, 589, 443, 595]),
            ("mic", [480, 629, 501, 637]),
        ] {
            let hit = stops.map(|f| changed(&base, f, rect));
            qa::record(
                out,
                &format!("{name}.{label}"),
                "贴脸指甲及话筒内部保护",
                hit == [0; 4],
                json!({"rect":rect,"changed_ge3":hit}),
            )?;
        }
    }
    let scale = [
        base.width() as f32 / a.source_width as f32,
        base.height() as f32 / a.source_height as f32,
    ];
    for (i, face) in faces.iter().enumerate() {
        let id = format!("{name}.{i}");
        let lm = face
            .landmarks_194
            .as_ref()
            .filter(|v| v.len() == 194)
            .context("missing 194 landmarks")?;
        let flow = a
            .face_smooth_flows
            .get(i)
            .and_then(Option::as_ref)
            .context("missing neural fluency")?;
        ensure!(
            flow.width == 512 && flow.height == 512 && flow.primary_xy.len() == 512 * 512 * 2,
            "unexpected flow contract"
        );
        let [l, t, r, b] = face.bbox;
        let rect = [
            (l * scale[0] - 8.) as u32,
            (t * scale[1] - 8.) as u32,
            ((r * scale[0] + 8.) as u32).min(base.width()),
            ((b * scale[1] + 8.) as u32).min(base.height()),
        ];
        let [l, t, r, b] = rect;
        ensure!(l < r && t < b, "invalid projected face");
        let mut organs = [0; 4];
        for [x, y] in face.kps {
            let u = ((x + 0.5) * scale[0]) as u32;
            let v = ((y + 0.5) * scale[1]) as u32;
            ensure!(
                u >= 4 && v >= 4 && u + 5 <= base.width() && v + 5 <= base.height(),
                "feature outside fixture"
            );
            for (i, frame) in stops.into_iter().enumerate() {
                organs[i] += changed(&base, frame, [u - 4, v - 4, u + 5, v + 5]);
            }
        }
        qa::record(
            out,
            &format!("{id}.features"),
            "双眼、鼻尖和两侧嘴角无明显像素变化",
            organs == [0; 4],
            json!({"changed_ge3":organs,"probe_size":9,"probes":5}),
        )?;
        let (w, h) = (r - l, b - t);
        let board = RgbaImage::from_fn(6 * w, h, |x, y| {
            let u = l + x % w;
            let v = t + y;
            if x / w < 5 {
                *[&base, &low, &half, &high, &full][(x / w) as usize].get_pixel(u, v)
            } else {
                let [r, g, b] = difference(base.get_pixel(u, v), full.get_pixel(u, v))
                    .map(|d| d.saturating_mul(8));
                Rgba([r, g, b, 255])
            }
        });
        board.save(out.join(format!("{id}.png")))?;
        let mut raw2 = 0.;
        let mut full2 = 0.;
        let mut dot = 0.;
        let mut err2 = 0.;
        let mut peak = 0_f32;
        for &[x, y] in &lm[109..=141] {
            let (dx, dy) = flow.sample_smooth_displacement(x, y, 1.);
            let (u, v) = f100.sample_at_source(x, y);
            let (p, q) = f50.sample_at_source(x, y);
            raw2 += dx * dx + dy * dy;
            full2 += u * u + v * v;
            dot += dx * u + dy * v;
            err2 += (p - 0.5 * u).powi(2) + (q - 0.5 * v).powi(2);
            peak = peak.max(u.hypot(v));
        }
        let cosine = dot / (raw2 * full2).sqrt().max(1e-10);
        let ratio = (full2 / raw2.max(1e-10)).sqrt();
        let half_error = (err2 / full2.max(1e-10)).sqrt();
        let hits = stops.map(|f| changed(&base, f, rect));
        qa::record(
            out,
            &format!("{id}.flow"),
            "下颌沿模型方向位移，各档实渲变化递增，半档保持线性",
            cosine > 0.7
                && peak > 0.1
                && half_error < 0.001
                && hits[0] > 0
                && hits.windows(2).all(|s| s[1] > s[0]),
            json!({"rect":rect,"raw_cos":cosine,"retained_rms_ratio":ratio,"peak_source_px":peak,"half_relative_error":half_error,"half_error_limit":0.001,"changed_ge3":hits,"board_columns":"0 / 25 / 50 / 75 / 100 / delta x8"}),
        )?;
        if selected.len() == 2 {
            let target = changed(&base, &selected[i], rect);
            let other = changed(&base, &selected[1 - i], rect);
            qa::record(
                out,
                &format!("{id}.isolation"),
                "单人调节只改变选中人物",
                target > 0 && other == 0,
                json!({"changed_selected_ge3":target,"changed_unselected_ge3":other}),
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn face_fluency() -> Result<()> {
    qa::run("face_fluency", |out| {
        for (name, count) in [("DSC03920", 1), ("DSC07526", 1), ("383A0158", 2)] {
            photo(out, name, count).with_context(|| name)?;
        }
        Ok(())
    })
}
