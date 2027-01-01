//! Signed pose, profile eligibility and neighboring faces in SDK previews.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

type Point = [f32; 2];

// Bilinear cells can invert at a corner even when their center is sound.
fn min_jacobian(field: &DenseWarpField) -> f32 {
    let (w, h) = (field.width as usize, field.height as usize);
    let sx = w as f32 / field.source_width as f32;
    let sy = h as f32 / field.source_height as f32;
    let diff = |i: usize, j: usize| {
        [
            field.xy[2 * j] - field.xy[2 * i],
            field.xy[2 * j + 1] - field.xy[2 * i + 1],
        ]
    };
    let mut min = 1.0_f32;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = y * w + x;
            if [i, i + 1, i + w, i + w + 1]
                .iter()
                .all(|&k| field.xy[2 * k] == 0. && field.xy[2 * k + 1] == 0.)
            {
                continue;
            }
            let u = [diff(i, i + 1), diff(i + w, i + w + 1)];
            let v = [diff(i, i + w), diff(i + 1, i + 1 + w)];
            for [a, b] in u {
                for [c, d] in v {
                    min = min.min((1. + a * sx) * (1. + d * sy) - b * c * sx * sy);
                }
            }
        }
    }
    min
}

fn displacement(field: &DenseWarpField, [x, y]: Point) -> Result<Point> {
    // The sampling field maps destination to source. Solve it at each feature.
    let error = |[u, v]: Point| {
        let (dx, dy) = field.sample_at_source(x + u, y + v);
        [u + dx, v + dy]
    };
    let mut shift = [0., 0.];
    for _ in 0..24 {
        let [u, v] = shift;
        let [dx, dy] = error(shift);
        let norm = dx.hypot(dy);
        if norm < 0.005 {
            return Ok(shift);
        }
        let [ax, ay] = error([u + 0.5, v]);
        let [bx, by] = error([u - 0.5, v]);
        let [cx, cy] = error([u, v + 0.5]);
        let [ex, ey] = error([u, v - 0.5]);
        let (a, b, c, d) = (ax - bx, cx - ex, ay - by, cy - ey);
        let det = a * d - b * c;
        ensure!(det > 0., "姿态位移出现折叠 {x}, {y}");
        let mut step = [(d * dx - b * dy) / det, (a * dy - c * dx) / det];
        for _ in 0..8 {
            let q = [u - step[0], v - step[1]];
            let [rx, ry] = error(q);
            if rx.hypot(ry) < norm {
                shift = q;
                break;
            }
            step = step.map(|v| 0.5 * v);
        }
    }
    anyhow::bail!("无法求解正向姿态位移 ({x}, {y})")
}

// Explicit locks on DSC01881 in the 1500px preview: microphone grille,
// collar, both ears and hair. These are inside the loose face crop.
const LOCKS: [[u32; 4]; 5] = [
    [455, 638, 528, 678],
    [373, 662, 393, 698],
    [326, 396, 343, 463],
    [645, 431, 664, 476],
    [417, 160, 558, 196],
];

// DSC06537 has a pink temple flower and two forehead ornaments that
// fall partly inside the 56-point outline.
const ORNAMENTS: [[u32; 4]; 3] = [
    [664, 479, 691, 520],
    [653, 429, 670, 445],
    [635, 407, 651, 421],
];

fn protected_peaks(base: &RgbaImage, on: &RgbaImage, rois: &[[u32; 4]]) -> Vec<u8> {
    rois.iter()
        .copied()
        .map(|[x0, y0, x1, y1]| {
            let mut peak = 0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (a, b) = (base.get_pixel(x, y), on.get_pixel(x, y));
                    for c in 0..3 {
                        peak = peak.max(a[c].abs_diff(b[c]));
                    }
                }
            }
            peak
        })
        .collect()
}

fn scene(out: &Path, name: &str, allowed: &[bool], levels: &[i32]) -> Result<()> {
    let mut s = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let base = qa::preview(&mut s, &Recipe::default(), 1500)?;
    let mut sheets = Vec::new();
    for (row, axis) in ["pitch", "yaw", "roll"].iter().enumerate() {
        let mut ramp = Vec::new();
        for (column, &amount) in levels.iter().enumerate() {
            let mut recipe = Recipe::default();
            let mut params = LiquifyParams::default();
            recipe.params.active_face = -1.;
            let mut values = [0.0; 3];
            values[row] = amount as f32;
            [params.face3d_pitch, params.face3d_yaw, params.face3d_roll] = values;
            [
                recipe.params.face3d_pitch,
                recipe.params.face3d_yaw,
                recipe.params.face3d_roll,
            ] = values;
            let on = qa::preview(&mut s, &recipe, 1500)?;
            ensure!(base.dimensions() == on.dimensions(), "预览尺寸变化");
            let analysis = s.analysis_snapshot().context("缺少人脸分析")?;
            let faces = &analysis.context.faces;
            ensure!(
                faces.len() == allowed.len(),
                "{name} 需 {} 张人脸，实测 {}",
                allowed.len(),
                faces.len()
            );
            let field = build_dense_warp_field(&analysis, &params, None)?;
            let scale = base.width() as f32 / analysis.source_width as f32;
            let mut regions = Vec::new();
            let mut metrics = Vec::new();
            let min_det = min_jacobian(&field);
            let mut valid = min_det > 0. && field.xy.iter().all(|v| v.is_finite());
            for (index, face) in faces.iter().enumerate() {
                let pts = face
                    .landmarks_194
                    .as_deref()
                    .filter(|p| p.len() == 194)
                    .context("缺少194点")?;
                let [x0, y0, x1, y1] = face.bbox.map(|v| v * scale);
                let pad = (x1 - x0).max(y1 - y0) * 0.35;
                let left = (x0 - pad) as u32;
                let top = (y0 - pad) as u32;
                let w = ((x1 + pad) as u32).min(base.width()) - left;
                let h = ((y1 + pad) as u32).min(base.height()) - top;
                regions.push([left, top, left + w, top + h]);
                if sheets.len() <= index {
                    sheets.push(RgbaImage::new(w * (levels.len() as u32 + 1), h * 3));
                }
                let mut changed = 0;
                let mut peak = 0;
                for y in 0..h {
                    for x in 0..w {
                        let xx = left + x;
                        let yy = top + y;
                        let a = *base.get_pixel(xx, yy);
                        let b = *on.get_pixel(xx, yy);
                        if column == 0 {
                            sheets[index].put_pixel(x, y + row as u32 * h, a);
                        }
                        sheets[index].put_pixel(x + (column as u32 + 1) * w, y + row as u32 * h, b);
                        if xx >= x0 as u32 && xx < x1 as u32 && yy >= y0 as u32 && yy < y1 as u32 {
                            let delta = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
                            changed += usize::from(delta >= 3);
                            peak = peak.max(delta);
                        }
                    }
                }
                let (x, y) = (pts[53][0] - pts[35][0], pts[53][1] - pts[35][1]);
                let iod = x.hypot(y);
                ensure!(iod > 5., "瞳距不足");
                let project = |[u, v]: Point| [(x * u + y * v) / iod, (x * v - y * u) / iod];
                let l = project(displacement(&field, pts[35])?);
                let r = project(displacement(&field, pts[53])?);
                let n = project(displacement(&field, pts[57])?);
                let value = [n[1], n[0], r[1] - l[1]][row];
                if allowed[index] {
                    valid &= value * amount.signum() as f32
                        > iod * 0.01 * (amount.abs() as f32 / 100.)
                        && changed >= 10;
                    if index == 0 {
                        ramp.push(value);
                    }
                } else {
                    valid &= peak <= 1 && [l, r, n].into_iter().all(|p| p[0].hypot(p[1]) < 0.05);
                }
                metrics.push(json!({"bbox":face.bbox,"allowed":allowed[index],"pose":face.pose_euler,"iod":iod,
                    "nose":n,"left_eye":l,"right_eye":r,"response_px":value,"changed_ge3":changed,"peak_u8":peak}));
            }
            let mut outside = 0;
            for (x, y, a) in base.enumerate_pixels() {
                if !regions
                    .iter()
                    .any(|&[l, t, r, b]| x >= l && x < r && y >= t && y < b)
                {
                    let b = on.get_pixel(x, y);
                    for c in 0..3 {
                        outside = outside.max(a[c].abs_diff(b[c]));
                    }
                }
            }
            let locks = match name {
                "DSC01881" => protected_peaks(&base, &on, &LOCKS),
                "DSC06537" => protected_peaks(&base, &on, &ORNAMENTS),
                _ => Vec::new(),
            };
            valid &= locks.iter().all(|&p| p <= 1);
            if !allowed.contains(&true) {
                valid &= field.is_identity() && base == on;
            }
            qa::record(
                out,
                &format!("{name}.{axis}.{amount}"),
                "姿态方向、有效人脸、侧脸与外围保护",
                valid && outside <= 1,
                json!({"faces":metrics,"regions":regions,"outside_peak_u8":outside,"level":amount,"protected_peak_u8":locks,"min_jacobian":min_det}),
            )?;
        }
        if ramp.len() > 1 {
            qa::record(
                out,
                &format!("{name}.{axis}.ramp"),
                "姿态滑杆逐档方向一致",
                ramp.windows(2).all(|p| p[0] < p[1]),
                json!({"levels":levels,"response_px":ramp}),
            )?;
        }
    }
    if name == "DSC01881" {
        let mut combined = Recipe::default();
        combined.params.face3d_pitch = 75.;
        combined.params.face3d_yaw = -65.;
        combined.params.face3d_roll = 55.;
        let rendered = qa::preview(&mut s, &combined, 1500)?;
        let peaks = protected_peaks(&base, &rendered, &LOCKS);
        let changed = base
            .pixels()
            .zip(rendered.pixels())
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) >= 3))
            .count();
        qa::record(
            out,
            "front.mixed",
            "三轴联动和话筒、衣领、耳缘、头发保护",
            changed > 100 && peaks.iter().all(|&v| v <= 1),
            json!({"protected_rois":LOCKS,"protected_peak_u8":peaks,"changed_ge3":changed}),
        )?;
        rendered.save(out.join("mixed.png"))?;
    }
    for (i, sheet) in sheets.into_iter().enumerate() {
        sheet.save(out.join(format!("{name}-{i}.png")))?;
        let tile = sheet.width() / (1 + levels.len() as u32);
        let diff = RgbaImage::from_fn(sheet.width(), sheet.height(), |x, y| {
            let a = sheet.get_pixel(x % tile, y);
            let b = sheet.get_pixel(x, y);
            if x < tile {
                return *a;
            }
            let [r, g, b] = [0, 1, 2].map(|c| a[c].abs_diff(b[c]).saturating_mul(8));
            Rgba([r, g, b, 255])
        });
        diff.save(out.join(format!("{name}-{i}-diff8.png")))?;
    }
    qa::record(
        out,
        &format!("{name}.reset"),
        "归零恢复原图",
        qa::preview(&mut s, &Recipe::default(), 1500)? == base,
        json!({"columns":levels,"rows":["pitch","yaw","roll"]}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn face3d() -> Result<()> {
    qa::run("face3d", |out| {
        scene(out, "DSC01881", &[true], &[-100, -50, -10, 10, 50, 100])?;
        scene(out, "DSC06537", &[true], &[-100, 100])?;
        scene(out, "DSC00946", &[false, false], &[100])?;
        scene(out, "DSC09209", &[true, false], &[100])?;
        // Near-contact main face and a defocused background bystander.
        // Both must stay still. The separated foreground pair is a positive control.
        scene(out, "DSC05832", &[false, false], &[100])?;
        scene(out, "383A0158", &[true, true], &[100])
    })
}
