//! SDK brow controls, signed response in the eye frame and protected regions.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Pt = [f32; 2];
const KEYS: [&str; 7] = [
    "height",
    "distance",
    "tilt",
    "thickness",
    "shape",
    "head",
    "tail",
];

fn controls(key: &str, value: f32, side: Option<usize>) -> (Recipe, LiquifyParams) {
    let mut r = Recipe::default();
    let mut p = LiquifyParams::default();
    macro_rules! split {
        ($master:ident, $left:ident, $right:ident) => {
            match side {
                Some(0) => {
                    r.params.$left = value;
                    p.$left = value;
                }
                Some(_) => {
                    r.params.$right = value;
                    p.$right = value;
                }
                None => {
                    r.params.$master = value;
                    p.$master = value;
                }
            }
        };
    }
    match key {
        "height" => split!(brow_height, brow_height_left, brow_height_right),
        "distance" => {
            // An explicit zero on the opposite side must override the nonzero master.
            p.brow_dist = value;
            r.params.brow_dist = value;
            if let Some(i) = side {
                r.params.reshape_sides_version = Some(1);
                p.brow_dist_left = (i == 1).then_some(0.);
                p.brow_dist_right = (i == 0).then_some(0.);
                r.params.brow_dist_left = p.brow_dist_left;
                r.params.brow_dist_right = p.brow_dist_right;
            }
        }
        "tilt" => split!(brow_tilt, brow_tilt_left, brow_tilt_right),
        "thickness" => split!(brow_thick, brow_thick_left, brow_thick_right),
        "shape" => split!(brow_shape, brow_shape_left, brow_shape_right),
        "head" => split!(brow_len, brow_len_left, brow_len_right),
        "tail" => split!(brow_tail, brow_tail_left, brow_tail_right),
        _ => unreachable!(),
    }
    (r, p)
}

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: Pt, b: Pt) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
fn norm(v: Pt) -> f32 {
    v[0].hypot(v[1])
}

// A bilinear cell reaches its minimum signed area scale at a corner.
fn minimum_area(field: &DenseWarpField) -> Result<f32> {
    let width = field.width as usize;
    let scale = [
        field.width as f32 / field.source_width as f32,
        field.height as f32 / field.source_height as f32,
    ];
    let shift = |i: usize| [field.xy[2 * i], field.xy[2 * i + 1]];
    let mut minimum = 1.0f32;
    for y in 0..field.height as usize - 1 {
        for x in 0..width - 1 {
            let i = y * width + x;
            let [a, b, c, d] = [i, i + 1, i + width, i + width + 1].map(shift);
            if a == b && a == c && a == d {
                continue;
            }
            for h in [sub(b, a), sub(d, c)] {
                for v in [sub(c, a), sub(d, b)] {
                    let det = (1. + h[0] * scale[0]) * (1. + v[1] * scale[1])
                        - (h[1] * scale[0]) * (v[0] * scale[1]);
                    ensure!(det.is_finite(), "眉部位移场出现无效值");
                    minimum = minimum.min(det);
                }
            }
        }
    }
    Ok(minimum)
}

// Project the inverse displacement sampled at fixed landmarks, negated to
// report signed responses in source pixels at the unmodified coordinates.
fn response(field: &DenseWarpField, pts: &[Pt], key: &str, side: usize) -> (f32, f32) {
    let a = sub(pts[53], pts[35]);
    let unit = a.map(|v| v / norm(a));
    let up = [unit[1], -unit[0]];
    let out = unit.map(|v| if side == 0 { -v } else { v });
    let shift: [Pt; 9] = std::array::from_fn(|i| {
        let [x, y] = pts[9 * side + i];
        let (dx, dy) = field.sample_at_source(x, y);
        [-dx, -dy]
    });
    let mean = |ids: &[usize], dir| {
        ids.iter().map(|&i| dot(shift[i], dir)).sum::<f32>() / ids.len() as f32
    };
    let signed = match key {
        "height" => mean(&[1, 2, 3, 6, 7, 8], up),
        "distance" => mean(&[1, 2, 3, 6, 7, 8], out),
        "tilt" => mean(&[0, 1, 8], up) - mean(&[4, 5], up),
        "thickness" => mean(&[1, 2, 3], up) - mean(&[6, 7, 8], up),
        "shape" => mean(&[2, 7], up) - mean(&[0, 4, 5], up),
        "head" => -mean(&[4, 5], out),
        "tail" => mean(&[0], out),
        _ => unreachable!(),
    };
    (signed, shift.into_iter().map(norm).fold(0., f32::max))
}

fn export_mixed(out: &Path, s: &mut Session, size: [u32; 2]) -> Result<()> {
    let mut recipe = Recipe::default();
    let p = &mut recipe.params;
    p.brow_height = 38.;
    p.brow_dist = 25.;
    p.brow_tilt = 45.;
    p.brow_thick = 35.;
    p.brow_shape = 50.;
    p.brow_len_left = 70.;
    p.brow_len_right = -80.;
    p.brow_tail_left = -60.;
    p.brow_tail_right = 65.;
    let edge = size[0].max(size[1]);
    let base = qa::preview(s, &Recipe::default(), edge)?;
    let preview = qa::preview(s, &recipe, edge)?;
    let path = out.join("DSC01881-mixed.png");
    s.export(
        &recipe,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(&path)?.into_rgba8();
    let mismatch = preview
        .pixels()
        .zip(exported.pixels())
        .filter(|(a, b)| a != b)
        .count();
    let active = base
        .pixels()
        .zip(preview.pixels())
        .filter(|(a, b)| a != b)
        .count();
    qa::record(
        out,
        "DSC01881.mixed",
        "七项联动且眉头眉尾反向分调，原尺寸预览与 PNG 导出一致",
        active > 0 && exported.dimensions() == (size[0], size[1]) && preview == exported,
        json!({"source":size,"preview":preview.dimensions(),"export":exported.dimensions(),"changed_px":active,"mismatch_px":mismatch}),
    )
}

fn scene(out: &Path, name: &str, split: bool, occluded: bool) -> Result<()> {
    let mut s = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let gpu = s.probe_backend()?;
    eprintln!(
        "browshape renderer={} device={}",
        gpu.backend, gpu.device_name
    );
    let base = qa::preview(&mut s, &Recipe::default(), 1500)?;
    let mut cases = vec![(-100., None), (100., None)];
    if split {
        cases.extend([
            (75., Some(0)),
            (75., Some(1)),
            (-75., Some(0)),
            (-75., Some(1)),
        ]);
    }
    // Trigger production analysis even if the neutral frame needs none.
    let first = qa::preview(&mut s, &controls(KEYS[0], -100., None).0, 1500)?;
    let a = s.analysis_snapshot().context("缺少正式人脸分析")?;
    let project = |[x, y]: Pt| {
        [
            ((x + 0.5) * base.width() as f32 / a.source_width as f32) as u32,
            ((y + 0.5) * base.height() as f32 / a.source_height as f32) as u32,
        ]
    };
    // The poster at the top right of DSC06729 also triggers the detector.
    // Locate the measured subject by the nose inside the visible face box.
    let faces: Vec<_> = a
        .context
        .faces
        .iter()
        .filter(|face| {
            let [x, y] = project(face.kps[2]);
            (360..670).contains(&x) && (375..785).contains(&y)
        })
        .collect();
    ensure!(
        faces.len() == 1,
        "实拍前景测量区内检出 {} 张人脸，全图 {} 张",
        faces.len(),
        a.context.faces.len()
    );
    let pts = faces[0]
        .landmarks_194
        .as_deref()
        .filter(|p| p.len() == 194)
        .context("缺少 194 点眉眼坐标")?;
    let coords: Vec<_> = pts[..54].iter().copied().map(project).collect();
    let x0 = coords
        .iter()
        .map(|p| p[0])
        .min()
        .unwrap()
        .saturating_sub(45);
    let y0 = coords
        .iter()
        .map(|p| p[1])
        .min()
        .unwrap()
        .saturating_sub(53);
    let w = (coords.iter().map(|p| p[0]).max().unwrap() + 45).min(base.width()) - x0;
    let h = (coords.iter().map(|p| p[1]).max().unwrap() + 32).min(base.height()) - y0;
    let features = [35, 53, 57, 73, 78, 83, 89, 125];
    // Hand-located wire arcs of DSC06729 in the 1000x1500 preview.
    // The upper right rim lies well outside the lens segmentation.
    let mut protected_points: Vec<_> = (18..26).chain(36..44).map(|i| coords[i]).collect();
    if occluded {
        ensure!(
            base.dimensions() == (1000, 1500),
            "眼镜实拍尺寸变化，需重新定位镜框"
        );
        protected_points.extend([
            [434, 553],
            [445, 552],
            [459, 553],
            [465, 555],
            [547, 538],
            [554, 533],
            [564, 528],
            [572, 525],
            [580, 524],
            [593, 525],
            [602, 528],
        ]);
    }
    let mut board = RgbaImage::new(w * (1 + cases.len() as u32), h * KEYS.len() as u32);
    let mut diff = board.clone();
    let mut first = Some(first);
    qa::record(
        out,
        &format!("{name}.region"),
        "原图和预览人脸位置可测量",
        w > 100 && h > 70 && coords[0][0] < coords[9][0],
        json!({"source":[a.source_width,a.source_height],"preview":base.dimensions(),"roi":[x0,y0,w,h],
               "rows":KEYS,"columns":cases,"landmarks":pts,"diff_multiplier":8,
               "faces_in_region":faces.len(),"faces_total":a.context.faces.len(),
               "tail_visibility":faces[0].visibility_142.as_ref().map(|v|[v[0],v[9]])}),
    )?;
    let src = image::imageops::crop_imm(&base, x0, y0, w, h).to_image();
    for (row, key) in KEYS.iter().enumerate() {
        let top = row as u32 * h;
        image::imageops::replace(&mut board, &src, 0, top as i64);
        image::imageops::replace(&mut diff, &src, 0, top as i64);
        for (col, &(value, side)) in cases.iter().enumerate() {
            let (recipe, p) = controls(key, value, side);
            let frame = if let Some(first) = first.take() {
                first
            } else {
                qa::preview(&mut s, &recipe, 1500)?
            };
            ensure!(frame.dimensions() == base.dimensions(), "眉部预览尺寸漂移");
            let field = build_dense_warp_field(&a, &p, None)?;
            let min_area = minimum_area(&field)?;
            let response = [0, 1].map(|i| response(&field, pts, key, i));
            let protected = features
                .into_iter()
                .map(|i| {
                    let (dx, dy) = field.sample_at_source(pts[i][0], pts[i][1]);
                    dx.hypot(dy)
                })
                .fold(0., f32::max);
            let mut changed = [0usize; 2];
            let left = (1 + col as u32) * w;
            for y in 0..h {
                for x in 0..w {
                    let b = base.get_pixel(x0 + x, y0 + y);
                    let f = frame.get_pixel(x0 + x, y0 + y);
                    let d: [u8; 3] = std::array::from_fn(|i| f[i].abs_diff(b[i]));
                    board.put_pixel(left + x, top + y, *f);
                    diff.put_pixel(
                        left + x,
                        top + y,
                        Rgba([
                            d[0].saturating_mul(8),
                            d[1].saturating_mul(8),
                            d[2].saturating_mul(8),
                            255,
                        ]),
                    );
                    if d.into_iter().max().unwrap() >= 3 {
                        for i in 0..2 {
                            if coords[i * 9..i * 9 + 9]
                                .iter()
                                .any(|[u, v]| u.abs_diff(x + x0) <= 6 && v.abs_diff(y + y0) <= 6)
                            {
                                changed[i] += 1;
                            }
                        }
                    }
                }
            }
            let peak = |centers: &[[u32; 2]], radius: u32| {
                let mut maximum = 0;
                for &[x, y] in centers {
                    for v in y.saturating_sub(radius)..=(y + radius).min(base.height() - 1) {
                        for u in x.saturating_sub(radius)..=(x + radius).min(base.width() - 1) {
                            for c in 0..3 {
                                maximum = maximum.max(
                                    base.get_pixel(u, v)[c].abs_diff(frame.get_pixel(u, v)[c]),
                                );
                            }
                        }
                    }
                }
                maximum
            };
            let guard = peak(&features.map(|i| project(pts[i])), 2);
            let lid_rim = peak(&protected_points, 1);
            // Verify the second detection on the background poster separately.
            let poster = if occluded { peak(&[[863, 92]], 137) } else { 0 };
            let directed = (0..2).all(|i| {
                if side.is_none_or(|v| v == i) {
                    response[i].0 * value.signum() > 0.01 && changed[i] >= 3
                } else {
                    response[i].1 <= 0.05 && changed[i] == 0
                }
            });
            qa::record(
                out,
                &format!("{name}.{key}.{col}"),
                if occluded {
                    "眼镜及刘海遮挡时保护上框、眼睑、瞳孔、鼻唇和背景海报"
                } else {
                    "眉毛方向、分侧实渲及瞳孔鼻唇保护"
                },
                (occluded || directed)
                    && min_area >= 0.20
                    && protected <= 0.05
                    && guard <= 1
                    && lid_rim <= 1
                    && poster <= 1
                    && (!occluded || *key != "tail" || changed == [0, 0]),
                json!({"value":value,"side":side,"left_right_signed_peak_px":response,
                       "brow_pixels_ge3":changed,"protected_px":protected,"protected_u8":guard,
                       "min_jacobian":min_area,"lid_rim_u8":lid_rim,"poster_u8":poster,
                       "occluded":occluded,"signed_direction":directed}),
            )?;
        }
    }
    board.save(out.join(format!("{name}.png")))?;
    diff.save(out.join(format!("{name}-diff8.png")))?;
    qa::record(
        out,
        &format!("{name}.reset"),
        "滑杆归零恢复原图",
        qa::preview(&mut s, &Recipe::default(), 1500)? == base,
        json!({}),
    )?;
    if split {
        export_mixed(out, &mut s, [a.source_width, a.source_height])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn browshape() -> Result<()> {
    qa::run("browshape", |out| {
        scene(out, "DSC01881", true, false)?;
        scene(out, "DSC00363", false, false)?;
        scene(out, "DSC06729", false, true)
    })
}
