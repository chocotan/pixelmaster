//! AI body shaping, using hand-located references on uncropped 1200 px previews.
use crate::qa;
use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_ai::warp::{build_dense_warp_with_report, DenseWarpField, LiquifyParams};
use pm_sdk::{Recipe, Session};
use serde_json::json;
use std::path::Path;

const SIZE: (u32, u32) = (800, 1200);

fn baseline(out: &Path, name: &str) -> Result<(Session, RgbaImage)> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    session.analyze(false)?;
    let base = qa::preview(&mut session, &Recipe::default(), SIZE.1)?;
    ensure!(
        base.dimensions() == SIZE || (name == "DSC01121" && base.dimensions() == (799, 1200)),
        "unexpected reference dimensions"
    );
    base.save(out.join(format!("{name}_base.png")))?;
    let a = session.analysis_snapshot().context("missing analysis")?;
    let count = if name == "DSC08247" { 2 } else { 1 };
    qa::record(
        out,
        &format!("{name}.people"),
        "人脸与人体关联",
        a.context.faces.len() == count
            && a.context
                .poses
                .iter()
                .filter(|p| p.face_index.is_some())
                .count()
                == count,
        json!({
            "source":[a.source_width,a.source_height],"preview":base.dimensions(),
            "faces":a.context.faces.iter().map(|f| f.bbox).collect::<Vec<_>>(),
            "poses":a.context.poses.iter().map(|p|json!({"bbox":p.bbox,"face":p.face_index})).collect::<Vec<_>>()
        }),
    )?;
    Ok((session, base))
}

struct Frame {
    image: RgbaImage,
    field: DenseWarpField,
}

fn render(
    out: &Path,
    session: &mut Session,
    base: &RgbaImage,
    id: &str,
    recipe: &Recipe,
) -> Result<Frame> {
    let p = &recipe.params;
    let image = qa::preview(session, recipe, SIZE.1)?;
    ensure!(
        image.dimensions() == base.dimensions(),
        "unexpected frame dimensions"
    );
    let a = session.analysis_snapshot().context("missing analysis")?;
    let built = build_dense_warp_with_report(
        &a,
        &LiquifyParams {
            body_slim: p.body_slim,
            body_slim_inc: p.body_slim_inc,
            body_bg_protect: p.body_bg_protect,
            ..Default::default()
        },
        (p.active_face >= 0.).then_some(p.active_face as usize),
        768,
    )?;
    let feature = |key| built.body_support.feature(key).is_some_and(|f| f.applied);
    let inc_expected = p.body_slim == 100. && p.body_slim_inc > 0.;
    qa::record(
        out,
        &format!("{id}.stages"),
        "主塑形与二次增强路径",
        feature("bodySlim") && feature("bodySlimInc") == inc_expected,
        json!({
            "bodySlim":p.body_slim,"bodySlimInc":p.body_slim_inc,
            "bodyBgProtect":p.body_bg_protect,"activeFace":p.active_face,
            "applied":[feature("bodySlim"),feature("bodySlimInc")],
            "incReason":built.body_support.feature("bodySlimInc").map(|f| &f.reason)
        }),
    )?;
    geometry(out, id, &built.field)?;
    image.save(out.join(format!("{id}.png")))?;
    let diff = RgbImage::from_fn(base.width(), base.height(), |x, y| {
        let a = base.get_pixel(x, y);
        let b = image.get_pixel(x, y);
        Rgb(std::array::from_fn(|c| {
            a[c].abs_diff(b[c]).saturating_mul(8)
        }))
    });
    diff.save(out.join(format!("{id}_diff8.png")))?;
    Ok(Frame {
        image,
        field: built.field,
    })
}

// Dense fields are backward displacements in original pixels. Evaluate the field
// at display pixel centers and convert each component to the display scale.
fn delta(field: &DenseWarpField, x: f32, y: f32) -> (f32, f32) {
    let sx = field.source_width as f32 / SIZE.0 as f32;
    let sy = field.source_height as f32 / SIZE.1 as f32;
    let (dx, dy) = field.sample_at_source((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5);
    (dx / sx, dy / sy)
}

// For bilinear reconstruction det(I + grad d) is affine within each cell.
// Check all four corners, including narrow folds missed by a center-only gradient.
fn geometry(out: &Path, id: &str, f: &DenseWarpField) -> Result<()> {
    let (w, h) = (f.width as usize, f.height as usize);
    let at = |x: usize, y: usize| {
        let i = 2 * (y * w + x);
        [f.xy[i], f.xy[i + 1]]
    };
    let grad = |a: [f32; 2], b: [f32; 2], s: f32| [(b[0] - a[0]) * s, (b[1] - a[1]) * s];
    let (sx, sy) = (
        w as f32 / f.source_width as f32,
        h as f32 / f.source_height as f32,
    );
    let mut min_det = f32::INFINITY;
    let mut pinch = 0;
    let mut edge = 0f32;
    let band = (w.min(h) / 50).max(2);
    for y in 0..h {
        for x in 0..w {
            let a = at(x, y);
            if x.min(y).min(w - 1 - x).min(h - 1 - y) < band {
                edge =
                    edge.max(a[0].hypot(a[1]) * 1536. / f.source_width.max(f.source_height) as f32);
            }
            if x + 1 == w || y + 1 == h {
                continue;
            }
            let (b, c, d) = (at(x + 1, y), at(x, y + 1), at(x + 1, y + 1));
            let mut cell = f32::INFINITY;
            for u in [grad(a, b, sx), grad(c, d, sx)] {
                for v in [grad(a, c, sy), grad(b, d, sy)] {
                    cell = cell.min((1. + u[0]) * (1. + v[1]) - u[1] * v[0]);
                }
            }
            min_det = min_det.min(cell);
            pinch += usize::from(cell < 0.25);
        }
    }
    let cells = (w - 1) * (h - 1);
    qa::record(
        out,
        &format!("{id}.geometry"),
        "反向采样场无折叠、尖锐挤压或画框外溢",
        f.xy.iter().all(|v| v.is_finite())
            && cells > 0
            && min_det > 0.15
            && 10000 * pinch <= cells
            && edge <= 2.,
        json!({"size":[w,h],"minCornerDet":min_det,"requiredMin":0.15,"cellsBelow025":pinch,"cells":cells,"edgeMaxPx1536":edge}),
    )?;
    Ok(())
}

#[derive(serde::Serialize)]
struct Region {
    roi: [u32; 4],
    p95_px1536: f32,
    peak_px1536: f32,
    changed_fraction: f32,
    peak_u8: u8,
}

fn region(base: &RgbaImage, f: &Frame, roi: [u32; 4]) -> Region {
    let [x0, y0, x1, y1] = roi;
    let sx = f.field.source_width as f32 / base.width() as f32;
    let sy = f.field.source_height as f32 / base.height() as f32;
    let mut displacements = Vec::new();
    let mut changed = 0;
    let mut peak = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            let (dx, dy) = f
                .field
                .sample_at_source((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5);
            displacements.push(dx.hypot(dy) * (1536. / f.field.source_height as f32));
            let a = base.get_pixel(x, y);
            let b = f.image.get_pixel(x, y);
            let diff = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
            peak = peak.max(diff);
            changed += usize::from(diff >= 3);
        }
    }
    let n = displacements.len();
    let p95 = *displacements
        .select_nth_unstable_by(n * 95 / 100, f32::total_cmp)
        .1;
    let max = displacements.into_iter().fold(0., f32::max);
    Region {
        roi,
        p95_px1536: p95,
        peak_px1536: max,
        changed_fraction: changed as f32 / n as f32,
        peak_u8: peak,
    }
}

// Absolute references come from the photo, independent of production masks.
// Scan from dark background into the silver top (left), arm (right), or white sign.
// Interpolate the threshold crossing to measure subpixel motion in the image.
fn crossing(img: &RgbaImage, x: u32, end: u32, y: u32, level: f32) -> Option<f32> {
    let luma = |x| {
        let c = img.get_pixel(x, y);
        (c[0] as f32 + 2. * c[1] as f32 + c[2] as f32) * 0.25
    };
    let mut prev = x;
    let mut a = luma(prev);
    if a >= level {
        return None;
    }
    while prev != end {
        let next = if prev < end { prev + 1 } else { prev - 1 };
        let b = luma(next);
        if b >= level {
            return Some(prev as f32 + (next as f32 - prev as f32) * (level - a) / (b - a));
        }
        prev = next;
        a = b;
    }
    None
}

fn contours(out: &Path, id: &str, base: &RgbaImage, f: &Frame, sign: f32) -> Result<f32> {
    let mut hits = 0;
    let mut left = 0.;
    let mut right = 0.;
    let mut field_left = 0.;
    let mut field_right = 0.;
    let mut guide = image::imageops::crop_imm(&f.image, 270, 565, 255, 68).to_image();
    for y in 586..611 {
        let edges = |i| {
            Some((
                crossing(i, 294, 354, y, 110.)?,
                crossing(i, 508, 455, y, 110.)?,
            ))
        };
        if let (Some((l0, r0)), Some((l1, r1))) = (edges(base), edges(&f.image)) {
            for x in [l0, r0] {
                guide.put_pixel(
                    x.round() as u32 - 270,
                    y - 565,
                    image::Rgba([255, 78, 0, 255]),
                );
            }
            for x in [l1, r1] {
                guide.put_pixel(
                    x.round() as u32 - 270,
                    y - 565,
                    image::Rgba([0, 240, 255, 255]),
                );
            }
            hits += 1;
            left += l1 - l0;
            right += r0 - r1;
            // src = dst + d. Inward motion samples further left on the
            // image's left side and further right on the opposite side.
            field_left -= delta(&f.field, l1, y as f32).0;
            field_right += delta(&f.field, r1, y as f32).0;
        }
    }
    if matches!(id, "minus100" | "plus100" | "extra100" | "bg_off") {
        image::imageops::resize(&guide, 1020, 272, image::imageops::FilterType::Nearest)
            .save(out.join(format!("{id}_contour4.png")))?;
    }
    let count = hits.max(1) as f32;
    let measured = [left / count, right / count];
    let expected = [field_left / count, field_right / count];
    let shrink = measured[0] + measured[1];
    let matches = (0..2).all(|i| {
        sign * measured[i] > 0.15
            && sign * expected[i] > 0.15
            && (measured[i] - expected[i]).abs() < 0.65
    });
    qa::record(
        out,
        &format!("{id}.width"),
        "上衣与贴身上臂轮廓的实测方向、幅度与采样场一致",
        hits >= 23 && matches,
        json!({"validRows":hits,"rows":[586,611],"inwardPx":measured,"fieldInwardPx":expected,"widthReductionPx":shrink}),
    )?;
    Ok(shrink)
}

fn protection(out: &Path, id: &str, base: &RgbaImage, f: &Frame) -> Result<Region> {
    let head = region(base, f, [366, 397, 420, 477]);
    let hand = region(base, f, [336, 646, 366, 665]);
    qa::record(
        out,
        &format!("{id}.head"),
        "五官未被连带变形",
        head.p95_px1536 <= 0.30 && head.peak_px1536 <= 1. && head.changed_fraction <= 0.01,
        json!(head),
    )?;
    qa::record(
        out,
        &format!("{id}.hand"),
        "腰间手指未被连带变形",
        hand.p95_px1536 <= 0.35 && hand.peak_px1536 <= 0.80 && hand.changed_fraction <= 0.01,
        json!(hand),
    )?;
    let sign = region(base, f, [615, 660, 663, 749]);
    let mut max_shift = 0f32;
    let mut valid = 0;
    // The light box is slightly tilted in the input. Preserve that very line,
    // measuring drift from the original crossing independently at each row.
    for y in 660..749 {
        let edge = |i| crossing(i, 615, 642, y, 155.);
        if let (Some(a), Some(b)) = (edge(base), edge(&f.image)) {
            max_shift = max_shift.max((a - b).abs());
            valid += 1;
        }
    }
    qa::record(
        out,
        &format!("{id}.sign"),
        "远处灯箱竖线无局部弯折",
        valid >= 85 && max_shift <= 0.5 && sign.peak_px1536 <= 0.5 && sign.changed_fraction <= 0.01,
        json!({"area":sign,"validRows":valid,"maxLineShiftPx":max_shift}),
    )?;
    Ok(region(base, f, [532, 631, 612, 755]))
}

fn single(out: &Path) -> Result<()> {
    let (mut session, base) = baseline(out, "DSC02636")?;
    let levels = [
        ("minus100", -100., 0.),
        ("minus75", -75., 0.),
        ("minus50", -50., 0.),
        ("minus25", -25., 0.),
        ("plus25", 25., 0.),
        ("plus50", 50., 0.),
        ("plus75", 75., 0.),
        ("plus100", 100., 0.),
        ("extra50", 100., 50.),
        ("extra100", 100., 100.),
    ];
    let mut widths = Vec::new();
    for (id, slim, inc) in levels {
        let mut r = Recipe::default();
        r.params.body_slim = slim;
        r.params.body_slim_inc = inc;
        let f = render(out, &mut session, &base, id, &r)?;
        let shrink = contours(out, id, &base, &f, slim.signum())?;
        let protected = protection(out, id, &base, &f)?;
        widths.push(shrink);
        if id == "plus75" {
            r.params.body_slim_inc = 100.;
            let blocked = render(out, &mut session, &base, "blocked", &r)?;
            qa::record(
                out,
                "blocked.unchanged",
                "未到满档时程度增强无效",
                blocked.image == f.image && blocked.field.xy == f.field.xy,
                json!({"main":75,"extra":100,"pixelsEqual":blocked.image==f.image,"fieldEqual":blocked.field.xy==f.field.xy}),
            )?;
        }
        if id == "extra100" {
            r.params.body_bg_protect = 0.;
            let off = render(out, &mut session, &base, "bg_off", &r)?;
            let unprotected = region(&base, &off, protected.roi);
            let off_shrink = contours(out, "bg_off", &base, &off, 1.)?;
            qa::record(
                out,
                "background.impact",
                "背景保护减轻灯箱图文变形并保留主体收窄",
                unprotected.p95_px1536 > 0.1
                    && protected.p95_px1536 < 0.5 * unprotected.p95_px1536
                    && unprotected.changed_fraction > 0.01
                    && protected.changed_fraction < 0.5 * unprotected.changed_fraction
                    && shrink >= 0.9 * off_shrink
                    && shrink <= 1.15 * off_shrink,
                json!({"on":protected,"off":unprotected,"onShrinkPx":shrink,"offShrinkPx":off_shrink}),
            )?;
        }
    }
    let reset = qa::preview(&mut session, &Recipe::default(), SIZE.1)?;
    qa::record(
        out,
        "reset",
        "调零后逐像素恢复",
        base == reset,
        json!({"dimensions":SIZE}),
    )?;
    widths.insert(4, 0.);
    let steps: Vec<_> = widths.windows(2).map(|p| p[1] - p[0]).collect();
    let mean = (widths[8] - widths[0]) / 8.;
    qa::record(
        out,
        "bodySlim.gain",
        "主滑块正负各四档连续收窄",
        mean > 0.25 && steps[..8].iter().all(|&s| s > 0.4 * mean && s < 1.6 * mean),
        json!({"levels":[-100,-75,-50,-25,0,25,50,75,100],"widthReductionPx":&widths[..9],"stepPx":&steps[..8]}),
    )?;
    qa::record(
        out,
        "bodySlimInc.gain",
        "满档后二次增强继续收窄",
        steps[8..].iter().all(|&s| s > 0.5 * mean && s < 3.5 * mean),
        json!({"levels":[0,50,100],"widthReductionPx":&widths[8..],"stepPx":&steps[8..]}),
    )?;
    Ok(())
}

// A slim, dark LED panel joint is visible just below the left person's hand.
// The upper and lower stretches are both unobstructed. Compare their movement
// separately so a pre-existing slope in the photograph does not count as bending.
fn nearby_joint(out: &Path, id: &str, base: &RgbaImage, f: &Frame) -> Result<()> {
    let locate = |img: &RgbaImage, y: u32| {
        let luma = |x| {
            img.get_pixel(x, y).0[..3]
                .iter()
                .map(|&v| v as u32)
                .sum::<u32>()
                / 3
        };
        let x = (434..451).min_by_key(|&x| luma(x))?;
        // The last column also crosses lettering. Use the local background median.
        let mut row: [u32; 17] = std::array::from_fn(|i| luma(434 + i as u32));
        row.sort_unstable();
        (x > 434 && x < 450 && luma(x) + 40 < row[8]).then_some(x)
    };
    let mut guide = image::imageops::crop_imm(&f.image, 387, 585, 109, 113).to_image();
    let mut shifts = [vec![], vec![]];
    for (i, rows) in [613..623, 665..679].into_iter().enumerate() {
        for y in rows {
            if let (Some(x0), Some(x1)) = (locate(base, y), locate(&f.image, y)) {
                shifts[i].push(x1 as i32 - x0 as i32);
                guide.put_pixel(x0 - 387, y - 585, image::Rgba([255, 78, 0, 255]));
                guide.put_pixel(x1 - 387, y - 585, image::Rgba([0, 240, 255, 255]));
            }
        }
    }
    let [top, bottom] = shifts.each_ref().map(|s| {
        let mut sorted = s.clone();
        sorted.sort_unstable();
        sorted.get(sorted.len() / 2).copied()
    });
    let peak = shifts.iter().flatten().map(|s| s.abs()).max();
    // At the coat's edge the seam and the garment can overlap. Keep those
    // raw observations visible, separate from the two unoccluded line spans.
    let contact: Vec<_> = (693..706)
        .filter_map(|y| Some(locate(&f.image, y)? as i32 - locate(base, y)? as i32))
        .collect();
    image::imageops::resize(&guide, 654, 678, image::imageops::FilterType::Nearest)
        .save(out.join(format!("{id}_joint6.png")))?;
    qa::record(
        out,
        &format!("{id}.joint"),
        "背景保护限制手旁拼缝两段无遮挡区域的相对偏移",
        shifts[0].len() >= 8
            && shifts[1].len() >= 11
            && peak.is_some_and(|v| v <= 2)
            && top.zip(bottom).is_some_and(|(a, b)| (b - a).abs() <= 1),
        json!({"upperRows":[613,623],"lowerRows":[665,679],"x":[434,451],"dxPx":shifts,
            "upperMedianPx":top,"lowerMedianPx":bottom,"maxBendPx":1,"peakPx":peak,"maxPeakPx":2,
            "diagnosticOnly":{"coatContactRows":[693,706],"dxPx":contact}}),
    )?;
    Ok(())
}

fn pair(out: &Path) -> Result<()> {
    let (mut session, base) = baseline(out, "DSC08247")?;
    let a = session.analysis_snapshot().context("missing analysis")?;
    // Fixed left/right image regions include the silhouette and face of each person,
    // leaving a gap between them. The face array is not sorted spatially.
    let boxes = [[182, 272, 459, 1050], [474, 320, 734, 1023]];
    for (i, (side, x0, x1)) in [("left", 310., 400.), ("right", 555., 655.)]
        .into_iter()
        .enumerate()
    {
        let index = a.context.faces.iter().position(|f| {
            let x = (f.bbox[0] + f.bbox[2]) * 0.5 * SIZE.0 as f32 / a.source_width as f32;
            (x0..x1).contains(&x)
        });
        let linked =
            index.is_some_and(|idx| a.context.poses.iter().any(|p| p.face_index == Some(idx)));
        qa::record(
            out,
            &format!("{side}.selected"),
            "选中指定人物并匹配人体",
            linked,
            json!({"faceIndex":index,"expectedFaceCenterX":[x0,x1]}),
        )?;
        let Some(face) = index else { continue };
        for (stage, main, extra) in [
            ("negative", -100., 0.),
            ("positive", 100., 0.),
            ("enhanced", 100., 100.),
        ] {
            let id = format!("{side}_{stage}");
            let mut r = Recipe::default();
            r.params.active_face = face as f32;
            r.params.body_slim = main;
            r.params.body_slim_inc = extra;
            let f = render(out, &mut session, &base, &id, &r)?;
            if side == "left" {
                nearby_joint(out, &id, &base, &f)?;
            }
            let target = region(&base, &f, boxes[i]);
            let neighbor = region(&base, &f, boxes[1 - i]);
            qa::record(
                out,
                &format!("{id}.target"),
                "选中人物的采样场与实际图像均有变化",
                target.changed_fraction >= 0.01 && target.p95_px1536 >= 0.5,
                json!(target),
            )?;
            qa::record(
                out,
                &format!("{id}.neighbor"),
                "未选人物保持原貌",
                neighbor.p95_px1536 <= 0.30
                    && neighbor.peak_px1536 <= 1.
                    && neighbor.changed_fraction <= 0.01,
                json!(neighbor),
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn body_slim() -> Result<()> {
    qa::run("body_slim", |out| {
        single(out)?;
        pair(out)?;
        // Wide sleeves and an occluded torso previously folded a cell after
        // stage-two protection was re-applied. Keep a real effect requirement.
        let (mut session, base) = baseline(out, "DSC01121")?;
        let mut recipe = Recipe::default();
        recipe.params.body_slim = 100.;
        recipe.params.body_slim_inc = 100.;
        let f = render(out, &mut session, &base, "sleeves", &recipe)?;
        let torso = region(&base, &f, [280, 655, 565, 980]);
        let face = region(&base, &f, [405, 330, 500, 440]);
        qa::record(
            out,
            "sleeves.target",
            "半身宽袖人物双满档保持腰身塑形",
            torso.p95_px1536 >= 1. && torso.changed_fraction >= 0.01,
            json!(torso),
        )?;
        qa::record(
            out,
            "sleeves.head",
            "半身双满档保护面部",
            face.p95_px1536 <= 0.3 && face.peak_px1536 <= 1. && face.changed_fraction <= 0.01,
            json!(face),
        )
    })
}
