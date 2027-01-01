//! Mole removal is a switch, independent of blemish intensity. All annotations
//! are hand-marked on the unrotated photo with its long side scaled to 640.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1536;

struct Scene {
    id: &'static str,
    faces: &'static [Rect],
    guards: &'static [Rect],
    target: Option<Rect>,
}

const SCENES: &[Scene] = &[
    Scene {
        id: "face_mole_02",
        faces: &[[78, 42, 430, 515]],
        guards: &[
            [142, 235, 215, 253],
            [295, 233, 361, 252],
            [152, 189, 216, 203],
            [220, 339, 295, 353],
            [208, 392, 305, 421],
        ],
        target: Some([352, 256, 365, 269]),
    },
    Scene {
        id: "face_mole_01",
        faces: &[[70, 10, 571, 575]],
        guards: &[
            [183, 234, 266, 262],
            [374, 235, 450, 261],
            [170, 184, 270, 203],
            [281, 364, 355, 385],
            [262, 432, 376, 465],
        ],
        target: Some([211, 284, 230, 303]),
    },
    Scene {
        id: "face_mole_04",
        faces: &[[90, 40, 540, 575]],
        guards: &[
            [214, 274, 273, 291],
            [373, 272, 422, 291],
            [372, 222, 425, 237],
            [288, 385, 353, 399],
            [266, 444, 377, 466],
        ],
        target: Some([437, 258, 449, 271]),
    },
    Scene {
        id: "face_mole_14",
        faces: &[[126, 99, 510, 547]],
        guards: &[
            [226, 276, 279, 297],
            [357, 277, 409, 295],
            [208, 240, 288, 256],
            [285, 372, 360, 384],
            [277, 423, 360, 451],
        ],
        target: Some([205, 276, 217, 288]),
    },
    Scene {
        id: "face_mole_15",
        faces: &[[73, 28, 555, 568]],
        guards: &[
            [198, 246, 258, 272],
            [367, 248, 416, 267],
            [204, 201, 258, 215],
            [283, 363, 349, 381],
            [259, 436, 373, 449],
        ],
        target: Some([239, 415, 255, 431]),
    },
    Scene {
        id: "face_mole_41",
        faces: &[[147, 80, 494, 483]],
        guards: &[
            [226, 242, 284, 263],
            [354, 242, 400, 260],
            [286, 331, 353, 346],
            [279, 381, 356, 400],
        ],
        target: None,
    },
    Scene {
        id: "383A0158",
        faces: &[[91, 144, 159, 225], [230, 132, 307, 224]],
        guards: &[
            [111, 181, 121, 187],
            [251, 171, 261, 176],
            [271, 171, 282, 176],
            [254, 196, 276, 202],
            [297, 173, 306, 186],
            [90, 232, 139, 259],
        ],
        target: Some([277, 179, 280, 181]),
    },
    Scene {
        id: "DSC09132",
        faces: &[[272, 97, 312, 144]],
        // The lip and teeth end before the adjoining patch of cheek.
        guards: &[[281, 111, 295, 116], [283, 124, 294, 133]],
        target: Some([293, 120, 297, 124]),
    },
    Scene {
        id: "DSC00316",
        faces: &[[144, 119, 319, 324]],
        guards: &[
            [182, 185, 223, 202],
            [263, 198, 296, 210],
            [211, 268, 255, 280],
            [295, 127, 322, 167],
            [321, 203, 369, 249],
            [173, 173, 188, 190],
        ],
        target: None,
    },
    Scene {
        id: "DSC06729",
        faces: &[[155, 193, 292, 326]],
        guards: &[
            [181, 239, 207, 252],
            [233, 235, 261, 245],
            [211, 242, 218, 266],
            [224, 235, 230, 257],
            [183, 276, 200, 283],
            [240, 264, 256, 272],
            [153, 273, 177, 303],
            [288, 0, 420, 102],
            [242, 279, 256, 289],
        ],
        target: None,
    },
    Scene {
        id: "DSC00476",
        faces: &[[143, 80, 370, 338]],
        guards: &[
            [182, 176, 214, 193],
            [250, 182, 287, 198],
            [294, 171, 320, 189],
            [308, 98, 342, 119],
            [209, 262, 252, 276],
        ],
        target: None,
    },
];

fn recipe(mole: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_mole = mole;
    r
}

fn max_error(a: &RgbaImage, b: &RgbaImage) -> u8 {
    a.as_raw()
        .iter()
        .zip(b.as_raw())
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn region(img: &RgbaImage, [l, t, r, b]: Rect) -> RgbaImage {
    imageops::crop_imm(img, l, t, r - l, b - t).to_image()
}

fn selection(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    on: &RgbaImage,
    rect: Rect,
) -> Result<()> {
    let snapshot = s.analysis_snapshot().context("缺失选脸分析")?;
    let mut people: Vec<_> = snapshot.context.faces.iter().enumerate().collect();
    people.sort_by(|a, b| a.1.bbox[0].total_cmp(&b.1.bbox[0]));
    ensure!(
        people.len() == 2,
        "双人图需要恰好两张人脸，实际 {}",
        people.len()
    );
    let ids = [people[0].0, people[1].0];
    let mut selected = |index: usize| -> Result<RgbaImage> {
        let mut r = recipe(100.);
        r.params.active_face = index as f32;
        Ok(region(&qa::preview(s, &r, EDGE)?, rect))
    };
    let left = selected(ids[0])?;
    let right = selected(ids[1])?;
    let (off, full) = (region(base, rect), region(on, rect));
    qa::record(
        out,
        "face_mole.selection",
        "双人合照仅选左脸时右脸目标不变，选右脸恢复祛痣",
        off != full && left == off && right == full,
        json!({"ids":ids,"target":rect,"left_peak":max_error(&off,&left),"right_error":max_error(&full,&right)}),
    )
}

fn variations(out: &Path, s: &mut Session, base: &RgbaImage, on: &RgbaImage) -> Result<()> {
    for (key, value, expected) in [
        ("boundary", 0.5, base),
        ("above", 0.501, on),
        ("one", 1., on),
    ] {
        let actual = qa::preview(s, &recipe(value), EDGE)?;
        qa::record(
            out,
            &format!("face_mole.{key}"),
            "严格大于 0.5 时满档祛痣",
            actual == *expected,
            json!({"value":value,"peak_error":max_error(expected, &actual)}),
        )?;
    }
    for (key, turns, h, v) in [
        ("r90", 1, false, false),
        ("r180", 2, false, false),
        ("r270", 3, false, false),
        ("flip_h", 0, true, false),
        ("flip_v", 0, false, true),
        ("transpose", 1, true, false),
        ("transverse", 3, true, false),
    ] {
        let mut draw = |value| -> Result<RgbaImage> {
            let mut r = recipe(value);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut img = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut img);
            }
            if v {
                imageops::flip_vertical_in_place(&mut img);
            }
            Ok(match turns {
                1 => imageops::rotate270(&img),
                2 => imageops::rotate180(&img),
                3 => imageops::rotate90(&img),
                _ => img,
            })
        };
        let orig = draw(0.)?;
        let edit = draw(100.)?;
        ensure!(
            orig.dimensions() == base.dimensions() && edit.dimensions() == on.dimensions(),
            "画布还原后尺寸变化"
        );
        let (mut xx, mut xy, mut yy) = (0f64, 0f64, 0f64);
        for ((&a, &b), (&c, &d)) in on
            .as_raw()
            .iter()
            .zip(base.as_raw())
            .zip(edit.as_raw().iter().zip(orig.as_raw()))
        {
            let x = f64::from(a) - f64::from(b);
            let y = f64::from(c) - f64::from(d);
            xx += x * x;
            xy += x * y;
            yy += y * y;
        }
        let cos = xy / (xx * yy).sqrt().max(1.);
        let gain = xy / xx.max(1.);
        let peak = max_error(on, &edit);
        qa::record(
            out,
            &format!("face_mole.{key}"),
            "还原画布后，眼下痣的修补位置与幅度保持一致",
            orig == *base && peak <= 1 && cos >= 0.99 && (0.95..=1.05).contains(&gain),
            json!({"base_equal":orig==*base,"cos":cos,"projection":gain,"peak_error":peak}),
        )?;
    }
    let path = out.join("full.png");
    s.export(
        &recipe(100.),
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(&path)?.to_rgba8();
    let reset = qa::preview(s, &recipe(0.), EDGE)?;
    let warm = qa::preview(s, &recipe(100.), EDGE)?;
    qa::record(
        out,
        "face_mole.replay",
        "原尺寸导出与预览一致，热切开关可恢复",
        exported == *on && reset == *base && warm == *on,
        json!({"export_size":exported.dimensions(),"export_peak":max_error(&exported,on),"reset_equal":reset==*base,"warm_equal":warm==*on}),
    )
}

fn inspect(out: &Path, scene: &Scene) -> Result<()> {
    let id = scene.id;
    let path = if id.starts_with("face_mole_") {
        qa::suites().join(format!("face_mole_50/images/{id}.png"))
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let mut s = qa::session(&path)?;
    let unloaded = s.analysis_snapshot().is_none();
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let raw = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let count = s
        .analysis_snapshot()
        .context("首次开启祛痣后无分析结果")?
        .context
        .faces
        .len();
    let (w, h) = base.dimensions();
    ensure!(raw.dimensions() == (w, h), "开关改变预览尺寸");
    let scale = |r: Rect| r.map(|p| (p * w.max(h) + 320) / 640);
    let faces: Vec<_> = scene.faces.iter().copied().map(scale).collect();
    let guards: Vec<_> = scene.guards.iter().copied().map(scale).collect();
    let target = scene.target.map(scale);
    let inside = |[l, t, r, b]: Rect, x, y| x >= l && y >= t && x < r && y < b;
    ensure!(
        faces
            .iter()
            .chain(&guards)
            .chain(&target)
            .all(|&[l, t, r, b]| l < r && r <= w && t < b && b <= h),
        "标注超出画幅"
    );
    let on = if id == "DSC00316" {
        let mut guarded = recipe(100.);
        guarded.params.makeup_protect = 100.;
        let result = qa::preview(&mut s, &guarded, EDGE)?;
        let [l, t, r, b] = scale([241, 166, 257, 182]);
        let (mut painted, mut raw_peak, mut restored_peak) = (0usize, 0u8, 0u8);
        for y in t..b {
            for x in l..r {
                let p = base[(x, y)];
                // Distinguish the red decoration from the skin surrounding it.
                if p[0].saturating_sub(p[1]) < 100 {
                    continue;
                }
                painted += 1;
                for c in 0..3 {
                    raw_peak = raw_peak.max(raw[(x, y)][c].abs_diff(p[c]));
                    restored_peak = restored_peak.max(result[(x, y)][c].abs_diff(p[c]));
                }
            }
        }
        qa::record(
            out,
            "face_mole.makeup",
            "护妆开启后额头红色妆点恢复原像素",
            painted > 0 && restored_peak == 0,
            json!({"painted":painted,"raw_peak":raw_peak,"protected_peak":restored_peak}),
        )?;
        region(&raw, faces[0]).save(out.join("opera_unprotected.png"))?;
        result
    } else {
        raw
    };
    let (mut alpha, mut outside, mut peak, mut active, mut total) = (0u8, 0u8, 0u8, 0u32, 0u32);
    let mut protected = vec![0u8; guards.len()];
    let mut guard_points = vec![[0u32; 2]; guards.len()];
    let (mut min_before, mut min_after, mut dy) = (255f64, 255f64, 0f64);
    let y8 = |p: &image::Rgba<u8>| {
        0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
    };
    for (x, y, p) in base.enumerate_pixels() {
        let q = &on[(x, y)];
        alpha = alpha.max(q[3].abs_diff(p[3]));
        let d = (0..3).map(|k| p[k].abs_diff(q[k])).max().unwrap();
        total += u32::from(d >= 3);
        if target.is_some_and(|r| inside(r, x, y)) {
            peak = peak.max(d);
            active += u32::from(d >= 3);
            min_before = min_before.min(y8(p));
            min_after = min_after.min(y8(q));
            dy += y8(q) - y8(p);
        }
        if d == 0 {
            continue;
        }
        if !faces.iter().any(|&r| inside(r, x, y)) {
            outside = outside.max(d);
        }
        for (i, &r) in guards.iter().enumerate() {
            if inside(r, x, y) && d > protected[i] {
                protected[i] = d;
                guard_points[i] = [x, y];
            }
        }
    }
    let area: u32 = faces.iter().map(|[l, t, r, b]| (r - l) * (b - t)).sum();
    let rate = 100. * f64::from(total) / f64::from(area);
    // The upper outer-eye spot lost its dark core when only two points
    // along the eyeliner were checked. Retain at least 80% of its original
    // 60-code recovery; counting changes around the rim misses this defect.
    let min_lift = if id == "face_mole_04" { 48. } else { 3. };
    let hit = if target.is_some() {
        active > 0 && peak >= 5 && dy > 0. && min_after - min_before >= min_lift
    } else {
        rate <= 1.5
    };
    qa::record(
        out,
        &format!("face_mole.{id}.effect"),
        "首次祛痣减淡目标暗点，负例检查脸内可见变化率",
        count >= faces.len() && hit,
        json!({"faces":count,"dimensions":[w,h],"target":target,"ge3_target":active,"target_peak":peak,
            "min_y":target.map(|_|[min_before,min_after]),"sum_dy":dy,"ge3_image":total,"ge3_face_pct":rate,"first_edit_without_preload":unloaded}),
    )?;
    qa::record(
        out,
        &format!("face_mole.{id}.guard"),
        "五官、妆饰、脸外与透明度保护",
        alpha == 0 && outside == 0 && protected.iter().all(|&p| p == 0),
        json!({"faces":faces,"guards":guards,"protected":protected,"points":guard_points,"outside":outside,"alpha":alpha}),
    )?;
    // Track the wider annotation including surrounding skin separately from
    // the exact lip and pigment checks above. Keep single-code drift visible.
    let neighborhood = match id {
        "DSC00316" => Some([241, 166, 257, 182]),
        "DSC09132" => Some([283, 124, 296, 133]),
        _ => None,
    };
    if let Some(rect) = neighborhood.map(scale) {
        let (a, b) = (region(&base, rect), region(&on, rect));
        let drift = max_error(&a, &b);
        let changed = a.pixels().zip(b.pixels()).filter(|(p, q)| p != q).count();
        qa::record(
            out,
            &format!("face_mole.{id}.nearby"),
            "含周围皮肤的完整标注框没有超过一级的变化",
            drift <= 1,
            json!({"rect":rect,"peak":drift,"changed":changed}),
        )?;
    }
    let [l, t, r, b] = *faces.last().unwrap();
    let width = r - l;
    RgbImage::from_fn(3 * width, b - t, |x, y| {
        let pos = (l + x % width, t + y);
        Rgb([0, 1, 2].map(|c| match x / width {
            0 => base[pos][c],
            1 => on[pos][c],
            _ => base[pos][c].abs_diff(on[pos][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_off_on_x8.png")))?;
    if id == "face_mole_02" {
        variations(out, &mut s, &base, &on)?;
    } else if id == "383A0158" {
        selection(out, &mut s, &base, &on, target.context("缺少右脸标注")?)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn face_mole() -> Result<()> {
    qa::run("face_mole", |out| {
        for scene in SCENES {
            inspect(out, scene).with_context(|| format!("祛痣 {}", scene.id))?;
        }
        Ok(())
    })
}
