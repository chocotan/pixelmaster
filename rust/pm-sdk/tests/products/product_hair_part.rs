//! Hair part filling. Regions are hand-marked at a 640 px long edge on the
//! unedited frame. All measurements use the SDK's original preview bytes.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1280;

struct Scene {
    id: &'static str,
    crown: Rect,
    part: Option<Rect>,
    protected: &'static [Rect],
}

const SCENES: &[Scene] = &[
    Scene {
        id: "hair_part_06",
        crown: [24, 0, 490, 336],
        part: Some([242, 46, 284, 246]),
        protected: &[[196, 334, 324, 374], [142, 386, 369, 468], [12, 0, 99, 77]],
    },
    Scene {
        id: "hair_part_07",
        crown: [58, 0, 588, 465],
        part: Some([283, 96, 354, 350]),
        protected: &[[264, 472, 376, 497], [205, 503, 433, 547], [1, 11, 55, 170]],
    },
    Scene {
        id: "hair_part_35",
        crown: [0, 0, 512, 485],
        part: Some([174, 88, 333, 339]),
        protected: &[
            [189, 512, 332, 546],
            [147, 550, 374, 616],
            [0, 470, 60, 612],
        ],
    },
    Scene {
        id: "hair_part_01",
        crown: [65, 0, 450, 264],
        part: Some([246, 48, 266, 189]),
        protected: &[[201, 229, 310, 279], [133, 291, 385, 465], [0, 0, 54, 255]],
    },
    Scene {
        id: "hair_part_02",
        crown: [20, 0, 622, 500],
        part: Some([294, 119, 337, 408]),
        protected: &[[251, 507, 374, 550], [182, 555, 456, 621], [0, 0, 87, 104]],
    },
    Scene {
        id: "20250614_0034",
        crown: [218, 49, 396, 123],
        part: Some([305, 67, 316, 97]),
        protected: &[
            [297, 106, 329, 124],
            [275, 132, 349, 212],
            [0, 240, 635, 371],
        ],
    },
    Scene {
        id: "20250614_0218",
        crown: [141, 120, 273, 184],
        part: Some([207, 139, 218, 163]),
        protected: &[
            [195, 171, 222, 188],
            [183, 201, 230, 258],
            [98, 313, 328, 450],
        ],
    },
    Scene {
        id: "383A0158",
        crown: [72, 109, 321, 169],
        part: Some([103, 134, 127, 153]),
        protected: &[
            [110, 173, 146, 211],
            [248, 163, 289, 202],
            [150, 224, 301, 453],
        ],
    },
    Scene {
        id: "20250614_0056",
        crown: [270, 52, 410, 150],
        part: None,
        protected: &[
            [293, 132, 343, 187],
            [299, 214, 319, 251],
            [0, 259, 633, 422],
        ],
    },
    Scene {
        id: "DSC08947",
        crown: [105, 101, 240, 189],
        part: None,
        protected: &[
            [142, 188, 205, 234],
            [228, 181, 260, 232],
            [115, 250, 239, 382],
        ],
    },
    Scene {
        id: "DSC09589",
        crown: [152, 60, 306, 149],
        part: None,
        protected: &[
            [189, 147, 229, 184],
            [178, 201, 277, 287],
            [111, 110, 158, 186],
        ],
    },
    Scene {
        id: "DSC08964",
        crown: [183, 104, 336, 177],
        part: None,
        protected: &[
            [199, 131, 210, 144],
            [276, 128, 291, 140],
            [291, 124, 302, 131],
            [217, 148, 246, 170],
            [303, 150, 326, 165],
        ],
    },
    Scene {
        id: "hair_part_41",
        crown: [0, 0, 640, 640],
        part: None,
        protected: &[[0, 0, 640, 640]],
    },
];

fn recipe(strength: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_hair_part = strength;
    r
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    x >= l && x < r && y >= t && y < b
}

fn compare(base: &RgbaImage, a: &RgbaImage, b: &RgbaImage) -> (f64, f64, u8) {
    let (mut aa, mut bb, mut ab, mut peak) = (0f64, 0f64, 0f64, 0);
    for ((&p, &q), &r) in base.iter().zip(a.iter()).zip(b.iter()) {
        let x = f64::from(q) - f64::from(p);
        let y = f64::from(r) - f64::from(p);
        aa += x * x;
        bb += y * y;
        ab += x * y;
        peak = peak.max(q.abs_diff(r));
    }
    (ab / (aa * bb).sqrt().max(1.), ab / aa.max(1.), peak)
}

fn variants(out: &Path, session: &mut Session, base: &RgbaImage, on: &RgbaImage) -> Result<()> {
    for value in [25., 50., 75.] {
        let image = qa::preview(session, &recipe(value), EDGE)?;
        let (cos, gain, _) = compare(base, on, &image);
        qa::record(
            out,
            &format!("hair_part.slider.{value}"),
            "发缝随强度连续收窄",
            cos >= 0.98 && (gain - f64::from(value) * 0.01).abs() < 0.05,
            json!({"cos":cos,"gain":gain}),
        )?;
    }
    for (name, turns, flip_h, flip_v) in [
        ("r90", 1, false, false),
        ("r180", 2, false, false),
        ("r270", 3, false, false),
        ("mirror", 0, true, false),
        ("flip_v", 0, false, true),
        ("transpose", 1, true, false),
        ("transverse", 3, true, false),
    ] {
        let mut draw = |value| -> Result<RgbaImage> {
            let mut r = recipe(value);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = flip_h;
            r.params.crop.flip_v = flip_v;
            let mut img = qa::preview(session, &r, EDGE)?;
            if flip_h {
                imageops::flip_horizontal_in_place(&mut img);
            }
            if flip_v {
                imageops::flip_vertical_in_place(&mut img);
            }
            let img = match turns {
                1 => imageops::rotate270(&img),
                2 => imageops::rotate180(&img),
                3 => imageops::rotate90(&img),
                _ => img,
            };
            ensure!(img.dimensions() == base.dimensions(), "还原画布后尺寸变化");
            Ok(img)
        };
        let orig = draw(0.)?;
        let edit = draw(100.)?;
        let (cos, gain, peak) = compare(base, on, &edit);
        qa::record(
            out,
            &format!("hair_part.{name}"),
            "旋转或镜像还原后发缝位置、幅度及底图保持一致",
            orig == *base && cos >= 0.99 && (gain - 1.).abs() <= 0.05 && peak <= 1,
            json!({"base_equal":orig==*base,"cos":cos,"gain":gain,"peak":peak}),
        )?;
    }
    let path = out.join("export.png");
    session.export(
        &recipe(100.),
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(path)?.to_rgba8();
    let reset = qa::preview(session, &recipe(0.), EDGE)?;
    let again = qa::preview(session, &recipe(100.), EDGE)?;
    qa::record(
        out,
        "hair_part.replay",
        "原尺寸预览与导出相同，归零和再次开启可复现",
        exported == *on && reset == *base && again == *on,
        json!({"export":exported==*on,"reset":reset==*base,"again":again==*on}),
    )
}

fn inspect(out: &Path, scene: &Scene) -> Result<()> {
    let id = scene.id;
    let path = if id.starts_with("hair_part_") {
        qa::suites().join(format!("hair_part_50/images/{id}.png"))
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let mut s = qa::session(&path)?;
    if id == "hair_part_01" {
        // The two endpoints are indistinguishable after 8-bit rounding.
        // Ask the SDK for its actual first-edit analysis request instead.
        let at = s
            .prepare_render_analysis_job(&recipe(0.1), false)?
            .is_some();
        let above = s
            .prepare_render_analysis_job(&recipe(0.1001), false)?
            .is_some();
        qa::record(
            out,
            "hair_part.threshold",
            "发缝强度 0.1% 仍关闭，越过边界才需要分析",
            !at && above && s.analysis_snapshot().is_none(),
            json!({"boundary_requested":at,"above_requested":above,"installed":s.analysis_snapshot().is_some()}),
        )?;
    }
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let cold = s.analysis_snapshot().is_none();
    let on = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s.analysis_snapshot().context("发缝首次编辑后无分析结果")?;
    let faces = &analysis.context.faces;
    let (w, h) = base.dimensions();
    let owners = faces
        .iter()
        .filter(|face| face.landmarks_194.as_ref().is_some_and(|p| p.len() == 194))
        .count();
    ensure!(base.dimensions() == on.dimensions(), "强度改变预览尺寸");
    let scale = |rect: Rect| rect.map(|p| (p * w.max(h) + 320) / 640);
    let crown = scale(scene.crown);
    let part = scene.part.map(scale);
    let protected: Vec<_> = scene.protected.iter().copied().map(scale).collect();
    for [l, t, r, b] in protected.iter().chain(&part).chain([&crown]) {
        ensure!(l < r && *r <= w && t < b && *b <= h, "发缝标注超出画幅");
    }
    let (mut outside, mut alpha, mut peak, mut active, mut hit) = (0, 0, 0, 0u32, 0u32);
    let mut guards = vec![0u8; protected.len()];
    let mut dy = 0f64;
    let mut worst = [0u32; 2];
    for (x, y, p) in base.enumerate_pixels() {
        let q = &on[(x, y)];
        alpha = alpha.max(p[3].abs_diff(q[3]));
        let d = (0..3).map(|c| p[c].abs_diff(q[c])).max().unwrap();
        if d == 0 {
            continue;
        }
        if !inside(crown, x, y) && d > outside {
            outside = d;
            worst = [x, y];
        }
        active += u32::from(d >= 3);
        if part.is_some_and(|rect| inside(rect, x, y)) {
            hit += u32::from(d >= 3);
            peak = peak.max(d);
            for (c, weight) in [0.299, 0.587, 0.114].into_iter().enumerate() {
                dy += weight * (f64::from(q[c]) - f64::from(p[c]));
            }
        }
        for (i, rect) in protected.iter().enumerate() {
            if inside(*rect, x, y) {
                guards[i] = guards[i].max(d);
            }
        }
    }
    let [l, t, r, b] = crown;
    if id == "hair_part_06" {
        let [x0, y0, x1, y1] = part.context("缺少纵幅发缝标注")?;
        let profile: Vec<f64> = (y0..y1)
            .map(|y| {
                let sum: f64 = (x0..x1)
                    .map(|x| {
                        let p = base[(x, y)];
                        let q = on[(x, y)];
                        (0..3)
                            .map(|c| f64::from(p[c]) - f64::from(q[c]))
                            .sum::<f64>()
                            / 3.
                    })
                    .sum();
                sum / f64::from(x1 - x0)
            })
            .collect();
        let (row, jump) = profile
            .windows(2)
            .enumerate()
            .map(|(i, p)| (i, (p[1] - p[0]).abs()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .context("发缝行数不足")?;
        let top = &profile[..profile.len() / 4];
        let upper = top.iter().sum::<f64>() / top.len() as f64;
        qa::record(
            out,
            "hair_part.crown",
            "纵向宽发缝上段有响应且无横向截断",
            upper > 1. && jump <= 8.,
            json!({"upper_mean":upper,"max_row_step":jump,"y":y0 + row as u32 + 1,"target":part}),
        )?;
    }
    let rate = f64::from(active) * 100. / f64::from((r - l) * (b - t));
    let effect = match part {
        Some([x, y, u, v]) => {
            let area = (u - x) * (v - y);
            owners > 0 && hit >= 20 && hit * 10 >= area && dy < -f64::from(area) && peak >= 8
        }
        None if id == "hair_part_41" => owners == 0 && active == 0,
        None => owners > 0 && rate <= 1.5,
    };
    qa::record(
        out,
        &format!("hair_part.{id}.effect"),
        "发缝明亮头皮变暗，负例可见变化受限",
        effect,
        json!({"cold":cold,"faces":faces.len(),"lm194":owners,"part":part,"target_ge3":hit,"peak":peak,"sum_dy":dy,
            "ge3":active,"ge3_crown_pct":rate,"crown":crown}),
    )?;
    qa::record(
        out,
        &format!("hair_part.{id}.guard"),
        "额头、五官、饰物、头顶以外及透明度保护",
        alpha == 0 && outside <= 1 && guards.iter().all(|&d| d == 0),
        json!({"outside":outside,"worst":worst,"protected":protected,"peaks":guards,"alpha":alpha}),
    )?;
    let width = r - l;
    RgbImage::from_fn(3 * width, b - t, |x, y| {
        let pos = (x % width + l, y + t);
        Rgb([0, 1, 2].map(|c| match x / width {
            0 => base[pos][c],
            1 => on[pos][c],
            _ => base[pos][c].abs_diff(on[pos][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_off_on_x8.png")))?;
    RgbImage::from_fn(w, h, |x, y| {
        Rgb([0, 1, 2].map(|c| base[(x, y)][c].abs_diff(on[(x, y)][c]).saturating_mul(8)))
    })
    .save(out.join(format!("{id}_full_x8.png")))?;
    if id == "383A0158" {
        ensure!(faces.len() == 2, "实拍合影须识别两张脸");
        let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
        let [x, y, u, v] = part.context("缺少左侧发缝标注")?;
        let crop = |img: &RgbaImage| imageops::crop_imm(img, x, y, u - x, v - y).to_image();
        let mut draw = |face: usize| -> Result<RgbaImage> {
            let mut r = recipe(100.);
            r.params.active_face = face as f32;
            Ok(crop(&qa::preview(&mut s, &r, EDGE)?))
        };
        let a = draw(left)?;
        let b = draw(1 - left)?;
        qa::record(
            out,
            "hair_part.selection",
            "双人图仅选右脸时左侧发缝原样保留",
            a != b && a == crop(&on) && b == crop(&base),
            json!({"left":left,"selected":a==crop(&on),"excluded":b==crop(&base)}),
        )?;
    }
    if id == "hair_part_01" {
        variants(out, &mut s, &base, &on)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_part() -> Result<()> {
    qa::run("hair_part", |out| {
        for scene in SCENES {
            inspect(out, scene).with_context(|| format!("发缝填充 {}", scene.id))?;
        }
        Ok(())
    })
}
