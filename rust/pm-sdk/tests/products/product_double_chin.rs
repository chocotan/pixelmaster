//! Real SDK previews for the two decoupled chin stages. Landmarks are detected
//! on first edit. Guard boxes were drawn on the unedited portraits at width 450.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::FineSemantic;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1280;

struct Scene {
    id: &'static str,
    edit: Rect,
    chin: Rect,
    lips: Rect,
    occluder: Rect,
    negative: bool,
}

const SCENES: &[Scene] = &[
    Scene {
        id: "double_chin_01",
        edit: [114, 202, 340, 384],
        chin: [202, 270, 248, 290],
        lips: [199, 244, 252, 260],
        occluder: [140, 338, 160, 360],
        negative: false,
    },
    Scene {
        id: "double_chin_02",
        edit: [70, 200, 390, 510],
        chin: [213, 365, 250, 385],
        lips: [197, 330, 247, 350],
        occluder: [89, 190, 105, 222],
        negative: false,
    },
    Scene {
        id: "double_chin_41",
        edit: [80, 200, 370, 465],
        chin: [208, 322, 242, 340],
        lips: [199, 295, 245, 310],
        occluder: [164, 112, 265, 135],
        negative: true,
    },
    Scene {
        id: "double_chin_45",
        edit: [80, 190, 370, 410],
        chin: [204, 295, 241, 311],
        lips: [196, 263, 255, 278],
        occluder: [144, 370, 164, 399],
        negative: true,
    },
    Scene {
        id: "DSC00476",
        edit: [138, 181, 370, 414],
        chin: [222, 298, 254, 311],
        lips: [222, 274, 264, 290],
        // The left edge of the raised palm slopes down and right across
        // the cheek. Check its interior here and its silhouette below.
        occluder: [354, 222, 383, 282],
        negative: false,
    },
    Scene {
        id: "DSC08947",
        edit: [130, 180, 261, 310],
        chin: [190, 248, 201, 253],
        lips: [185, 235, 207, 243],
        occluder: [225, 259, 248, 288],
        negative: false,
    },
];

fn recipe(master: f32, fold: f32, shadow: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_double_chin = master;
    r.params.retouch_double_chin_fold = fold;
    r.params.retouch_double_chin_shadow = shadow;
    r
}

fn similarity(a: &RgbaImage, b: &RgbaImage, c: &RgbaImage, d: &RgbaImage) -> (f64, f64, u16) {
    let (mut xx, mut yy, mut xy, mut peak) = (0.0_f64, 0.0_f64, 0.0_f64, 0u16);
    for ((&p, &q), (&r, &s)) in a
        .as_raw()
        .iter()
        .zip(b.as_raw())
        .zip(c.as_raw().iter().zip(d.as_raw()))
    {
        let x = f64::from(q) - f64::from(p);
        let y = f64::from(s) - f64::from(r);
        xx += x * x;
        yy += y * y;
        xy += x * y;
        peak = peak.max((x - y).abs() as u16);
    }
    (
        (yy / xx.max(1.)).sqrt(),
        xy / (xx * yy).sqrt().max(1.),
        peak,
    )
}

fn controls(out: &Path, s: &mut Session, base: &RgbaImage, both: &RgbaImage) -> Result<()> {
    let zero = qa::preview(s, &recipe(100., 0., 0.), EDGE)?;
    let half = qa::preview(s, &recipe(50., 100., 100.), EDGE)?;
    let child = qa::preview(s, &recipe(100., 50., 50.), EDGE)?;
    let (gain, cos, _) = similarity(base, both, base, &half);
    qa::record(
        out,
        "double_chin.controls",
        "主子项相乘，双子项归零无效应",
        zero == *base && half == child && (0.35..=0.65).contains(&gain) && cos > 0.85,
        json!({"zero":zero==*base,"equal_products":half==child,"half_ratio":gain,"cos":cos}),
    )?;

    for (name, turns, h, v) in [
        ("rotate", 1, false, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
    ] {
        let mut render = |weight| -> Result<RgbaImage> {
            let mut r = recipe(weight, 100., 100.);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let im = qa::preview(s, &r, EDGE)?;
            Ok(if h {
                imageops::flip_horizontal(&im)
            } else if v {
                imageops::flip_vertical(&im)
            } else {
                imageops::rotate270(&im)
            })
        };
        let neutral = render(0.)?;
        let edited = render(100.)?;
        ensure!(
            neutral.dimensions() == base.dimensions() && edited.dimensions() == base.dimensions(),
            "还原画幅失败"
        );
        let (ratio, cos, peak) = similarity(base, both, &neutral, &edited);
        qa::record(
            out,
            &format!("double_chin.{name}"),
            "旋转或镜像复原后，变化位置、方向及幅度对齐",
            neutral == *base && (0.95..=1.05).contains(&ratio) && cos >= 0.99,
            json!({"base_equal":neutral==*base,"effect_ratio":ratio,"cos":cos,"peak_error":peak}),
        )?;
    }

    // Isolate the incremental shadow over the same jawline setting on each
    // side of the front-view attenuation threshold.
    let mut jaw = |j, shadow| {
        let mut r = recipe(100., 100., shadow);
        r.params.retouch_jawline = j;
        qa::preview(s, &r, EDGE)
    };
    let (a, b, c, d) = (
        jaw(29., 0.)?,
        jaw(29., 100.)?,
        jaw(31., 0.)?,
        jaw(31., 100.)?,
    );
    let (ratio, cos, _) = similarity(&a, &b, &c, &d);
    qa::record(
        out,
        "double_chin.jawline",
        "正脸下颌线增强跨过 30% 时阴影相应减弱",
        (0.54..=0.66).contains(&ratio) && cos >= 0.97,
        json!({"shadow_ratio_31_over_29":ratio,"cos":cos}),
    )?;

    let path = out.join("export.png");
    s.export(
        &recipe(100., 100., 100.),
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(path)?.to_rgba8();
    let reset = qa::preview(s, &recipe(0., 100., 100.), EDGE)?;
    qa::record(
        out,
        "double_chin.export",
        "原尺寸预览与 PNG 完全一致，主项归零恢复原图",
        exported == *both && reset == *base,
        json!({"export_equal":exported==*both,"reset_equal":reset==*base}),
    )
}

fn scene(out: &Path, sample: &Scene) -> Result<()> {
    let id = sample.id;
    let path = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("double_chin_50/images/{id}.png"))
    };
    let mut s = qa::session(&path)?;
    let base = qa::preview(&mut s, &recipe(0., 100., 100.), EDGE)?;
    let fold = qa::preview(&mut s, &recipe(100., 100., 0.), EDGE)?;
    let shadow = qa::preview(&mut s, &recipe(100., 0., 100.), EDGE)?;
    let both = qa::preview(&mut s, &recipe(100., 100., 100.), EDGE)?;
    let dim = base.dimensions();
    let analysis = s
        .analysis_snapshot()
        .context("未获得首次编辑所需的人脸分析")?;
    let aligned = analysis
        .context
        .faces
        .iter()
        .any(|f| f.landmarks_194.as_ref().is_some_and(|x| x.len() == 194));
    let scale = |rect: Rect| rect.map(|x| (x * dim.0 + 225) / 450);
    let [l, t, r, b] = scale(sample.edit);
    let guards = [sample.chin, sample.lips, sample.occluder].map(scale);
    ensure!(
        r <= dim.0 && b <= dim.1 && guards.iter().all(|g| g[2] <= dim.0 && g[3] <= dim.1),
        "标注超出画幅"
    );
    if id == "DSC00476" {
        let mut hand_pixels = 0;
        let mut edits = 0;
        for (x, y, p) in base.enumerate_pixels() {
            let px = x * analysis.proxy_width / dim.0;
            let py = y * analysis.proxy_height / dim.1;
            let hand = analysis.fine_masks.iter().flatten().any(|m| {
                m.sample(px, py, FineSemantic::LeftHand).max(m.sample(
                    px,
                    py,
                    FineSemantic::RightHand,
                )) >= 77
            });
            if hand {
                hand_pixels += 1;
                edits += u32::from([&fold, &shadow, &both].iter().any(|im| im[(x, y)] != *p));
            }
        }
        qa::record(
            out,
            "double_chin.hand",
            "所有检出的手部在三种配方下均无改动",
            hand_pixels > 0 && edits == 0,
            json!({"hand_pixels": hand_pixels, "changed": edits}),
        )?;
    }
    for (name, img) in [("fold", &fold), ("shadow", &shadow), ("both", &both)] {
        ensure!(dim == img.dimensions(), "主子项改变了画幅");
        let (mut peak, mut spill, mut alpha, mut guard) = (0u8, 0u8, 0u8, [0u8; 3]);
        let mut spill_box = [dim.0, dim.1, 0, 0];
        let mut spill_count = 0;
        let (mut bright, mut dark, mut ge3, mut net) = (0u32, 0u32, 0u32, 0i64);
        for (x, y, p) in img.enumerate_pixels() {
            let a = base[(x, y)];
            alpha = alpha.max(p[3].abs_diff(a[3]));
            let delta = [0, 1, 2].map(|c| i32::from(p[c]) - i32::from(a[c]));
            let m = delta.iter().map(|d| d.unsigned_abs() as u8).max().unwrap();
            if m == 0 {
                continue;
            }
            for (i, &[x0, y0, x1, y1]) in guards.iter().enumerate() {
                if x >= x0 && x < x1 && y >= y0 && y < y1 {
                    guard[i] = guard[i].max(m);
                }
            }
            if x < l || x >= r || y < t || y >= b {
                spill = spill.max(m);
                spill_count += 1;
                spill_box[0] = spill_box[0].min(x);
                spill_box[1] = spill_box[1].min(y);
                spill_box[2] = spill_box[2].max(x + 1);
                spill_box[3] = spill_box[3].max(y + 1);
                continue;
            }
            peak = peak.max(m);
            let dy = 2126 * delta[0] + 7152 * delta[1] + 722 * delta[2];
            bright += u32::from(dy >= 30000);
            dark += u32::from(dy <= -30000);
            ge3 += u32::from(m >= 3);
            net += i64::from(dy);
        }
        let rate = ge3 as f64 * 100. / f64::from(dim.0 * dim.1);
        let effect = if sample.negative {
            rate <= 1.5
        } else {
            ge3 >= 20 && (name != "shadow" || (net < 0 && dark > bright))
        };
        qa::record(
            out,
            &format!("double_chin.{id}.{name}"),
            "祛除、独立阴影与叠加实效，检查阴影方向或硬负例",
            aligned && effect,
            json!({"size":dim,"aligned":aligned,"roi":[l,t,r,b],"negative":sample.negative,"peak":peak,"ge3_px":ge3,"ge3_pct":rate,"dark_ge3":dark,"bright_ge3":bright,"sum_dY":net as f64/10000.}),
        )?;
        qa::record(
            out,
            &format!("double_chin.{id}.{name}.guard"),
            "正面下巴、嘴唇、遮挡物、区域外与透明度无变化",
            aligned && guard == [0; 3] && spill == 0 && alpha == 0,
            json!({"guards":guards,"guard_peak":guard,"spill":spill,"spill_px":spill_count,
                   "spill_box":(spill_count>0).then_some(spill_box),"alpha":alpha}),
        )?;
    }
    let w = r - l;
    RgbImage::from_fn(w * 5, b - t, |x, y| {
        let at = (l + x % w, t + y);
        let img = [&base, &fold, &shadow, &both, &both][(x / w) as usize];
        Rgb([0, 1, 2].map(|c| {
            if x >= 4 * w {
                img[at][c].abs_diff(base[at][c]).saturating_mul(8)
            } else {
                img[at][c]
            }
        }))
    })
    .save(out.join(format!("{id}_base_fold_shadow_both_x8.png")))?;
    if id == "double_chin_01" {
        controls(out, &mut s, &base, &both)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn double_chin() -> Result<()> {
    qa::run("double_chin", |out| {
        for sample in SCENES {
            scene(out, sample).with_context(|| format!("祛双下巴 {}", sample.id))?;
        }
        Ok(())
    })
}
