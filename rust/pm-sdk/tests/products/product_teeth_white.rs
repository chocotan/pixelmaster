//! Tooth whitening, its two modifiers and protected regions on real portraits.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

// Hand-marked, half-open rectangles on an unedited preview, independent of parsing.
struct Scene {
    id: &'static str,
    mouth: Rect,
    enamel: Rect,
    lip: Rect,
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

// CIE Lab L* and b* from the original sRGB samples, with D65 reference white.
fn light_yellow(pixel: &Rgba<u8>) -> [f64; 2] {
    let [r, g, b] = [0, 1, 2].map(|i| {
        let v = f64::from(pixel[i]) / 255.;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let f = |v: f64| {
        if v > 216. / 24389. {
            v.cbrt()
        } else {
            (24389. / 27. * v + 16.) / 116.
        }
    };
    let y = f(0.2126729 * r + 0.7151522 * g + 0.072175 * b);
    let z = f((0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883);
    [116. * y - 16., 200. * (y - z)]
}

#[derive(Default)]
struct Response {
    outside: usize,
    outside_peak: u8,
    alpha: usize,
    lip_peak: u8,
    changed: usize,
    new_over_250: usize,
    dl: f64,
    db: f64,
}

fn measure(base: &RgbaImage, on: &RgbaImage, scene: &Scene) -> Result<Response> {
    ensure!(on.dimensions() == base.dimensions(), "preview size changed");
    let mut m = Response::default();
    for (i, (a, b)) in base.pixels().zip(on.pixels()).enumerate() {
        if a == b {
            continue;
        }
        m.alpha += usize::from(a[3] != b[3]);
        let peak = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
        let (x, y) = (i as u32 % base.width(), i as u32 / base.width());
        if !contains(scene.mouth, x, y) {
            m.outside += 1;
            m.outside_peak = m.outside_peak.max(peak);
            continue;
        }
        if contains(scene.lip, x, y) {
            m.lip_peak = m.lip_peak.max(peak);
        }
        if contains(scene.enamel, x, y) {
            m.changed += usize::from(peak >= 3);
            let (p, q) = (light_yellow(a), light_yellow(b));
            m.dl += q[0] - p[0];
            m.db += q[1] - p[1];
            let y = |p: &Rgba<u8>| {
                299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2])
            };
            m.new_over_250 += usize::from(y(a) <= 250_000 && y(b) > 250_000);
        }
    }
    let [l, t, r, b] = scene.enamel;
    let count = f64::from((r - l) * (b - t));
    m.dl /= count;
    m.db /= count;
    Ok(m)
}

fn render(out: &Path, scene: Scene) -> Result<()> {
    let id = scene.id;
    let path = qa::photo(&format!("{id}.jpg"))?;
    let mut s = qa::session(&path)?;
    // No explicit analyze call. First edit must request teeth automatically.
    let base = qa::preview(&mut s, &Recipe::default(), 1500)?;
    let [l, t, r, b] = scene.mouth;
    ensure!(
        r <= base.width() && b <= base.height(),
        "invalid mouth window for {id}"
    );
    let mut modes = vec![("full", "牙齿美白 100", [100., 70., 70.])];
    if id == "DSC07526" {
        modes.splice(
            0..0,
            [
                ("low", "牙齿美白 25", [25., 70., 70.]),
                ("half", "牙齿美白 50", [50., 70., 70.]),
            ],
        );
        modes.extend([
            ("bright", "单独明度", [100., 100., 0.]),
            ("desat", "单独祛黄", [100., 0., 100.]),
            ("disabled", "子项全关", [100., 0., 0.]),
            ("reset", "主项归零", [0., 100., 100.]),
        ]);
    } else if id == "DSC09589" {
        modes.push(("max", "明度和祛黄全开", [100., 100., 100.]));
    }
    let (w, h) = (r - l, b - t);
    let mut board = RgbImage::new(w * 3, h * modes.len() as u32);
    let mut previous = [0., 0.];
    let mut bright = None;
    for (i, (key, label, levels)) in modes.into_iter().enumerate() {
        let mut recipe = Recipe::default();
        let [amount, brightness, desaturation] = levels;
        recipe.params.teeth_white = amount;
        if !matches!(key, "low" | "half" | "full") {
            recipe.params.teeth_brightness = brightness;
            recipe.params.teeth_desaturation = desaturation;
        }
        let on = qa::preview(&mut s, &recipe, 1500)?;
        if i == 0 {
            let analysis = s.analysis_snapshot().context("首次牙齿编辑未取得分析")?;
            ensure!(
                !analysis.context.faces.is_empty() && analysis.bank().is_some(),
                "{id} 无人脸或牙齿语义图"
            );
        }
        if id == "DSC09209" {
            // Only the left subject is showing teeth. Resolve the actual face order.
            let analysis = s.analysis_snapshot().context("缺少双人分析")?;
            ensure!(analysis.context.faces.len() == 2, "双人样片未检出两张脸");
            for (index, face) in analysis.context.faces.iter().enumerate() {
                let left = face.bbox[0] < analysis.source_width as f32 * 0.5;
                recipe.params.active_face = index as f32;
                let single = qa::preview(&mut s, &recipe, 1500)?;
                let expected = if left { &on } else { &base };
                qa::record(
                    out,
                    &format!("{id}.face{index}"),
                    "只处理选中且露齿的人脸",
                    &single == expected && on != base,
                    json!({"left":left,"face_index":index,"unexpected_pixels":single.pixels().zip(expected.pixels()).filter(|(a,b)|a!=b).count()}),
                )?;
            }
        }
        let m = measure(&base, &on, &scene)?;
        let direction = match key {
            "reset" | "disabled" => base == on,
            "bright" => {
                bright = Some([m.dl, m.db]);
                m.dl > 0.
            }
            "desat" => bright.is_some_and(|[dl, db]| m.db < 0. && m.db < db && dl > m.dl),
            _ if id == "DSC00316" => base == on,
            _ if id == "DSC01019" => m.dl > 0. && m.db >= 0.,
            _ => {
                let ok = m.dl > previous[0] && m.db < previous[1];
                previous = [m.dl, m.db];
                ok
            }
        };
        for y in t..b {
            for x in l..r {
                let (a, z) = (base[(x, y)], on[(x, y)]);
                let row = y - t + h * i as u32;
                board[(x - l, row)] = Rgb([a[0], a[1], a[2]]);
                board[(x - l + w, row)] = Rgb([z[0], z[1], z[2]]);
                board[(x - l + 2 * w, row)] =
                    Rgb([0, 1, 2].map(|c| a[c].abs_diff(z[c]).saturating_mul(8)));
            }
        }
        let active = amount > 0. && brightness + desaturation > 0. && id != "DSC00316";
        qa::record(
            out,
            &format!("{id}.{key}"),
            label,
            direction
                && (!active || m.changed > 0)
                && m.alpha == 0
                && m.outside == 0
                && m.lip_peak == 0
                && m.new_over_250 == 0,
            json!({"master_brightness_desaturation":levels,"size":on.dimensions(),"mouth":scene.mouth,
                "enamel":scene.enamel,"lip":scene.lip,"core_changed_ge3":m.changed,"core_new_y_gt250":m.new_over_250,
                "delta_L":m.dl,"delta_b":m.db,"lip_peak":m.lip_peak,"outside":m.outside,
                "outside_peak":m.outside_peak,"alpha_changes":m.alpha,"board":format!("{id}.png"),"row":i,"gain":8}),
        )?;
    }
    board.save(out.join(format!("{id}.png")))?;
    if id == "DSC06456" {
        let (width, height) = image::image_dimensions(path)?;
        let original = qa::preview(&mut s, &Recipe::default(), height)?;
        let native = |r: Rect| r.map(|v| (v * height + 750) / 1500);
        let target = Scene {
            id,
            mouth: native(scene.mouth),
            enamel: native(scene.enamel),
            lip: native(scene.lip),
        };
        let mut recipe = Recipe::default();
        recipe.params.teeth_white = 100.;
        let preview = qa::preview(&mut s, &recipe, height)?;
        let path = out.join(format!("{id}.native.png"));
        let result = s
            .export(
                &recipe,
                ExportOptions {
                    path: path.clone(),
                    format: "png".into(),
                    include_metadata: false,
                    ..Default::default()
                },
            )
            .with_context(|| format!("原尺寸 PNG 导出失败 {}", path.display()))?;
        let png = image::open(&result.out_path)
            .with_context(|| format!("无法读取已导出的 PNG {}", result.out_path))?
            .into_rgba8();
        let applied = measure(&original, &png, &target)?;
        let mismatch = preview
            .pixels()
            .zip(png.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            out,
            &format!("{id}.native"),
            "原尺寸预览与 PNG 一致且仅牙齿提亮",
            png.dimensions() == (width, height)
                && png == preview
                && applied.dl > 0.
                && applied.changed > 0
                && applied.lip_peak == 0
                && applied.alpha == 0
                && applied.outside == 0
                && applied.new_over_250 == 0,
            json!({"size":png.dimensions(),"mismatch":mismatch,"delta_L":applied.dl,
                "core_changed_ge3":applied.changed,"outside":applied.outside,
                "outside_peak":applied.outside_peak,"lip_peak":applied.lip_peak,
                "core_new_y_gt250":applied.new_over_250,"alpha_changes":applied.alpha}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn teeth_white() -> Result<()> {
    qa::run("teeth_white", |out| {
        for scene in [
            Scene {
                id: "DSC07526",
                mouth: [432, 535, 536, 602],
                enamel: [472, 566, 488, 570],
                lip: [472, 577, 494, 581],
            },
            Scene {
                id: "DSC09589",
                mouth: [453, 398, 554, 459],
                enamel: [494, 429, 509, 433],
                lip: [493, 441, 512, 445],
            },
            Scene {
                id: "DSC09209",
                mouth: [585, 381, 700, 451],
                enamel: [629, 414, 648, 419],
                lip: [627, 430, 648, 435],
            },
            Scene {
                id: "DSC01019",
                mouth: [595, 528, 683, 588],
                enamel: [638, 561, 646, 563],
                lip: [636, 567, 643, 569],
            },
            Scene {
                id: "DSC00316",
                mouth: [480, 599, 608, 683],
                enamel: [523, 639, 551, 649],
                lip: [524, 628, 550, 636],
            },
            Scene {
                id: "DSC06456",
                mouth: [378, 505, 468, 565],
                enamel: [425, 534, 431, 537],
                lip: [422, 523, 430, 528],
            },
        ] {
            render(out, scene)?;
        }
        Ok(())
    })
}
