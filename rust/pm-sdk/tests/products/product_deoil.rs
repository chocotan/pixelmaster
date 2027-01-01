//! Face-only de-oiling through the production SDK. Regions were annotated on
//! the source portraits with the long edge at 620. Verify fine edges at full size.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::FineSemantic;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
struct Scene {
    id: &'static str,
    face: Rect,
    highlight: Option<Rect>,
    // Iris cores, lips and the occluder or an additional protected area.
    protected: [Rect; 4],
}

const SCENES: &[Scene] = &[
    Scene {
        id: "face_deoil_01",
        face: [130, 80, 490, 490],
        highlight: Some([286, 155, 331, 196]),
        protected: [
            [245, 250, 259, 261],
            [364, 249, 375, 261],
            [292, 385, 326, 400],
            [245, 209, 261, 216],
        ],
    },
    Scene {
        id: "face_deoil_02",
        face: [65, 37, 449, 515],
        highlight: Some([184, 236, 214, 334]),
        protected: [
            [133, 251, 145, 261],
            [262, 234, 275, 244],
            [182, 399, 220, 413],
            [323, 81, 385, 119],
        ],
    },
    Scene {
        id: "face_deoil_29",
        face: [118, 45, 491, 512],
        highlight: Some([266, 116, 335, 182]),
        protected: [
            [223, 242, 236, 253],
            [374, 240, 386, 252],
            [287, 386, 313, 412],
            [195, 18, 266, 43],
        ],
    },
    Scene {
        id: "face_deoil_41",
        face: [139, 80, 480, 518],
        highlight: None,
        protected: [
            [244, 275, 256, 287],
            [366, 275, 377, 286],
            [289, 422, 332, 434],
            [382, 92, 420, 135],
        ],
    },
    Scene {
        id: "DSC00476",
        face: [137, 80, 357, 316],
        highlight: Some([200, 187, 242, 233]),
        protected: [
            [190, 175, 198, 183],
            [255, 178, 262, 185],
            [212, 255, 236, 263],
            [298, 176, 312, 184],
        ],
    },
    Scene {
        id: "DSC06572",
        face: [140, 134, 265, 249],
        highlight: Some([194, 175, 225, 204]),
        protected: [
            [184, 179, 189, 182],
            [218, 168, 222, 171],
            [211, 211, 217, 214],
            [136, 313, 151, 339],
        ],
    },
    Scene {
        id: "DSC08947",
        face: [124, 130, 231, 255],
        highlight: Some([161, 185, 197, 214]),
        protected: [
            [160, 185, 165, 188],
            [190, 183, 194, 186],
            [175, 217, 186, 221],
            [202, 206, 223, 209],
        ],
    },
    Scene {
        id: "DSC06729",
        face: [138, 176, 296, 332],
        highlight: Some([201, 249, 237, 277]),
        protected: [
            [188, 237, 194, 241],
            [233, 231, 239, 235],
            [213, 282, 223, 286],
            [213, 233, 219, 235],
        ],
    },
];

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.deoil = amount;
    r
}

fn orientation(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    for mirror in [false, true] {
        let mut render = |strength| -> Result<RgbaImage> {
            let mut r = recipe(strength);
            r.params.crop.flip_v = mirror;
            r.params.crop.quarter_turns = u8::from(!mirror);
            let frame = qa::preview(s, &r, 1500)?;
            Ok(if mirror {
                imageops::flip_vertical(&frame)
            } else {
                imageops::rotate270(&frame)
            })
        };
        let neutral = render(0.)?;
        let edited = render(100.)?;
        ensure!(
            neutral.dimensions() == base.dimensions() && edited.dimensions() == base.dimensions(),
            "还原画布方向后图像尺寸不符"
        );
        let (mut norm, mut changed, mut dot, mut peak) = (0., 0., 0., 0u8);
        for ((&a, &b), &c) in base.as_raw().iter().zip(full.as_raw()).zip(edited.as_raw()) {
            let x = f64::from(b) - f64::from(a);
            let y = f64::from(c) - f64::from(a);
            norm += x * x;
            changed += y * y;
            dot += x * y;
            peak = peak.max(b.abs_diff(c));
        }
        let ratio = (changed / norm.max(1.)).sqrt();
        let cosine = dot / (norm * changed).sqrt().max(1.);
        qa::record(
            out,
            if mirror { "deoil.flip" } else { "deoil.rotate" },
            if mirror {
                "上下镜像后去油对齐"
            } else {
                "旋转 90° 后去油对齐"
            },
            neutral == *base && (0.95..=1.05).contains(&ratio) && cosine >= 0.99,
            json!({"base_equal":neutral == *base,"effect_ratio":ratio,"cos":cosine,"peak_delta":peak}),
        )?;
    }
    Ok(())
}

fn scene(out: &Path, a: &Scene) -> Result<()> {
    let id = a.id;
    let file = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("face_deoil_50/images/{id}.png"))
    };
    let mut s = qa::session(&file)?;
    let base = qa::preview(&mut s, &recipe(0.), 1500)?;
    let full = qa::preview(&mut s, &recipe(100.), 1500)?;
    let half = qa::preview(&mut s, &recipe(50.), 1500)?;
    let dim = base.dimensions();
    ensure!(
        dim == full.dimensions() && dim == half.dimensions(),
        "{id} 滑块改变画幅"
    );
    let analysis = s
        .analysis_snapshot()
        .context("去油缺少人脸分析，无法核验保护区")?;
    let face_count = analysis.context.faces.len();
    let aligned = analysis
        .context
        .faces
        .iter()
        .any(|f| f.landmarks_194.as_ref().is_some_and(|p| p.len() >= 142));
    let scale = |r: Rect| r.map(|v| (v * dim.1 + 310) / 620);
    // The matte portrait's ears reach x=225 and x=799. Include both in
    // FaceSkin but retain the narrower original negative-area denominator.
    let [l, t, r, b] = if id == "face_deoil_41" {
        scale([130, 80, 490, 518])
    } else {
        scale(a.face)
    };
    ensure!(
        l < r && t < b && r <= dim.0 && b <= dim.1,
        "{id} 人脸标注越界"
    );
    let guard = a.protected.map(scale);
    if id == "DSC00476" || id == "DSC08947" {
        let [u, v, w, h] = guard[3];
        let mut hits = 0;
        let mut confidence = [0u32; 4];
        let mut drift = [0u32; 4];
        for y in v..h {
            for x in u..w {
                let px = x * analysis.proxy_width / dim.0;
                let py = y * analysis.proxy_height / dim.1;
                let hand = analysis.fine_masks.iter().flatten().fold(0u8, |sum, f| {
                    sum.saturating_add(f.sample(px, py, FineSemantic::LeftHand))
                        .saturating_add(f.sample(px, py, FineSemantic::RightHand))
                });
                let bin = match hand {
                    0 => 0,
                    1..=16 => 1,
                    17..=64 => 2,
                    _ => 3,
                };
                confidence[bin] += 1;
                drift[bin] +=
                    u32::from(full[(x, y)] != base[(x, y)] || half[(x, y)] != base[(x, y)]);
                if hand > 64 {
                    hits += 1;
                }
            }
        }
        qa::record(
            out,
            &format!("deoil.{id}.hand"),
            "遮挡框内可检测到手部",
            hits > 0,
            json!({"hand_pixels":hits,"pixels":(w-u)*(h-v),"proxy_bins_0_16_64_255":confidence,"changed":drift}),
        )?;
    }
    let [x0, y0, x1, y1] = scale(a.highlight.unwrap_or(a.face));
    let mut peaks = [0u8; 4];
    let (mut spill, mut alpha, mut active, mut peak, mut drop_hits) =
        (0u8, 0u8, 0usize, 0u8, 0usize);
    let (mut dot, mut power, mut luma, mut chroma) = (0., 0., 0., 0.);
    for (x, y, p) in base.enumerate_pixels() {
        let (q, m) = (full[(x, y)], half[(x, y)]);
        alpha = alpha.max(p[3].abs_diff(q[3])).max(p[3].abs_diff(m[3]));
        let diff = |px: &image::Rgba<u8>| (0..3).map(|c| p[c].abs_diff(px[c])).max().unwrap();
        let d = diff(&q);
        let both = d.max(diff(&m));
        for (j, &[u, v, w, h]) in guard.iter().enumerate() {
            if x >= u && x < w && y >= v && y < h {
                peaks[j] = peaks[j].max(both);
            }
        }
        if x < l || x >= r || y < t || y >= b {
            spill = spill.max(both);
            continue;
        }
        if x >= x0 && x < x1 && y >= y0 && y < y1 {
            let delta = [0, 1, 2].map(|c| f64::from(q[c]) - f64::from(p[c]));
            let dy = 0.299 * delta[0] + 0.587 * delta[1] + 0.114 * delta[2];
            luma += dy;
            chroma += delta[0] - delta[2];
            drop_hits += usize::from(dy <= -3.);
            active += usize::from(d >= 3);
            peak = peak.max(d);
            for c in 0..3 {
                dot += delta[c] * (f64::from(m[c]) - f64::from(p[c]));
                power += delta[c] * delta[c];
            }
        }
    }
    let n = f64::from((x1 - x0) * (y1 - y0));
    let gain = dot / power.max(1.);
    let rate = 100. * active as f64 / n;
    let ok = if a.highlight.is_some() {
        (drop_hits >= 20 || peak >= 5)
            && luma < 0.
            && (gain - 0.5).abs() <= 0.08
            && (id.starts_with("DSC") || chroma > 0.)
    } else {
        rate <= 1.5
    };
    qa::record(
        out,
        &format!("deoil.{id}.effect"),
        if a.highlight.is_some() {
            "油光区减亮与半档幅度"
        } else {
            "高调哑光脸部误伤面积"
        },
        aligned && ok,
        json!({"dimensions":dim,"faces":face_count,"landmarks":aligned,"region":[x0,y0,x1,y1],"darkened_ge3":drop_hits,"ge3_pct":rate,"peak":peak,"mean_dY":luma/n,"mean_dR_minus_dB":chroma/n,"half_projection":gain}),
    )?;
    qa::record(
        out,
        &format!("deoil.{id}.protection"),
        "眼唇、遮挡物、脸外和透明度保护",
        aligned && peaks == [0; 4] && spill == 0 && alpha == 0,
        json!({"face":[l,t,r,b],"guards":guard,"guard_peaks":peaks,"outside":spill,"alpha":alpha}),
    )?;
    let w = r - l;
    RgbImage::from_fn(4 * w, b - t, |x, y| {
        let at = (l + x % w, t + y);
        let pixel = |im: &RgbaImage| [0, 1, 2].map(|c| im[at][c]);
        Rgb(match x / w {
            0 => pixel(&base),
            1 => pixel(&half),
            2 => pixel(&full),
            _ => [0, 1, 2].map(|c| base[at][c].abs_diff(full[at][c]).saturating_mul(8)),
        })
    })
    .save(out.join(format!("{id}_0_50_100_x8.png")))?;
    if id == "face_deoil_02" {
        orientation(out, &mut s, &base, &full)?;
    }
    if id == "face_deoil_01" {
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
        let exported = image::open(path)?.to_rgba8();
        let reset = qa::preview(&mut s, &recipe(0.), 1500)?;
        qa::record(
            out,
            "deoil.export",
            "原尺寸预览与 PNG 一致，归零恢复原图",
            exported == full && reset == base,
            json!({"export_dimensions":exported.dimensions(),"preview_dimensions":dim,"export_equal":exported==full,"reset_equal":reset==base}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn deoil() -> Result<()> {
    qa::run("deoil", |out| {
        for sample in SCENES {
            scene(out, sample).with_context(|| format!("面部祛油光 {}", sample.id))?;
        }
        Ok(())
    })
}
