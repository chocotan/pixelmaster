//! Lower-face edits in real portraits and independent stubble/shadow suites.
//! Rectangles use a 620-pixel long edge, annotated from the unedited sources.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
#[derive(Clone, Copy)]
enum Target {
    Stubble,
    FineStubble,
    Shadow,
    ClearStubble,
    ClearShadow,
    StyledBeard,
    Occlusion,
}

struct Portrait {
    id: &'static str,
    face: Rect,
    target: Rect,
    // Eyes, both nostrils and lip/teeth core.
    guards: [Rect; 4],
    expected: Target,
}

const CASES: &[Portrait] = &[
    Portrait {
        id: "DSC00393",
        face: [227, 75, 415, 282],
        target: [300, 252, 353, 272],
        guards: [
            [310, 153, 400, 166],
            [336, 205, 345, 209],
            [350, 208, 355, 211],
            [330, 226, 352, 240],
        ],
        expected: Target::Stubble,
    },
    Portrait {
        id: "DSC00393_full",
        face: [227, 75, 415, 282],
        target: [300, 252, 353, 272],
        guards: [
            [310, 153, 400, 166],
            [336, 205, 345, 209],
            [350, 208, 355, 211],
            [330, 226, 352, 240],
        ],
        expected: Target::FineStubble,
    },
    Portrait {
        id: "DSC08947",
        face: [132, 144, 224, 248],
        target: [202, 206, 223, 209], // finger across cheek
        guards: [
            [157, 181, 196, 189],
            [173, 205, 176, 207],
            [181, 205, 184, 207],
            [174, 217, 186, 221],
        ],
        expected: Target::Occlusion,
    },
    Portrait {
        id: "beard_stubble_02",
        face: [96, 98, 425, 510],
        target: [224, 349, 288, 379],
        guards: [
            [216, 233, 379, 248],
            [282, 330, 293, 335],
            [324, 333, 332, 338],
            [269, 389, 322, 410],
        ],
        expected: Target::Stubble,
    },
    Portrait {
        id: "beard_02",
        face: [61, 99, 427, 544],
        target: [175, 378, 224, 408],
        guards: [
            [163, 248, 326, 266],
            [219, 358, 229, 363],
            [265, 358, 276, 363],
            [216, 420, 278, 441],
        ],
        expected: Target::Shadow,
    },
    Portrait {
        id: "beard_stubble_41",
        face: [94, 92, 399, 507],
        target: [155, 356, 334, 479],
        guards: [
            [174, 246, 323, 260],
            [225, 340, 234, 345],
            [262, 340, 271, 345],
            [219, 391, 277, 414],
        ],
        expected: Target::ClearStubble,
    },
    Portrait {
        id: "beard_41",
        face: [125, 75, 495, 520],
        target: [229, 370, 405, 476],
        guards: [
            [235, 254, 386, 271],
            [287, 353, 294, 357],
            [324, 353, 332, 357],
            [282, 406, 332, 421],
        ],
        expected: Target::ClearShadow,
    },
    Portrait {
        id: "beard_stubble_46",
        face: [94, 81, 414, 593],
        target: [125, 331, 366, 521],
        guards: [
            [177, 231, 319, 245],
            [227, 315, 236, 319],
            [264, 315, 273, 319],
            [225, 365, 274, 380],
        ],
        expected: Target::StyledBeard,
    },
];

fn recipe(master: f32, stubble: f32, shadow: f32, protect: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_beard = master;
    r.params.retouch_beard_stubble = stubble;
    r.params.retouch_beard_shadow = shadow;
    r.params.retouch_beard_protect = protect;
    r
}

fn inside([x0, y0, x1, y1]: Rect, x: u32, y: u32) -> bool {
    (x0..x1).contains(&x) && (y0..y1).contains(&y)
}

// Both controls can brighten the same hairs. Compare spatial detail as
// well as brightness so interchanging their model endpoints cannot pass.
fn gradient_energy(frame: &RgbaImage, [l, t, r, b]: Rect) -> f64 {
    let mut energy = 0.;
    for y in t..b {
        for x in l..r {
            for (u, v) in [(x + 1, y), (x, y + 1)] {
                if u < r && v < b {
                    for c in 0..3 {
                        let d = frame[(x, y)][c].abs_diff(frame[(u, v)][c]);
                        energy += f64::from(d).powi(2);
                    }
                }
            }
        }
    }
    energy
}

fn orientation(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    protected: bool,
) -> Result<()> {
    for (id, turn, h, v) in [
        ("rotate", 1, false, false),
        ("mirror", 0, true, false),
        ("flip", 0, false, true),
    ] {
        let mut render = |strength| -> Result<RgbaImage> {
            let mut r = recipe(strength, 0., 0., if protected { 100. } else { 0. });
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let frame = qa::preview(s, &r, 1280)?;
            Ok(if h {
                imageops::flip_horizontal(&frame)
            } else if v {
                imageops::flip_vertical(&frame)
            } else {
                imageops::rotate270(&frame)
            })
        };
        let neutral = render(0.)?;
        let edited = render(100.)?;
        ensure!(
            neutral.dimensions() == base.dimensions() && edited.dimensions() == base.dimensions(),
            "还原方向后的尺寸不符"
        );
        let (mut norm, mut gain, mut dot, mut peak) = (0., 0., 0., 0u8);
        for ((&a, &b), &c) in base.as_raw().iter().zip(full.as_raw()).zip(edited.as_raw()) {
            let dx = f64::from(b) - f64::from(a);
            let dy = f64::from(c) - f64::from(a);
            norm += dx * dx;
            gain += dy * dy;
            dot += dx * dy;
            peak = peak.max(b.abs_diff(c));
        }
        let ratio = (gain / norm.max(1.)).sqrt();
        let cos = dot / (gain * norm).sqrt().max(1.);
        let suffix = if protected { ".protected" } else { "" };
        qa::record(
            out,
            &format!("beard.{id}{suffix}"),
            "旋转或镜像还原后胡须增量方向和幅度一致",
            neutral == *base && cos >= 0.99 && (0.95..=1.05).contains(&ratio),
            json!({"base_equal":neutral == *base, "cos":cos, "ratio":ratio, "peak":peak, "protected":protected}),
        )?;
    }
    Ok(())
}

fn check(out: &Path, case: &Portrait) -> Result<()> {
    let id = case.id;
    let file = if id.starts_with("DSC") {
        // Keep original texture in the close-up, within the software adapter's
        // mask storage limit. The dedicated fixtures stay at native resolution.
        let path = out.join(format!("{id}.png"));
        let name = id.trim_end_matches("_full");
        let source = image::open(qa::photo(&format!("{name}.jpg"))?)?;
        let frame = if id == "DSC00393" {
            // Chin stubble is only a few pixels across in a reduced full shot.
            let scale = |v: u32| (source.width() * v + 310) / 620;
            source.crop_imm(scale(185), scale(40), scale(275), scale(275))
        } else {
            source
        };
        frame
            .resize(1280, 1280, imageops::FilterType::Lanczos3)
            .to_rgb8()
            .save(&path)?;
        path
    } else {
        let suite = id.rsplit_once('_').unwrap().0;
        qa::suites().join(format!("{suite}_50/images/{id}.png"))
    };
    let edge = 1280;
    let mut s = qa::session(&file)?;
    let base = qa::preview(&mut s, &Recipe::default(), edge)?;
    let full = qa::preview(&mut s, &recipe(100., 0., 0., 0.), edge)?;
    let analysis = s
        .analysis_snapshot()
        .context("首次操作祛胡须未触发人脸分析")?;
    let aligned = analysis
        .context
        .faces
        .iter()
        .any(|f| f.landmarks_194.as_ref().is_some_and(|p| p.len() >= 142));
    if let Some(p) = analysis
        .context
        .faces
        .first()
        .and_then(|f| f.landmarks_194.as_ref())
    {
        let sx = base.width() as f32 / analysis.source_width as f32;
        let sy = base.height() as f32 / analysis.source_height as f32;
        let pts = p
            .iter()
            .map(|&[x, y]| [(x + 0.5) * sx, (y + 0.5) * sy])
            .collect::<Vec<_>>();
        std::fs::write(
            out.join(format!("{id}_points.json")),
            serde_json::to_string(&pts)?,
        )?;
    }
    let half = qa::preview(&mut s, &recipe(50., 0., 0., 0.), edge)?;
    let stubble = qa::preview(&mut s, &recipe(0., 100., 0., 0.), edge)?;
    let shadow = qa::preview(&mut s, &recipe(0., 0., 100., 0.), edge)?;
    let protect = qa::preview(&mut s, &recipe(100., 0., 0., 100.), edge)?;
    let only = qa::preview(&mut s, &recipe(0., 0., 0., 100.), edge)?;
    let frames = [&full, &half, &stubble, &shadow, &protect];
    let dim = base.dimensions();
    ensure!(
        frames.iter().all(|im| im.dimensions() == dim),
        "祛胡须改变画幅"
    );
    let scale = |r: Rect| -> Rect {
        let (origin, edge) = if id == "DSC00393" {
            ([185, 40, 185, 40], 275)
        } else {
            ([0; 4], 620)
        };
        std::array::from_fn(|i| ((r[i] - origin[i]) * dim.0.max(dim.1) + edge / 2) / edge)
    };
    let face = scale(case.face);
    let guards = case.guards.map(scale);
    let target = scale(case.target);
    let [l, t, r, b] = face;
    ensure!(l < r && r <= dim.0 && t < b && b <= dim.1, "标注越界");
    let (mut alpha, mut spill, mut peak) = (0u8, 0u8, [0u8; 4]);
    let mut outside_peak_xy = None;
    let mut outside_changed = 0;
    let (mut ge3, mut maxima, mut light) = ([0usize; 5], [0u8; 5], [0f64; 5]);
    let mut changed = [0usize; 5];
    let mut half_rounding_error = 0.0_f64;
    let (mut norm, mut half_dot, mut protect_dot) = (0., 0., 0.);
    for (x, y, original) in base.enumerate_pixels() {
        let d = frames.map(|im| {
            let px = im[(x, y)];
            alpha = alpha.max(original[3].abs_diff(px[3]));
            [0, 1, 2].map(|c| f64::from(px[c]) - f64::from(original[c]))
        });
        let changes = d.map(|p| p.into_iter().map(|v| v.abs() as u8).max().unwrap());
        let m = *changes.iter().max().unwrap();
        if !inside(face, x, y) {
            if m > spill {
                spill = m;
                outside_peak_xy = Some([x, y]);
            }
            outside_changed += usize::from(m > 0);
        }
        for (i, &guard) in guards.iter().enumerate() {
            if inside(guard, x, y) {
                peak[i] = peak[i].max(m);
            }
        }
        if inside(target, x, y) {
            for i in 0..5 {
                changed[i] += usize::from(changes[i] > 0);
                maxima[i] = maxima[i].max(changes[i]);
                ge3[i] += usize::from(changes[i] >= 3);
                light[i] += 0.299 * d[i][0] + 0.587 * d[i][1] + 0.114 * d[i][2];
            }
            for c in 0..3 {
                half_rounding_error = half_rounding_error.max((d[1][c] - d[0][c] * 0.5).abs());
            }
        }
        for c in 0..3 {
            norm += d[0][c] * d[0][c];
            half_dot += d[0][c] * d[1][c];
            protect_dot += d[0][c] * d[4][c];
        }
    }
    let pixels = f64::from((target[2] - target[0]) * (target[3] - target[1]));
    let rate = ge3.map(|v| 100. * v as f64 / pixels);
    let gain = half_dot / norm.max(1.);
    let kept = protect_dot / norm.max(1.);
    let neutral_gradient = gradient_energy(&base, target).max(1.);
    let detail = [&stubble, &shadow].map(|im| gradient_energy(im, target) / neutral_gradient);
    let positive = |channel: usize| {
        ge3[channel] >= 10
            && light[channel] > 0.
            && ge3[0] >= 10
            && (gain - 0.5).abs() <= 0.08
            && detail[0] < detail[1].min(1.)
    };
    // Each dedicated negative labels its own effect. A smooth shave may
    // still show blue shadow. The bare-skin and styled-beard cases check both.
    let (label, ok) = match case.expected {
        Target::Stubble => ("细胡渣减淡与半档响应", positive(2)),
        // With a full-scene face most changes are only 1 or 2 code values.
        // Check the half-strength residual directly instead of dividing by it.
        Target::FineStubble => (
            "全景微弱胡渣响应和半档量化误差",
            changed[2] >= 10
                && light[2] > 0.
                && ge3[0] >= 10
                && light[0] > light[1]
                && light[1] > 0.
                && half_rounding_error <= 1.5,
        ),
        Target::Shadow => ("胡青减淡与半档响应", positive(3)),
        Target::ClearStubble => ("已剃净胡渣，胡青可能仍在", rate[2] <= 1.5),
        Target::ClearShadow | Target::StyledBeard => (
            "无胡青或浓密造型胡须保护",
            rate[2] <= 1.5 && rate[3] <= 1.5 && rate[0] <= 1.5,
        ),
        Target::Occlusion => ("脸颊上的手指保护", maxima == [0; 5]),
    };
    qa::record(
        out,
        &format!("beard.{id}.effect"),
        label,
        aligned && ok,
        json!({"lm142":aligned,"dim":dim,"target":target,"order":["master","half","stubble","shadow","protected"],
            "ge3":ge3,"ge3_pct":rate,"changed":changed,"peak":maxima,"mean_dY":light.map(|v|v/pixels),
            "half_projection":gain,"half_max_error":half_rounding_error,
            "gradient_energy_ratio_stubble_shadow":detail}),
    )?;
    qa::record(
        out,
        &format!("beard.{id}.protection"),
        "眼鼻唇齿、脸外及透明度保护",
        aligned && peak == [0; 4] && alpha == 0 && spill == 0,
        json!({"guards":guards,"guard_peak":peak,"alpha":alpha,"outside":spill,"face":face,
        "outside_peak_xy":outside_peak_xy,"outside_changed":outside_changed}),
    )?;
    qa::record(
        out,
        &format!("beard.{id}.switch"),
        "胡型保护单独启用不修图，联动不放大",
        only == base
            && (0.0..=1.0).contains(&kept)
            && (!matches!(case.expected, Target::Stubble | Target::Shadow)
                || (kept > 0. && kept < 1. && protect != full)),
        json!({"standalone_equal":only==base,"protected_projection":kept}),
    )?;
    let w = r - l;
    RgbImage::from_fn(w * 6, b - t, |x, y| {
        let at = (l + x % w, t + y);
        let col = (x / w) as usize;
        Rgb([0, 1, 2].map(|c| {
            if col == 5 {
                base[at][c].abs_diff(full[at][c]).saturating_mul(8)
            } else {
                [&base, &stubble, &shadow, &full, &protect][col][at][c]
            }
        }))
    })
    .save(out.join(format!("{id}_orig_stubble_shadow_full_protect_x8.png")))?;
    if id == "beard_stubble_02" {
        orientation(out, &mut s, &base, &full, false)?;
        orientation(out, &mut s, &base, &protect, true)?;
        let path = out.join("export.png");
        s.export(
            &recipe(100., 0., 0., 0.),
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let exported = image::open(path)?.to_rgba8();
        let reset = qa::preview(&mut s, &Recipe::default(), 1280)?;
        qa::record(
            out,
            "beard.export",
            "原尺寸预览与 PNG 一致、归零恢复原图",
            exported == full && reset == base,
            json!({"same":exported==full,"reset":reset==base,"size":exported.dimensions()}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn beard() -> Result<()> {
    qa::run("beard", |out| {
        for case in CASES {
            check(out, case).with_context(|| format!("祛胡须 {}", case.id))?;
        }
        Ok(())
    })
}
