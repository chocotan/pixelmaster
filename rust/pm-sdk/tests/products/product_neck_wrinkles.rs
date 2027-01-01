//! Exercise the real two-stage neck correction on first edit. Manual regions
//! refer to source photos resized to width 450, line probes to the noted widths.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1280;
type Rect = [u32; 4];

struct Scene {
    id: &'static str,
    neck: Rect,
    // Lips, front of chin, then hair / collar / chain / hand.
    guards: [Rect; 4],
    negative: bool,
}

const SCENES: &[Scene] = &[
    Scene {
        id: "neck_wrinkles_01",
        neck: [130, 250, 328, 390],
        guards: [
            [196, 226, 251, 245],
            [207, 258, 242, 278],
            [98, 354, 128, 392],
            [110, 119, 139, 201],
        ],
        negative: false,
    },
    Scene {
        id: "neck_wrinkles_02",
        neck: [108, 268, 361, 410],
        guards: [
            [216, 246, 257, 266],
            [219, 282, 255, 304],
            [75, 382, 98, 433],
            [311, 160, 328, 204],
        ],
        negative: false,
    },
    Scene {
        id: "neck_wrinkles_04",
        neck: [126, 293, 337, 477],
        guards: [
            [198, 280, 246, 300],
            [204, 320, 246, 340],
            [91, 425, 128, 455],
            [157, 181, 204, 202],
        ],
        negative: false,
    },
    Scene {
        id: "neck_wrinkles_26",
        neck: [91, 249, 366, 432],
        guards: [
            [195, 245, 254, 261],
            [211, 282, 242, 298],
            [62, 404, 91, 438],
            [165, 155, 197, 174],
        ],
        negative: false,
    },
    Scene {
        id: "neck_wrinkles_41",
        neck: [102, 281, 350, 424],
        guards: [
            [202, 268, 247, 285],
            [211, 302, 240, 319],
            [74, 402, 95, 432],
            [145, 74, 180, 103],
        ],
        negative: true,
    },
    Scene {
        id: "neck_wrinkles_46",
        neck: [95, 285, 342, 434],
        guards: [
            [200, 274, 246, 294],
            [210, 306, 239, 324],
            [174, 394, 265, 414],
            [146, 355, 155, 376],
        ],
        negative: true,
    },
    Scene {
        id: "neck_wrinkles_48",
        neck: [140, 285, 319, 451],
        guards: [
            [205, 272, 244, 291],
            [213, 309, 242, 326],
            [103, 320, 163, 448],
            [296, 323, 339, 451],
        ],
        negative: true,
    },
    Scene {
        id: "neck_wrinkles_49",
        neck: [145, 275, 304, 384],
        guards: [
            [201, 249, 244, 270],
            [215, 293, 242, 303],
            [159, 315, 306, 385],
            [292, 120, 330, 172],
        ],
        negative: true,
    },
    Scene {
        id: "DSC00307",
        neck: [113, 360, 264, 483],
        guards: [
            [171, 340, 216, 351],
            [169, 365, 212, 384],
            [211, 491, 235, 505],
            [258, 295, 328, 345],
        ],
        negative: false,
    },
    Scene {
        id: "DSC00476",
        neck: [193, 278, 363, 425],
        guards: [
            [218, 274, 264, 291],
            [230, 302, 265, 317],
            [253, 462, 284, 481],
            [351, 219, 394, 290],
        ],
        negative: false,
    },
    Scene {
        id: "DSC07082",
        neck: [165, 277, 376, 375],
        guards: [
            [176, 286, 203, 298],
            [332, 325, 352, 338],
            [302, 326, 338, 355],
            [196, 351, 207, 368],
        ],
        negative: true,
    },
];

fn recipe(degree: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_neck_wrinkles = degree;
    r
}

fn orientation(
    out: &Path,
    id: &str,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    neck: Rect,
) -> Result<()> {
    let analysis = s.analysis_snapshot().context("方向核查缺少源图尺寸")?;
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    let resized = (sw, sh) != base.dimensions();
    let (pw, ph) = (112, 96);
    let (x, y) = (
        (neck[0] + neck[2]) * sw / (2 * base.width()) - pw / 2,
        (neck[1] + neck[3]) * sh / (2 * base.height()) - ph / 2,
    );
    let native = s.render_region(&recipe(0.), x, y, pw, ph, false)?;
    for (name, turns, h, v) in [
        ("rotate", 1, false, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
        ("rotate_mirror", 3, true, false),
    ] {
        let oriented = |degree| {
            let mut r = recipe(degree);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            r
        };
        let restore = |mut frame: RgbaImage| {
            if h {
                imageops::flip_horizontal_in_place(&mut frame);
            }
            if v {
                imageops::flip_vertical_in_place(&mut frame);
            }
            match turns {
                1 => imageops::rotate270(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            }
        };
        // Verify a native neck patch exactly. Independent downsampling in
        // opposite directions can change a neutral preview by one code.
        let (mut u, mut z, rw, rh, ow, oh) = match turns {
            1 => (sh - y - ph, x, ph, pw, sh, sw),
            3 => (y, sw - x - pw, ph, pw, sh, sw),
            _ => (x, y, pw, ph, sw, sh),
        };
        if h {
            u = ow - u - rw;
        }
        if v {
            z = oh - z - rh;
        }
        let patch = s.render_region(&oriented(0.), u, z, rw, rh, false)?;
        let patch =
            restore(RgbaImage::from_raw(rw, rh, patch.rgba).context("无法解码原尺寸颈部裁片")?);
        let native_equal = patch.as_raw() == &native.rgba;
        let neutral = restore(qa::preview(s, &oriented(0.), EDGE)?);
        let edited = restore(qa::preview(s, &oriented(100.), EDGE)?);
        ensure!(
            neutral.dimensions() == base.dimensions() && edited.dimensions() == base.dimensions(),
            "复原后画幅不一致"
        );
        let (mut aa, mut bb, mut ab, mut peak) = (0., 0., 0., 0.);
        let (mut neutral_peak, mut neutral_changes) = (0u8, 0usize);
        for ((&p, &q), (&r, &t)) in base
            .as_raw()
            .iter()
            .zip(full.as_raw())
            .zip(neutral.as_raw().iter().zip(edited.as_raw()))
        {
            let a = f64::from(q) - f64::from(p);
            let b = f64::from(t) - f64::from(r);
            neutral_peak = neutral_peak.max(p.abs_diff(r));
            neutral_changes += usize::from(p != r);
            aa += a * a;
            bb += b * b;
            ab += a * b;
            peak = f64::max(peak, (a - b).abs());
        }
        let ratio = (bb / aa.max(1.)).sqrt();
        let cos = ab / (aa * bb).sqrt().max(1.);
        let [l, t, r, b] = neck;
        let outside = neutral
            .enumerate_pixels()
            .filter(|&(x, y, p)| {
                let q = edited[(x, y)];
                (*p != q && (x < l || x >= r || y < t || y >= b)) || p[3] != q[3]
            })
            .count();
        let ok = native_equal
            && neutral_peak <= u8::from(resized)
            && cos >= 0.99
            && (0.95..=1.05).contains(&ratio)
            && peak <= 2.
            && outside == 0;
        qa::record(
            out,
            &format!("neck_wrinkles.{id}.{name}"),
            "旋转或镜像复原后颈纹变化仍对齐",
            ok,
            json!({"base_equal":neutral==*base,"cos":cos,"effect_ratio":ratio,"peak_error":peak,
                   "native_equal":native_equal,"resized":resized,"neutral_peak":neutral_peak,
                   "neutral_channel_changes":neutral_changes,"outside_or_alpha":outside}),
        )?;
        if !ok {
            edited.save(out.join(format!("{id}_{name}_restored.png")))?;
        }
    }
    Ok(())
}

// Evaluate the dark line itself against two parallel strips. A lift of
// all three equally (or an unrelated change in the neck box) cannot pass.
fn contrast(im: &RgbaImage, real: bool) -> f64 {
    let (w, x0, x1, y0, slope, gap, rad) = if real {
        (1365., 900., 920., 1018., -0.6, 11., 2.5)
    } else {
        (1024., 500., 520., 714., 0., 7., 1.5)
    };
    let scale = f64::from(im.width()) / w;
    let strip = |offset: f64| {
        let (mut sum, mut count) = (0., 0.);
        for x in (x0 * scale).floor() as u32..=(x1 * scale).floor() as u32 {
            let source_x = (f64::from(x) + 0.5) / scale - 0.5;
            let y = y0 + (source_x - (x0 + x1) / 2.) * slope + offset;
            let top = ((y - rad + 0.5) * scale - 0.5).ceil() as u32;
            let bottom = ((y + rad + 0.5) * scale - 0.5).floor() as u32;
            for row in top..=bottom {
                let p = im[(x, row)];
                sum +=
                    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
                count += 1.;
            }
        }
        sum / count
    };
    (strip(-gap) + strip(gap)) * 0.5 - strip(0.)
}

fn scene(out: &Path, case: &Scene) -> Result<()> {
    let id = case.id;
    let path = if id.starts_with("DSC") {
        qa::photo(&format!("{id}.jpg"))?
    } else {
        qa::suites().join(format!("neck_wrinkles_50/images/{id}.png"))
    };
    let mut s = qa::session(&path)?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    let dim = base.dimensions();
    ensure!(
        dim == full.dimensions() && dim == half.dimensions(),
        "滑块改变画幅"
    );
    let analysis = s.analysis_snapshot().context("首次祛颈纹缺失人脸分析")?;
    let bank = analysis.bank().context("缺少颈部语义分割")?;
    let aligned = analysis
        .context
        .faces
        .iter()
        .filter(|f| f.landmarks_194.as_ref().is_some_and(|p| p.len() >= 142))
        .count();
    let scale = |r: Rect| r.map(|v| (v * dim.0 + 225) / 450);
    let neck = scale(case.neck);
    let guards = case.guards.map(scale);
    let inside = |[l, t, r, b]: Rect, x, y| x >= l && x < r && y >= t && y < b;
    ensure!(
        guards
            .iter()
            .chain([neck].iter())
            .all(|&[l, t, r, b]| l < r && t < b && r <= dim.0 && b <= dim.1),
        "颈部或保护区标注越界"
    );
    let (mut peak, mut spill, mut alpha, mut peaks) = (0u8, 0u8, 0u8, [0u8; 4]);
    let (mut outside_pixels, mut outside_box) = (0u32, [dim.0, dim.1, 0, 0]);
    let (mut active, mut lifted, mut hand, mut hand_edits) = (0u32, 0u32, 0u32, 0u32);
    let (mut dot, mut power) = (0., 0.);
    let (mut strong_dot, mut strong_power) = (0., 0.);
    for (x, y, a) in base.enumerate_pixels() {
        let (b, c) = (full[(x, y)], half[(x, y)]);
        alpha = alpha.max(a[3].abs_diff(b[3])).max(a[3].abs_diff(c[3]));
        let mut m = 0;
        let mut both = 0;
        for k in 0..3 {
            m = m.max(a[k].abs_diff(b[k]));
            both = both.max(m).max(a[k].abs_diff(c[k]));
        }
        if id == "DSC00476" {
            let (px, py) = (
                x * analysis.proxy_width / dim.0,
                y * analysis.proxy_height / dim.1,
            );
            if analysis.fine_masks.iter().flatten().any(|f| {
                f.sample(px, py, FineSemantic::LeftHand).max(f.sample(
                    px,
                    py,
                    FineSemantic::RightHand,
                )) >= 77
            }) {
                hand += 1;
                hand_edits += u32::from(both > 0);
            }
        }
        if both == 0 {
            continue;
        }
        for (i, &r) in guards.iter().enumerate() {
            if inside(r, x, y) {
                peaks[i] = peaks[i].max(both);
            }
        }
        if !inside(neck, x, y) {
            spill = spill.max(both);
            outside_pixels += 1;
            outside_box[0] = outside_box[0].min(x);
            outside_box[1] = outside_box[1].min(y);
            outside_box[2] = outside_box[2].max(x + 1);
            outside_box[3] = outside_box[3].max(y + 1);
            continue;
        }
        peak = peak.max(m);
        active += u32::from(m >= 3);
        lifted += u32::from(i16::from(b[1]) - i16::from(a[1]) >= 3);
        for k in 0..3 {
            let d = f64::from(b[k]) - f64::from(a[k]);
            power += d * d;
            dot += d * (f64::from(c[k]) - f64::from(a[k]));
            // A full-scale difference of 1..3 can fall into the worker's
            // per-channel ±1 dead zone at 50%. Measure proportionality above it.
            if d.abs() >= 4. {
                strong_power += d * d;
                strong_dot += d * (f64::from(c[k]) - f64::from(a[k]));
            }
        }
    }
    let ratio = dot / power.max(1.);
    let strong_ratio = strong_dot / strong_power.max(1.);
    let pct = 100. * f64::from(active) / f64::from(dim.0 * dim.1);
    let enough = aligned >= if id == "DSC07082" { 2 } else { 1 };
    let effect = if case.negative {
        pct <= 1.5
    } else {
        active >= 20
            && lifted >= 10
            && ratio > 0.
            && ratio < 1.
            && (strong_ratio - 0.5).abs() <= 0.08
    };
    qa::record(
        out,
        &format!("neck_wrinkles.{id}.effect"),
        "颈纹局部响应、半档幅度或负例误改面积",
        enough && effect,
        json!({"neck":neck,"size":dim,"landmark_faces":aligned,"negative":case.negative,"peak":peak,"ge3":active,"ge3_frame_pct":pct,"lifted_green_ge3":lifted,"half_projection":ratio,
        "half_projection_ge4":strong_ratio,"source":[analysis.source_width,analysis.source_height]}),
    )?;
    qa::record(
        out,
        &format!("neck_wrinkles.{id}.guard"),
        "下巴、嘴唇、遮挡物和颈外保持原样",
        enough
            && peaks == [0; 4]
            && spill == 0
            && alpha == 0
            && hand_edits == 0
            && (id != "DSC00476" || hand > 0),
        json!({"guards":guards,"guard_peaks":peaks,"outside":spill,"outside_pixels":outside_pixels,
               "outside_box":(outside_pixels>0).then_some(outside_box),"alpha":alpha,"hand_pixels":hand,"hand_edits":hand_edits}),
    )?;
    if spill != 0 || peaks != [0; 4] {
        base.save(out.join(format!("{id}_base.png")))?;
        full.save(out.join(format!("{id}_full.png")))?;
        RgbImage::from_fn(dim.0, dim.1, |x, y| {
            let (px, py) = (
                x * analysis.proxy_width / dim.0,
                y * analysis.proxy_height / dim.1,
            );
            let i = (py * analysis.proxy_width + px) as usize;
            let mut mask = [0u8; 3];
            for slot in 0..bank.slots() {
                let p = bank.slot(i, slot);
                mask[0] = mask[0].max(p[Sem::Hair as usize]);
                mask[1] = mask[1].max(p[Sem::NeckSkin as usize]);
                if let Some(m) = analysis.fine_masks[slot].as_ref() {
                    mask[2] = mask[2].max(m.sample(px, py, FineSemantic::Torso));
                }
            }
            Rgb(mask)
        })
        .save(out.join(format!("{id}_hair_neck_torso.png")))?;
    }
    let [l, t, r, b] = neck;
    let w = r - l;
    RgbImage::from_fn(w * 4, b - t, |x, y| {
        let at = (l + x % w, t + y);
        let p = [&base, &half, &full, &full][(x / w) as usize][at];
        Rgb([0, 1, 2].map(|k| {
            if x >= 3 * w {
                p[k].abs_diff(base[at][k]).saturating_mul(8)
            } else {
                p[k]
            }
        }))
    })
    .save(out.join(format!("{id}_0_50_100_x8.png")))?;
    if matches!(id, "neck_wrinkles_01" | "DSC00476") {
        let [a, h, b] = [&base, &half, &full].map(|im| contrast(im, id == "DSC00476"));
        qa::record(
            out,
            &format!("neck_wrinkles.{id}.contrast"),
            "颈部暗纹对比度逐档下降且不反向",
            a > h && h > b && b >= 0.,
            json!({"base":a,"half":h,"full":b}),
        )?;
    }
    if id == "DSC07082" {
        let left = analysis
            .context
            .faces
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.bbox[0].total_cmp(&b.bbox[0]))
            .context("双人照缺少可选人脸")?
            .0;
        let mut selected = recipe(100.);
        selected.params.active_face = left as f32;
        let frame = qa::preview(&mut s, &selected, EDGE)?;
        ensure!(frame.dimensions() == dim, "选人改变画幅");
        let mut edits = 0;
        let mut wrong_owner = 0;
        let mut mismatch = 0;
        for (x, y, p) in frame.enumerate_pixels() {
            if x * 450 < 275 * dim.0 {
                edits += u32::from(*p != base[(x, y)]);
                mismatch += u32::from(*p != full[(x, y)]);
            } else {
                wrong_owner += u32::from(*p != base[(x, y)]);
            }
        }
        qa::record(
            out,
            "neck_wrinkles.selection",
            "选中左侧人物后，右侧人物不受影响",
            edits > 0 && wrong_owner == 0 && mismatch == 0,
            json!({"selected":left,"left_edits":edits,"other_edits":wrong_owner,"left_mismatch":mismatch}),
        )?;
    }
    if matches!(id, "neck_wrinkles_01" | "DSC00307") {
        orientation(out, id, &mut s, &base, &full, neck)?;
    }
    if id == "neck_wrinkles_01" {
        let export = out.join("export.png");
        s.export(
            &recipe(100.),
            ExportOptions {
                path: export.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let png = image::open(export)?.to_rgba8();
        let reset = qa::preview(&mut s, &recipe(0.), EDGE)?;
        qa::record(
            out,
            "neck_wrinkles.export",
            "原尺寸预览与导出一致，归零还原",
            png == full && reset == base,
            json!({"export_equal":png==full,"reset_equal":reset==base}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn neck_wrinkles() -> Result<()> {
    qa::run("neck_wrinkles", |out| {
        for case in SCENES {
            scene(out, case).with_context(|| format!("祛颈纹 {}", case.id))?;
        }
        Ok(())
    })
}
