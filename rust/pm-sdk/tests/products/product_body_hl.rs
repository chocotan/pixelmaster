//! Body frequency separation in the first real SDK edit, including selection, framing and export.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, ImageBuffer, Luma, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1200;

fn edit([amount, high, low]: [f32; 3]) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_body_hlsmooth = amount;
    r.params.body_hl_high = high;
    r.params.body_hl_low = low;
    r
}

fn changes(a: &RgbaImage, b: &RgbaImage, [l, t, r, d]: Rect) -> [usize; 3] {
    let (mut changed, mut visible, mut max) = (0, 0, 0);
    for y in t..d {
        for x in l..r {
            let peak = (0..3)
                .map(|k| a[(x, y)][k].abs_diff(b[(x, y)][k]))
                .max()
                .unwrap();
            changed += usize::from(peak != 0);
            visible += usize::from(peak >= 3);
            max = max.max(usize::from(peak));
        }
    }
    [changed, visible, max]
}

// At a 1200 px long edge the Body G5 midrange is the standard deviation
// of Gaussian(2) - Gaussian(11). Also report the shorter 3/13 box response.
fn energy(img: &RgbaImage, [l, t, r, b]: Rect) -> [f64; 3] {
    let at = |x, y| {
        let p = img[(x, y)];
        0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
    };
    let pad = 44;
    let patch = ImageBuffer::from_fn(r - l + 2 * pad, b - t + 2 * pad, |x, y| {
        Luma([at(x + l - pad, y + t - pad) as f32 / 255.])
    });
    let fine = imageops::blur(&patch, 2.);
    let coarse = imageops::blur(&patch, 11.);
    let mut sum = [0., 0., 0.];
    let mut mean_band = 0.;
    for y in t..b {
        for x in l..r {
            let mean = |d: u32| {
                let s = (y - d..=y + d)
                    .flat_map(|v| (x - d..=x + d).map(move |u| at(u, v)))
                    .sum::<f64>();
                s / f64::from((2 * d + 1).pow(2))
            };
            sum[0] += (at(x, y)
                - 0.25 * (at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1)))
            .powi(2);
            let i = (x - l + pad, y - t + pad);
            let band = 255. * f64::from(fine[i][0] - coarse[i][0]);
            mean_band += band;
            sum[1] += band * band;
            sum[2] += (mean(1) - mean(6)).powi(2);
        }
    }
    let n = f64::from((r - l) * (b - t));
    sum[1] -= mean_band.powi(2) / n;
    sum.map(|x| (x.max(0.) / n).sqrt())
}

fn response(
    a: &RgbaImage,
    b: &RgbaImage,
    full: &RgbaImage,
    neutral: &RgbaImage,
) -> (usize, f64, f64) {
    let (mut n, mut dot, mut aa, mut bb) = (0, 0i64, 0i64, 0i64);
    for (((p, q), r), off) in a
        .pixels()
        .zip(b.pixels())
        .zip(full.pixels())
        .zip(neutral.pixels())
    {
        for k in 0..3 {
            let u = i64::from(r[k]) - i64::from(p[k]);
            if u.abs() >= 4 {
                let v = i64::from(q[k]) - i64::from(off[k]);
                n += 1;
                dot += u * v;
                aa += u * u;
                bb += v * v;
            }
        }
    }
    (
        n,
        dot as f64 / aa.max(1) as f64,
        dot as f64 / (aa as f64 * bb as f64).sqrt().max(1.),
    )
}

fn framing(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    max: &RgbaImage,
    guards: &[Rect],
) -> Result<()> {
    for (id, turn, mirror) in [
        ("cw", 1, false),
        ("mirror", 0, true),
        ("cw_mirror", 1, true),
    ] {
        let mut render = |v| -> Result<_> {
            let mut r = edit([v, 100., 100.]);
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = mirror;
            let mut f = qa::preview(s, &r, EDGE)?;
            if mirror {
                imageops::flip_horizontal_in_place(&mut f);
            }
            if turn == 1 {
                f = imageops::rotate270(&f);
            }
            ensure!(f.dimensions() == base.dimensions(), "inverse geometry");
            Ok(f)
        };
        let neutral = render(0.)?;
        let on = render(100.)?;
        // Compare effects against the neutral frame sampled in the same orientation.
        let (n, ratio, cos) = response(base, &on, max, &neutral);
        let neutral_diff = changes(base, &neutral, [0, 0, base.width(), base.height()]);
        let locked = guards
            .iter()
            .map(|&r| changes(&neutral, &on, r)[0])
            .sum::<usize>();
        qa::record(
            out,
            id,
            "旋转和镜像后身体位置、强度与保护区",
            neutral_diff[2] <= 1
                && n >= 100
                && cos >= 0.95
                && (0.9..=1.1).contains(&ratio)
                && locked == 0,
            json!({"neutral_changed_ge3_peak":neutral_diff,"neutral_equal":neutral==*base,"turn":turn,"mirror":mirror,"channels_ge4":n,"response":ratio,"cos":cos,"guard_changed":locked}),
        )?;
        on.save(out.join(format!("{id}.png")))?;
    }
    Ok(())
}

fn scene(out: &Path, name: &str, skin: Rect, guards: &[Rect], check_preview: bool) -> Result<()> {
    let input = qa::photo(&format!("{name}.jpg"))?;
    let mut s = qa::session(&input)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(
        base.dimensions() == (800, 1200),
        "{name} needs 800x1200 preview"
    );
    base.save(out.join(format!("{name}-base.png")))?;
    let modes = [
        ("a30", [30., 50., 50.]),
        ("a65", [65., 50., 50.]),
        ("mid", [100., 50., 50.]),
        ("soft", [100., 0., 50.]),
        ("bh100", [100., 100., 50.]),
        ("low0", [100., 50., 0.]),
        ("low100", [100., 50., 100.]),
        ("b100", [100., 55., 50.]),
        ("bl100", [100., 55., 100.]),
        ("max", [100., 100., 100.]),
        ("off", [0., 100., 100.]),
    ];
    let mut frames = Vec::new();
    for (key, levels) in modes {
        let on = qa::preview(&mut s, &edit(levels), EDGE)?;
        ensure!(base.dimensions() == on.dimensions(), "geometry changed");
        let [changed, visible, peak] = changes(&base, &on, [0, 0, 800, 1200]);
        let alpha = base
            .pixels()
            .zip(on.pixels())
            .filter(|(a, b)| a[3] != b[3])
            .count();
        let locked: Vec<_> = guards.iter().map(|&r| changes(&base, &on, r)[2]).collect();
        let area = changes(&base, &on, skin);
        let effective = if key == "off" {
            base == on
        } else {
            visible >= 10 && area[0] > 0
        };
        qa::record(
            out,
            &format!("{name}.{key}"),
            "身体高低频生效范围及脸、衣物、背景保护",
            effective && alpha == 0 && locked.iter().all(|&v| v == 0),
            json!({"amount_high_low":levels,"changed":changed,"visible_ge3":visible,"peak":peak,
            "alpha":alpha,"skin":skin,"skin_changed_ge3_peak":area,"guards":guards,"guard_peaks":locked}),
        )?;
        if matches!(key, "b100" | "bh100" | "bl100" | "max") {
            on.save(out.join(format!("{name}-{key}.png")))?;
        }
        frames.push(on);
    }
    for (i, target) in [(0, 0.5), (1, 0.75)] {
        let (n, ratio, cos) = response(&base, &frames[i], &frames[2], &base);
        qa::record(
            out,
            &format!("{name}.amount{i}"),
            "主量 30 和 65 档的分段响应",
            n >= 100 && (ratio - target).abs() <= 0.06,
            json!({"amount":modes[i].1[0],"expected":target,"response":ratio,"channels_ge4":n,"cos":cos}),
        )?;
    }
    for (band, keys, label) in [
        (0, [3, 2, 4], "高频控制身体皮肤细节"),
        (1, [5, 2, 6], "低频平滑身体皮肤起伏"),
    ] {
        let bands = keys.map(|k| energy(&frames[k], skin));
        let rms = bands.map(|e| e[band]);
        let boxes = bands.map(|e| e[2]);
        let [a, b, c] = rms;
        let ok = if band == 0 {
            a < b && b < c
        } else {
            a > b && b > c && boxes[0] > boxes[2]
        };
        qa::record(
            out,
            &format!("{name}.band{band}"),
            label,
            ok,
            json!({"controls":[0,50,100],"rms":rms,"skin":skin,"box3_13":boxes}),
        )?;
    }
    let mut r = edit(modes[7].1);
    r.params.face_hl_smooth = 100.;
    r.params.face_hl_high = 55.;
    let both = qa::preview(&mut s, &r, EDGE)?;
    r.params.retouch_body_hlsmooth = 0.;
    let face = qa::preview(&mut s, &r, EDGE)?;
    let face_only = changes(&base, &face, guards[0]);
    let overwritten = changes(&face, &both, guards[0]);
    let body = changes(&face, &both, skin);
    qa::record(
        out,
        &format!("{name}.both"),
        "脸与身体同时开启时脸内无覆写且身体仍生效",
        face_only[1] >= 10 && overwritten[0] == 0 && body[0] > 0,
        json!({"face_changed_ge3_peak":face_only,"overwritten":overwritten,"body_changed_ge3_peak":body}),
    )?;
    both.save(out.join(format!("{name}-fb100.png")))?;
    face.save(out.join(format!("{name}-f100.png")))?;
    // Export each full-size original and its matched neutral frame for the
    // independent G8 area-downsampled comparison. Also request a same-size
    // preview on the 8.9 MP photo, where its resolution is uncapped.
    let (w, h) = image::image_dimensions(input)?;
    let export_png = |session: &mut Session, recipe: &Recipe, tag: &str| -> Result<_> {
        let file = out.join(format!("{name}-{tag}.png"));
        session.export(
            recipe,
            ExportOptions {
                path: file.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let frame = image::open(file)?.into_rgba8();
        ensure!(frame.dimensions() == (w, h), "{name} export geometry");
        Ok(frame)
    };
    let body = edit(modes[7].1);
    if check_preview {
        framing(out, &mut s, &base, &frames[9], guards)?;
        let original = qa::preview(&mut s, &Recipe::default(), w.max(h))?;
        let preview = qa::preview(&mut s, &body, w.max(h))?;
        let png = export_png(&mut s, &body, "export")?;
        let mismatch = png
            .pixels()
            .zip(preview.pixels())
            .filter(|(p, q)| p != q)
            .count();
        let changed = original
            .pixels()
            .zip(preview.pixels())
            .filter(|(p, q)| p != q)
            .count();
        original.save(out.join(format!("{name}-native-neutral.png")))?;
        qa::record(
            out,
            "png",
            "原尺寸预览与实际 PNG 导出逐像素一致",
            preview.dimensions() == (w, h) && preview == png && changed > 0,
            json!({"photo":name,"changed":changed,"mismatch":mismatch,"preview":preview.dimensions(),"export":png.dimensions()}),
        )?;
    } else {
        let neutral = export_png(&mut s, &Recipe::default(), "native-neutral")?;
        let on = export_png(&mut s, &body, "export")?;
        let native = |[l, t, r, b]: Rect| {
            [
                l * w / base.width(),
                t * h / base.height(),
                r * w / base.width(),
                b * h / base.height(),
            ]
        };
        let target = changes(&neutral, &on, native(skin));
        let face = changes(&neutral, &on, native(guards[0]));
        let bg = changes(&neutral, &on, native(guards[2]));
        qa::record(
            out,
            &format!("{name}.native"),
            "原尺寸 PNG 身体生效并保护面部、背景",
            target[1] >= 10 && face[0] == 0 && bg[0] == 0,
            json!({"size":[w,h],"skin":target,"face":face,"background":bg}),
        )?;
    }
    Ok(())
}

fn selection(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let mut r = edit([100., 100., 100.]);
    let all = qa::preview(&mut s, &r, EDGE)?;
    let a = s
        .analysis_snapshot()
        .context("first body edit did not produce an analysis")?;
    ensure!(a.context.faces.len() == 2, "383A0158 requires two faces");
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let arms = [[121, 460, 158, 548], [621, 454, 652, 586]];
    for (i, f) in a.context.faces.iter().enumerate() {
        let side = usize::from(f.bbox[0] > a.source_width as f32 * 0.5);
        r.params.active_face = i as f32;
        let on = qa::preview(&mut s, &r, EDGE)?;
        let selected = changes(&base, &on, arms[side]);
        let other = changes(&base, &on, arms[1 - side]);
        let mismatch = changes(&all, &on, arms[side]);
        qa::record(
            out,
            &format!("pair.{i}"),
            "双人礼服逐人选择只处理指定手臂",
            selected[1] >= 10 && other[0] == 0 && mismatch[0] == 0,
            json!({"selected":i,"arms":arms,"side":side,"changed_ge3_peak":selected,"other":other,"mismatch":mismatch}),
        )?;
    }
    Ok(())
}

fn ownership(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("DSC07312.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let r = edit([100., 100., 100.]);
    let all = qa::preview(&mut s, &r, EDGE)?;
    let subject = changes(&base, &all, [346, 714, 490, 836]);
    let screen = changes(&base, &all, [564, 0, 785, 475]);
    let a = s.analysis_snapshot().context("missing stage analysis")?;
    qa::record(
        out,
        "stage",
        "舞台人物生效，背屏海报保持不变",
        subject[1] >= 100 && screen[0] == 0,
        json!({"subject":subject,"screen":screen,"faces":a.context.faces.len(),"poses":a.context.poses.len()}),
    )?;
    all.save(out.join("stage-max.png"))?;
    base.save(out.join("stage-neutral.png"))?;
    // A real torso-and-arms crop exercises the no-face route separately.
    let mut src = qa::session(&qa::photo("DSC01881.jpg")?)?;
    let frame = qa::preview(&mut src, &Recipe::default(), EDGE)?;
    let crop = out.join("torso.png");
    imageops::crop_imm(&frame, 0, 540, 800, 660)
        .to_image()
        .save(&crop)?;
    let mut torso = qa::session(&crop)?;
    let on = qa::preview(&mut torso, &r, EDGE)?;
    let off = qa::preview(&mut torso, &Recipe::default(), EDGE)?;
    let a = torso
        .analysis_snapshot()
        .context("missing torso analysis")?;
    let arm = changes(&off, &on, [173, 320, 213, 380]);
    let bg = changes(&off, &on, [0, 0, 40, 230]);
    on.save(out.join("torso-max.png"))?;
    qa::record(
        out,
        "torso",
        "独立无脸画面仍处理前臂且不改背景",
        a.context.faces.is_empty() && arm[1] >= 10 && bg[0] == 0,
        json!({"faces":a.context.faces.len(),"poses":a.context.poses.len(),"arm":arm,"background":bg}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn body_hl() -> Result<()> {
    qa::run("body_hl", |out| {
        scene(
            out,
            "DSC06401",
            [651, 625, 694, 697],
            &[
                [500, 383, 583, 506],
                [465, 766, 555, 805],
                [37, 380, 99, 475],
                [540, 568, 573, 586],
            ],
            false,
        )?;
        scene(
            out,
            "DSC04061",
            [455, 742, 525, 800],
            &[
                [304, 254, 365, 346],
                [490, 496, 523, 551],
                [675, 51, 750, 180],
                [308, 400, 345, 408],
            ],
            false,
        )?;
        scene(
            out,
            "DSC01881",
            [173, 860, 213, 920],
            &[
                // The jaw curves inward at the chin. Keep the neck shadow
                // below its two corners out of the facial guard.
                [319, 284, 478, 445],
                [360, 445, 435, 474],
                [364, 1022, 395, 1083],
                [15, 32, 151, 264],
                [366, 519, 383, 539],
            ],
            true,
        )?;
        selection(out)?;
        ownership(out)?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
        let on = qa::preview(&mut s, &edit([100., 100., 100.]), EDGE)?;
        qa::record(
            out,
            "empty",
            "无皮肤画面保持原图",
            base == on,
            json!({"size":base.dimensions()}),
        )
    })
}
