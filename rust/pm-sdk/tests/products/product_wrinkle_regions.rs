//! Single-slider and combined SDK frames on the dedicated wrinkle portraits.
//! Rectangles are annotated on the original images, independent of the model or landmarks.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
struct Anchor {
    image: u8,
    key: &'static str,
    label: &'static str,
    cores: &'static [Rect],
    half_gain: f64,
}
const ANCHORS: [Anchor; 8] = [
    Anchor {
        image: 1,
        key: "ttw",
        label: "抬头纹",
        cores: &[[380, 245, 657, 338]],
        half_gain: 0.5,
    },
    Anchor {
        image: 6,
        key: "czw",
        label: "川字纹",
        cores: &[[450, 283, 571, 405]],
        half_gain: 0.5,
    },
    Anchor {
        image: 11,
        key: "yzw",
        label: "眼周纹",
        cores: &[[270, 456, 336, 511], [684, 452, 752, 513]],
        half_gain: 0.25,
    },
    Anchor {
        image: 16,
        key: "bbw",
        label: "鼻背纹",
        cores: &[[482, 408, 547, 508]],
        half_gain: 0.25,
    },
    Anchor {
        image: 21,
        key: "flw",
        label: "法令纹",
        cores: &[[388, 592, 430, 686], [581, 592, 633, 686]],
        half_gain: 0.25,
    },
    Anchor {
        image: 27,
        key: "ljw",
        label: "脸颊纹",
        cores: &[[296, 611, 346, 744], [710, 620, 750, 746]],
        half_gain: 0.25,
    },
    Anchor {
        image: 32,
        key: "mow",
        label: "木偶纹",
        cores: &[[366, 704, 408, 776], [608, 705, 645, 774]],
        half_gain: 0.5,
    },
    Anchor {
        image: 37,
        key: "zzw",
        label: "嘴周纹",
        cores: &[[431, 642, 490, 680], [535, 642, 589, 680]],
        half_gain: 0.25,
    },
];

fn render(session: &mut Session, keys: &[&str], amount: f32) -> Result<RgbaImage> {
    let mut recipe = Recipe::default();
    let p = &mut recipe.params;
    for key in keys {
        match *key {
            "ttw" => p.retouch_forehead_wrinkles = amount,
            "czw" => p.retouch_frown_wrinkles = amount,
            "yzw" => p.retouch_crow_feet = amount,
            "bbw" => p.retouch_nasal_wrinkles = amount,
            "flw" => p.retouch_nasolabial_folds = amount,
            "flw_left" => p.retouch_nasolabial_folds_left = amount,
            "flw_right" => p.retouch_nasolabial_folds_right = amount,
            "ljw" => p.retouch_cheek_wrinkles = amount,
            "mow" => p.retouch_marionette_lines = amount,
            "zzw" => p.retouch_perioral_wrinkles = amount,
            _ => unreachable!(),
        }
    }
    recipe.validate()?;
    qa::preview(session, &recipe, 1280)
}

fn difference(a: &RgbaImage, b: &RgbaImage) -> Result<Vec<u8>> {
    ensure!(a.dimensions() == b.dimensions(), "意外改变图像尺寸");
    Ok(a.pixels()
        .zip(b.pixels())
        .map(|(a, b)| {
            a[0].abs_diff(b[0])
                .max(a[1].abs_diff(b[1]))
                .max(a[2].abs_diff(b[2]))
        })
        .collect())
}

fn pixels([x0, y0, x1, y1]: Rect, w: u32) -> impl Iterator<Item = usize> {
    (y0..y1).flat_map(move |y| (x0..x1).map(move |x| (y * w + x) as usize))
}

fn board(
    out: &Path,
    name: &str,
    a: &RgbaImage,
    b: &RgbaImage,
    [l, t, r, bottom]: Rect,
) -> Result<()> {
    let w = r - l;
    RgbImage::from_fn(3 * w, bottom - t, |x, y| {
        let src = a.get_pixel(l + x % w, t + y);
        let dst = b.get_pixel(l + x % w, t + y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => src[c],
            1 => dst[c],
            _ => src[c].abs_diff(dst[c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{name}_x8.png")))?;
    Ok(())
}

// A smoothing edit can brighten a valley and darken a ridge. Measure signed
// alignment with the full edit and contrast against a fixed source neighbourhood.
fn detail(frame: &RgbaImage, i: usize) -> f64 {
    let w = frame.width() as usize;
    let luma = |j: usize| {
        let p = &frame.as_raw()[4 * j..4 * j + 3];
        0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
    };
    let mut sum = 0.;
    for d in [3, 6] {
        sum += luma(i - d) + luma(i + d) + luma(i - d * w) + luma(i + d * w);
    }
    luma(i) - sum / 8.
}

fn check_sides(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    anchor: &Anchor,
) -> Result<()> {
    let mut counts = [[0usize; 2]; 2];
    let mut fields = Vec::new();
    for (j, key) in ["flw_left", "flw_right"].into_iter().enumerate() {
        let frame = render(s, &[key], 100.)?;
        let d = difference(base, &frame)?;
        for (k, &rect) in anchor.cores.iter().enumerate() {
            counts[j][k] = pixels(rect, base.width()).filter(|&i| d[i] >= 3).count();
        }
        fields.push(d);
        board(out, key, base, &frame, [284, 506, 750, 795])?;
    }
    let joint = render(s, &["flw_left", "flw_right"], 100.)?;
    let linked_peak = difference(full, &joint)?.into_iter().max().unwrap_or(0);
    let overlap: u64 = fields[0]
        .iter()
        .zip(&fields[1])
        .map(|(a, b)| u64::from(*a.min(b)))
        .sum();
    let mass = fields
        .iter()
        .map(|d| d.iter().map(|&x| u64::from(x)).sum::<u64>())
        .min()
        .unwrap_or(0);
    qa::record(
        out,
        "wrinkles.flw.sides",
        "左右法令纹独立，双侧等强与联动一致",
        counts[0][0] >= 20
            && counts[1][1] >= 20
            && counts[0][1] == 0
            && counts[1][0] == 0
            && mass > 0
            && overlap * 20 <= mass
            && linked_peak == 0,
        json!({"image":anchor.image,"left_right_ge3":counts,"shared_mass":overlap,"smaller_mass":mass,"linked_peak":linked_peak}),
    )
}

fn positive(
    out: &Path,
    s: &mut Session,
    anchor: &Anchor,
    base: &RgbaImage,
    all: &RgbaImage,
    first: &RgbaImage,
) -> Result<()> {
    ensure!(base.dimensions() == (1024, 1024), "固定标注要求 1024×1024");
    let mut deltas = Vec::new();
    let mut target = None;
    let mut tiles = RgbImage::new(4 * 360, 2 * 400);
    for (j, a) in ANCHORS.iter().enumerate() {
        let single = render(s, &[a.key], 100.)?;
        let d = difference(base, &single)?;
        for y in 0..400 {
            for x in 0..360 {
                let v = d[((y * 2 + 120) * 1024 + x * 2 + 152) as usize].saturating_mul(8);
                tiles.put_pixel(
                    (j % 4) as u32 * 360 + x,
                    (j / 4) as u32 * 400 + y,
                    Rgb([v; 3]),
                );
            }
        }
        deltas.push(d);
        if a.key == anchor.key {
            target = Some(single);
        }
    }
    tiles.save(out.join(format!("{}_matrix_x8.png", anchor.key)))?;
    let full = target.context("missing target slider")?;
    let first_peak = difference(first, &full)?.into_iter().max().unwrap_or(0);
    let half = render(s, &[anchor.key], 50.)?;
    let k = ANCHORS.iter().position(|a| a.key == anchor.key).unwrap();
    let d = &deltas[k];
    let half_delta = difference(base, &half)?;
    let combined = difference(base, all)?;
    let mut peak = 0;
    let mut hits = 0;
    let mut half_hits = 0;
    let mut mass = 0u64;
    let mut shared = [0u64; 8];
    let mut core_mass = [0u64; 8];
    let (mut e0, mut e1, mut dot, mut power, mut joint) = (0., 0., 0., 0., 0.);
    for &rect in anchor.cores {
        for i in pixels(rect, base.width()) {
            peak = peak.max(d[i]);
            hits += usize::from(d[i] >= 3);
            half_hits += usize::from(half_delta[i] >= 3);
            mass += u64::from(d[i]);
            for j in 0..8 {
                shared[j] += u64::from(d[i].min(deltas[j][i]));
                core_mass[j] += u64::from(deltas[j][i]);
            }
            e0 += detail(base, i).powi(2);
            e1 += detail(&full, i).powi(2);
            for c in 4 * i..4 * i + 3 {
                let v = f64::from(base.as_raw()[c]);
                let f = f64::from(full.as_raw()[c]) - v;
                power += f * f;
                dot += f * (f64::from(half.as_raw()[c]) - v);
                joint += f * (f64::from(all.as_raw()[c]) - v);
            }
        }
    }
    let gain = dot / power.max(1.);
    let joint_gain = joint / power.max(1.);
    let contrast = (e1 / e0.max(1.)).sqrt();
    let mut key_overlap = shared.map(|v| v as f64 / mass.max(1) as f64);
    key_overlap[k] = 0.;
    let max_overlap = key_overlap.into_iter().fold(0., f64::max);
    let mut union_mass = 0u64;
    let mut all_mass = 0u64;
    let mut full_shared = [0u64; 8];
    for (i, &v) in combined.iter().enumerate() {
        let mut strongest = 0;
        for j in 0..8 {
            strongest = strongest.max(deltas[j][i]);
            full_shared[j] += u64::from(d[i].min(deltas[j][i]));
        }
        union_mass += u64::from(strongest);
        all_mass += u64::from(v);
    }
    let full_mass = full_shared[k];
    let full_overlap = full_shared.map(|v| (full_mass > 0).then(|| v as f64 / full_mass as f64));
    let joint_ratio = all_mass as f64 / union_mass.max(1) as f64;
    let keys = ANCHORS.each_ref().map(|a| a.key);
    let area = anchor.cores;
    let l = area.iter().map(|r| r[0]).min().unwrap() - 48;
    let t = area.iter().map(|r| r[1]).min().unwrap() - 48;
    let r = area.iter().map(|r| r[2]).max().unwrap() + 48;
    let b = area.iter().map(|r| r[3]).max().unwrap() + 48;
    board(out, anchor.key, base, &full, [l, t, r, b])?;
    qa::record(
        out,
        &format!("wrinkles.{}.response", anchor.key),
        anchor.label,
        hits >= 20 && e1 < e0 && (gain - anchor.half_gain).abs() <= 0.08 && first_peak == 0,
        json!({"image":anchor.image,"cores":area,"peak":peak,"count_ge3":hits,"half_ge3":half_hits,"half_projection":gain,"expected_half":anchor.half_gain,"detail_rms_ratio":contrast,"first_replay_peak":first_peak}),
    )?;
    qa::record(
        out,
        &format!("wrinkles.{}.isolation", anchor.key),
        "分区串扰与全开幅度",
        mass > 0
            && core_mass.iter().all(|m| *m <= mass)
            && max_overlap <= 0.05
            && (0.95..=1.05).contains(&joint_gain)
            && (0.95..=1.05).contains(&joint_ratio),
        json!({"image":anchor.image,"order":keys,"core_mass":core_mass,"core_overlap":key_overlap,"whole_frame_overlap":full_overlap,"combined_projection":joint_gain,"all_over_strongest":joint_ratio}),
    )?;
    if anchor.key == "flw" {
        check_sides(out, s, base, &full, anchor)?;
    }
    Ok(())
}

fn scene(out: &Path, id: u8, anchor: Option<&Anchor>) -> Result<()> {
    let root = qa::suites();
    let file = root.join(format!("face_wrinkles_50/images/face_wrinkles_{id:02}.png"));
    let mut s = qa::session(&file)?;
    // Exercise the requested zone before an all-on render can fill the shared face cache.
    let first = anchor.map(|a| render(&mut s, &[a.key], 100.)).transpose()?;
    let base = render(&mut s, &[], 0.)?;
    let all = render(&mut s, &ANCHORS.each_ref().map(|a| a.key), 100.)?;
    let delta = difference(&base, &all)?;
    let analysis = s
        .analysis_snapshot()
        .context("没有真实人脸分析，不能判断负例")?;
    let pts = analysis
        .context
        .faces
        .first()
        .and_then(|f| f.landmarks_194.as_deref())
        .filter(|p| p.len() == 194)
        .context("缺少 194 点，不能把漏检视为无误伤")?;
    ensure!(analysis.context.faces.len() == 1, "专属样本应为单人");
    let w = base.width();
    let h = base.height();
    let map = |[x, y]: [f32; 2]| {
        [
            (x + 0.5) * w as f32 / analysis.source_width as f32,
            (y + 0.5) * h as f32 / analysis.source_height as f32,
        ]
    };
    let ps: Vec<_> = pts.iter().copied().map(map).collect();
    let mut rect = [w, h, 0, 0];
    for &[x, y] in &ps {
        rect[0] = rect[0].min(x as u32);
        rect[1] = rect[1].min(y as u32);
        rect[2] = rect[2].max(x as u32 + 1).min(w);
        rect[3] = rect[3].max(y as u32 + 1).min(h);
    }
    ensure!(rect[2] > rect[0] && rect[3] > rect[1], "人脸框无效");
    let mut protected_peak = 0;
    for range in [18..26, 36..44, 73..95] {
        let len = range.len() as f32;
        let x = (ps[range.clone()].iter().map(|p| p[0]).sum::<f32>() / len) as u32;
        let y = (ps[range].iter().map(|p| p[1]).sum::<f32>() / len) as u32;
        ensure!(x > 4 && y > 4 && x + 4 < w && y + 4 < h, "五官保护框无效");
        for i in pixels([x - 4, y - 4, x + 5, y + 5], w) {
            protected_peak = protected_peak.max(delta[i]);
        }
    }
    let hits = pixels(rect, w).filter(|&i| delta[i] >= 3).count();
    let area = (rect[2] - rect[0]) * (rect[3] - rect[1]);
    let fp = 100. * hits as f64 / area as f64;
    let peak = delta.iter().max().copied().unwrap_or(0);
    let bg = pixels([0, 0, 80, 80], w)
        .chain(pixels([w - 80, 0, w, 80], w))
        .map(|i| delta[i])
        .max()
        .unwrap_or(0);
    board(out, &format!("{id:02}_all"), &base, &all, rect)?;
    qa::record(
        out,
        &format!("wrinkles.{id:02}.protected"),
        if anchor.is_none() {
            "无皱纹人脸全开误伤与保护区"
        } else {
            "全开五官与背景保护"
        },
        protected_peak == 0 && bg == 0 && (anchor.is_some() || fp <= 1.5),
        json!({"image":id,"rect":rect,"face_ge3":hits,"face_ge3_pct":fp,"peak":peak,"eye_mouth_peak":protected_peak,"background_peak":bg}),
    )?;
    if let (Some(a), Some(first)) = (anchor, first) {
        positive(out, &mut s, a, &base, &all, &first)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn wrinkle_regions() -> Result<()> {
    qa::run("wrinkle_regions", |out| {
        for a in &ANCHORS {
            scene(out, a.image, Some(a))?;
        }
        for i in 41..=50 {
            scene(out, i, None)?;
        }
        Ok(())
    })
}
