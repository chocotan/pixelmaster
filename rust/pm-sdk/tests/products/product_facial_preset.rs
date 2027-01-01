//! Facial presets are slider combinations. Use the desktop's actual half and
//! full recipes and measure the settled image independently of the warp grid.
use crate::qa;
use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{Recipe, Session};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};

const EDGE: u32 = 1500;
type Rect = [u32; 4];

fn open(name: &str, digest: &str) -> Result<Session> {
    let path = qa::photo(name)?;
    ensure!(
        format!("{:x}", Sha256::digest(fs::read(&path)?)) == digest,
        "{name}: verify the hand-placed measurement windows against the changed input"
    );
    qa::session(&path)
}

#[derive(Deserialize)]
struct Preset {
    variant: String,
    label: String,
    half: Value,
    on: Value,
}

fn recipe(params: &Value) -> Result<Recipe> {
    let r: Recipe = serde_json::from_value(json!({"version":2,"params":params}))?;
    r.validate()?;
    Ok(r)
}

fn catalog() -> Result<Vec<Preset>> {
    let path = std::env::var_os("PM_QA_CONTROL_LIST").context("missing desktop control list")?;
    let controls: Vec<Value> = serde_json::from_slice(&fs::read(path)?)?;
    let control = controls
        .iter()
        .find(|c| c["field"] == "facial_preset")
        .context("no face presets")?;
    let rows: Vec<Preset> = serde_json::from_value(control["cases"].clone())?;
    let ids: BTreeSet<_> = rows.iter().map(|r| r.variant.as_str()).collect();
    ensure!(
        rows.len() == 7 && ids == BTreeSet::from(["1", "2", "3", "4", "5", "6", "7"]),
        "review new or missing face presets"
    );
    Ok(rows)
}

fn changed(a: &RgbaImage, b: &RgbaImage, [l, t, r, end]: Rect) -> usize {
    (t..end)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&(x, y)| (0..3).any(|c| a.get_pixel(x, y)[c].abs_diff(b.get_pixel(x, y)[c]) >= 3))
        .count()
}

fn board(
    out: &Path,
    id: &str,
    base: &RgbaImage,
    half: &RgbaImage,
    full: &RgbaImage,
    [l, t, r, end]: Rect,
) -> Result<String> {
    let w = r - l;
    let name = format!("{id}.png");
    RgbImage::from_fn(w * 4, end - t, |x, y| {
        let (i, j) = (l + x % w, t + y);
        let (p, q) = (base.get_pixel(i, j), full.get_pixel(i, j));
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => p[c],
            1 => half.get_pixel(i, j)[c],
            2 => q[c],
            _ => p[c].abs_diff(q[c]).saturating_mul(8),
        }))
    })
    .save(out.join(&name))?;
    Ok(name)
}

#[derive(serde::Serialize)]
struct Features {
    eye_darkness: [u32; 2],
    nostril_separation: f32,
    mouth_width: u32,
    jaw_width: f32,
}

// These windows are hand placed on DSC01881 at a 1500 px long edge. Use
// separate nostril centroids and closed-contour widths so translation cannot
// stand in for narrowing. The eyelid apertures are dark on this photograph.
fn features(frame: &RgbaImage) -> Result<Features> {
    ensure!(
        frame.dimensions() == (1000, EDGE),
        "changed reference dimensions"
    );
    let green = |x, y| frame.get_pixel(x, y)[1];
    let darkness = |[l, t, r, b]: Rect| {
        (t..b)
            .flat_map(|y| (l..r).map(move |x| u32::from(90_u8.saturating_sub(green(x, y)))))
            .sum()
    };
    let center = |l, r| -> Result<f32> {
        let (mut sum, mut mass) = (0, 0);
        for x in l..r {
            for y in 459..491 {
                let weight = u32::from(75_u8.saturating_sub(green(x, y)));
                mass += weight;
                sum += weight * x;
            }
        }
        ensure!(mass > 0, "nostril not found");
        Ok(sum as f32 / mass as f32)
    };
    let width = |mut hits: std::ops::Range<u32>, keep: &dyn Fn(u32) -> bool| -> Result<u32> {
        let left = hits.find(|&x| keep(x)).context("missing left edge")?;
        let right = hits.rfind(|&x| keep(x)).context("missing right edge")?;
        Ok(right + 1 - left)
    };
    let mut jaw = 0;
    for y in 510..557 {
        jaw += width(335..655, &|x| green(x, y) >= 72)?;
    }
    Ok(Features {
        eye_darkness: [[390, 364, 482, 418], [512, 370, 603, 423]].map(darkness),
        nostril_separation: center(491, 538)? - center(450, 491)?,
        mouth_width: width(434..555, &|x| {
            (510..545).filter(|&y| green(x, y) < 94).count() >= 4
        })?,
        jaw_width: jaw as f32 / 47.,
    })
}

// One-step brightness-constancy fit in each weak sub-edit. Subtract a
// matched ablation, keeping every other part of the preset active.
fn shift(a: &RgbaImage, b: &RgbaImage, [l, t, r, end]: Rect, [dx, dy]: [u32; 2]) -> Result<f64> {
    let mean = |x, y| (f64::from(a.get_pixel(x, y)[1]) + f64::from(b.get_pixel(x, y)[1])) * 0.5;
    let (mut numer, mut denom) = (0., 0.);
    for y in t..end {
        for x in l..r {
            let g = (mean(x + dx, y + dy) - mean(x - dx, y - dy)) * 0.5;
            numer += g * (f64::from(a.get_pixel(x, y)[1]) - f64::from(b.get_pixel(x, y)[1]));
            denom += g * g;
        }
    }
    ensure!(denom > 0., "no edge for differential measurement");
    Ok(numer / denom)
}

fn sub_edits(out: &Path, s: &mut Session, p: &Preset, r: &Recipe, full: &RgbaImage) -> Result<()> {
    let mut ablation = |omit: fn(&mut Recipe)| -> Result<RgbaImage> {
        let mut a = r.clone();
        omit(&mut a);
        qa::preview(s, &a, EDGE)
    };
    let id = &p.variant;
    if matches!(id.as_str(), "2" | "4" | "6") {
        let nose = ablation(|a| a.params.nose_len = 0.)?;
        let upper_lip = ablation(|a| a.params.philtrum = 0.)?;
        let tip = shift(&nose, full, [456, 446, 531, 495], [0, 1])?;
        let lip = shift(&upper_lip, full, [453, 491, 534, 540], [0, 1])?;
        qa::record(
            out,
            &format!("{id}.vertical"),
            &format!("{} · 单独核实鼻尖和上唇上移", p.label),
            tip < 0. && lip < 0.,
            json!({"tip_delta_y":tip,"upper_lip_delta_y":lip,"nose_len":r.params.nose_len,"philtrum":r.params.philtrum}),
        )?;
    }
    if matches!(id.as_str(), "3" | "4") {
        let no_jaw = ablation(|a| a.params.hegu = 0.)?;
        let left = shift(&no_jaw, full, [357, 491, 410, 555], [1, 0])?;
        let right = shift(&no_jaw, full, [573, 496, 627, 561], [1, 0])?;
        qa::record(
            out,
            &format!("{id}.jaw"),
            &format!("{} · 去掉其他控件共同位移后两侧下颌向外", p.label),
            left < 0. && right > 0. && right - left > 0.3,
            json!({"left_delta_x":left,"right_delta_x":right,"hegu":r.params.hegu}),
        )?;
    }
    Ok(())
}

fn portrait(out: &Path, rows: &[Preset]) -> Result<()> {
    let mut s = open(
        "DSC01881.jpg",
        "0a44e3b824a703caeccf45928672bdfd43e04aa02ec8410ee44a4b2d1d3c4020",
    )?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    let neutral = features(&base)?;
    let mut previous: Vec<RgbaImage> = Vec::new();
    let face = [308, 226, 678, 641];
    for p in rows {
        let id = &p.variant;
        let half = qa::preview(&mut s, &recipe(&p.half)?, EDGE)?;
        let r = recipe(&p.on)?;
        let full = qa::preview(&mut s, &r, EDGE)?;
        let medium = features(&half)?;
        let high = features(&full)?;
        let file = board(out, id, &base, &half, &full, [300, 222, 700, 670])?;
        let sign = if id == "4" { 1. } else { -1. };
        let check = |f: &Features| {
            (0..2).all(|i| f.eye_darkness[i] > neutral.eye_darkness[i])
                && f.nostril_separation < neutral.nostril_separation
                && f.mouth_width < neutral.mouth_width
                && (f.jaw_width - neutral.jaw_width) * sign > 0.
        };
        let different = previous.iter().map(|im| changed(im, &full, face)).min();
        let half_count = changed(&base, &half, face);
        let full_count = changed(&base, &full, face);
        let guards = [
            [18, 24, 205, 172],
            [805, 30, 971, 165],
            [454, 660, 535, 704],
        ]
        .map(|bounds| changed(&base, &full, bounds) + changed(&base, &half, bounds));
        qa::record(
            out,
            &format!("{id}.portrait"),
            &format!("{} · 眼裂、鼻翼、嘴宽和下颌方向，远背景与话筒保护", p.label),
            check(&medium)
                && check(&high)
                && (high.jaw_width - medium.jaw_width) * sign > 0.
                && full_count > half_count
                && half_count > 500
                && guards == [0; 3]
                && different.is_none_or(|n| n > 500),
            json!({"board":file,"columns":["原图","50","100","差图 ×8"],"before":neutral,"half":medium,"full":high,
                "changed":[half_count,full_count],"guard_changes":guards,"min_previous_changes":different}),
        )?;
        sub_edits(out, &mut s, p, &r, &full)?;
        previous.push(full);
    }
    let reset = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    qa::record(
        out,
        "portrait.reset",
        "切换七款后归零逐像素还原",
        base == reset,
        Value::Null,
    )
}

fn pair(out: &Path, rows: &[Preset]) -> Result<()> {
    let mut s = open(
        "383A0158.jpg",
        "807a9f181191a35a883070cc1298cb0229cea7c08922fa6b7d106604a57b8fbd",
    )?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(base.dimensions() == (1000, EDGE), "changed pair dimensions");
    for p in rows {
        let mut r = recipe(&p.on)?;
        let all = qa::preview(&mut s, &r, EDGE)?;
        ensure!(all.dimensions() == base.dimensions());
        let a = s
            .analysis_snapshot()
            .context("missing analysis for two people")?;
        ensure!(a.context.faces.len() == 2, "expected two people");
        let mut faces = [[209, 325, 393, 553], [523, 310, 743, 544]];
        if a.context.faces[0].bbox[0] > a.context.faces[1].bbox[0] {
            faces.swap(0, 1);
        }
        let counts = faces.map(|rect| changed(&base, &all, rect));
        let mut images = RgbImage::new(2 * 565, 2 * 253);
        let mut place = |im: &RgbaImage, x: u32, y: u32| {
            let crop = RgbImage::from_fn(565, 253, |i, j| {
                let [r, g, b, _] = im.get_pixel(i + 196, j + 305).0;
                Rgb([r, g, b])
            });
            image::imageops::replace(&mut images, &crop, i64::from(565 * x), i64::from(253 * y));
        };
        place(&base, 0, 0);
        place(&all, 1, 0);
        for selected in [0, 1] {
            r.params.active_face = selected as f32;
            let on = qa::preview(&mut s, &r, EDGE)?;
            ensure!(on.dimensions() == base.dimensions());
            let selected_then_other = [faces[selected], faces[1 - selected]];
            let [target, other] = selected_then_other.map(|rect| changed(&base, &on, rect));
            place(&on, selected as u32, 1);
            qa::record(
                out,
                &format!("{}.pair.{selected}", p.variant),
                &format!("{} · 仅改变第 {} 张脸", p.label, selected + 1),
                target > 200 && other == 0,
                json!({"selected":target,"other":other,"rectangles":selected_then_other}),
            )?;
        }
        let file = format!("{}.pair.png", p.variant);
        images.save(out.join(&file))?;
        qa::record(
            out,
            &format!("{}.pair.all", p.variant),
            &format!("{} · 全选时两张脸均生效", p.label),
            counts.iter().all(|&n| n > 200),
            json!({"active":counts,"board":file,"panels":["原图","全选","第 1 人","第 2 人"]}),
        )?;
    }
    qa::record(
        out,
        "pair.reset",
        "双人分选后归零逐像素还原",
        qa::preview(&mut s, &Recipe::default(), EDGE)? == base,
        Value::Null,
    )
}

#[test]
#[ignore = "requires the desktop control catalog, two local photos, CPU ORT and wgpu"]
fn facial_preset() -> Result<()> {
    qa::run("facial_preset", |out| {
        let rows = catalog()?;
        portrait(out, &rows)?;
        pair(out, &rows)
    })
}
