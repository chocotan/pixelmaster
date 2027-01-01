//! Hair color unification. Regions are hand-marked on the unedited 640px
//! long-edge image. The two ombré crops have opposite reference locations.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1280;
struct Scene {
    id: &'static str,
    hair: Rect,
    protected: &'static [Rect],
    gradient: Option<(Rect, Rect, i32)>,
}

const SCENES: &[Scene] = &[
    Scene {
        id: "hair_col_neg_01",
        hair: [60, 30, 468, 640],
        protected: &[[207, 182, 319, 352], [235, 410, 275, 525], [0, 0, 50, 416]],
        gradient: Some(([234, 67, 302, 109], [340, 448, 413, 532], -100)),
    },
    Scene {
        id: "hair_col_pos_01",
        hair: [56, 14, 482, 640],
        protected: &[
            [179, 191, 285, 286],
            [211, 298, 278, 331],
            [257, 394, 283, 504],
            [0, 0, 42, 419],
        ],
        gradient: Some(([249, 73, 317, 113], [348, 416, 424, 527], 100)),
    },
    Scene {
        id: "DSC08947",
        hair: [93, 98, 281, 465],
        protected: &[
            [169, 194, 204, 231],
            [242, 201, 267, 219],
            [185, 279, 225, 307],
            [313, 255, 366, 275],
        ],
        gradient: None,
    },
    Scene {
        id: "383A0158",
        hair: [43, 100, 345, 337],
        protected: &[
            [111, 179, 137, 208],
            [254, 167, 279, 199],
            [224, 285, 320, 344],
            [176, 136, 218, 201],
        ],
        gradient: None,
    },
    Scene {
        id: "DSC05775",
        hair: [138, 112, 319, 295],
        protected: &[
            [201, 206, 236, 236],
            [112, 193, 143, 217],
            [163, 148, 173, 161],
            [177, 297, 236, 323],
        ],
        gradient: None,
    },
    Scene {
        id: "hair_col_pos_41",
        hair: [55, 15, 458, 640],
        protected: &[[203, 159, 317, 319], [229, 387, 302, 521], [0, 0, 54, 384]],
        gradient: None,
    },
    Scene {
        id: "hair_col_neg_41",
        hair: [48, 10, 472, 640],
        protected: &[[210, 175, 306, 318], [222, 388, 288, 494], [4, 5, 46, 285]],
        gradient: None,
    },
    Scene {
        id: "hair_col_pos_44",
        hair: [83, 16, 590, 640],
        protected: &[[257, 199, 394, 330], [287, 411, 365, 533], [8, 33, 90, 287]],
        gradient: None,
    },
    Scene {
        id: "20250614_0034",
        hair: [185, 40, 440, 265],
        protected: &[
            [285, 142, 340, 205],
            [252, 260, 363, 296],
            [79, 128, 168, 218],
        ],
        gradient: None,
    },
];

fn recipe(value: i32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_hair_color_unify = value as f32;
    r
}

fn scaled(r: Rect) -> Rect {
    r.map(|v| v * EDGE / 640)
}

fn inside([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn color(frame: &RgbaImage, rect: Rect) -> [f64; 3] {
    let [l, t, r, b] = scaled(rect);
    let mut sum = [0.; 3];
    for y in t..b {
        for x in l..r {
            for c in 0..3 {
                sum[c] += f64::from(frame[(x, y)][c]);
            }
        }
    }
    sum.map(|v| v / f64::from((r - l) * (b - t)))
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>().sqrt()
}

fn compare(
    base: &RgbaImage,
    full: &RgbaImage,
    orig: &RgbaImage,
    actual: &RgbaImage,
) -> Result<(f64, f64, u8)> {
    ensure!(
        [full, orig, actual]
            .iter()
            .all(|i| i.dimensions() == base.dimensions()),
        "画幅与原片不符"
    );
    let (mut xy, mut xx, mut yy, mut peak) = (0., 0., 0., 0u8);
    for ((&p, &q), (&a, &b)) in base
        .iter()
        .zip(full.iter())
        .zip(orig.iter().zip(actual.iter()))
    {
        let x = f64::from(q) - f64::from(p);
        let y = f64::from(b) - f64::from(a);
        xy += x * y;
        xx += x * x;
        yy += y * y;
        peak = peak.max(b.abs_diff(q));
    }
    Ok((xy / (xx * yy).sqrt().max(1.), xy / xx.max(1.), peak))
}

fn variants(
    out: &Path,
    s: &mut Session,
    id: &str,
    base: &RgbaImage,
    full: &RgbaImage,
    amount: i32,
) -> Result<()> {
    for value in [amount / 4, amount / 2, amount * 3 / 4] {
        let frame = qa::preview(s, &recipe(value), EDGE)?;
        let (cos, gain, _) = compare(base, full, base, &frame)?;
        let error = base
            .iter()
            .zip(full.iter())
            .zip(frame.iter())
            .map(|((&a, &b), &c)| {
                // A saturated endpoint only bounds the pre-clamp delta.
                // The intermediate value must obey the bound and direction.
                let e = f64::from(c)
                    - f64::from(a)
                    - (f64::from(b) - f64::from(a)) * f64::from(value.abs()) / 100.;
                match b {
                    0 => e.max(0.),
                    255 => (-e).max(0.),
                    _ => e.abs(),
                }
            })
            .fold(0f64, f64::max);
        qa::record(
            out,
            &format!("hair_uniform.{id}.slider{value}"),
            "双向强度插值与量化",
            cos >= 0.98 && (gain - f64::from(value.abs()) / 100.).abs() <= 0.04 && error <= 1.,
            json!({"cos":cos,"gain":gain,"max_error":error}),
        )?;
    }
    let mut tiny = recipe(0);
    tiny.params.retouch_hair_color_unify = (amount as f32) * 0.0005;
    let inactive = qa::preview(s, &tiny, EDGE)?;
    qa::record(
        out,
        &format!("hair_uniform.{id}.neutral"),
        "中点附近保留输入字节",
        inactive == *base,
        json!({"value":tiny.params.retouch_hair_color_unify}),
    )?;
    for (op, turns, h) in [
        ("rotate", 1, false),
        ("mirror", 0, true),
        ("transpose", 1, true),
    ] {
        let mut render = |u| -> Result<RgbaImage> {
            let mut r = recipe(u);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            let mut f = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut f);
            }
            Ok(if turns == 1 {
                imageops::rotate270(&f)
            } else {
                f
            })
        };
        let orig = render(0)?;
        let edited = render(amount)?;
        let (cos, gain, peak) = compare(base, full, &orig, &edited)?;
        qa::record(
            out,
            &format!("hair_uniform.{id}.{op}"),
            "画布还原后发根与发尾方向、幅度一致",
            orig == *base && cos >= 0.99 && (gain - 1.).abs() <= 0.05 && peak <= 1,
            json!({"base_equal":orig==*base,"cos":cos,"gain":gain,"peak":peak}),
        )?;
    }
    let r = recipe(amount);
    let file = out.join(format!("{id}_export.png"));
    s.export(
        &r,
        ExportOptions {
            path: file.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(file)?.to_rgba8();
    let frame = s.render_region(&r, 235, 53, 546, 966, false)?;
    let crop = imageops::crop_imm(&exported, 235, 53, 546, 966).to_image();
    let small = qa::preview(s, &r, EDGE / 2)?;
    let initial = qa::preview(s, &recipe(0), EDGE / 2)?;
    let shrink = |f: &RgbaImage| {
        imageops::resize(
            f,
            small.width(),
            small.height(),
            imageops::FilterType::Triangle,
        )
    };
    let (cos, gain, peak) = compare(&shrink(base), &shrink(full), &initial, &small)?;
    let reset = qa::preview(s, &recipe(0), EDGE)?;
    let again = qa::preview(s, &r, EDGE)?;
    let crop_equal = &frame.rgba == crop.as_raw();
    qa::record(
        out,
        &format!("hair_uniform.{id}.export"),
        "缩放后同向等幅，原尺寸预览、导出与局部裁片一致",
        exported == *full
            && crop_equal
            && reset == *base
            && again == *full
            && cos >= 0.98
            && (gain - 1.).abs() <= 0.05,
        json!({"export_equal":exported==*full,"crop_equal":crop_equal,"reset":reset==*base,
            "replay":again==*full,"half_cos":cos,"half_gain":gain,"half_peak":peak}),
    )?;
    Ok(())
}

fn scene(out: &Path, a: &Scene) -> Result<()> {
    let id = a.id;
    let source = if id.starts_with("hair_col_") {
        let (feature, _) = id.rsplit_once('_').unwrap();
        qa::suites().join(format!("{feature}_50/images/{id}.png"))
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let input = out.join(format!("{id}_input.png"));
    image::open(source)?
        .resize(EDGE, EDGE, imageops::FilterType::Triangle)
        .to_rgb8()
        .save(&input)?;
    let mut s = qa::session(&input)?;
    let cold = s.analysis_snapshot().is_none();
    let neg = qa::preview(&mut s, &recipe(-100), EDGE)?;
    let analysis = s.analysis_snapshot().context("首次编辑无分析结果")?;
    let bank = analysis.bank().context("缺少发丝及人物分区")?;
    for slot in 0..bank.slots() {
        let mask = RgbImage::from_fn(analysis.proxy_width, analysis.proxy_height, |x, y| {
            let i = (y * analysis.proxy_width + x) as usize;
            let px = bank.slot(i, slot);
            Rgb([
                px[Sem::Hair as usize],
                px[Sem::AllSkin as usize].max(px[Sem::Clothes as usize]),
                analysis.hat_mask.as_ref().map_or(0, |h| h[i]),
            ])
        });
        if mask.pixels().any(|p| p[0] > 12) {
            mask.save(out.join(format!("{id}_{slot}_hair_skincloth_hat.png")))?;
            let owned = analysis.fine_masks.body_hair_owner(slot);
            RgbImage::from_fn(analysis.proxy_width, analysis.proxy_height, |x, y| {
                let p = bank.slot((y * analysis.proxy_width + x) as usize, slot);
                Rgb([
                    p[Sem::Hair as usize],
                    p[Sem::WholePerson as usize],
                    owned.map_or(255, |f| {
                        let [l, t, r, b] = f.rect;
                        if (l..r).contains(&x) && (t..b).contains(&y) {
                            f.sample(x, y, FineSemantic::BodyHairOwner)
                        } else {
                            255
                        }
                    }),
                ])
            })
            .save(out.join(format!("{id}_{slot}_hair_person_owner.png")))?;
        }
    }
    let faces = &analysis.context.faces;
    let base = qa::preview(&mut s, &recipe(0), EDGE)?;
    let pos = qa::preview(&mut s, &recipe(100), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(
        neg.dimensions() == (w, h) && pos.dimensions() == (w, h) && w.max(h) == EDGE,
        "编辑改变了图像尺寸"
    );
    let hair = scaled(a.hair);
    let guards: Vec<_> = a.protected.iter().copied().map(scaled).collect();
    for &[l, t, r, b] in guards.iter().chain([&hair]) {
        ensure!(l < r && r <= w && t < b && b <= h, "空标注或标注越界");
    }
    let mut guard = vec![0u8; guards.len()];
    let mut active = [0usize; 2];
    let mut peak = [0u8; 2];
    let (mut outside, mut alpha, mut different) = (0u8, 0u8, 0usize);
    let mut worst = [0, 0];
    for (x, y, p) in base.enumerate_pixels() {
        different += usize::from(neg[(x, y)] != pos[(x, y)]);
        for (k, im) in [&neg, &pos].iter().enumerate() {
            let q = im[(x, y)];
            alpha = alpha.max(p[3].abs_diff(q[3]));
            let d = (0..3).map(|c| p[c].abs_diff(q[c])).max().unwrap();
            if d == 0 {
                continue;
            }
            if inside(hair, x, y) {
                active[k] += usize::from(d >= 3);
                peak[k] = peak[k].max(d);
            } else if d > outside {
                outside = d;
                worst = [x, y];
            }
            for (idx, &rect) in guards.iter().enumerate() {
                if inside(rect, x, y) {
                    guard[idx] = guard[idx].max(d);
                }
            }
        }
    }
    // A hard negative is defined for its own endpoint. A tip-reference edit
    // can still change a root-reference control and vice versa.
    let control = match id {
        "hair_col_pos_41" | "hair_col_pos_44" => Some(1),
        "hair_col_neg_41" => Some(0),
        _ => None,
    };
    let activity = match control {
        Some(i) => peak[i] < 8,
        None => different >= 40 && active.iter().all(|&n| n >= 40),
    };
    qa::record(
        out,
        &format!("hair_uniform.{id}.response"),
        "首次启用发色统一与反向切换，均匀发色避免明显改色",
        cold && !faces.is_empty() && activity,
        json!({"cold":cold,"faces":faces.len(),"control_endpoint":control,"ge3_neg_pos":active,
         "peak_neg_pos":peak,"different":different,"hair":hair}),
    )?;
    qa::record(
        out,
        &format!("hair_uniform.{id}.guard"),
        "五官、手、配饰、服装、背景与透明度保护",
        guard.iter().all(|&v| v == 0) && alpha == 0 && outside <= 1,
        json!({"rects":guards,"guard_peaks":guard,"outside":outside,"worst":worst,"alpha":alpha}),
    )?;
    let [l, t, r, b] = hair;
    let width = r - l;
    RgbImage::from_fn(width * 5, b - t, |x, y| {
        let at = (l + x % width, t + y);
        Rgb([0, 1, 2].map(|c| match x / width {
            0 => neg[at][c],
            1 => base[at][c],
            2 => pos[at][c],
            3 => neg[at][c].abs_diff(base[at][c]).saturating_mul(8),
            _ => pos[at][c].abs_diff(base[at][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_neg_off_pos_x8.png")))?;
    if let Some((root, tip, u)) = a.gradient {
        let full = if u < 0 { &neg } else { &pos };
        let (target, reference) = if u < 0 { (root, tip) } else { (tip, root) };
        let before = color(&base, target);
        let after = color(full, target);
        let src = color(&base, reference);
        let dst = color(full, reference);
        let gap = distance(before, src);
        let shift = distance(before, after);
        let drift = distance(src, dst);
        qa::record(
            out,
            &format!("hair_uniform.{id}.direction"),
            "发根和发尾色差收窄，校正区比参照区变化更大",
            gap > 20. && shift > drift && distance(after, src) < gap && distance(after, dst) < gap,
            json!({"amount":u,"target":scaled(target),"reference":scaled(reference),"target_before":before,
             "target_after":after,"reference_before":src,"reference_after":dst,"shift":shift,"drift":drift,
             "gap_before":gap,"gap_after":distance(after,dst)}),
        )?;
        variants(out, &mut s, id, &base, full, u)?;
    }
    if id == "383A0158" {
        ensure!(faces.len() == 2, "合影须检测到双人");
        let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
        let crop = |f: &RgbaImage| imageops::crop_imm(f, 440, 214, 230, 278).to_image();
        let mut draw = |i| -> Result<RgbaImage> {
            let mut r = recipe(100);
            r.params.active_face = i as f32;
            Ok(crop(&qa::preview(&mut s, &r, EDGE)?))
        };
        let l = draw(left)?;
        let r = draw(1 - left)?;
        let (cos, gain, peak) = compare(&crop(&base), &crop(&pos), &crop(&base), &r)?;
        r.save(out.join("selected.png"))?;
        qa::record(
            out,
            "hair_uniform.selection",
            "合影中所选人物独立生效，另一人保持原样",
            l == crop(&base) && peak <= 1 && cos >= 0.99 && (gain - 1.).abs() <= 0.05 && l != r,
            json!({"left":left,"excluded":l==crop(&base),"selected":r==crop(&pos),"distinct":l!=r,
                "cos":cos,"gain":gain,"peak":peak}),
        )?;
    }
    Ok(())
}

fn native(out: &Path) -> Result<()> {
    let file = qa::photo("20250614_0034.jpg")?;
    let size = image::image_dimensions(&file)?;
    let mut s = qa::session(&file)?;
    let [l, t, r, b] = [195, 47, 435, 302].map(|v| v * size.0.max(size.1) / 640);
    let (w, h) = (r - l, b - t);
    let edit = recipe(100);
    // Retouch regions are capped at 1536 per edge. Request identical
    // native sampling phases for the active and neutral tiles.
    let draw = |s: &mut Session, settings: &Recipe| -> Result<RgbaImage> {
        let mut result = RgbaImage::new(w, h);
        for y in (t..b).step_by(1280) {
            for x in (l..r).step_by(1280) {
                let (tw, th) = ((r - x).min(1280), (b - y).min(1280));
                let f = s.render_region(settings, x, y, tw, th, false)?;
                ensure!(
                    (f.origin_x, f.origin_y, f.pixel_width, f.pixel_height) == (x, y, tw, th)
                        && (f.full_width, f.full_height) == size,
                    "裁片与原片像素坐标不一致"
                );
                let patch = RgbaImage::from_raw(tw, th, f.rgba).context("局部渲染长度不符")?;
                imageops::replace(&mut result, &patch, i64::from(x - l), i64::from(y - t));
            }
        }
        Ok(result)
    };
    let tile = draw(&mut s, &edit)?;
    let raw = draw(&mut s, &recipe(0))?;
    tile.save(out.join("native_tile.png"))?;
    raw.save(out.join("native_off.png"))?;
    let dst = out.join("native.png");
    s.export(
        &edit,
        ExportOptions {
            path: dst.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(dst)?.into_rgba8();
    ensure!(exported.dimensions() == size, "原尺寸导出画幅变化");
    let crop = imageops::crop_imm(&exported, l, t, w, h).to_image();
    let peak = tile
        .iter()
        .zip(crop.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    let mut active = 0usize;
    let mut lectern = 0;
    let [x0, y0, x1, y1] = [252, 260, 363, 296].map(|v| v * size.0.max(size.1) / 640);
    for (i, (a, b)) in raw
        .as_raw()
        .chunks_exact(4)
        .zip(tile.as_raw().chunks_exact(4))
        .enumerate()
    {
        let d = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
        active += usize::from(d >= 3);
        if inside([x0, y0, x1, y1], l + i as u32 % w, t + i as u32 / w) {
            lectern = lectern.max(d);
        }
    }
    qa::record(
        out,
        "hair_uniform.native",
        "原片实际尺寸裁片与 PNG 导出，前景谱架不染色",
        active >= 40 && peak <= 1 && lectern == 0,
        json!({"size":size,"region":[l,t,r,b],"ge3":active,"peak":peak,"stand_peak":lectern}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_uniform() -> Result<()> {
    qa::run("hair_uniform", |out| {
        for a in SCENES {
            scene(out, a).with_context(|| format!("发色统一 {}", a.id))?;
        }
        native(out)
    })
}
