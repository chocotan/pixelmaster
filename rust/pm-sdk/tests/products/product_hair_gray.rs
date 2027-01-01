//! Gray root coverage and dyed-hair protection on the actual composited SDK frame.
//! Rectangles were marked on the unedited image at a 512 px long edge.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{LocalToneSemantic as Sem, FACE_PROTECTION};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1280;
type Rect = [u32; 4];

fn recipe(amount: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_hair_gray = amount;
    r
}

fn compare(a: &RgbaImage, b: &RgbaImage, c: &RgbaImage, d: &RgbaImage) -> Result<(f64, f64, u8)> {
    ensure!(
        [b, c, d].iter().all(|p| p.dimensions() == a.dimensions()),
        "预览画幅不符"
    );
    let (mut xx, mut xy, mut yy, mut peak) = (0., 0., 0., 0);
    for ((&p, &q), (&r, &s)) in a.iter().zip(b.iter()).zip(c.iter().zip(d.iter())) {
        let x = f64::from(q) - f64::from(p);
        let y = f64::from(s) - f64::from(r);
        xx += x * x;
        xy += x * y;
        yy += y * y;
        peak = peak.max(q.abs_diff(s));
    }
    Ok((
        xy / (xx * yy).sqrt().max(1.),
        (yy / xx.max(1.)).sqrt(),
        peak,
    ))
}

fn replay(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    for strength in [25., 50., 75.] {
        let edit = qa::preview(s, &recipe(strength), EDGE)?;
        let (cos, ratio, _) = compare(base, full, base, &edit)?;
        qa::record(
            out,
            &format!("hair_gray.slider.{strength}"),
            "白发压暗量随滑块成比例变化",
            cos >= 0.98 && (ratio - f64::from(strength) / 100.).abs() <= 0.05,
            json!({"cos":cos,"ratio":ratio}),
        )?;
    }
    for (name, turns, h, v) in [
        ("r90", 1, false, false),
        ("r180", 2, false, false),
        ("r270", 3, false, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
        ("r90_mirror", 1, true, false),
        ("r270_mirror", 3, true, false),
    ] {
        let mut draw = |degree| -> Result<RgbaImage> {
            let mut r = recipe(degree);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut image = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut image);
            }
            if v {
                imageops::flip_vertical_in_place(&mut image);
            }
            Ok(match turns {
                1 => imageops::rotate270(&image),
                2 => imageops::rotate180(&image),
                3 => imageops::rotate90(&image),
                _ => image,
            })
        };
        let orig = draw(0.)?;
        let edit = draw(100.)?;
        let (cos, ratio, peak) = compare(base, full, &orig, &edit)?;
        qa::record(
            out,
            &format!("hair_gray.{name}"),
            "旋转镜像还原后白发位置、强度和底图一致",
            orig == *base && cos >= 0.99 && (0.95..=1.05).contains(&ratio) && peak <= 1,
            json!({"base_equal":orig==*base,"cos":cos,"ratio":ratio,"peak":peak}),
        )?;
    }
    let path = out.join("export.png");
    s.export(
        &recipe(100.),
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let export = image::open(path)?.to_rgba8();
    let reset = qa::preview(s, &recipe(0.), EDGE)?;
    let again = qa::preview(s, &recipe(100.), EDGE)?;
    qa::record(
        out,
        "hair_gray.export",
        "原尺寸导出、归零及重开逐字节一致",
        export == *full && reset == *base && again == *full,
        json!({"export":export==*full,"reset":reset==*base,"again":again==*full}),
    )?;
    let small = qa::preview(s, &recipe(0.), EDGE / 2)?;
    let edit = qa::preview(s, &recipe(100.), EDGE / 2)?;
    let shrink = |p: &RgbaImage| {
        imageops::resize(
            p,
            small.width(),
            small.height(),
            imageops::FilterType::Triangle,
        )
    };
    let (cos, ratio, _) = compare(&shrink(base), &shrink(full), &small, &edit)?;
    qa::record(
        out,
        "hair_gray.scale",
        "缩小预览仍准确覆盖发根",
        cos >= 0.85 && (0.8..=1.2).contains(&ratio),
        json!({"cos":cos,"ratio":ratio,"size":[small.width(),small.height()]}),
    )
}

// Keep the two previously marked gray roots on opposite halves. Selection
// must follow the actual detected face IDs, regardless of detection order.
fn paired_selection(out: &Path) -> Result<()> {
    let mut pair = RgbImage::new(1024, 640);
    for (i, id) in ["hair_gray_01", "hair_gray_09"].into_iter().enumerate() {
        let photo = image::open(qa::suites().join(format!("hair_gray_50/images/{id}.png")))?;
        let reduced = photo
            .resize_exact(512, 640, imageops::FilterType::Triangle)
            .to_rgb8();
        imageops::replace(&mut pair, &reduced, i as i64 * 512, 0);
    }
    let path = out.join("paired.png");
    pair.save(&path)?;
    let mut session = qa::session(&path)?;
    let both = qa::preview(&mut session, &recipe(100.), EDGE)?;
    let base = qa::preview(&mut session, &recipe(0.), EDGE)?;
    let analysis = session.analysis_snapshot().context("双人场景缺失分析")?;
    let faces = &analysis.context.faces;
    ensure!(faces.len() == 2, "双人场景实际识别 {} 张人脸", faces.len());
    let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
    for (i, slot) in [left, 1 - left].into_iter().enumerate() {
        let mut r = recipe(100.);
        r.params.active_face = slot as f32;
        let on = qa::preview(&mut session, &r, EDGE)?;
        let (mut active, mut leak, mut peak) = (0usize, 0u8, 0u8);
        for (x, y, q) in on.enumerate_pixels() {
            let diff =
                |img: &RgbaImage| (0..3).map(|c| q[c].abs_diff(img[(x, y)][c])).max().unwrap();
            if x / 512 == i as u32 {
                active += usize::from(diff(&base) >= 3);
                peak = peak.max(diff(&both));
            } else {
                leak = leak.max(diff(&base));
            }
        }
        qa::record(
            out,
            &format!("hair_gray.selection.{i}"),
            "双人分别选择，未选人物保持原图",
            active >= 20 && leak == 0 && peak <= 1,
            json!({"face":slot,"ge3":active,"other_peak":leak,"all_vs_one":peak}),
        )?;
    }
    Ok(())
}

fn inspect(out: &Path, id: &str, target: Option<Rect>) -> Result<()> {
    let path = if id.starts_with("hair_gray_") {
        qa::suites().join(format!("hair_gray_50/images/{id}.png"))
    } else if let Some(stem) = id.strip_prefix("ffhq_") {
        qa::data_root().join(format!(
            "shared/ffhq/google-drive/images1024x1024/{}000/{stem}.png",
            &stem[..2]
        ))
    } else {
        qa::photo(&format!("{id}.jpg"))?
    };
    let mut s = qa::session(&path)?;
    let cold = s.analysis_snapshot().is_none();
    if id == "hair_gray_01" && cold {
        // The exact boundary may need a no-face fallback. The small
        // neighboring values cannot be distinguished by 8-bit output alone.
        let below = s
            .prepare_render_analysis_job(&recipe(0.0999), false)?
            .is_some();
        let boundary = s
            .prepare_render_analysis_job(&recipe(0.1), false)?
            .is_some();
        let above = s
            .prepare_render_analysis_job(&recipe(0.1001), false)?
            .is_some();
        qa::record(
            out,
            "hair_gray.threshold",
            "低于 0.1% 不请求分析，临界点需判定是否为背影",
            !below && boundary && above && s.analysis_snapshot().is_none(),
            json!({"below":below,"boundary":boundary,"above":above}),
        )?;
    }
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let a = s.analysis_snapshot().context("白发首次编辑后缺失分析")?;
    let bank = a.bank().context("缺少发区分割")?;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let (w, h) = base.dimensions();
    ensure!(full.dimensions() == (w, h), "白发改变画幅");
    let target = target.map(|rect| rect.map(|v| (v * w.max(h) + 256) / 512));
    let mut peaks = [0u8; 4];
    let mut affected_core = 0u32;
    let (mut hit, mut dark, mut affected, mut hair_area, mut peak) = (0u32, 0f64, 0u32, 0u32, 0u8);
    let (pw, ph) = (a.proxy_width, a.proxy_height);
    let mask = RgbImage::from_fn(pw, ph, |x, y| {
        let mut m = [0; 3];
        for slot in 0..bank.slots() {
            let p = bank.slot((y * pw + x) as usize, slot);
            m[0] = m[0].max(p[Sem::Hair as usize]);
            m[1] = m[1].max(p[Sem::WholePerson as usize]);
            for part in FACE_PROTECTION {
                m[2] = m[2].max(p[part as usize]);
            }
        }
        Rgb(m)
    });
    for (x, y, p) in base.enumerate_pixels() {
        let q = full[(x, y)];
        let m = mask[((2 * x + 1) * pw / (2 * w), (2 * y + 1) * ph / (2 * h))];
        let d = (0..3).map(|i| p[i].abs_diff(q[i])).max().unwrap();
        peaks[0] = peaks[0].max(p[3].abs_diff(q[3]));
        if m[2] >= 192 {
            peaks[1] = peaks[1].max(d);
        }
        if m[1] == 0 {
            peaks[2] = peaks[2].max(d);
        }
        if m[0] == 0 {
            peaks[3] = peaks[3].max(d);
        }
        affected += u32::from(d >= 3);
        affected_core += u32::from(d >= 3 && m[0] >= 128);
        hair_area += u32::from(m[0] >= 128);
        if target.is_none_or(|[l, t, r, b]| x >= l && y >= t && x < r && y < b) {
            hit += u32::from(d >= 3);
            peak = peak.max(d);
            for (i, k) in [0.299, 0.587, 0.114].into_iter().enumerate() {
                dark += k * (f64::from(p[i]) - f64::from(q[i]));
            }
        }
    }
    let fraction = 100. * f64::from(affected_core) / f64::from(hair_area.max(1));
    let boxes: Vec<_> = a.context.faces.iter().map(|face| face.bbox).collect();
    let ok = hair_area >= 64
        && if target.is_some() {
            hit >= 20 && dark > 0. && peak >= 8
        } else {
            fraction <= 1.5 && peak <= 4
        };
    qa::record(
        out,
        &format!("hair_gray.{id}.effect"),
        if target.is_some() {
            "暖白或灰发根变暗"
        } else {
            "彩色假发、漂染及天然浅发保护"
        },
        ok,
        json!({"cold":cold,"faces":boxes,"source":[a.source_width,a.source_height],"size":[w,h],"target":target,"ge3":affected,"core_ge3":affected_core,"hair_area":hair_area,"ge3_hair_pct":fraction,"target_ge3":hit,"peak":peak,"sum_dark":dark}),
    )?;
    qa::record(
        out,
        &format!("hair_gray.{id}.guard"),
        "五官、背景、发区外和透明度不变",
        peaks == [0; 4],
        json!({"order":["alpha","organs","background","outside_hair"],"peaks":peaks}),
    )?;
    mask.save(out.join(format!("{id}_mask.png")))?;
    RgbImage::from_fn(3 * w, h, |x, y| {
        let pos = (x % w, y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => base[pos][c],
            1 => full[pos][c],
            _ => base[pos][c].abs_diff(full[pos][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_off_on_x8.png")))?;
    if id == "hair_gray_01" {
        let boundary = qa::preview(&mut s, &recipe(0.1), EDGE)?;
        qa::record(
            out,
            "hair_gray.face_boundary",
            "已识别人脸在 0.1% 临界点保持原图",
            !boxes.is_empty() && boundary == base,
            json!({"faces":boxes.len(),"identical":boundary==base}),
        )?;
        replay(out, &mut s, &base, &full)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_gray() -> Result<()> {
    qa::run("hair_gray", |out| {
        for (id, target) in [
            ("hair_gray_01", Some([142, 63, 259, 99])),
            ("hair_gray_02", Some([218, 76, 277, 111])),
            ("hair_gray_09", Some([210, 42, 264, 78])),
            ("hair_gray_19", Some([83, 125, 114, 190])),
            ("hair_gray_24", Some([83, 143, 106, 192])),
            ("hair_gray_25", Some([149, 108, 168, 169])),
            ("hair_gray_32", Some([185, 53, 291, 89])),
            ("hair_gray_33", Some([90, 120, 112, 164])),
            ("ffhq_04160", Some([56, 166, 96, 295])),
            ("ffhq_00144", Some([59, 96, 98, 197])),
            ("hair_gray_41", None),
            ("hair_gray_42", None),
            ("hair_gray_43", None),
            ("hair_gray_44", None),
            ("hair_gray_45", None),
            ("hair_gray_46", None),
            ("hair_gray_47", None),
            ("hair_gray_48", None),
            ("hair_gray_49", None),
            ("hair_gray_50", None),
            ("DSC02590", None),
            ("DSC02617", None),
            ("DSC04037", None),
            ("DSC04115", None),
            ("DSC04584", None),
            ("DSC05832", None),
            ("DSC05221", None),
        ] {
            inspect(out, id, target).with_context(|| format!("祛白发 {id}"))?;
        }
        paired_selection(out)
    })
}
