//! Hair gloss. The manually marked regions are in the original photo's
//! orientation, scaled to a 600 px long edge. Metrics use full SDK pixels.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1200;
struct Scene {
    id: &'static str,
    head: Rect,
    strands: Rect,
    guards: &'static [Rect],
}

const SCENES: &[Scene] = &[
    Scene {
        id: "20250614_0034",
        head: [180, 40, 414, 241],
        strands: [253, 69, 318, 86],
        guards: &[
            [261, 117, 322, 199],
            [108, 243, 391, 305],
            [405, 44, 492, 201],
        ],
    },
    Scene {
        id: "DSC04955",
        head: [94, 125, 302, 366],
        strands: [157, 171, 203, 196],
        guards: &[
            [154, 218, 204, 251],
            // The upper left corner of the palm is covered by a curl.
            [142, 289, 177, 318],
            [136, 298, 142, 318],
            [225, 131, 270, 191],
        ],
    },
    Scene {
        id: "DSC09589",
        head: [144, 55, 305, 226],
        strands: [195, 83, 233, 105],
        guards: &[
            [185, 150, 219, 178],
            [108, 207, 133, 235],
            [309, 70, 380, 279],
        ],
    },
    Scene {
        id: "DSC02385",
        head: [104, 36, 320, 258],
        strands: [255, 151, 279, 206],
        guards: &[
            [182, 159, 230, 209],
            [146, 71, 169, 88],
            // A lock of blond hair lies over the left rim of the yellow clip.
            [168, 113, 176, 127],
            [164, 120, 168, 127],
            [50, 358, 112, 394],
        ],
    },
    Scene {
        id: "DSC08947",
        head: [95, 94, 262, 438],
        strands: [138, 133, 189, 154],
        guards: &[
            [157, 190, 187, 219],
            [220, 191, 241, 198],
            [150, 255, 198, 300],
        ],
    },
    Scene {
        id: "383A0158",
        head: [35, 90, 320, 310],
        strands: [137, 219, 151, 272],
        guards: &[
            [104, 170, 132, 190],
            [236, 160, 264, 192],
            [201, 238, 283, 294],
            [69, 322, 245, 433],
        ],
    },
];

fn recipe(value: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_hair_gloss = value;
    r
}

fn contains([l, t, r, b]: Rect, x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

fn similarity(
    a: &RgbaImage,
    b: &RgbaImage,
    c: &RgbaImage,
    d: &RgbaImage,
) -> Result<(f64, f64, u8)> {
    ensure!(
        [b, c, d].iter().all(|f| f.dimensions() == a.dimensions()),
        "头发光泽比较画幅不一致"
    );
    let (mut aa, mut bb, mut ab, mut peak) = (0f64, 0f64, 0f64, 0u8);
    for (((&x, &y), &u), &v) in a.iter().zip(b.iter()).zip(c.iter()).zip(d.iter()) {
        let p = f64::from(y) - f64::from(x);
        let q = f64::from(v) - f64::from(u);
        aa += p * p;
        ab += p * q;
        bb += q * q;
        peak = peak.max(y.abs_diff(v));
    }
    Ok((
        ab / (aa * bb).sqrt().max(1.),
        (bb / aa.max(1.)).sqrt(),
        peak,
    ))
}

fn variants(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    for (turns, h, v) in [
        (1, false, false),
        (2, false, false),
        (3, false, false),
        (0, true, false),
        (0, false, true),
        (1, true, false),
        (3, true, false),
    ] {
        let mut render = |value| -> Result<RgbaImage> {
            let mut r = recipe(value);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut img = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut img);
            }
            if v {
                imageops::flip_vertical_in_place(&mut img);
            }
            Ok(match turns {
                1 => imageops::rotate270(&img),
                2 => imageops::rotate180(&img),
                3 => imageops::rotate90(&img),
                _ => img,
            })
        };
        let off = render(0.)?;
        let on = render(100.)?;
        let (cos, gain, peak) = similarity(base, full, &off, &on)?;
        if turns == 1 && !h {
            on.save(out.join("rotate90_restored.png"))?;
        }
        qa::record(
            out,
            &format!(
                "hair_gloss.orientation.{turns}_{}_{}",
                u8::from(h),
                u8::from(v)
            ),
            "旋转镜像后亮暗位置及强度不变",
            off == *base && cos >= 0.99 && (0.95..=1.05).contains(&gain) && peak <= 1,
            json!({"turns":turns,"flip_h":h,"flip_v":v,"base_equal":off==*base,"cos":cos,"gain":gain,"peak":peak}),
        )?;
    }
    let small0 = qa::preview(s, &recipe(0.), 600)?;
    let small1 = qa::preview(s, &recipe(100.), 600)?;
    let shrink = |image: &RgbaImage| {
        imageops::resize(
            image,
            small0.width(),
            small0.height(),
            imageops::FilterType::Triangle,
        )
    };
    let (cos, gain, peak) = similarity(&shrink(base), &shrink(full), &small0, &small1)?;
    qa::record(
        out,
        "hair_gloss.scale",
        "缩放预览保持高光位置和幅度",
        small0.width().max(small0.height()) == 600 && cos >= 0.85 && (0.80..=1.20).contains(&gain),
        json!({"small":small0.dimensions(),"cos":cos,"gain":gain,"output_peak":peak}),
    )?;
    let mut smooth = recipe(0.);
    smooth.params.retouch_hair_smooth = 65.;
    let sm = qa::preview(s, &smooth, EDGE)?;
    smooth.params.retouch_hair_gloss = 100.;
    let both = qa::preview(s, &smooth, EDGE)?;
    let (cos, gain, _) = similarity(base, full, &sm, &both)?;
    qa::record(
        out,
        "hair_gloss.smooth",
        "柔顺联动后光泽仍然生效",
        sm != *base && both != *full && both != sm && cos >= 0.70 && (0.50..=1.50).contains(&gain),
        json!({"gloss_cos":cos,"gloss_gain":gain,"smooth_effect":sm!=*base,"both_distinct":both!=*full&&both!=sm}),
    )?;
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
    let png = image::open(path)?.to_rgba8();
    let reset = qa::preview(s, &recipe(0.), EDGE)?;
    let again = qa::preview(s, &recipe(100.), EDGE)?;
    qa::record(
        out,
        "hair_gloss.replay",
        "原尺寸导出、归零和再次编辑逐像素复现",
        png == *full && reset == *base && again == *full,
        json!({"export":png==*full,"reset":reset==*base,"again":again==*full}),
    )
}

fn inspect(out: &Path, scene: &Scene) -> Result<()> {
    let id = scene.id;
    let path = out.join(format!("{id}.png"));
    image::open(qa::photo(&format!("{id}.jpg"))?)?
        .resize(EDGE, EDGE, imageops::FilterType::Triangle)
        .to_rgb8()
        .save(&path)?;
    let mut s = qa::session(&path)?;
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100.), EDGE)?;
    let analysis = s
        .analysis_snapshot()
        .context("头发光泽首次调整未触发人物分析")?;
    let bank = analysis.bank().context("头发光泽缺少人物分区")?;
    let faces = &analysis.context.faces;
    let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
    let half = qa::preview(&mut s, &recipe(50.), EDGE)?;
    ensure!(
        base.dimensions() == full.dimensions()
            && base.dimensions() == half.dimensions()
            && base.width().max(base.height()) == EDGE,
        "光泽启用前后画幅不符"
    );
    let scale = |rect: Rect| rect.map(|v| v * 2);
    let head = scale(scene.head);
    let strands = scale(scene.strands);
    let guards: Vec<_> = scene.guards.iter().copied().map(scale).collect();
    let mut guard_peaks = vec![0u8; guards.len()];
    let mut unowned = 0usize;
    let mut unowned_peak = 0u8;
    let (mut spill, mut alpha, mut peak, mut chroma) = (0u8, 0u8, 0u8, 0i16);
    let (mut bright, mut dark, mut hits, mut chroma_outliers) = (0usize, 0usize, 0usize, 0usize);
    for (x, y, p) in base.enumerate_pixels() {
        let q = &full[(x, y)];
        let m = &half[(x, y)];
        alpha = alpha.max(p[3].abs_diff(q[3])).max(p[3].abs_diff(m[3]));
        let delta = [0, 1, 2].map(|k| i16::from(q[k]) - i16::from(p[k]));
        let d = delta[1];
        let any = (0..3)
            .map(|k| p[k].abs_diff(q[k]).max(p[k].abs_diff(m[k])))
            .max()
            .unwrap();
        if any != 0 {
            let u = ((2 * x + 1) * analysis.proxy_width) / (2 * base.width());
            let v = ((2 * y + 1) * analysis.proxy_height) / (2 * base.height());
            let i = (v * analysis.proxy_width + u) as usize;
            let hair = (0..bank.slots()).any(|slot| {
                let m = bank.slot(i, slot);
                let cover = analysis.fine_masks[slot].as_ref().is_some_and(|f| {
                    [
                        FineSemantic::LeftHand,
                        FineSemantic::RightHand,
                        FineSemantic::EyeGlasses,
                    ]
                    .into_iter()
                    .any(|part| f.sample(u, v, part) >= 128)
                });
                m[Sem::Hair as usize] > 0
                    && m[Sem::WholePerson as usize] >= 128
                    && m[Sem::AllSkin as usize] < 128
                    && m[Sem::AllFace as usize] < 128
                    && m[Sem::Clothes as usize] < 128
                    && !cover
            });
            if !hair || analysis.hat_mask.as_ref().is_some_and(|hat| hat[i] >= 128) {
                unowned += 1;
                unowned_peak = unowned_peak.max(any);
            }
        }
        if !contains(head, x, y) {
            spill = spill.max(any);
        }
        for (n, &guard) in guards.iter().enumerate() {
            if contains(guard, x, y) {
                guard_peaks[n] = guard_peaks[n].max(any);
            }
        }
        if contains(strands, x, y) {
            hits += usize::from(d.abs() >= 3);
        }
        bright += usize::from(d >= 3);
        dark += usize::from(d <= -3);
        peak = peak.max(any);
        if (0..3).all(|c| q[c] > 0 && q[c] < 255) {
            let spread = delta.iter().max().unwrap() - delta.iter().min().unwrap();
            chroma = chroma.max(spread);
            chroma_outliers += usize::from(spread > 1);
        }
    }
    let (cos, gain, _) = similarity(&base, &full, &base, &half)?;
    qa::record(
        out,
        &format!("hair_gloss.{id}.effect"),
        "首次编辑发丝有响应，半档位置和幅度正确",
        cold && !faces.is_empty()
            && hits >= 5
            && peak >= 5
            && cos >= 0.95
            && (0.45..=0.55).contains(&gain),
        json!({"cold":cold,"faces":faces.len(),"dim":base.dimensions(),"bright_ge3":bright,"dark_ge3":dark,"peak":peak,"strands":strands,"strand_ge3":hits,"half_cos":cos,"half_gain":gain}),
    )?;
    qa::record(
        out,
        &format!("hair_gloss.{id}.guard"),
        "五官、手部、配饰、背景和透明度保护",
        guard_peaks.iter().all(|&p| p == 0) && spill == 0 && alpha == 0 && unowned == 0,
        json!({"guards":guards,"guard_peaks":guard_peaks,"outside_head":spill,"alpha":alpha,"unowned":unowned,"unowned_peak":unowned_peak}),
    )?;
    qa::record(
        out,
        &format!("hair_gloss.{id}.luma"),
        "未饱和像素三色通道增量一致",
        chroma <= 1,
        json!({"max_channel_spread":chroma,"non_neutral_px":chroma_outliers}),
    )?;
    // On this wig the crown is a positive, but the marked swath below it
    // stays within one code value in the full-strength reference replay.
    if id == "DSC09589" {
        let [left, top, right, bottom] = scale([223, 100, 251, 142]);
        let mut over = 0u32;
        let mut max_delta = 0u8;
        for y in top..bottom {
            for x in left..right {
                let at = (x, y);
                let d = (0..3)
                    .map(|c| full[at][c].abs_diff(base[at][c]))
                    .max()
                    .unwrap();
                over += u32::from(d >= 3);
                max_delta = max_delta.max(d);
            }
        }
        let total = (right - left) * (bottom - top);
        let rate = 100. * f64::from(over) / f64::from(total);
        qa::record(
            out,
            "hair_gloss.DSC09589.quiet",
            "红色假发静默区变化达到 3 级的比例不超过 1.5%",
            rate <= 1.5,
            json!({"rect":[left,top,right,bottom],"pixels":total,"ge3":over,"fp_pct":rate,"peak":max_delta}),
        )?;
    }
    let [l, t, r, b] = head;
    let w = r - l;
    RgbImage::from_fn(w * 4, b - t, |x, y| {
        let p = (l + x % w, t + y);
        let rgb = |img: &RgbaImage| [0, 1, 2].map(|i| img[p][i]);
        Rgb(match x / w {
            0 => rgb(&base),
            1 => rgb(&half),
            2 => rgb(&full),
            _ => [0, 1, 2].map(|i| base[p][i].abs_diff(full[p][i]).saturating_mul(8)),
        })
    })
    .save(out.join(format!("{id}_0_50_100_x8.png")))?;
    // Keep the full frames and the actual soft parser inputs for independent
    // review of mask ownership, occlusions and signed brightness changes.
    base.save(out.join(format!("{id}_base.png")))?;
    full.save(out.join(format!("{id}_full.png")))?;
    for slot in 0..bank.slots() {
        let face = analysis.slot_faces()[slot];
        if face < 0 {
            continue;
        }
        let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
        RgbImage::from_fn(pw, ph, |x, y| {
            let p = bank.slot((y * pw + x) as usize, slot);
            Rgb([
                p[Sem::Hair as usize],
                p[Sem::WholePerson as usize],
                p[Sem::AllSkin as usize],
            ])
        })
        .save(out.join(format!("{id}_mask_{face}.png")))?;
    }
    std::fs::write(
        out.join(format!("{id}_faces.json")),
        serde_json::to_vec(&faces.iter().map(|f| f.bbox).collect::<Vec<_>>())?,
    )?;
    if id == "20250614_0034" {
        let boundary = qa::preview(&mut s, &recipe(0.1), EDGE)?;
        qa::record(
            out,
            "hair_gloss.off",
            "激活边界保持原图",
            boundary == base,
            json!({"value":0.1,"unchanged":boundary==base}),
        )?;
        for value in [25., 75.] {
            let result = qa::preview(&mut s, &recipe(value), EDGE)?;
            let (cos, gain, _) = similarity(&base, &full, &base, &result)?;
            qa::record(
                out,
                &format!("hair_gloss.slider.{value}"),
                "各档高光与阴影增量随强度缩放",
                cos >= 0.95 && (gain - f64::from(value) / 100.).abs() <= 0.05,
                json!({"cos":cos,"gain":gain}),
            )?;
        }
        variants(out, &mut s, &base, &full)?;
    }
    if id == "383A0158" {
        ensure!(
            faces.len() == 2,
            "双人头发光泽验收需要两张脸，实际 {}",
            faces.len()
        );
        for (idx, face) in faces.iter().enumerate() {
            let mut r = recipe(100.);
            r.params.active_face = idx as f32;
            let selected = qa::preview(&mut s, &r, EDGE)?;
            let left = face.bbox[0] + face.bbox[2] < base.width() as f32;
            let (mut active, mut other_peak) = (0usize, 0u8);
            for (x, y, p) in base.enumerate_pixels() {
                let d = (0..3)
                    .map(|k| p[k].abs_diff(selected[(x, y)][k]))
                    .max()
                    .unwrap();
                if (x < base.width() / 2) == left {
                    active += usize::from(d >= 3);
                } else {
                    other_peak = other_peak.max(d);
                }
            }
            qa::record(
                out,
                &format!("hair_gloss.select.{idx}"),
                "双人单选仅修改当前人物头发",
                active >= 20 && other_peak == 0,
                json!({"left":left,"active_ge3":active,"other_peak":other_peak}),
            )?;
        }
    }
    Ok(())
}

// The original landscape photo is wider than the preview contract. Request
// its entire head at 1:1 through the zoom API and compare to the same pixels
// in a native-resolution PNG, preserving non-zero canvas offsets.
fn native(out: &Path) -> Result<()> {
    let scene = &SCENES[0];
    let path = qa::photo(&format!("{}.jpg", scene.id))?;
    let (width, height) = image::image_dimensions(&path)?;
    let scale = |v| v * width.max(height) / 600;
    let [x, y, right, bottom] = scene.head.map(scale);
    let (w, h) = (right - x, bottom - y);
    let mut s = qa::session(&path)?;
    // A retouch zoom tile has a 1536 px edge limit. Check the complete
    // head, including both internal seams, in non-overlapping tiles.
    let mut zoom = |degree| -> Result<RgbaImage> {
        const TILE: u32 = 1280;
        let mut image = RgbaImage::new(w, h);
        for v in (y..bottom).step_by(TILE as usize) {
            for u in (x..right).step_by(TILE as usize) {
                let (tw, th) = ((right - u).min(TILE), (bottom - v).min(TILE));
                let p = s.render_region(&recipe(degree), u, v, tw, th, false)?;
                ensure!(
                    (p.full_width, p.full_height) == (width, height)
                        && (p.origin_x, p.origin_y) == (u, v)
                        && (p.pixel_width, p.pixel_height) == (tw, th),
                    "头部局部预览期望 ({u},{v}) {tw}×{th}，实际 ({},{}) {}×{}",
                    p.origin_x,
                    p.origin_y,
                    p.pixel_width,
                    p.pixel_height
                );
                let tile = RgbaImage::from_raw(tw, th, p.rgba).context("头部局部预览像素不足")?;
                imageops::replace(&mut image, &tile, (u - x).into(), (v - y).into());
            }
        }
        Ok(image)
    };
    let full = zoom(100.)?;
    let base = zoom(0.)?;
    full.save(out.join("native_zoom.png"))?;
    base.save(out.join("native_base.png"))?;
    let file = out.join("native.png");
    s.export(
        &recipe(100.),
        ExportOptions {
            path: file.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(file)?.into_rgba8();
    ensure!(exported.dimensions() == (width, height), "原片导出尺寸不符");
    let reference = imageops::crop_imm(&exported, x, y, w, h).to_image();
    let mismatch = reference
        .pixels()
        .zip(full.pixels())
        .filter(|(a, b)| a != b)
        .count();
    let peak = reference
        .iter()
        .zip(full.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    let [l, t, r, b] = scene.strands.map(scale);
    let mut active = 0;
    for j in t..b {
        for i in l..r {
            let at = (i - x, j - y);
            active += usize::from(full[at][1].abs_diff(base[at][1]) >= 3);
        }
    }
    qa::record(
        out,
        "hair_gloss.native",
        "原片高光生效，100% 局部预览与原尺寸 PNG 一致",
        active >= 20 && mismatch == 0,
        json!({"source":[width,height],"png":exported.dimensions(),"region_xywh":[x,y,w,h],"strand_ge3":active,"pixels_different":mismatch,"peak":peak}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_gloss() -> Result<()> {
    qa::run("hair_gloss", |out| {
        for scene in SCENES {
            inspect(out, scene).with_context(|| format!("头发光泽 {}", scene.id))?;
        }
        native(out)?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let base = qa::preview(&mut s, &recipe(0.), EDGE)?;
        let edited = qa::preview(&mut s, &recipe(100.), EDGE)?;
        qa::record(
            out,
            "hair_gloss.no_person",
            "无人物画面原样保留",
            base == edited,
            json!({"identical":base==edited}),
        )
    })
}
