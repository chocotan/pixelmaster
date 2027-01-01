//! Body tone matching. Annotations refer to 1200 px long-edge lossless copies of the
//! camera portraits. Metrics use the rendered bytes, never the display boards.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const EDGE: u32 = 1200;

fn recipe(body: f32, face: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.body_skin_uniform = body;
    r.params.retouch_face_skin_unify = face;
    r
}

fn portrait(out: &Path, id: &str) -> Result<Session> {
    let path = out.join(format!("{id}.png"));
    let photo = image::open(qa::photo(&format!("{id}.jpg"))?)?
        .resize(EDGE, EDGE, imageops::FilterType::Triangle)
        .into_rgb8();
    ensure!(
        photo.height() == EDGE && (800..=801).contains(&photo.width()),
        "{id} 标注与画布不匹配"
    );
    photo.save(&path)?;
    qa::session(&path)
}

fn board(out: &Path, name: &str, frames: [&RgbaImage; 3]) -> Result<()> {
    let (w, h) = frames[0].dimensions();
    ensure!(
        frames.iter().all(|im| im.dimensions() == (w, h)),
        "画幅发生变化"
    );
    RgbImage::from_fn(w * 5, h, |x, y| {
        let at = (x % w, y);
        let col = (x / w) as usize;
        Rgb([0, 1, 2].map(|c| {
            if col < 3 {
                frames[col][at][c]
            } else {
                frames[col - 2][at][c]
                    .abs_diff(frames[0][at][c])
                    .saturating_mul(8)
            }
        }))
    })
    .save(out.join(format!("{name}_x8.png")))?;
    Ok(())
}

fn peak(base: &RgbaImage, edit: &RgbaImage, [x0, y0, x1, y1]: Rect) -> u8 {
    let mut max = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            for k in 0..3 {
                max = max.max(base[(x, y)][k].abs_diff(edit[(x, y)][k]));
            }
        }
    }
    max
}

fn change(base: &RgbaImage, full: &RgbaImage, other: &RgbaImage) -> Result<(usize, f64, f64, u8)> {
    ensure!(
        base.dimensions() == full.dimensions() && full.dimensions() == other.dimensions(),
        "匀肤改变画幅"
    );
    let (mut a, mut b, mut dot, mut active, mut drift) = (0., 0., 0., 0, 0);
    for ((p, q), r) in base.pixels().zip(full.pixels()).zip(other.pixels()) {
        let mut max = 0;
        for c in 0..3 {
            let x = f64::from(q[c]) - f64::from(p[c]);
            let y = f64::from(r[c]) - f64::from(p[c]);
            a += x * x;
            b += y * y;
            dot += x * y;
            drift = drift.max(q[c].abs_diff(r[c]));
            max = max.max(q[c].abs_diff(p[c]));
        }
        active += usize::from(max >= 3);
    }
    Ok((
        active,
        (b / a.max(1.)).sqrt(),
        dot / (a * b).sqrt().max(1.),
        drift,
    ))
}

fn chroma(im: &RgbaImage, [l, t, r, b]: Rect) -> [f64; 2] {
    let mut sum = [0.; 2];
    for y in t..b {
        for x in l..r {
            let [r, g, b, _] = im[(x, y)].0.map(f64::from);
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            sum[0] += (b - y) / 1.772;
            sum[1] += (r - y) / 1.402;
        }
    }
    sum.map(|v| v / f64::from((r - l) * (b - t)))
}

fn orientations(out: &Path, s: &mut Session, base: &RgbaImage, full: &RgbaImage) -> Result<()> {
    for (id, turns, h, v) in [
        ("rotate90", 1, false, false),
        ("rotate180", 2, false, false),
        ("rotate270", 3, false, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
        ("transpose", 1, true, false),
        ("combined", 3, true, false),
    ] {
        let mut render = |degree| -> Result<RgbaImage> {
            let mut r = recipe(degree, 0.);
            r.params.crop.quarter_turns = turns;
            r.params.crop.flip_h = h;
            r.params.crop.flip_v = v;
            let mut im = qa::preview(s, &r, EDGE)?;
            if h {
                imageops::flip_horizontal_in_place(&mut im);
            }
            if v {
                imageops::flip_vertical_in_place(&mut im);
            }
            Ok(match turns {
                1 => imageops::rotate270(&im),
                2 => imageops::rotate180(&im),
                3 => imageops::rotate90(&im),
                _ => im,
            })
        };
        let neutral = render(0.)?;
        let edited = render(100.)?;
        let (_, ratio, cos, err) = change(base, full, &edited)?;
        if id == "rotate90" || id == "mirror" {
            board(out, id, [base, full, &edited])?;
        }
        qa::record(
            out,
            &format!("body_uniform.{id}"),
            "还原画布后身体匀肤方向及幅度一致",
            base == &neutral && (0.95..=1.05).contains(&ratio) && cos >= 0.99 && err <= 1,
            json!({"neutral_equal":base==&neutral,"turns":turns,"flip_h":h,"flip_v":v,
               "cos":cos,"ratio":ratio,"max_error":err}),
        )?;
    }
    Ok(())
}

fn coupled(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
    cheek: Rect,
    arm: Rect,
) -> Result<()> {
    let face = qa::preview(s, &recipe(0., 100.), EDGE)?;
    let both = qa::preview(s, &recipe(100., 100.), EDGE)?;
    let restored = qa::preview(s, &recipe(100., 0.), EDGE)?;
    let arm_shift = peak(full, &both, arm);
    let face_shift = peak(base, &face, cheek);
    let cheek_extra = peak(&face, &both, cheek);
    board(out, "reference", [full, &both, &restored])?;
    qa::record(
        out,
        "body_uniform.reference",
        "身体使用已调节的面部参考，切回原参考时缓存失效",
        face_shift >= 3 && arm_shift > 0 && cheek_extra == 0 && restored == *full,
        json!({"cheek":cheek,"arm":arm,"face_shift":face_shift,"body_response":arm_shift,
            "cheek_extra":cheek_extra,"restored":restored==*full}),
    )?;
    let r = recipe(100., 100.);
    let path = out.join("combined.png");
    s.export(
        &r,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(path)?.to_rgba8();
    let [l, t, x, y] = arm;
    let tile = s.render_region(&r, l, t, x - l, y - t, false)?;
    let expected = imageops::crop_imm(&both, l, t, x - l, y - t).to_image();
    let tile_ok = tile.width == x - l && tile.height == y - t && tile.rgba == *expected.as_raw();
    let reset = qa::preview(s, &Recipe::default(), EDGE)?;
    qa::record(
        out,
        "body_uniform.export",
        "局部预览与组合效果全幅无损导出一致，归零恢复",
        tile_ok && both == exported && reset == *base,
        json!({"tile":arm,"tile_equal":tile_ok,"png_equal":both==exported,"reset_equal":reset==*base}),
    )
}

// Complement the manually marked fabric, eye, and prop rectangles with the
// full-resolution protected contours, including any isolated changed pixel.
fn boundaries(
    out: &Path,
    id: &str,
    s: &Session,
    base: &RgbaImage,
    edits: [&RgbaImage; 2],
) -> Result<()> {
    let a = s.analysis_snapshot().context("身体匀肤缺少人物分析")?;
    let bank = a.bank().context("身体匀肤缺少人物分割")?;
    ensure!(
        (a.proxy_width, a.proxy_height) == base.dimensions(),
        "人物分割与标注尺寸不符"
    );
    let mut counts = [0usize; 4];
    let mut maxima = [0u8; 4];
    let mut locations = [None; 4];
    for (i, px) in base.pixels().enumerate() {
        let mut drift = 0;
        for im in edits {
            let rgb = &im.as_raw()[i * 4..i * 4 + 3];
            for c in 0..3 {
                drift = drift.max(px[c].abs_diff(rgb[c]));
            }
        }
        if drift == 0 {
            continue;
        }
        let mut planes = [0, 0, 0, bank.background(i)];
        for slot in 0..bank.slots() {
            let mask = bank.slot(i, slot);
            for (k, sem) in [Sem::AllFace, Sem::Clothes, Sem::Hair].iter().enumerate() {
                planes[k] = planes[k].max(mask[*sem as usize]);
            }
        }
        for (k, weight) in planes.into_iter().enumerate() {
            if weight >= 128 {
                counts[k] += 1;
                if drift > maxima[k] {
                    maxima[k] = drift;
                    locations[k] = Some([i as u32 % base.width(), i as u32 / base.width()]);
                }
            }
        }
    }
    qa::record(
        out,
        &format!("body_uniform.{id}.contours"),
        "全图检查人脸、服装、头发及背景保护边界",
        counts == [0; 4],
        json!({"regions":["face","clothes","hair","background"],"threshold_u8":128,"changed":counts,"peaks":maxima,"where":locations}),
    )
}

fn single(out: &Path, id: &str, cheek: Rect, skin: Rect, guards: &[Rect]) -> Result<()> {
    let mut s = portrait(out, id)?;
    let cold = s.analysis_snapshot().is_none();
    let full = qa::preview(&mut s, &recipe(100., 0.), EDGE)?;
    let faces = s
        .analysis_snapshot()
        .context("首次身体匀肤没有人物分析")?
        .context
        .faces
        .len();
    let half = qa::preview(&mut s, &recipe(50., 0.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0., 0.), EDGE)?;
    let (active, ratio, cos, _) = change(&base, &full, &half)?;
    let edit = peak(&base, &full, skin);
    let diff = [&base, &half, &full].map(|frame| {
        let face = chroma(frame, cheek);
        let body = chroma(frame, skin);
        (face[0] - body[0]).hypot(face[1] - body[1])
    });
    board(out, id, [&base, &half, &full])?;
    boundaries(out, id, &s, &base, [&half, &full])?;
    qa::record(
        out,
        &format!("body_uniform.{id}.strength"),
        "首次编辑可见，半档与满档方向和强度响应",
        cold && faces > 0
            && active > 100
            && edit >= 3
            && (0.45..=0.55).contains(&ratio)
            && cos >= 0.95,
        json!({"cold":cold,"faces":faces,"skin":skin,"skin_peak":edit,"active_ge3":active,
            "half_ratio":ratio,"cos":cos,"cheek":cheek,"chroma_distance":diff}),
    )?;
    let peaks: Vec<_> = guards
        .iter()
        .chain([&cheek])
        .map(|&r| peak(&base, &half, r).max(peak(&base, &full, r)))
        .collect();
    let alpha_ok = [&half, &full]
        .iter()
        .all(|frame| frame.pixels().zip(base.pixels()).all(|(p, q)| p[3] == q[3]));
    qa::record(
        out,
        &format!("body_uniform.{id}.guards"),
        "脸部、服装、配饰、背景及透明度保护",
        alpha_ok && peaks.iter().all(|&v| v == 0),
        json!({"guards":guards,"cheek":cheek,"peaks":peaks,"alpha_equal":alpha_ok}),
    )?;
    let neck = match id {
        "DSC01881" => [322, 495, 345, 520],
        "DSC08947" => [360, 459, 379, 472],
        "DSC02636" => [374, 469, 388, 480],
        _ => anyhow::bail!("缺少 {id} 的颈部标注"),
    };
    let neck_peak = [peak(&base, &half, neck), peak(&base, &full, neck)];
    qa::record(
        out,
        &format!("body_uniform.{id}.neck"),
        "保留可见颈部的匀肤响应",
        neck_peak[1] >= 3 && neck_peak[0] > 0 && neck_peak[0] < neck_peak[1],
        json!({"box":neck,"peaks":neck_peak}),
    )?;
    if id == "DSC01881" {
        let threshold = qa::preview(&mut s, &recipe(0.1, 0.), EDGE)?;
        qa::record(
            out,
            "body_uniform.threshold",
            "千分之一阈值不改变原图",
            threshold == base,
            json!({"degree":0.1,"equal":threshold==base}),
        )?;
        // The arms are in deep shade. Check brightness separately from
        // hue so a darker arm cannot pass just by changing saturation.
        let distance = [&base, &half, &full].map(|im| {
            let mean = |[l, t, r, b]: Rect| -> f64 {
                let mut y_sum = 0.;
                for y in t..b {
                    for x in l..r {
                        let [r, g, b, _] = im[(x, y)].0.map(f64::from);
                        y_sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    }
                }
                y_sum / f64::from((r - l) * (b - t))
            };
            (mean(cheek) - mean(skin)).abs()
        });
        qa::record(
            out,
            "body_uniform.shadow",
            "阴影手臂与面颊的亮度差随强度缩小",
            distance[2] < distance[1] && distance[1] < distance[0],
            json!({"luma_gap_u8":distance}),
        )?;
        // Measure the signed correction, so the natural shadow boundary
        // under the chin is not counted as a discontinuity in the effect.
        let mut jump = 0;
        for y in 461..503 {
            for x in 322..361 {
                for c in 0..3 {
                    let d = |pos| i16::from(full[pos][c]) - i16::from(base[pos][c]);
                    jump = jump
                        .max((d((x, y)) - d((x - 1, y))).abs())
                        .max((d((x, y)) - d((x, y - 1))).abs());
                }
            }
        }
        qa::record(
            out,
            "body_uniform.jaw",
            "下颌到颈部过渡连续，保留颈部有效变化",
            jump < 8 && neck_peak[1] >= 20,
            json!({"box":[321,460,361,503],"max_step":jump,"neck_peak":neck_peak[1]}),
        )?;
        orientations(out, &mut s, &base, &full)?;
        coupled(out, &mut s, &base, &full, cheek, skin)?;
    }
    Ok(())
}

fn pair(out: &Path) -> Result<()> {
    let mut s = portrait(out, "383A0158")?;
    let all = qa::preview(&mut s, &recipe(100., 0.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0., 0.), EDGE)?;
    let faces = &s
        .analysis_snapshot()
        .context("双人匀肤未分析人脸")?
        .context
        .faces;
    ensure!(faces.len() == 2, "双人合照人脸数为 {}", faces.len());
    let left = usize::from(faces[0].bbox[0] > faces[1].bbox[0]);
    let arms = [[132, 532, 162, 571], [628, 516, 661, 591]];
    let guards = [
        [192, 323, 276, 389],
        [465, 308, 540, 386],
        [187, 560, 272, 610],
        [488, 548, 605, 618],
        [225, 463, 241, 468], // double strand of pearls
        [609, 672, 613, 678], // silver bracelet charm
        [458, 671, 463, 674], // thin red cord
        [0, 0, 800, 180],
    ];
    let all_peaks = arms.map(|r| peak(&base, &all, r));
    for (side, slot) in [left, 1 - left].into_iter().enumerate() {
        let mut r = recipe(100., 0.);
        r.params.active_face = slot as f32;
        let one = qa::preview(&mut s, &r, EDGE)?;
        let peaks = arms.map(|r| peak(&base, &one, r));
        // x=380 runs through the gap between the two subjects, away from the
        // left subject's leg and the right subject's exposed upper arm.
        let mut other = 0;
        let mut to_all = 0u8;
        for (x, y, px) in one.enumerate_pixels() {
            if (x < 380) == (side == 0) {
                for k in 0..3 {
                    to_all = to_all.max(px[k].abs_diff(all[(x, y)][k]));
                }
            } else {
                other += usize::from(*px != base[(x, y)]);
            }
        }
        boundaries(out, &format!("pair_{side}"), &s, &base, [&all, &one])?;
        let protected = guards.map(|r| peak(&base, &one, r).max(peak(&base, &all, r)));
        board(out, &format!("pair_{side}"), [&base, &all, &one])?;
        qa::record(
            out,
            &format!("body_uniform.pair_{side}"),
            "双人分别选中，保留旁人及参考脸",
            all_peaks.iter().all(|&p| p >= 3)
                && peaks[side] >= 3
                && peaks[1 - side] == 0
                && other == 0
                && to_all <= 1
                && protected.iter().all(|&p| p == 0),
            json!({"side":side,"face_slot":slot,"arms":arms,"both":all_peaks,"one":peaks,"guards":guards,"peaks":protected,
              "other_changes":other,"error_to_all":to_all}),
        )?;
    }
    Ok(())
}

fn closed_collars(out: &Path) -> Result<()> {
    // A high collar next to the chin must not acquire the neck correction.
    let mut s = portrait(out, "DSC00498")?;
    let full = qa::preview(&mut s, &recipe(100., 0.), EDGE)?;
    let faces = s
        .analysis_snapshot()
        .context("戏服合照没有人物分析")?
        .context
        .faces
        .len();
    let half = qa::preview(&mut s, &recipe(50., 0.), EDGE)?;
    let base = qa::preview(&mut s, &recipe(0., 0.), EDGE)?;
    let marked = [
        [254, 558, 300, 617],
        [442, 590, 473, 615], // raised collars
        [251, 503, 287, 535],
        [445, 539, 478, 559], // face paint
        [140, 741, 655, 891],
        [0, 0, 800, 404], // railing and backdrop
    ];
    let peaks = marked.map(|r| peak(&base, &half, r).max(peak(&base, &full, r)));
    board(out, "DSC00498", [&base, &half, &full])?;
    qa::record(
        out,
        "body_uniform.collars",
        "高领戏服、脸谱及前景栏杆保持原样",
        faces > 0 && peaks.iter().all(|&v| v == 0),
        json!({"faces":faces,"guards":marked,"peaks":peaks}),
    )
}

fn native(out: &Path) -> Result<()> {
    let input = qa::photo("DSC01881.jpg")?;
    let size = image::image_dimensions(&input)?;
    let mut s = qa::session(&input)?;
    let r = recipe(100., 0.);
    let _preview = qa::preview(&mut s, &r, EDGE)?;
    let path = out.join("native.png");
    s.export(
        &r,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(path)?.to_rgba8();
    ensure!(exported.dimensions() == size, "身体匀肤导出尺寸变动");
    // Include the arm, skin-to-dress contour, and the adjacent dress.
    let [l, t, x, y] = [100u32, 854, 350, 987].map(|v| v * size.1 / EDGE);
    let mut patch = |r: &Recipe| -> Result<RgbaImage> {
        let f = s.render_region(r, l, t, x - l, y - t, false)?;
        RgbaImage::from_raw(x - l, y - t, f.rgba).context("局部预览读取失败")
    };
    let live = patch(&r)?;
    let base = patch(&Recipe::default())?;
    let saved = imageops::crop_imm(&exported, l, t, x - l, y - t).to_image();
    let (n, ratio, cos, err) = change(&base, &live, &saved)?;
    board(out, "native", [&base, &live, &saved])?;
    qa::record(
        out,
        "body_uniform.native",
        "原片手臂和衣物交界处，局部预览与原尺寸 PNG 一致",
        n > 100 && err <= 1 && cos >= 0.99 && (0.95..=1.05).contains(&ratio),
        json!({"native_size":size,"box":[l,t,x,y],"active_ge3":n,"peak_error":err,"cos":cos,"ratio":ratio}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn body_uniform() -> Result<()> {
    qa::run("body_uniform", |out| {
        single(
            out,
            "DSC01881",
            [320, 345, 355, 375],
            [173, 910, 217, 960],
            &[
                [308, 251, 469, 424],
                [334, 410, 444, 449],
                [370, 530, 410, 550],
                [376, 775, 396, 803],
                [113, 770, 116, 774],
                [137, 773, 142, 778],
                [265, 1054, 515, 1175],
                [0, 0, 800, 100],
            ],
        )?;
        single(
            out,
            "DSC08947",
            [304, 383, 320, 410],
            [345, 796, 370, 830],
            &[
                [295, 340, 390, 386],
                [327, 416, 370, 434],
                [394, 490, 438, 585],
                [530, 400, 559, 432],
                [283, 1004, 328, 1060],
                [0, 0, 800, 193],
            ],
        )?;
        single(
            out,
            "DSC02636",
            [375, 436, 387, 451],
            [440, 830, 467, 865],
            &[
                [373, 412, 416, 450],
                [380, 452, 405, 462],
                [361, 509, 432, 605],
                [386, 650, 419, 663],
                [266, 541, 277, 546],
                [503, 680, 637, 776],
                [0, 0, 800, 286],
            ],
        )?;
        pair(out)?;
        closed_collars(out)?;
        let mut s = qa::session(&qa::chart(out)?)?;
        let full = qa::preview(&mut s, &recipe(100., 0.), EDGE)?;
        let base = qa::preview(&mut s, &recipe(0., 0.), EDGE)?;
        qa::record(
            out,
            "body_uniform.chart",
            "无人物色卡不改色",
            base == full,
            json!({"identical":base==full}),
        )?;
        drop(s);
        native(out)
    })
}
