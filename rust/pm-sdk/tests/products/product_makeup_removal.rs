//! Test the full-face control in the SDK, including its source-space orientation.
//! Hand annotations refer to the untouched frame at a 1200 px long edge.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

type Rect = [u32; 4];

fn edit(strength: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_makeup_removal = strength;
    r
}

fn region(a: &RgbaImage, b: &RgbaImage, [l, t, r, d]: Rect) -> (u32, u8, i32) {
    let (mut count, mut peak, mut red_drop) = (0, 0, 0);
    for y in t..d {
        for x in l..r {
            let (p, q) = (a[(x, y)], b[(x, y)]);
            let diff = [0, 1, 2]
                .map(|c| p[c].abs_diff(q[c]))
                .into_iter()
                .max()
                .unwrap();
            count += u32::from(diff >= 3);
            peak = peak.max(diff);
            red_drop += i32::from(p[0]) - i32::from(p[1]) - i32::from(q[0]) + i32::from(q[1]);
        }
    }
    (count, peak, red_drop)
}

fn response(a: &RgbaImage, b: &RgbaImage, c: &RgbaImage) -> (f64, f64, u8) {
    let (mut ab, mut ac, mut dot, mut peak) = (0., 0., 0., 0u8);
    for ((&p, &q), &r) in a.as_raw().iter().zip(b.as_raw()).zip(c.as_raw()) {
        let u = f64::from(q) - f64::from(p);
        let v = f64::from(r) - f64::from(p);
        ab += u * u;
        ac += v * v;
        dot += u * v;
        peak = peak.max(q.abs_diff(r));
    }
    (
        dot / (ab * ac).sqrt().max(1.),
        (ac / ab.max(1.)).sqrt(),
        peak,
    )
}

fn orientations(
    out: &Path,
    session: &mut Session,
    base: &RgbaImage,
    full: &RgbaImage,
) -> Result<()> {
    for (id, turn, flip, vertical) in [
        ("rotate", 1, false, false),
        ("rotate180", 2, false, false),
        ("rotate270", 3, false, false),
        ("mirror", 0, true, false),
        ("vertical", 0, false, true),
        ("both", 1, true, false),
        ("turn_vertical", 1, false, true),
    ] {
        let mut render = |level| -> Result<_> {
            let mut r = edit(level);
            r.params.crop.quarter_turns = turn;
            r.params.crop.flip_h = flip;
            r.params.crop.flip_v = vertical;
            let mut frame = qa::preview(session, &r, 1200)?;
            if flip {
                frame = imageops::flip_horizontal(&frame);
            }
            if vertical {
                frame = imageops::flip_vertical(&frame);
            }
            frame = match turn {
                1 => imageops::rotate270(&frame),
                2 => imageops::rotate180(&frame),
                3 => imageops::rotate90(&frame),
                _ => frame,
            };
            ensure!(frame.dimensions() == base.dimensions(), "旋转还原尺寸错误");
            Ok(frame)
        };
        let neutral = render(0.)?;
        let on = render(100.)?;
        let (cos, gain, peak) = response(base, full, &on);
        qa::record(
            out,
            &format!("makeup_removal.{id}"),
            "旋转或镜像还原后妆容减淡位置、方向及幅度",
            neutral == *base && cos >= 0.99 && (0.95..=1.05).contains(&gain) && peak <= 1,
            json!({"turn":turn,"flip_h":flip,"flip_v":vertical,"base_equal":neutral==*base,"cos":cos,"gain":gain,"peak_u8":peak}),
        )?;
    }
    Ok(())
}

fn delivery(out: &Path, session: &mut Session, full: &RgbaImage, [x, y, r, b]: Rect) -> Result<()> {
    let path = out.join("full.png");
    session.export(
        &edit(100.),
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let file = image::open(path)?.into_rgba8();
    ensure!(
        file.dimensions() == full.dimensions(),
        "妆容减淡导出尺寸变化"
    );
    let tile = session.render_region(&edit(100.), x, y, r - x, b - y, false)?;
    let crop = imageops::crop_imm(&file, x, y, r - x, b - y).to_image();
    let error = |a: &[u8], b: &[u8]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(255)
    };
    let preview = error(full.as_raw(), file.as_raw());
    let local = error(&tile.rgba, crop.as_raw());
    qa::record(
        out,
        "makeup_removal.export",
        "妆容减淡全图预览、局部预览和同尺寸 PNG 一致",
        tile.rgba.len() == crop.len() && preview <= 1 && local <= 1,
        json!({"preview_peak":preview,"tile_peak":local,"xyxy":[x,y,r,b]}),
    )
}

fn open_portrait(out: &Path, id: &str) -> Result<Session> {
    // Keep the delivery fixture at preview resolution for an exact pixel comparison.
    let path = out.join(format!("{id}.png"));
    image::open(qa::photo(&format!("{id}.jpg"))?)?
        .resize(1200, 1200, imageops::FilterType::Triangle)
        .to_rgb8()
        .save(&path)?;
    qa::session(&path)
}

fn portrait(out: &Path, id: &str, face: Rect, lip: Rect, guards: &[Rect]) -> Result<()> {
    let mut session = open_portrait(out, id)?;
    let cold = session.analysis_snapshot().is_none();
    // The second detected face in DSC06729 is on a poster in the background.
    let recipe = |level| {
        let mut r = edit(level);
        if id == "DSC06729" {
            r.params.active_face = 0.;
        }
        r
    };
    let full = qa::preview(&mut session, &recipe(100.), 1200)?;
    let faces = session
        .analysis_snapshot()
        .context("首次减妆缺少分析")?
        .context
        .faces
        .len();
    let half = qa::preview(&mut session, &recipe(50.), 1200)?;
    let base = qa::preview(&mut session, &recipe(0.), 1200)?;
    ensure!(
        [&full, &half, &base]
            .iter()
            .all(|p| p.dimensions() == (800, 1200)),
        "实拍标注尺寸不符"
    );
    let [l, t, r, b] = face;
    let (mut outside, mut alpha) = (0u32, 0u32);
    for (x, y, p) in base.enumerate_pixels() {
        let (q, m) = (full[(x, y)], half[(x, y)]);
        alpha += u32::from(p[3] != q[3] || p[3] != m[3]);
        if !(l..r).contains(&x) || !(t..b).contains(&y) {
            outside += u32::from(*p != q || *p != m);
        }
    }
    let full_lip = region(&base, &full, lip);
    let half_lip = region(&base, &half, lip);
    let guard_peak: Vec<_> = guards
        .iter()
        .map(|&g| region(&base, &full, g).1.max(region(&base, &half, g).1))
        .collect();
    let (cos, gain, _) = response(&base, &full, &half);
    let w = r - l;
    RgbImage::from_fn(4 * w, b - t, |x, y| {
        let k = (l + x % w, t + y);
        Rgb([0, 1, 2].map(|c| match x / w {
            0 => base[k][c],
            1 => half[k][c],
            2 => full[k][c],
            _ => base[k][c].abs_diff(full[k][c]).saturating_mul(8),
        }))
    })
    .save(out.join(format!("{id}_x8.png")))?;
    qa::record(
        out,
        &format!("makeup_removal.{id}"),
        "首次减妆降低唇部红度，保护眼球、牙齿、手部、镜框与背景",
        cold && faces > 0
            && full_lip.0 >= 20
            && full_lip.2 > half_lip.2
            && half_lip.2 > 0
            && (0.45..=0.55).contains(&gain)
            && cos >= 0.95
            && outside == 0
            && alpha == 0
            && guard_peak.iter().all(|&x| x == 0),
        json!({"cold":cold,"faces":faces,"face":face,"lip":lip,"lip_order":["ge3","max_u8","red_minus_green_drop"],
            "lip_full":full_lip,"lip_half":half_lip,"guards":guards,"guard_peak":guard_peak,"outside":outside,"alpha":alpha,
            "cos":cos,"half_gain":gain,"board":format!("{id}_x8.png")}),
    )?;
    if id == "DSC08947" {
        let cheek = [295, 382, 313, 399];
        let paint = region(&base, &full, cheek);
        qa::record(
            out,
            "makeup_removal.paint",
            "粉色脸颊彩绘实际减淡",
            paint.0 >= 20 && paint.2 > 0,
            json!({"xyxy":cheek,"ge3":paint.0,"peak":paint.1,"red_drop":paint.2}),
        )?;
        let mut protected = edit(100.);
        protected.params.makeup_protect = 100.;
        let protected = qa::preview(&mut session, &protected, 1200)?;
        let reset = qa::preview(&mut session, &Recipe::default(), 1200)?;
        qa::record(
            out,
            "makeup_removal.reset",
            "单独减妆不被妆容保护抵消，复位后恢复原图",
            protected == full && reset == base,
            json!({"protected_matches":protected==full,"reset_matches":reset==base}),
        )?;
        orientations(out, &mut session, &base, &full)?;
        delivery(out, &mut session, &full, face)?;
    } else if id == "DSC06729" {
        let all = qa::preview(&mut session, &edit(100.), 1200)?;
        let poster = [570, 0, 800, 181];
        let alone = region(&base, &full, poster);
        let both = region(&base, &all, poster);
        qa::record(
            out,
            "makeup_removal.poster",
            "选中主角时海报原样，全选时检查第二张识别人脸",
            faces == 2 && alone.1 == 0 && both.0 == 0,
            json!({"poster":poster,"selected":alone,"all_faces":both}),
        )?;
    }
    Ok(())
}

fn pair(out: &Path) -> Result<()> {
    let mut session = open_portrait(out, "DSC00946")?;
    let base = qa::preview(&mut session, &edit(0.), 1200)?;
    let both = qa::preview(&mut session, &edit(100.), 1200)?;
    ensure!(
        base.dimensions() == (800, 1200) && both.dimensions() == base.dimensions(),
        "双人标注尺寸不符"
    );
    let a = session.analysis_snapshot().context("缺少戏妆双人分析")?;
    ensure!(a.context.faces.len() == 2, "戏妆样片未检出两人");
    let left = usize::from(a.context.faces[0].bbox[0] > a.context.faces[1].bbox[0]);
    let mut recipe = edit(100.);
    recipe.params.active_face = left as f32;
    let selected = qa::preview(&mut session, &recipe, 1200)?;
    let targets = [[339, 381, 399, 501], [481, 428, 572, 549]];
    let all = targets.map(|r| region(&base, &both, r));
    let one = targets.map(|r| region(&base, &selected, r));
    qa::record(
        out,
        "makeup_removal.selection",
        "双人戏妆按人选择，未选中面部无变化",
        all.iter().all(|v| v.0 >= 20) && one[0].0 >= 20 && one[1].1 == 0,
        json!({"left_id":left,"windows":targets,"all":all,"selected":one}),
    )
}

fn negative(out: &Path, number: u8) -> Result<()> {
    let suite = qa::suites().join("makeup_removal_50");
    let id = format!("makeup_removal_{number}");
    let path = suite.join("images").join(format!("{id}.png"));
    let sha = format!("{:x}", Sha256::digest(fs::read(&path)?));
    let manifest = fs::read_to_string(suite.join("manifest.jsonl"))?;
    let entries = manifest
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    let row = entries
        .iter()
        .find(|r| r["id"] == id)
        .context("缺少减妆验收集清单项")?;
    ensure!(
        row["role"] == "eval_only"
            && row["kind"] == "hard_neg"
            && row["sha256"] == sha
            && row["subtag"]
                .as_str()
                .is_some_and(|s| s.starts_with("hneg_bare_natural_")),
        "{id} 素颜负例标记或原图 SHA-256 不符"
    );
    let mut session = qa::session(&path)?;
    let on = qa::preview(&mut session, &edit(100.), 1200)?;
    let faces = session
        .analysis_snapshot()
        .context("素颜样张分析缺失")?
        .context
        .faces
        .len();
    let off = qa::preview(&mut session, &edit(0.), 1200)?;
    ensure!(on.dimensions() == off.dimensions(), "负例预览尺寸变化");
    let full = region(&off, &on, [0, 0, off.width(), off.height()]);
    if number == 41 {
        return qa::record(
            out,
            "makeup_removal.negative",
            "专属素颜负例 41 全幅原样",
            faces > 0 && on == off,
            json!({"faces":faces,"sha256":sha,"ge3":full.0,"peak":full.1}),
        );
    }
    // Independent source annotation. The product regression uses the hard-negative
    // pixel threshold on the two-brow area, separate from the full model metrics.
    ensure!(
        number == 50
            && off.dimensions() == (960, 1200)
            && sha == "6609d3c2c3400d90b4766f0eb2d489cdd24b720220fd2352f99356ab18304bbc",
        "素颜眉毛回归样张与标注版本不一致"
    );
    let window = [255, 360, 708, 445];
    let [l, t, r, b] = window;
    let brow = region(&off, &on, window);
    let area = (r - l) * (b - t);
    let fp = f64::from(brow.0) * 100. / f64::from(area);
    let before = format!("{id}_neutral.png");
    let after = format!("{id}_full.png");
    off.save(out.join(&before))?;
    on.save(out.join(&after))?;
    let ok = faces == 1 && fp <= 1.5;
    let reason = if faces != 1 {
        "素颜样张未检出唯一人脸"
    } else if !ok {
        "素颜硬负例眉区误改超过 1.5%，请复核专属 50 图裸模型同名样本与 SDK 无损预览"
    } else {
        "素颜眉区误改率在硬负例门槛内"
    };
    qa::record(
        out,
        "makeup_removal.natural_brows",
        "素颜硬负例 50 的天然眉毛保护",
        ok,
        json!({"reason":reason,"sample":id,"source":row["rel_path"],"role":row["kind"],
            "subtag":row["subtag"],"sha256":sha,"faces":faces,"size":on.dimensions(),
            "neutral":before,"output":after,"brows_xyxy":window,"brow_px":area,"brow_ge3":brow.0,
            "brow_peak_u8":brow.1,"brow_fp_pct":fp,"fp_limit_pct":1.5,"full_ge3":full.0,"full_peak_u8":full.1}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn makeup_removal() -> Result<()> {
    qa::run("makeup_removal", |out| {
        portrait(
            out,
            "DSC08947",
            [262, 283, 433, 484],
            [333, 427, 365, 435],
            &[
                [313, 357, 320, 364],
                [370, 354, 376, 360],
                [338, 420, 358, 423],
                [399, 398, 437, 403],
            ],
        )?;
        portrait(
            out,
            "DSC07526",
            [297, 303, 508, 521],
            [375, 461, 400, 468],
            &[
                [362, 381, 370, 387],
                [423, 389, 430, 396],
                [377, 452, 397, 456],
                [340, 505, 346, 517],
            ],
        )?;
        portrait(
            out,
            "DSC06729",
            [293, 358, 545, 615],
            [397, 547, 444, 558],
            &[
                [365, 460, 373, 466],
                [453, 449, 461, 454],
                [339, 517, 360, 522],
                [403, 450, 426, 455],
                [353, 523, 363, 525],
                [369, 521, 374, 523],
            ],
        )?;
        pair(out)?;
        negative(out, 41)?;
        negative(out, 50)
    })
}
