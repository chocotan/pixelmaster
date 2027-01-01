//! Makeup protection on source-annotated portraits. All coordinates refer to
//! an uncropped 1200 px long edge (1280 for the dark forehead chain).
use crate::qa;

use anyhow::{ensure, Result};
use image::{imageops, Rgb, RgbImage, RgbaImage};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn recipe(blemish: f32, bags: f32, unify: f32, protect: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.retouch_blemish = blemish;
    r.params.retouch_eye_bag = bags;
    r.params.retouch_face_skin_unify = unify;
    r.params.makeup_protect = protect;
    r
}

fn measure(a: &RgbaImage, b: &RgbaImage, [l, t, r, bottom]: Rect) -> [u64; 3] {
    let mut stats = [0; 3];
    for y in t..bottom {
        for x in l..r {
            let d = (0..3)
                .map(|c| a[(x, y)][c].abs_diff(b[(x, y)][c]) as u64)
                .max()
                .unwrap();
            stats[0] += u64::from(d >= 3);
            stats[1] += d;
            stats[2] = stats[2].max(d);
        }
    }
    stats
}

fn board(out: &Path, key: &str, [l, t, r, b]: Rect, frames: [&RgbaImage; 3]) -> Result<()> {
    let width = r - l;
    RgbImage::from_fn(width * 5, b - t, |x, y| {
        let column = (x / width) as usize;
        let xy = (l + x % width, t + y);
        Rgb([0, 1, 2].map(|c| {
            if column < 3 {
                frames[column][xy][c]
            } else {
                frames[0][xy][c]
                    .abs_diff(frames[column - 2][xy][c])
                    .saturating_mul(8)
            }
        }))
    })
    .save(out.join(format!("{key}_x8.png")))?;
    Ok(())
}

fn scene(out: &Path, name: &str, region: Rect, band: Rect) -> Result<()> {
    let path = out.join(format!("{name}.png"));
    let chain = name == "DSC07429";
    let (edge, filter) = if chain {
        (1280, imageops::FilterType::Lanczos3)
    } else {
        (1200, imageops::FilterType::Triangle)
    };
    image::open(qa::photo(&format!("{name}.jpg"))?)?
        .resize(edge, edge, filter)
        .to_rgb8()
        .save(&path)?;
    let mut s = qa::session(&path)?;
    let first = s.analysis_snapshot().is_none();
    let eye = name == "DSC00946";
    let mut edit = if chain {
        let mut r = recipe(0., 0., 0., 100.);
        r.params.retouch_mole = 100.;
        r
    } else if eye {
        recipe(0., 100., 0., 100.)
    } else {
        recipe(100., 0., 0., 100.)
    };
    let protected = qa::preview(&mut s, &edit, edge)?;
    let faces = s.analysis_snapshot().map_or(0, |a| a.context.faces.len());
    let base = qa::preview(&mut s, &Recipe::default(), edge)?;
    edit.params.makeup_protect = 0.;
    let raw = qa::preview(&mut s, &edit, edge)?;
    let size = base.dimensions();
    ensure!(
        size == raw.dimensions() && size == protected.dimensions() && size.0.max(size.1) == edge,
        "{name} 预览尺寸错误"
    );
    let whole = [0, 0, size.0, size.1];
    let a = measure(&base, &raw, region);
    let b = measure(&base, &protected, region);
    let changed = measure(&raw, &protected, whole);
    let alpha = raw
        .pixels()
        .zip(protected.pixels())
        .filter(|(a, b)| a[3] != b[3])
        .count();
    board(out, name, band, [&base, &raw, &protected])?;
    let (label, ok) = match name {
        "DSC00946" => (
            "两人戏妆，眼下高饱和妆色免受祛眼袋提亮",
            faces >= 2 && a[2] >= 30 && b[2] * 2 < a[2] && b[1] * 2 < a[1],
        ),
        "DSC08947" => (
            "祛痘保留腮红和脸颊彩绘，非保护区仍有实际修复",
            a[0] >= 20 && b[1] * 2 < a[1] && measure(&base, &protected, whole)[0] > b[0],
        ),
        "DSC04674" => (
            "素颜祛痘不受固定腮红区域抑制",
            a[0] >= 10 && changed[0] == 0,
        ),
        "DSC04676" | "DSC04871" => (
            "发际垂饰的细亮边不被祛痘压暗",
            a[2] >= 3 && b[2] <= 1 && measure(&base, &protected, whole)[0] > 0,
        ),
        "DSC07429" => ("祛痣时保留额头深色星链", a[2] >= 10 && b[2] <= 1),
        _ => (
            "真实额头痘点保留修复幅度",
            a[2] >= 10 && b[1] * 100 >= a[1] * 95,
        ),
    };
    qa::record(
        out,
        &format!("makeup_protect.{name}"),
        label,
        ok && alpha == 0 && faces > 0,
        json!({"first_edit_without_preload":first,"faces":faces,
          "xyxy":region,"order":["ge3_pixels","sum_max_abs_rgb","peak"],
          "unprotected":a,"protected":b,"toggle_whole":changed,"alpha_changes":alpha,
          "board":format!("{name}_x8.png")}),
    )?;

    if eye && faces >= 2 {
        let analysis = s.analysis_snapshot().unwrap();
        let left = analysis
            .context
            .faces
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.bbox[0].total_cmp(&b.bbox[0]))
            .unwrap()
            .0;
        edit.params.active_face = left as f32;
        let selected = qa::preview(&mut s, &edit, 1200)?;
        edit.params.makeup_protect = 100.;
        let guarded = qa::preview(&mut s, &edit, 1200)?;
        let other = [504, 464, 572, 505];
        let before = measure(&base, &selected, region);
        let after = measure(&base, &guarded, region);
        let other_on = measure(&base, &raw, other);
        let other_off = measure(&base, &guarded, other);
        qa::record(
            out,
            "makeup_protect.selection",
            "按人物选择，只调整左侧人物并保留眼下妆色",
            before[2] >= 30 && after[1] * 2 < before[1] && other_on[0] > 0 && other_off[2] <= 1,
            json!({"face_id":left,"selected_raw":before,"selected_protected":after,
                "other_xyxy":other,"other_all_faces":other_on,"other_excluded":other_off}),
        )?;
    }
    if name == "DSC08947" {
        edit.params.makeup_protect = 0.5;
        let disabled = qa::preview(&mut s, &edit, 1200)?;
        edit.params.makeup_protect = 1.;
        let enabled = qa::preview(&mut s, &edit, 1200)?;
        let modifier = qa::preview(&mut s, &recipe(0., 0., 0., 100.), 1200)?;
        let reset = qa::preview(&mut s, &Recipe::default(), 1200)?;
        qa::record(
            out,
            "makeup_protect.switch",
            "单独开关无输出，0.5 关闭，1 与 100 等效，复位精确",
            disabled == raw && enabled == protected && modifier == base && reset == base,
            json!({"disabled":measure(&raw,&disabled,whole),"enabled":measure(&protected,&enabled,whole),
            "alone":base==modifier,"reset":base==reset}),
        )?;
        let file = out.join("paint_export.png");
        s.export(
            &edit,
            ExportOptions {
                path: file.clone(),
                format: "png".into(),
                include_metadata: false,
                ..Default::default()
            },
        )?;
        let png = image::open(file)?.to_rgba8();
        ensure!(size == png.dimensions(), "妆容保护导出改变尺寸");
        let parity = measure(&protected, &png, whole);
        let [x, y, x1, y1] = band;
        let tile = s.render_region(&edit, x, y, x1 - x, y1 - y, false)?;
        let crop = imageops::crop_imm(&png, x, y, x1 - x, y1 - y).to_image();
        let tile_max = tile
            .rgba
            .iter()
            .zip(crop.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(255);
        qa::record(
            out,
            "makeup_protect.export",
            "保护开启时整幅预览、局部预览与同尺寸 PNG 导出",
            parity[2] <= 1 && tile_max <= 1 && tile.rgba.len() == crop.len(),
            json!({"preview_vs_png":parity,"tile_vs_png_peak":tile_max,"xyxy":band,"size":size}),
        )?;
    }
    if name == "DSC00393" {
        let upstream = qa::preview(&mut s, &recipe(0., 0., 100., 0.), 1200)?;
        let guard = qa::preview(&mut s, &recipe(0., 0., 100., 100.), 1200)?;
        let with_bags = qa::preview(&mut s, &recipe(0., 100., 100., 100.), 1200)?;
        let pair = qa::preview(&mut s, &recipe(100., 0., 100., 100.), 1200)?;
        let both = qa::preview(&mut s, &recipe(100., 100., 100., 100.), 1200)?;
        let eyes = [550, 292, 797, 359];
        for (id, label, entry, result) in [
            (
                "upstream",
                "祛眼袋保护不回退上游肤色统一",
                &guard,
                &with_bags,
            ),
            ("groups", "祛痘和祛眼袋两次保护互不回退", &pair, &both),
        ] {
            let inside = measure(entry, result, eyes);
            let outside = measure(entry, result, whole)[0] - inside[0];
            qa::record(
                out,
                &format!("makeup_protect.{id}"),
                label,
                upstream == guard
                    && measure(&base, &guard, whole)[0] > 100
                    && inside[0] > 0
                    && outside == 0,
                json!({"eyes":eyes,"inside":inside,"outside_ge3":outside,"unify_independent":upstream==guard}),
            )?;
            board(out, id, band, [&base, entry, result])?;
        }
    }
    Ok(())
}

fn native_paint(out: &Path) -> Result<()> {
    let input = qa::photo("DSC08947.jpg")?;
    let (w, h) = image::image_dimensions(&input)?;
    let mut s = qa::session(&input)?;
    let edit = recipe(100., 0., 0., 100.);
    let path = out.join("native.png");
    s.export(
        &edit,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let native = image::open(path)?.to_rgba8();
    ensure!(native.dimensions() == (w, h), "原图导出改变画幅");
    let [l, t, r, b] = [283u32, 373, 403, 409].map(|v| v * h / 1200);
    let window = imageops::crop_imm(&native, l, t, r - l, b - t).to_image();
    let mut tile = |recipe: &Recipe| -> Result<RgbaImage> {
        let f = s.render_region(recipe, l, t, r - l, b - t, false)?;
        RgbaImage::from_raw(r - l, b - t, f.rgba)
            .ok_or_else(|| anyhow::anyhow!("原图局部预览读取失败"))
    };
    let preview = tile(&edit)?;
    let base = tile(&Recipe::default())?;
    let raw = tile(&recipe(100., 0., 0., 0.))?;
    let rect = [0, 0, r - l, b - t];
    let unprotected = measure(&base, &raw, rect);
    let protected = measure(&base, &window, rect);
    let parity = measure(&preview, &window, rect);
    board(out, "native", rect, [&base, &raw, &window])?;
    qa::record(
        out,
        "makeup_protect.native",
        "原片彩绘保护，原尺寸局部预览与 PNG 导出",
        unprotected[0] > 0 && protected[1] < unprotected[1] && parity[2] <= 1,
        json!({"source":[w,h],"xyxy":[l,t,r,b],"unprotected":unprotected,
            "protected":protected,"preview_vs_export":parity,"board":"native_x8.png"}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn makeup_protect() -> Result<()> {
    qa::run("makeup_protect", |out| {
        for (id, region, band) in [
            ("DSC00946", [358, 416, 393, 452], [309, 375, 570, 505]),
            ("DSC08947", [283, 373, 403, 409], [260, 321, 421, 450]),
            ("DSC04674", [311, 437, 424, 478], [274, 288, 473, 528]),
            ("DSC00393", [583, 149, 667, 211], [403, 123, 828, 530]),
            ("DSC04676", [351, 407, 355, 420], [297, 369, 410, 450]),
            ("DSC04871", [384, 384, 387, 395], [330, 348, 436, 429]),
            ("DSC07429", [407, 324, 441, 401], [365, 300, 501, 420]),
        ] {
            scene(out, id, region, band)?;
        }
        native_paint(out)
    })
}
