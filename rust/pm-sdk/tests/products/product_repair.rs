//! Exercise the repair commands issued by pm-desktop, including its project restore path.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::repair::{CloneBlendMode as Blend, RepairMode as Mode, RepairStroke};
use pm_sdk::{ExportOptions, PreviewOptions, Recipe, Session};
use serde_json::{json, Value};
use std::path::Path;

const W: u32 = 512;
const H: u32 = 384;
const X: u32 = 368;
const Y: u32 = 240;
const OFFSET: [f32; 2] = [-0.5, -1.0 / 3.0]; // (368,240) samples (112,112).
const R: u32 = 24; // Desktop brush size 125 on a 384 px short edge.

fn chart() -> RgbImage {
    RgbImage::from_fn(W, H, |x, y| {
        if (32..192).contains(&x) && (32..192).contains(&y) {
            // Non-periodic patch detail inside a differently lit, flat source field.
            let d = if (104..120).contains(&x) && (104..120).contains(&y) {
                ((11 * x + 17 * y + x * y) % 49) as u8
            } else {
                24
            };
            Rgb([166 + d, 111 - d, 115 + d])
        } else if [X - 64, X, X + 64]
            .iter()
            .any(|&cx| x.abs_diff(cx).pow(2) + y.abs_diff(Y).pow(2) <= 7 * 7)
        {
            Rgb([21, 32, 19])
        } else {
            Rgb([102, 172, 78])
        }
    })
}

fn uv(x: u32, y: u32) -> [f32; 2] {
    [x as f32 / W as f32, y as f32 / H as f32]
}

fn brush(mode: Mode, blend: Blend, source: Option<[f32; 2]>) -> RepairStroke {
    RepairStroke {
        mode,
        blend_mode: blend,
        points: vec![uv(X, Y)],
        radius: R as f32 / H as f32,
        feather: 0.0,
        opacity: 1.0,
        source_offset: source,
    }
}

fn command(s: &mut Session, action: &str) -> Result<Value> {
    Ok(serde_json::from_str(
        &s.repair_command(&json!({"action":action}).to_string())?,
    )?)
}

fn add(s: &mut Session, stroke: &RepairStroke) -> Result<()> {
    let edit =
        json!({"action":"addStroke", "crop": Recipe::default().params.crop, "stroke":stroke});
    s.repair_command(&edit.to_string())?;
    Ok(())
}

fn frame(s: &mut Session) -> Result<RgbaImage> {
    let image = qa::preview(s, &Recipe::default(), W)?;
    ensure!(
        image.dimensions() == (W, H),
        "unexpected repair preview {:?}",
        image.dimensions()
    );
    Ok(image)
}

fn difference(a: &RgbaImage, b: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(W, H, |x, y| {
        Rgb(std::array::from_fn(|c| {
            a[(x, y)][c].abs_diff(b[(x, y)][c]).saturating_mul(8)
        }))
    })
}

// Use integer reference arithmetic on the actual unedited preview. The heal should
// transplant only the detail relative to the source surround, not its colour cast.
fn expected(base: &RgbaImage, stroke: &RepairStroke, x: u32, y: u32, c: usize) -> u8 {
    let background = base[(X, Y - 16)][c];
    if stroke.source_offset.is_none() {
        return background;
    }
    let src = i32::from(base[(x - 256, y - 128)][c]);
    let dst = i32::from(base[(x, y)][c]);
    if stroke.mode == Mode::Patch {
        return (i32::from(background) + src - i32::from(base[(112, 96)][c])) as u8;
    }
    let blended = match stroke.blend_mode {
        Blend::Normal => src,
        Blend::Multiply => (src * dst + 127) / 255,
        Blend::Screen => src + dst - (src * dst + 127) / 255,
        Blend::Darken => src.min(dst),
        Blend::Lighten => src.max(dst),
    };
    (dst as f32 + stroke.opacity * (blended - dst) as f32).round() as u8
}

fn verify_stroke(
    out: &Path,
    s: &mut Session,
    base: &RgbaImage,
    id: &str,
    name: &str,
    stroke: RepairStroke,
) -> Result<()> {
    command(s, "clear")?;
    add(s, &stroke)?;
    let snapshot = command(s, "exportState")?;
    let saved: Value = serde_json::from_str(
        snapshot["state"]
            .as_str()
            .context("missing repair snapshot")?,
    )?;
    let first = &saved["ops"][0]["stroke"];
    let restored: RepairStroke = serde_json::from_value(first.clone())?;
    // The automatic patch gesture is a horizontal segment, other gestures are dabs.
    let span = if stroke.points.len() > 1 { 64. } else { 0. };
    let radius = stroke.radius * H as f32;
    let source_ok = restored.source_offset.is_some_and(|[u, v]| {
        if let Some(selected) = stroke.source_offset {
            return [u, v] == selected;
        }
        let [dx, dy] = [u * W as f32, v * H as f32];
        (dx.abs() - 2. * span).max(0.).hypot(dy) >= 2. * radius
            && stroke.points.iter().all(|[x, y]| {
                (radius..=W as f32 - radius).contains(&((x + u) * W as f32))
                    && (radius..=H as f32 - radius).contains(&((y + v) * H as f32))
            })
    });
    qa::record(
        out,
        &format!("{id}.source"),
        &format!("{name} · 取样点和已保存参数"),
        snapshot["count"] == 1
            && restored.mode == stroke.mode
            && restored.blend_mode == stroke.blend_mode
            && restored.points == stroke.points
            && restored.radius == stroke.radius
            && restored.feather == stroke.feather
            && restored.opacity == stroke.opacity
            && source_ok,
        json!({"requested":stroke,"saved":first}),
    )?;

    let edited = frame(s)?;
    edited.save(out.join(format!("{id}.png")))?;
    difference(base, &edited).save(out.join(format!("{id}_diff8.png")))?;
    let (mut changed, mut outside, mut alpha, mut peak) = (0, 0, 0, 0u8);
    for (x, y, p) in edited.enumerate_pixels() {
        let q = base[(x, y)];
        let dx = ((x as f32 + 0.5 - X as f32).abs() - span).max(0.);
        let dy = y as f32 + 0.5 - Y as f32;
        let distance = dx.hypot(dy);
        alpha += usize::from(q[3] != p[3]);
        if distance >= radius {
            outside += usize::from(*p != q);
        } else {
            changed += usize::from(*p != q);
            if stroke.feather == 0.0 || distance <= 3.0 {
                for c in 0..3 {
                    peak = peak.max(p[c].abs_diff(expected(base, &stroke, x, y, c)));
                }
            }
        }
    }
    qa::record(
        out,
        &format!("{id}.target"),
        name,
        changed > 100 && peak <= 1,
        json!({"changed_pixels":changed,"peak_error_u8":peak,"center":edited[(X,Y)].0,
            "max_error_u8":1,"min_changed_exclusive":100,"image":format!("{id}.png")}),
    )?;
    qa::record(
        out,
        &format!("{id}.protection"),
        &format!("{name} · 取样区、笔刷外和透明度保护"),
        outside == 0 && alpha == 0,
        json!({"outside_changed":outside,"alpha_changed":alpha,
            "diff":format!("{id}_diff8.png")}),
    )?;
    if stroke.feather > 0. {
        // Sample an axis free of the source texture and destination blemishes.
        let falloff = [12, 16, 20, 23].map(|d| edited[(X + d, Y)][0].abs_diff(base[(X + d, Y)][0]));
        qa::record(
            out,
            "stamp.feather.falloff",
            "软边画笔由内向外平滑衰减",
            falloff.windows(2).all(|p| p[0] > p[1]) && falloff[0] >= 40 && falloff[3] <= 3,
            json!({"distances":[12,16,20,23],"red_delta":falloff}),
        )?;
    }
    Ok(())
}

fn history(out: &Path, s: &mut Session, base: &RgbaImage) -> Result<()> {
    let recipe = Recipe::default();
    command(s, "clear")?;
    add(s, &brush(Mode::Patch, Blend::Normal, Some(OFFSET)))?;
    let one = frame(s)?;
    let first = command(s, "exportState")?;
    // Sample the previous repair, with the original source outside the requested ROI.
    let target_y = 96;
    let dy = Y - target_y;
    let mut stamp = brush(Mode::Stamp, Blend::Normal, Some([0., dy as f32 / H as f32]));
    stamp.points = vec![uv(X, target_y)];
    add(s, &stamp)?;
    let two = frame(s)?;
    let both = command(s, "exportState")?;
    two.save(out.join("two_strokes.png"))?;
    difference(base, &two).save(out.join("two_strokes_diff8.png"))?;
    let mut expected = one.clone();
    for y in target_y - 8..target_y + 8 {
        for x in X - 8..X + 8 {
            expected[(x, y)] = one[(x, y + dy)];
        }
    }
    qa::record(
        out,
        "history.source",
        "图章从上一笔修补后的纹理取样",
        two == expected && one != two,
        json!({"source":[X,Y], "target":[X,target_y],"count":both["count"]}),
    )?;
    let origin = (X - 11, target_y - 10);
    let roi = s.render_region(&recipe, origin.0, origin.1, 24, 21, false)?;
    let crop = image::imageops::crop_imm(&two, origin.0, origin.1, 24, 21).to_image();
    qa::record(
        out,
        "history.region",
        "跨区域取样与完整预览一致",
        (roi.origin_x, roi.origin_y) == origin
            && (roi.pixel_width, roi.pixel_height) == crop.dimensions()
            && roi.rgba == crop.into_raw(),
        json!({"origin":[roi.origin_x,roi.origin_y],"extent":[roi.pixel_width,roi.pixel_height]}),
    )?;
    let neutral = s.render_preview(
        &recipe,
        PreviewOptions {
            neutral_compare: true,
            ..Default::default()
        },
    )?;
    qa::record(
        out,
        "history.compare",
        "对比模式显示原图，结束对比恢复双笔效果",
        neutral.rgba == *base.as_raw() && frame(s)? == two,
        json!({"size":base.dimensions()}),
    )?;
    let undo = command(s, "undo")?;
    qa::record(
        out,
        "history.undo",
        "撤销仅移除最后一笔",
        undo["applied"] == true
            && undo["count"] == 1
            && undo["canRedo"] == true
            && frame(s)? == one,
        undo,
    )?;
    let redo = command(s, "redo")?;
    qa::record(
        out,
        "history.redo",
        "重做逐像素恢复第二笔",
        redo["applied"] == true
            && redo["count"] == 2
            && redo["canRedo"] == false
            && frame(s)? == two,
        redo,
    )?;
    let clear = command(s, "clear")?;
    qa::record(
        out,
        "history.clear",
        "清空笔画和历史后恢复原图",
        clear["count"] == 0
            && clear["canUndo"] == false
            && clear["canRedo"] == false
            && frame(s)? == *base,
        clear,
    )?;
    for (id, label, snapshot, image) in [
        ("history.restore_one", "还原第一笔快照", &first, &one),
        ("history.restore_two", "还原双笔快照", &both, &two),
    ] {
        s.restore_manual_tools(recipe.params.crop, None, snapshot["state"].as_str())?;
        let restored = command(s, "exportState")?;
        qa::record(
            out,
            id,
            label,
            frame(s)? == *image && restored["state"] == snapshot["state"],
            json!({"count":restored["count"],"state":restored["state"]}),
        )?;
    }
    let path = out.join("restored_export.png");
    s.export(
        &recipe,
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            ..Default::default()
        },
    )?;
    let export = image::open(path)?.into_rgba8();
    qa::record(
        out,
        "history.export",
        "快照还原后无损导出与双笔预览一致",
        export == two,
        json!({"dimensions":export.dimensions(),"image":"restored_export.png"}),
    )?;
    s.restore_manual_tools(recipe.params.crop, None, None)?;
    let status = command(s, "status")?;
    qa::record(
        out,
        "history.restore_empty",
        "还原无修复历史步骤时撤去全部修复",
        frame(s)? == *base && status["count"] == 0 && status["active"] == false,
        json!({"status":status}),
    )
}

#[test]
#[ignore = "requires wgpu"]
fn repair() -> Result<()> {
    qa::run("repair", |out| {
        let path = out.join("repair_chart.png");
        chart().save(&path)?;
        let mut session = qa::session(&path)?;
        let base = frame(&mut session)?;
        base.save(out.join("baseline.png"))?;
        let mut check =
            |id, name, stroke| verify_stroke(out, &mut session, &base, id, name, stroke);
        check(
            "spot",
            "污点修复自动去除中央暗点",
            brush(Mode::Spot, Blend::Normal, None),
        )?;
        let mut line = brush(Mode::Patch, Blend::Normal, None);
        line.points = vec![uv(X - 64, Y), uv(X, Y), uv(X + 64, Y)];
        check("patch.auto", "修补画笔自动取样连续修复三个暗点", line)?;
        check(
            "patch.manual",
            "修补画笔保留指定纹理并匹配目标底色",
            brush(Mode::Patch, Blend::Normal, Some(OFFSET)),
        )?;
        for (id, name, blend) in [
            ("stamp.normal", "图章正常", Blend::Normal),
            ("stamp.multiply", "图章叠底", Blend::Multiply),
            ("stamp.screen", "图章滤色", Blend::Screen),
            ("stamp.darken", "图章变暗", Blend::Darken),
            ("stamp.lighten", "图章变亮", Blend::Lighten),
        ] {
            check(id, name, brush(Mode::Stamp, blend, Some(OFFSET)))?;
        }
        let stamp = brush(Mode::Stamp, Blend::Normal, Some(OFFSET));
        check(
            "stamp.size",
            "图章扩大画笔",
            RepairStroke {
                radius: 2. * stamp.radius,
                ..stamp.clone()
            },
        )?;
        check(
            "stamp.opacity",
            "图章半透明混合",
            RepairStroke {
                opacity: 0.5,
                ..stamp.clone()
            },
        )?;
        check(
            "stamp.feather",
            "图章软边中心保持强度",
            RepairStroke {
                feather: 1.,
                ..stamp
            },
        )?;
        history(out, &mut session, &base)
    })
}
