//! Exercise the nine desktop brushes on an XY ruler. No photographs or models required.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_render_contract::RenderExtent;
use pm_sdk::{
    liquify::{LiquifyBrushMode as Mode, LiquifyDab},
    ExportOptions, Recipe, RenderFidelity, Session, ViewportJob,
};
use serde_json::{json, Value};
use std::path::Path;

const W: u32 = 256;
const H: u32 = 192;
const X: u32 = W / 2;
const Y: u32 = H / 2;

fn command(session: &mut Session, request: Value) -> Result<Value> {
    Ok(serde_json::from_str(
        &session.liquify_command(&request.to_string())?,
    )?)
}

fn brush(mode: Mode) -> LiquifyDab {
    LiquifyDab {
        mode,
        x: (X as f32 + 0.5) / W as f32,
        y: (Y as f32 + 0.5) / H as f32,
        dx: 0.,
        dy: 0.,
        radius: 64. / H as f32,
        pressure: 1.,
        rate: 1.,
        density: 0.25,
        direction: 1.,
        pin_edges: true,
    }
}

// One desktop gesture is sent in one "dabs" batch. Project history replays exported
// state, whereas streaming consumers use beginStroke / undo / redo separately.
fn stroke(session: &mut Session, brush: LiquifyDab) -> Result<()> {
    let drag = matches!(brush.mode, Mode::Push | Mode::PushLeft);
    let count = match brush.mode {
        Mode::Freeze | Mode::Thaw => 1,
        _ => 12,
    };
    let dabs: Vec<_> = (0..count)
        .map(|i| {
            let mut dab = brush.clone();
            if drag {
                dab.dx = 2. / W as f32;
                dab.x += (i as f32 - 5.5) * dab.dx;
            }
            dab
        })
        .collect();
    command(
        session,
        json!({"action":"dabs","crop":Recipe::default().params.crop,"dabs":dabs}),
    )?;
    Ok(())
}

fn render(session: &mut Session) -> Result<RgbaImage> {
    let frame = qa::preview(session, &Recipe::default(), W)?;
    ensure!(
        frame.dimensions() == (W, H),
        "unexpected ruler size {:?}",
        frame.dimensions()
    );
    Ok(frame)
}

// Red and green increase by one unit per pixel. Subtract the rendered sample
// from the baseline to measure visible motion (opposite to the UV sampling offset).
fn motion(base: &RgbaImage, frame: &RgbaImage, x: u32, y: u32) -> [f32; 2] {
    let mut shift = [0.; 2];
    for j in y - 3..=y + 3 {
        for i in x - 3..=x + 3 {
            for c in 0..2 {
                shift[c] += (base[(i, j)][c] as f32 - frame[(i, j)][c] as f32) / 49.;
            }
        }
    }
    shift
}

fn evidence(out: &Path, id: &str, base: &RgbaImage, frame: &RgbaImage) -> Result<()> {
    frame.save(out.join(format!("{id}.png")))?;
    RgbImage::from_fn(W, H, |x, y| {
        Rgb(std::array::from_fn(|c| {
            base[(x, y)][c].abs_diff(frame[(x, y)][c]).saturating_mul(8)
        }))
    })
    .save(out.join(format!("{id}_diff_x8.png")))?;
    Ok(())
}

fn directions(out: &Path, session: &mut Session, base: &RgbaImage) -> Result<()> {
    // At right, left, bottom and top, resolve motion into radial and tangent
    // components. A mere color change or a translation cannot pass all four.
    for (mode, id, label, sign) in [
        (Mode::Push, "push", "推挤随拖动向右", 1.),
        (Mode::PushLeft, "push_left", "向右拖动时左推向上", 1.),
        (
            Mode::PushLeft,
            "push_left_alt",
            "左推反向参数（Alt）向下",
            -1.,
        ),
        (Mode::Pucker, "pucker", "收缩向心", 1.),
        (Mode::Bloat, "bloat", "膨胀离心", 1.),
        (Mode::Twirl, "twirl", "旋转沿切线逆时针", 1.),
        (Mode::Twirl, "twirl_alt", "旋转反向参数（Alt）顺时针", -1.),
    ] {
        command(session, json!({"action":"reset"}))?;
        stroke(
            session,
            LiquifyDab {
                direction: sign,
                ..brush(mode)
            },
        )?;
        let frame = render(session)?;
        evidence(out, id, base, &frame)?;
        let points = [(1, 0), (-1, 0), (0, 1), (0, -1)].map(|(u, v)| {
            let [dx, dy] = motion(
                base,
                &frame,
                (X as i32 + 24 * u) as u32,
                (Y as i32 + 24 * v) as u32,
            );
            let (ax, ay) = match mode {
                Mode::Push => (1., 0.),
                Mode::PushLeft => (0., -sign),
                Mode::Pucker => (-u as f32, -v as f32),
                Mode::Bloat => (u as f32, v as f32),
                Mode::Twirl => (sign * v as f32, -sign * u as f32),
                _ => unreachable!(),
            };
            [dx * ax + dy * ay, dy * ax - dx * ay]
        });
        let leak = frame
            .enumerate_pixels()
            .filter(|(x, y, p)| {
                x.abs_diff(X).pow(2) + y.abs_diff(Y).pow(2) > 78 * 78 && *p != &base[(*x, *y)]
            })
            .count();
        qa::record(
            out,
            &format!("liquify.{id}"),
            label,
            points
                .iter()
                .all(|[along, cross]| *along >= 2. && cross.abs() <= 1.5)
                && leak == 0,
            json!({"right_left_bottom_top_along_cross_u8":points,"outside_changed_px":leak,
                   "image":format!("{id}.png"),"diff":format!("{id}_diff_x8.png")}),
        )?;
        if id == "twirl" {
            command(session, json!({"action":"reset"}))?;
            stroke(
                session,
                LiquifyDab {
                    rate: 0.75,
                    ..brush(mode)
                },
            )?;
            let slow = render(session)?;
            evidence(out, "twirl_slow", base, &slow)?;
            let speed = -motion(base, &slow, X + 24, Y)[1];
            qa::record(
                out,
                "liquify.rate",
                "相同停留时间下提高旋转速率增大切向位移",
                speed > 0.5 && points[0][0] > speed * 1.5,
                json!({"rate75":speed, "rate100":points[0][0]}),
            )?;
        }
    }
    Ok(())
}

fn shape_controls(out: &Path, session: &mut Session, base: &RgbaImage) -> Result<()> {
    let mut push = |pressure, density, radius_px| -> Result<_> {
        command(session, json!({"action":"reset"}))?;
        stroke(
            session,
            LiquifyDab {
                pressure,
                density,
                radius: radius_px / H as f32,
                ..brush(Mode::Push)
            },
        )?;
        render(session)
    };
    let full = push(1., 0.25, 64.)?;
    let light = push(0.25, 0.25, 64.)?;
    let dense = push(1., 1., 64.)?;
    let narrow = push(1., 0.25, 24.)?;
    evidence(out, "push_light", base, &light)?;
    evidence(out, "push_dense", base, &dense)?;
    let center = |f| motion(base, f, X, Y)[0];
    let rim = |f| motion(base, f, X, Y + 40)[0];
    qa::record(
        out,
        "liquify.pressure",
        "压力增大时中心位移增加",
        center(&light) > 1. && center(&full) > 2. * center(&light),
        json!({"p25":center(&light),"p100":center(&full)}),
    )?;
    qa::record(
        out,
        "liquify.density",
        "密度增加时外围作用增强",
        rim(&full) > 1. && rim(&dense) > rim(&full) + 1.,
        json!({"d25":rim(&full),"d100":rim(&dense)}),
    )?;
    qa::record(
        out,
        "liquify.size",
        "减小笔刷范围后外围不受影响",
        rim(&narrow) == 0. && center(&narrow) > 3. && rim(&full) > 1.,
        json!({"r24_rim":rim(&narrow),"r24_center":center(&narrow),"r64_rim":rim(&full)}),
    )?;
    evidence(out, "narrow", base, &narrow)?;
    stroke(session, brush(Mode::Smooth))?;
    let smooth = render(session)?;
    evidence(out, "smooth", base, &smooth)?;
    // Smoothing reduces the peak AND redistributes displacement to both shoulders.
    let shoulder = |f| (motion(base, f, X, Y - 18)[0] + motion(base, f, X, Y + 18)[0]) * 0.5;
    qa::record(
        out,
        "liquify.smooth",
        "平滑降低尖峰并拓宽变形过渡",
        center(&smooth) > 1.
            && center(&smooth) < center(&narrow) - 1.
            && shoulder(&smooth) > shoulder(&narrow) + 0.3,
        json!({"peak_before_after":[center(&narrow),center(&smooth)],"shoulder_before_after":[shoulder(&narrow),shoulder(&smooth)]}),
    )?;
    command(session, json!({"action":"reset"}))?;
    stroke(session, brush(Mode::Push))?;
    stroke(session, brush(Mode::Reconstruct))?;
    let reduced = render(session)?;
    evidence(out, "reconstruct", base, &reduced)?;
    qa::record(
        out,
        "liquify.reconstruct",
        "重建局部向原图收敛",
        center(&reduced) > 0. && center(&reduced) < 0.7 * center(&full),
        json!({"before":center(&full),"after":center(&reduced)}),
    )?;

    let mut edge = vec![];
    for pin in [false, true] {
        command(session, json!({"action":"reset"}))?;
        command(session, json!({"action":"setPinEdges","pinEdges":pin}))?;
        stroke(
            session,
            LiquifyDab {
                y: 0.5 / H as f32,
                pin_edges: pin,
                ..brush(Mode::Push)
            },
        )?;
        let f = render(session)?;
        evidence(out, if pin { "pinned" } else { "unpinned" }, base, &f)?;
        edge.push([
            base[(X, 0)][0].abs_diff(f[(X, 0)][0]),
            motion(base, &f, X, 12)[0] as u8,
        ]);
    }
    qa::record(
        out,
        "liquify.pin_edges",
        "固定边缘衰减边界位移并保留内侧形变",
        edge[0][0] > 5 && edge[1][0] < edge[0][0] / 2 && edge[1][1] > 5,
        json!({"unpinned_pinned_edge_inner_u8":edge}),
    )
}

fn masks(out: &Path, session: &mut Session, input: &Path, base: &RgbaImage) -> Result<()> {
    command(session, json!({"action":"reset"}))?;
    for _ in 0..3 {
        stroke(
            session,
            LiquifyDab {
                radius: 36. / H as f32,
                ..brush(Mode::Freeze)
            },
        )?;
    }
    let mask = session
        .liquify_freeze_overlay(input)?
        .context("missing freeze overlay")?;
    let overlay = RgbaImage::from_raw(mask.width, mask.height, mask.rgba)
        .context("invalid freeze overlay")?;
    overlay.save(out.join("freeze_overlay.png"))?;
    let unchanged = render(session)? == *base;
    let snapshot = command(session, json!({"action":"exportState"}))?;
    stroke(session, brush(Mode::Push))?;
    let frozen = render(session)?;
    evidence(out, "freeze", base, &frozen)?;
    let center_changed = (Y - 4..=Y + 4)
        .flat_map(|y| (X - 4..=X + 4).map(move |x| (x, y)))
        .filter(|&p| frozen[p] != base[p])
        .count();
    let outer = motion(base, &frozen, X, Y + 40)[0];
    qa::record(
        out,
        "liquify.freeze",
        "冻结层本身不改色，受保护中心静止且外围仍可推挤",
        unchanged
            && overlay[(X, Y)][3] > 120
            && overlay[(X, Y + 40)][3] == 0
            && center_changed == 0
            && outer > 1.,
        json!({"mask_only_unchanged":unchanged,"center_changed_px":center_changed,"outside_dx":outer,
               "overlay_alpha":[overlay[(X,Y)][3],overlay[(X,Y+40)][3]]}),
    )?;
    let status = command(session, json!({"action":"clearFreeze"}))?;
    let kept = render(session)? == frozen;
    qa::record(
        out,
        "liquify.clear_freeze",
        "清除冻结保留已有变形",
        status["hasFreeze"] == false && session.liquify_freeze_overlay(input)?.is_none() && kept,
        json!({"warp_preserved":kept,"status":status}),
    )?;
    let saved = snapshot["state"].as_str().context("missing freeze state")?;
    for (id, label) in [
        ("thaw", "解冻后中心可再次移动"),
        ("invert", "反选交换冻结区与可动区"),
    ] {
        session.restore_manual_tools(Recipe::default().params.crop, Some(saved), None)?;
        if id == "thaw" {
            stroke(session, brush(Mode::Thaw))?;
        } else {
            command(session, json!({"action":"invertFreeze"}))?;
        }
        stroke(session, brush(Mode::Push))?;
        let frame = render(session)?;
        evidence(out, id, base, &frame)?;
        let center = motion(base, &frame, X, Y)[0];
        let outside = motion(base, &frame, X, Y + 40)[0];
        qa::record(
            out,
            &format!("liquify.{id}"),
            label,
            center > 5.
                && if id == "thaw" {
                    outside > 1.
                } else {
                    outside == 0.
                },
            json!({"center_dx":center,"outer_dx":outside}),
        )?;
    }
    Ok(())
}

fn history(out: &Path, session: &mut Session, input: &Path, base: &RgbaImage) -> Result<()> {
    let mut recipe = Recipe::default();
    let crop = recipe.params.crop;
    session.restore_manual_tools(crop, None, None)?;
    command(session, json!({"action":"beginSession","crop":crop}))?;
    command(session, json!({"action":"beginStroke","crop":crop}))?;
    stroke(session, brush(Mode::Push))?;
    command(session, json!({"action":"beginStroke","crop":crop}))?;
    stroke(session, brush(Mode::Freeze))?;
    let committed = command(session, json!({"action":"commitSession"}))?;
    let pushed = render(session)?;
    let saved = command(session, json!({"action":"exportState"}))?;
    let undo = command(session, json!({"action":"undo"}))?;
    let reverted = render(session)? == *base;
    let redo = command(session, json!({"action":"redo"}))?;
    let replayed = render(session)? == pushed;
    qa::record(
        out,
        "liquify.history",
        "两笔合并提交后一次撤销和重做同步恢复图像与冻结层",
        pushed != *base
            && committed["undoDepth"] == 1
            && undo["applied"] == true
            && undo["hasFreeze"] == false
            && reverted
            && redo["applied"] == true
            && redo["hasFreeze"] == true
            && replayed,
        json!({"undo":undo,"redo":redo,"restored_base":reverted,"replayed":replayed}),
    )?;

    command(session, json!({"action":"beginSession","crop":crop}))?;
    command(session, json!({"action":"reset"}))?;
    let cleared = render(session)? == *base && session.liquify_freeze_overlay(input)?.is_none();
    let cancel = command(session, json!({"action":"cancelSession"}))?;
    let preserved = render(session)? == pushed;
    qa::record(
        out,
        "liquify.cancel",
        "取消会话恢复重置前的笔触和冻结",
        cleared && cancel["hasFreeze"] == true && cancel["undoDepth"] == 1 && preserved,
        json!({"reset_cleared":cleared,"warp_preserved":preserved,"status":cancel}),
    )?;

    command(session, json!({"action":"scaleWarp","factor":0.5}))?;
    let half = render(session)?;
    let ratio = motion(base, &half, X, Y)[0] / motion(base, &pushed, X, Y)[0];
    qa::record(
        out,
        "liquify.half",
        "全局减弱后标尺位移减半",
        (0.45..=0.55).contains(&ratio),
        json!({"motion_ratio":ratio}),
    )?;
    let restore = command(session, json!({"action":"scaleWarp","factor":0.}))?;
    let exact = render(session)? == *base;
    qa::record(
        out,
        "liquify.restore",
        "还原变形保留冻结和固定边缘",
        exact
            && restore["active"] == false
            && restore["hasFreeze"] == true
            && restore["pinEdges"] == true,
        json!({"pixel_exact":exact,"status":restore}),
    )?;

    session.restore_manual_tools(crop, None, None)?;
    let empty = render(session)? == *base && session.liquify_freeze_overlay(input)?.is_none();
    recipe.params.exposure = -0.5;
    let extent = RenderExtent::source(W, H)?;
    let job = ViewportJob::for_full_canvas(extent, extent, RenderFidelity::ExactSettled);
    let graded = session.render_viewport(&recipe, job.clone(), None)?.pixels;
    session.restore_manual_tools(
        crop,
        Some(saved["state"].as_str().context("missing saved state")?),
        None,
    )?;
    let loaded = render(session)? == pushed;
    let mask = session.liquify_freeze_overlay(input)?.is_some();
    qa::record(
        out,
        "liquify.snapshot",
        "工程空步骤及已存步骤重放",
        empty && loaded && mask,
        json!({"empty":empty,"restored_pixels":loaded,"restored_mask":mask}),
    )?;
    let warped = session.render_viewport(&recipe, job.clone(), None)?.pixels;
    let compared = session
        .render_liquify_comparison(&recipe, job.clone())?
        .pixels;
    let returned = session.render_viewport(&recipe, job, None)?.pixels;
    qa::record(
        out,
        "liquify.compare",
        "按住对比仅隐藏液化并保留调色，松开复原",
        graded != *base.as_raw() && graded != warped && compared == graded && returned == warped,
        json!({"grading_visible":graded!=*base.as_raw(),"warp_visible":graded!=warped,
               "compare_matches_graded":compared==graded,"returned":returned==warped}),
    )?;

    let path = out.join("export.png");
    session.export(
        &Recipe::default(),
        ExportOptions {
            path: path.clone(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    let exported = image::open(path)?.into_rgba8();
    let mismatch = exported
        .pixels()
        .zip(pushed.pixels())
        .filter(|(a, b)| a != b)
        .count();
    qa::record(
        out,
        "liquify.export",
        "原尺寸 PNG 导出与液化预览逐像素一致",
        pushed != *base && exported == pushed,
        json!({"dimensions":exported.dimensions(),"mismatch_px":mismatch}),
    )
}

#[test]
#[ignore = "requires wgpu"]
fn product_liquify() -> Result<()> {
    qa::run("liquify", |out| {
        let input = out.join("ruler.png");
        RgbImage::from_fn(W, H, |x, y| {
            let grid = if x % 16 < 2 || y % 16 < 2 { 225 } else { 40 };
            Rgb([x as u8, (y + 32) as u8, grid])
        })
        .save(&input)?;
        let input = input.canonicalize()?;
        let mut session = qa::session(&input)?;
        let base = render(&mut session)?;
        base.save(out.join("baseline.png"))?;
        eprintln!("liquify renderer: {:?}", session.probe_backend()?);
        directions(out, &mut session, &base)?;
        shape_controls(out, &mut session, &base)?;
        masks(out, &mut session, &input, &base)?;
        history(out, &mut session, &input, &base)
    })
}
