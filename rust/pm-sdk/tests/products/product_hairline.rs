//! Hairline height, measured at the visible fringe and the landmark apex.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, LiquifyParams};
use pm_sdk::{ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4];

fn recipe(level: f32) -> Recipe {
    let mut r = Recipe::default();
    r.params.hairline = level;
    r
}

fn peak(a: &RgbaImage, b: &RgbaImage, xy: (u32, u32)) -> u8 {
    (0..3).map(|c| a[xy][c].abs_diff(b[xy][c])).max().unwrap()
}

fn changed(a: &RgbaImage, b: &RgbaImage, [l, t, r, bottom]: Rect) -> usize {
    (t..bottom)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&xy| peak(a, b, xy) >= 3)
        .count()
}

fn board(
    out: &Path,
    id: &str,
    a: &RgbaImage,
    b: &RgbaImage,
    [l, t, r, bottom]: Rect,
) -> Result<()> {
    let w = r - l;
    RgbaImage::from_fn(w * 3, bottom - t, |x, y| {
        let p = (l + x % w, t + y);
        match x / w {
            0 => a[p],
            1 => b[p],
            _ => {
                let [r, g, b] = [0, 1, 2].map(|c| a[p][c].abs_diff(b[p][c]).saturating_mul(8));
                Rgba([r, g, b, 255])
            }
        }
    })
    .save(out.join(format!("{id}.png")))?;
    Ok(())
}

// Dark hair above pale skin on DSC01881. Multiple adjacent rows reject highlights.
fn boundary(im: &RgbaImage) -> Result<f32> {
    let mut total = 0;
    for x in 470..540 {
        total += (180..310)
            .find(|&y| {
                (y..y + 4).all(|v| {
                    let p = im[(x, v)];
                    u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2]) > 355
                })
            })
            .context("DSC01881 has no dark hair to forehead transition")?;
    }
    Ok(total as f32 / 70.)
}

fn sliders(out: &Path, s: &mut Session) -> Result<()> {
    let base = qa::preview(s, &Recipe::default(), EDGE)?;
    ensure!(base.dimensions() == (1000, EDGE), "DSC01881 dimensions");
    let neutral_y = boundary(&base)?;
    let mut half = 0.;
    for level in [-50_i32, -100, 50, 100] {
        let amount = level as f32;
        let im = qa::preview(s, &recipe(amount), EDGE)?;
        let a = s.analysis_snapshot().context("first edit lacks analysis")?;
        ensure!(a.context.faces.len() == 1, "DSC01881 expects one face");
        let p = a.context.faces[0]
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() == 194)
            .context("missing 194 landmarks")?;
        let f = build_dense_warp_field(
            &a,
            &LiquifyParams {
                hairline: amount,
                ..Default::default()
            },
            None,
        )?;
        // At the central vertex of the displaced arch the inverse map should
        // return the original apex. Check the final protected dense field.
        let forward = [0, 1].map(|k| {
            let brow = |i: usize| {
                let inner = (p[i + 4][k] + p[i + 5][k]) / 2.;
                let next = (p[i + 3][k] + p[i + 6][k]) / 2.;
                inner + (inner - next) * 0.25
            };
            let origin = (brow(0) + brow(9)) * 0.5;
            (p[153][k] - origin) * (0.1316 * amount / 100.)
        });
        let (dx, dy) = f.sample_at_source(p[153][0] + forward[0], p[153][1] + forward[1]);
        let ratio = dx.hypot(dy) / forward[0].hypot(forward[1]);
        let epe = (dx + forward[0]).hypot(dy + forward[1]) * 1024. / a.source_height as f32;
        // The drag grid and final render sample the same source coordinates
        // at node centers. This does not assume equality between grid nodes.
        let (gw, gh, drag) = pm_sdk::compute_warp_grid_for_analysis(
            &a,
            &Recipe::default().params,
            &recipe(amount).params,
            128,
            128,
        )?;
        let mut drag_max = 0_f32;
        for (i, v) in drag.chunks_exact(2).enumerate() {
            let (w, h) = (a.source_width as f32, a.source_height as f32);
            let u = (i as u32 % gw) as f32;
            let t = (i as u32 / gw) as f32;
            let (x, y) = f.sample_at_source(
                (u + 0.5) * w / gw as f32 - 0.5,
                (t + 0.5) * h / gh as f32 - 0.5,
            );
            let error = (v[0] * w - x).hypot(v[1] * h - y);
            ensure!(error.is_finite(), "nonfinite drag displacement");
            drag_max = drag_max.max(error);
        }
        let lift = neutral_y - boundary(&im)?;
        let visible = changed(&base, &im, [420, 180, 603, 318]);
        let locked = [
            [5, 120, 270, 429],
            [728, 120, 995, 429],
            [407, 336, 457, 352],
            [536, 346, 584, 359],
            [416, 377, 461, 405],
            [542, 386, 583, 408],
            [465, 450, 527, 479],
            [456, 523, 539, 558],
            [463, 635, 523, 680],
        ]
        .map(|r| changed(&base, &im, r));
        if level.abs() == 50 {
            half = lift;
        }
        let id = format!("hairline.{level}");
        board(out, &id, &base, &im, [302, 155, 700, 443])?;
        qa::record(
            out,
            &id,
            "发际线升降、额顶位移与五官保护",
            visible > 100
                && locked == [0; 9]
                && lift * amount.signum() > 1.
                && (level.abs() == 50 || (0.3..=0.7).contains(&(half / lift)))
                && (0.92..=1.08).contains(&ratio)
                && epe <= 1.2
                && drag_max <= 0.01,
            json!({"image":"DSC01881.jpg","level":level,"lift_preview_px":lift,
                "apex_forward_reference":forward,"apex_inverse_dense":[dx,dy],
                "ratio":ratio,"epe_1024":epe,"drag_max_px":drag_max,"active_rgb_ge3":visible,
                "background_brows_eyes_nose_lips_mic_ge3":locked,"board_x8":format!("{id}.png")}),
        )?;
    }
    let reset = qa::preview(s, &Recipe::default(), EDGE)?;
    qa::record(
        out,
        "hairline.reset",
        "归零逐像素还原",
        reset == base,
        json!({"size":base.dimensions()}),
    )
}

fn delivery(out: &Path, s: &mut Session) -> Result<()> {
    let neutral = qa::preview(s, &Recipe::default(), 8192)?;
    let r = recipe(100.);
    let frame = qa::preview(s, &r, 8192)?;
    let size = s.analysis_snapshot().context("missing source size")?;
    ensure!(
        frame.dimensions() == (size.source_width, size.source_height),
        "expected native preview"
    );
    let active = changed(&neutral, &frame, [0, 0, frame.width(), frame.height() / 3]);
    for (id, mirrored) in [("rotate", false), ("mirror", true)] {
        let mut render = |mut r: Recipe| -> Result<RgbaImage> {
            r.params.crop.quarter_turns = u8::from(!mirrored);
            r.params.crop.flip_h = mirrored;
            let im = qa::preview(s, &r, 8192)?;
            Ok(if mirrored {
                imageops::flip_horizontal(&im)
            } else {
                imageops::rotate270(&im)
            })
        };
        let base = render(Recipe::default())?;
        let edited = render(recipe(100.))?;
        ensure!(
            edited.dimensions() == frame.dimensions(),
            "orientation size difference"
        );
        let error = frame
            .as_raw()
            .iter()
            .zip(edited.as_raw())
            .map(|(&a, &b)| a.abs_diff(b))
            .max();
        qa::record(
            out,
            &format!("hairline.{id}"),
            "发际线原尺寸回正",
            active > 100 && neutral == base && error.is_some_and(|e| e <= 1),
            json!({"mirrored":mirrored,"base_equal":neutral == base,"max_error":error,"active_rgb_ge3":active}),
        )?;
    }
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
    let exported = image::open(path)?.into_rgba8();
    qa::record(
        out,
        "hairline.export",
        "发际线原尺寸预览与 PNG 导出一致",
        active > 100 && exported == frame,
        json!({"size":frame.dimensions(),"active_rgb_ge3":active,"equal":exported == frame}),
    )
}

fn protection(out: &Path) -> Result<()> {
    let mut s = qa::session(&qa::photo("383A0158.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(base.dimensions() == (1000, EDGE), "383A0158 dimensions");
    for i in 0..2 {
        let mut r = recipe(-100.);
        r.params.active_face = i as f32;
        let frame = qa::preview(&mut s, &r, EDGE)?;
        let a = s.analysis_snapshot().context("missing pair analysis")?;
        ensure!(a.context.faces.len() == 2, "383A0158 expects two faces");
        let mut rects = [[193, 302, 391, 535], [517, 273, 749, 537]];
        if a.context.faces[i].bbox[0] > a.context.faces[1 - i].bbox[0] {
            rects.swap(0, 1);
        }
        let counts = rects.map(|r| changed(&base, &frame, r));
        let id = format!("hairline.pair{i}");
        board(out, &id, &base, &frame, [180, 260, 760, 544])?;
        qa::record(
            out,
            &id,
            "合照发际线仅调整指定人物",
            counts[0] > 100 && counts[1] == 0,
            json!({"image":"383A0158.jpg","face":i,"rects":rects,"rgb_ge3_selected_other":counts,"board_x8":format!("{id}.png")}),
        )?;
    }
    drop(s);
    let mut s = qa::session(&qa::photo("DSC08829.jpg")?)?;
    let base = qa::preview(&mut s, &Recipe::default(), EDGE)?;
    ensure!(base.dimensions() == (1000, EDGE), "DSC08829 dimensions");
    for level in [-100, 100] {
        let im = qa::preview(&mut s, &recipe(level as f32), EDGE)?;
        let active = changed(&base, &im, [368, 304, 576, 419]);
        let protected = [
            [627, 211, 795, 348],
            [384, 474, 460, 514],
            [495, 464, 576, 510],
            [356, 777, 663, 1043],
        ]
        .map(|r| changed(&base, &im, r));
        let cord = [[562, 330], [577, 360], [589, 390], [600, 420], [608, 440]]
            .map(|[x, y]| peak(&base, &im, (x, y)));
        let id = format!("hairline.bow{level}");
        board(out, &id, &base, &im, [289, 178, 811, 543])?;
        qa::record(
            out,
            &id,
            "刘海生效并保护蝴蝶结、编绳、眼睛和手",
            active > 100 && protected == [0; 4] && cord.iter().all(|&v| v < 3),
            json!({"image":"DSC08829.jpg","level":level,"active_rgb_ge3":active,
                "bow_eyes_hand_ge3":protected,"cord_deltas":cord,"board_x8":format!("{id}.png")}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hairline() -> Result<()> {
    qa::run("hairline", |out| {
        let mut s = qa::session(&qa::photo("DSC01881.jpg")?)?;
        sliders(out, &mut s)?;
        delivery(out, &mut s)?;
        drop(s);
        protection(out)
    })
}
