//! The hair silhouette must move on the requested side in the rendered image.
//! Also compare drag grid nodes with the settled map around a real occluder.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, LiquifyParams};
use pm_sdk::{compute_warp_grid_for_analysis, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn recipe([master, left, right]: [f32; 3]) -> Recipe {
    let mut r = Recipe::default();
    r.params.hair_volume = master;
    r.params.hair_volume_left = left;
    r.params.hair_volume_right = right;
    r
}

fn changed(a: &RgbaImage, b: &RgbaImage, [x0, y0, x1, y1]: Rect) -> usize {
    (y0..y1)
        .flat_map(|y| (x0..x1).map(move |x| (x, y)))
        .filter(|&p| (0..3).any(|c| a[p][c].abs_diff(b[p][c]) >= 3))
        .count()
}

fn board(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage, [x0, y0, x1, y1]: Rect) -> Result<()> {
    let w = x1 - x0;
    RgbaImage::from_fn(w * 3, y1 - y0, |x, y| {
        let p = (x0 + x % w, y0 + y);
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

// Dark hair against the tiled wall. Measure the median outward motion of
// the actual silhouette across many rows, independently of landmarks/flow.
fn silhouette(base: &RgbaImage, on: &RgbaImage) -> Result<[i32; 2]> {
    let mut motion = [0; 2];
    for (side, result) in motion.iter_mut().enumerate() {
        let mut rows = Vec::new();
        for y in 235..360 {
            let edge = |image: &RgbaImage| {
                (150..362).find(|&d| {
                    let x = if side == 0 { d } else { 1023 - d };
                    image[(x, y)][1] < 100
                })
            };
            if let (Some(before), Some(after)) = (edge(base), edge(on)) {
                rows.push(before as i32 - after as i32);
            }
        }
        ensure!(rows.len() >= 100, "hair contour missing on side {side}");
        rows.sort_unstable();
        *result = rows[rows.len() / 2];
    }
    Ok(motion)
}

fn split_controls(out: &Path) -> Result<()> {
    let root = qa::suites();
    let mut session = qa::session(&root.join("comfy_accept_v1/face_50/images/face_48.png"))?;
    let base = qa::preview(&mut session, &Recipe::default(), 1024)?;
    ensure!(base.dimensions() == (1024, 1024), "face_48 fixture changed");
    let mut middle = [0; 2];
    let mut opposed = None;
    for (key, controls, directions) in [
        ("half", [50., 0., 0.], [1, 1]),
        ("full", [100., 0., 0.], [1, 1]),
        ("reduce", [-100., 0., 0.], [-1, -1]),
        ("left", [0., 100., 0.], [1, 0]),
        ("right", [0., 0., -100.], [0, -1]),
        ("opposed", [0., 100., -50.], [1, -1]),
        ("offset", [50., 100., -100.], [1, -1]),
    ] {
        let id = format!("hair_volume.{key}");
        let on = qa::preview(&mut session, &recipe(controls), 1024)?;
        ensure!(on.dimensions() == base.dimensions(), "changed preview size");
        let motion = silhouette(&base, &on)?;
        let sides = [[150, 100, 435, 490], [589, 100, 874, 490]].map(|r| changed(&base, &on, r));
        // A loose strand crosses the left grout line immediately above the
        // horizontal seam. Measure exposed grout separately from that strand.
        let protected = [
            [0, 0, 175, 510],
            [850, 0, 1024, 510],
            [294, 2, 316, 131],
            [720, 2, 780, 149],
            [481, 80, 545, 227],
            [362, 392, 659, 445],
            [416, 461, 613, 725],
        ]
        .map(|r| changed(&base, &on, r));
        let mut ok = protected == [0; 7]
            && (0..2).all(|i| match directions[i] {
                0 => motion[i] == 0 && sides[i] == 0,
                sign => motion[i] * sign >= 2 && sides[i] > 100,
            });
        match key {
            "half" => middle = motion,
            "full" => ok &= (0..2).all(|i| motion[i] > middle[i]),
            "opposed" => opposed = Some(on.clone()),
            "offset" => ok &= opposed.as_ref() == Some(&on),
            _ => {}
        }
        board(out, &id, &base, &on, [140, 40, 884, 499])?;
        qa::record(
            out,
            &id,
            "发量分侧方向、瓷砖直线和五官保护",
            ok,
            json!({"image":"face_48.png","master_left_right":controls,"outward_px":motion,
                   "rgb_ge3_left_tile_with_crossing_strands":changed(&base, &on, [266, 2, 330, 149]),
                   "rgb_ge3_sides":sides,"rgb_ge3_tiles_apex_eyes_face":protected,
                   "board_x8":format!("{id}.png")}),
        )?;
    }
    let reset = qa::preview(&mut session, &Recipe::default(), 1024)?;
    qa::record(
        out,
        "hair_volume.reset",
        "发量归零逐像素还原",
        reset == base,
        json!({"size":base.dimensions()}),
    )
}

fn occluded(out: &Path) -> Result<()> {
    let mut session = qa::session(&qa::photo("DSC00307.jpg")?)?;
    let r = recipe([-100., 0., 0.]);
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    let on = qa::preview(&mut session, &r, 1500)?;
    ensure!(
        on.height() == 1500
            && (999..=1001).contains(&on.width())
            && on.dimensions() == base.dimensions(),
        "unexpected DSC00307 dimensions {:?}",
        on.dimensions()
    );
    let a = session
        .analysis_snapshot()
        .context("missing DSC00307 face analysis")?;
    let f = build_dense_warp_field(
        &a,
        &LiquifyParams {
            hair_volume: -100.,
            ..Default::default()
        },
        None,
    )?;
    let neutral = Recipe::default();
    let mut max_error = [0f32; 2];
    let mut drag_ms = [0f64; 2];
    for (i, (before, after)) in [(&neutral, &r), (&r, &neutral)].into_iter().enumerate() {
        let started = std::time::Instant::now();
        let (w, h, grid) =
            compute_warp_grid_for_analysis(&a, &before.params, &after.params, 128, 128)?;
        drag_ms[i] = started.elapsed().as_secs_f64() * 1000.;
        ensure!(
            w == 128 && h == 128 && grid.len() == 2 * 128 * 128,
            "incomplete hair volume drag grid"
        );
        let (sw, sh) = (a.source_width as f32, a.source_height as f32);
        for (n, g) in grid.chunks_exact(2).enumerate() {
            let x = (n as u32 % w) as f32 + 0.5;
            let y = (n as u32 / w) as f32 + 0.5;
            let (u, v) = (x * sw / w as f32 - 0.5, y * sh / h as f32 - 0.5);
            let (dx, dy) = (g[0] * sw, g[1] * sh);
            let (ex, ey) = if i == 0 {
                f.sample_at_source(u, v)
            } else {
                let (x, y) = f.sample_at_source(u + dx, v + dy);
                (-x, -y)
            };
            let err = (dx - ex).hypot(dy - ey);
            ensure!(err.is_finite(), "nonfinite hair volume drag grid");
            max_error[i] = max_error[i].max(err);
        }
    }
    let active = changed(&base, &on, [169, 323, 310, 529]);
    // The thumb narrows toward the nail. The upper-right corner of the
    // contact rectangle is a strand crossing the thumbnail. Trace the
    // exposed nail and pad separately and also report the mixed rectangle.
    let thumb = [
        [590, 465, 598, 475],
        [586, 475, 600, 485],
        [584, 485, 604, 505],
        [588, 505, 601, 510],
    ];
    let protected = [
        changed(&base, &on, [400, 297, 474, 307]),
        thumb.iter().map(|&r| changed(&base, &on, r)).sum(),
        changed(&base, &on, [261, 569, 536, 625]),
    ];
    board(
        out,
        "hair_volume.occlusion",
        &base,
        &on,
        [135, 220, 745, 648],
    )?;
    qa::record(
        out,
        "hair_volume.occlusion",
        "发量拖动与撤销坐标、手部和双眼保护",
        active > 100 && protected == [0; 3] && max_error.iter().all(|&v| v <= 2.),
        json!({"image":"DSC00307.jpg","active":active,"rgb_ge3_hands_eyes":protected,
            "thumb_regions":thumb,"rgb_ge3_contact_with_hair":changed(&base,&on,[590,467,605,500]),
            "drag_ms_forward_reverse":drag_ms,
            "max_source_px_forward_reverse":max_error,"board_x8":"hair_volume.occlusion.png"}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn hair_volume() -> Result<()> {
    qa::run("hair_volume", |out| {
        split_controls(out)?;
        occluded(out)?;
        for (name, key, label, crop) in [
            (
                "DSC07526.jpg",
                "window",
                "发量保护窗框与手指",
                [299, 289, 703, 673],
            ),
            (
                "DSC03364.jpg",
                "hat",
                "发量保护帽檐与手",
                [187, 120, 831, 515],
            ),
            (
                "383A0158.jpg",
                "pair",
                "发量只调整选中人脸",
                [120, 240, 804, 560],
            ),
        ] {
            let mut session = qa::session(&qa::photo(name)?)?;
            let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
            let mut r = recipe([100., 0., 0.]);
            if key == "pair" {
                r.params.active_face = 0.;
            }
            let on = qa::preview(&mut session, &r, 1500)?;
            ensure!(
                on.height() == 1500 && (999..=1001).contains(&on.width()),
                "changed fixture {name}"
            );
            let a = session
                .analysis_snapshot()
                .context("missing face analysis")?;
            let faces = &a.context.faces;
            let (active, protected) = match key {
                "pair" => {
                    ensure!(faces.len() == 2, "383A0158 needs two detected faces");
                    let mut rects = [[146, 271, 412, 528], [491, 255, 787, 528]];
                    if faces[0].bbox[0] > a.source_width as f32 * 0.5 {
                        rects.swap(0, 1);
                    }
                    (
                        changed(&base, &on, rects[0]),
                        vec![changed(&base, &on, rects[1])],
                    )
                }
                "window" => (
                    changed(&base, &on, [407, 338, 653, 457]),
                    [
                        [351, 300, 381, 515],
                        [425, 609, 443, 663],
                        [435, 470, 549, 500],
                    ]
                    .map(|r| changed(&base, &on, r))
                    .to_vec(),
                ),
                _ => {
                    ensure!(
                        faces.len() == 1 && a.hat_mask.is_some(),
                        "missing hat or face analysis"
                    );
                    (
                        changed(&base, &on, crop),
                        vec![changed(&base, &on, [208, 215, 772, 418])],
                    )
                }
            };
            let id = format!("hair_volume.{key}");
            board(out, &id, &base, &on, crop)?;
            qa::record(
                out,
                &id,
                label,
                (key == "hat" || active > 100) && protected.iter().all(|&n| n == 0),
                json!({"image":name,"faces":faces.len(),"active":active,"rgb_ge3_protected":protected,
                       "board_x8":format!("{id}.png")}),
            )?;
        }
        Ok(())
    })
}
