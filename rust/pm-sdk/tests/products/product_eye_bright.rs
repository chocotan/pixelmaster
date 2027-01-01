//! Linked bright-eye controls, measured separately in both eye windows on real photos.
use crate::qa;

use anyhow::{ensure, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
// Half-open screen-space windows, checked on the neutral preview independently of the parser.
type Eyes = [[u32; 4]; 2];

#[derive(Default)]
struct Difference {
    changed: [usize; 2],
    sum: [u64; 2],
    new_clip: [usize; 2],
    outside: usize,
    alpha: usize,
}

fn difference(a: &RgbaImage, b: &RgbaImage, eyes: Eyes) -> Difference {
    let mut diff = Difference::default();
    for (i, (p, q)) in a.pixels().zip(b.pixels()).enumerate() {
        if p == q {
            continue;
        }
        diff.alpha += usize::from(p[3] != q[3]);
        let (x, y) = (i as u32 % a.width(), i as u32 / a.width());
        if let Some(side) = eyes
            .iter()
            .position(|&[l, t, r, b]| (l..r).contains(&x) && (t..b).contains(&y))
        {
            let delta = [0, 1, 2].map(|c| p[c].abs_diff(q[c]));
            diff.changed[side] += usize::from(delta.iter().any(|&v| v >= 3));
            diff.sum[side] += delta.into_iter().map(u64::from).sum::<u64>();
            diff.new_clip[side] +=
                usize::from((0..3).all(|c| p[c] < 254) && (0..3).any(|c| q[c] >= 254));
        } else {
            diff.outside += 1;
        }
    }
    diff
}

fn render_scene(out: &Path, name: &str, eyes: Eyes, isolate: bool) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    ensure!(
        base.dimensions() == (1000, EDGE),
        "unexpected size for {name}"
    );
    let x0 = eyes[0][0] - 15;
    let y0 = eyes[0][1].min(eyes[1][1]) - 15;
    let w = eyes[1][2] + 15 - x0;
    let h = eyes[0][3].max(eyes[1][3]) + 15 - y0;
    let mut modes = vec![
        ("low", "亮眼 25", [25., 80., 80., 40.]),
        ("medium", "亮眼 50", [50., 80., 80., 40.]),
        ("full", "亮眼 100", [100., 80., 80., 40.]),
    ];
    if isolate {
        modes.extend([
            ("white", "单独提亮眼白", [100., 100., 0., 0.]),
            ("pupil", "单独增强眼瞳", [100., 0., 100., 0.]),
            ("highlight60", "单独增强高光 60", [100., 0., 0., 60.]),
            ("highlight100", "单独增强高光 100", [100., 0., 0., 100.]),
            ("disabled", "子项全关", [100., 0., 0., 0.]),
        ]);
    }
    modes.push(("reset", "总量归零", [0., 100., 100., 100.]));
    let mut board = RgbImage::new(3 * w, h * modes.len() as u32);
    let mut previous_sum = [0; 2];
    let mut high60 = None;
    for (row, (key, label, levels)) in modes.into_iter().enumerate() {
        let mut recipe = Recipe::default();
        let [amount, white, pupil, highlight] = levels;
        recipe.params.eye_bright = amount;
        if !matches!(key, "low" | "medium" | "full") {
            recipe.params.eye_bright_white = white;
            recipe.params.eye_bright_pupil = pupil;
            recipe.params.eye_bright_highlight = highlight;
        }
        let on = qa::preview(&mut session, &recipe, EDGE)?;
        ensure!(
            base.dimensions() == on.dimensions(),
            "{name} {key} changed size"
        );
        let diff = difference(&base, &on, eyes);
        let response = match key {
            "reset" | "disabled" => base == on,
            "low" | "medium" | "full" => {
                let ok = (0..2).all(|i| diff.changed[i] >= 4 && diff.sum[i] > previous_sum[i]);
                previous_sum = diff.sum;
                ok
            }
            _ => diff.changed.iter().all(|&n| n > 0),
        };
        if let Some(ref prior) = high60 {
            let step = difference(prior, &on, eyes);
            qa::record(
                out,
                &format!("{name}.highlight_step"),
                "高光 60 到 100 仍可调",
                step.sum.iter().all(|&s| s > 0) && step.outside == 0,
                json!({"rgb_abs_sum":step.sum,"changed_ge3":step.changed,"outside":step.outside}),
            )?;
            high60 = None;
        }
        for y in 0..h {
            for x in 0..w {
                let a = base[(x0 + x, y0 + y)];
                let b = on[(x0 + x, y0 + y)];
                let line = row as u32 * h + y;
                board[(x, line)] = Rgb([a[0], a[1], a[2]]);
                board[(x + w, line)] = Rgb([b[0], b[1], b[2]]);
                board[(x + 2 * w, line)] =
                    Rgb([0, 1, 2].map(|c| a[c].abs_diff(b[c]).saturating_mul(8)));
            }
        }
        qa::record(
            out,
            &format!("{name}.{key}"),
            label,
            response && diff.outside == 0 && diff.alpha == 0,
            json!({"eyes":eyes,"master_white_pupil_highlight":levels,"changed_ge3":diff.changed,
                   "rgb_abs_sum":diff.sum,"outside":diff.outside,"alpha_changes":diff.alpha,
                   "new_clip_ge254":diff.new_clip,"board":format!("{name}.png"),"row":row,"difference_gain":8}),
        )?;
        if key == "highlight60" {
            high60 = Some(on);
        }
    }
    board.save(out.join(format!("{name}.png")))?;
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn eye_bright() -> Result<()> {
    qa::run("eye_bright", |out| {
        render_scene(
            out,
            "DSC01881",
            [[405, 375, 471, 405], [525, 381, 592, 412]],
            true,
        )?;
        render_scene(
            out,
            "DSC06729",
            [[434, 567, 491, 594], [542, 552, 601, 580]],
            true,
        )?;
        render_scene(
            out,
            "DSC06572",
            [[431, 424, 478, 449], [513, 398, 557, 425]],
            false,
        )
    })
}
