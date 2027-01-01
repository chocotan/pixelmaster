//! HeadNarrow moves the eyes along with the outline. Track real eye texture
//! independently of the landmark detector, including when selecting one face.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];
const RAMP: &[(i32, i32)] = &[(-100, -1), (-50, -1), (50, -1), (100, -1)];

#[derive(Clone, Copy)]
struct Subject {
    eyes: [[i32; 2]; 2],
    rect: Rect,
}

// Find a matching 15×15 RGB patch in the rendered portrait, in preview pixels.
fn motion(base: &RgbaImage, on: &RgbaImage, [x, y]: [i32; 2]) -> [i32; 2] {
    let mut best = (u32::MAX, [0, 0]);
    for dy in -9..=9 {
        for dx in -12..=12 {
            let mut cost = 0;
            for j in y - 7..=y + 7 {
                for i in x - 7..=x + 7 {
                    let a = base.get_pixel(i as u32, j as u32);
                    let b = on.get_pixel((i + dx) as u32, (j + dy) as u32);
                    for c in 0..3 {
                        cost += u32::from(a[c].abs_diff(b[c]));
                    }
                }
            }
            best = best.min((cost, [dx, dy]));
        }
    }
    best.1
}

fn compare(
    out: &Path,
    id: &str,
    base: &RgbaImage,
    on: &RgbaImage,
    [x0, y0, x1, y1]: Rect,
) -> Result<(u32, u8)> {
    let mut changed = 0;
    let mut peak = 0;
    let w = x1 - x0;
    let board = RgbaImage::from_fn(3 * w, y1 - y0, |x, y| {
        let a = base.get_pixel(x0 + x % w, y0 + y);
        let b = on.get_pixel(x0 + x % w, y0 + y);
        match x / w {
            0 => *a,
            1 => *b,
            _ => {
                let d = [0, 1, 2].map(|c| a[c].abs_diff(b[c]));
                let max = *d.iter().max().unwrap();
                changed += u32::from(max >= 3);
                peak = peak.max(max);
                let [r, g, b] = d.map(|n| n.saturating_mul(8));
                Rgba([r, g, b, 255])
            }
        }
    });
    board.save(out.join(format!("{id}.png")))?;
    Ok((changed, peak))
}

fn scene(out: &Path, stem: &str, subjects: &[Subject], steps: &[(i32, i32)]) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{stem}.jpg"))?)?;
    let neutral = Recipe::default();
    let base = qa::preview(&mut session, &neutral, 1500)?;
    ensure!(
        (999..=1001).contains(&base.width()) && base.height() == 1500,
        "{stem}: expected 1500px portrait preview"
    );
    let mut ramp = Vec::new();
    for (step, &(strength, selection)) in steps.iter().enumerate() {
        let id = format!("{stem}.{strength}.{selection}");
        let mut recipe = Recipe::default();
        recipe.params.face_small = strength as f32;
        recipe.params.active_face = selection as f32;
        let on = match qa::preview(&mut session, &recipe, 1500) {
            Ok(image) => image,
            Err(e) => {
                qa::record(
                    out,
                    &id,
                    "小脸实渲失败",
                    false,
                    json!({"error":format!("{e:#}")}),
                )?;
                continue;
            }
        };
        ensure!(
            base.dimensions() == on.dimensions(),
            "preview dimensions changed"
        );
        let analysis = session
            .analysis_snapshot()
            .context("missing face analysis")?;
        let faces = &analysis.context.faces;
        let centres: Vec<_> = faces
            .iter()
            .map(|f| {
                (f.bbox[0] + f.bbox[2]) * 0.5 * base.width() as f32 / analysis.source_width as f32
            })
            .collect();
        if step == 0 {
            let bystanders = matches!(stem, "DSC05832" | "DSC08001");
            let count_ok = if bystanders {
                faces.len() > subjects.len()
            } else {
                faces.len() == subjects.len()
            };
            let targets = subjects.iter().all(|subject| {
                centres
                    .iter()
                    .any(|x| (subject.rect[0] as f32..subject.rect[2] as f32).contains(x))
            });
            qa::record(
                out,
                &format!("{stem}.detected"),
                "检测到目标人脸，遮挡与人群样片含其他人脸",
                count_ok && targets,
                json!({"centres_x":centres,"subjects":subjects.len(),"requires_bystanders":bystanders}),
            )?;
        }
        let alpha = base.pixels().zip(on.pixels()).all(|(a, b)| a[3] == b[3]);
        let (bg, peak) = compare(out, &format!("{id}.bg"), &base, &on, [60, 50, 940, 115])?;
        qa::record(
            out,
            &format!("{id}.bg"),
            "远背景与透明度保持不变",
            bg == 0 && alpha,
            json!({"rgb_ge3":bg,"peak":peak,"alpha_same":alpha,"faces":centres,"source":[analysis.source_width,analysis.source_height]}),
        )?;
        for (i, face) in subjects.iter().enumerate() {
            let key = format!("{id}.face{i}");
            let (changed, peak) = compare(out, &key, &base, &on, face.rect)?;
            let active = selection < 0
                || centres
                    .get(selection as usize)
                    .is_some_and(|&x| (face.rect[0] as f32..face.rect[2] as f32).contains(&x));
            let shifts = face.eyes.map(|p| motion(&base, &on, p));
            let contraction = shifts[0][0] - shifts[1][0];
            if steps == RAMP {
                ramp.push(contraction);
            }
            let ok = if active {
                changed > 0 && contraction * strength.signum() > 0
            } else {
                changed == 0 && shifts == [[0; 2]; 2]
            };
            qa::record(
                out,
                &key,
                "小脸正档缩短眼距、负档增大，未选人物保持不变",
                ok,
                json!({"active":active,"eyes":face.eyes,"motion":shifts,"contraction_px":contraction,
                    "rgb_ge3":changed,"peak":peak,"rect":face.rect,"board":format!("{key}.png")}),
            )?;
        }
        let protected = match stem {
            // Include the grille interior as well as the leading edge at the chin.
            "DSC01881" => Some(("mic", [478, 629, 504, 685])),
            "DSC07526" => Some(("finger", [438, 589, 443, 595])),
            _ => None,
        };
        if let Some((part, rect)) = protected {
            let key = format!("{id}.{part}");
            let (changed, peak) = compare(out, &key, &base, &on, rect)?;
            qa::record(
                out,
                &key,
                "遮挡脸部的话筒或手指保持稳定",
                changed == 0,
                json!({"rect":rect,"rgb_ge3":changed,"peak":peak}),
            )?;
        }
    }
    if steps == RAMP {
        qa::record(
            out,
            &format!("{stem}.ramp"),
            "小脸双向四档眼距连续变化",
            ramp.len() == 4 && ramp.windows(2).all(|w| w[0] < w[1]),
            json!({"amount":[-100,-50,50,100],"contraction_px":ramp}),
        )?;
    }
    let reset = qa::preview(&mut session, &neutral, 1500)?;
    qa::record(
        out,
        &format!("{stem}.reset"),
        "小脸归零后逐像素还原",
        base == reset,
        json!({"preview":reset.dimensions()}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn head_narrow() -> Result<()> {
    qa::run("head_narrow", |out| {
        scene(
            out,
            "DSC01881",
            &[Subject {
                eyes: [[440, 389], [559, 394]],
                rect: [315, 253, 677, 697],
            }],
            RAMP,
        )?;
        scene(
            out,
            "383A0158",
            &[
                Subject {
                    eyes: [[277, 431], [327, 422]],
                    rect: [209, 325, 393, 553],
                },
                Subject {
                    eyes: [[599, 404], [648, 404]],
                    rect: [523, 310, 743, 544],
                },
            ],
            &[(100, -1), (100, 0), (100, 1)],
        )?;
        // Occluded and distant bystanders previously blocked the foreground face.
        scene(
            out,
            "DSC05832",
            &[Subject {
                eyes: [[434, 496], [571, 503]],
                rect: [320, 305, 700, 760],
            }],
            &[(100, -1)],
        )?;
        scene(
            out,
            "DSC08001",
            &[Subject {
                eyes: [[464, 420], [509, 427]],
                rect: [385, 320, 560, 535],
            }],
            &[(100, -1)],
        )?;
        scene(
            out,
            "DSC07526",
            &[Subject {
                eyes: [[456, 480], [531, 492]],
                rect: [354, 328, 648, 682],
            }],
            &[(100, -1)],
        )
    })
}
