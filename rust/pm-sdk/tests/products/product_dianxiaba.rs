//! Signed chin projection. Measure the visible chin separately from the nearest
//! finger or held object. No ground truth is derived from the warp implementation.
use crate::qa;
use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{Recipe, Session};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;

const EDGE: u32 = 1500;
const STEPS: [i32; 8] = [-100, -75, -50, -25, 25, 50, 75, 100];
type Rect = [u32; 4];

struct Fixture {
    stem: &'static str,
    digest: &'static str,
    chin: [i32; 2],
    lip: Rect,
    fixed: Rect,
    fixed_label: &'static str,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        stem: "DSC07526",
        digest: "56df1f220b7ba7478c79210eb2d8260e95dbd6f03226bf63b71c275808506e8d",
        chin: [477, 624],
        lip: [457, 566, 509, 584],
        fixed: [584, 598, 657, 649],
        fixed_label: "墙面横线",
    },
    Fixture {
        stem: "DSC01881",
        digest: "0a44e3b824a703caeccf45928672bdfd43e04aa02ec8410ee44a4b2d1d3c4020",
        chin: [493, 606],
        lip: [454, 519, 530, 556],
        fixed: [480, 629, 501, 637],
        fixed_label: "下巴前话筒网罩",
    },
    Fixture {
        stem: "DSC00393",
        digest: "feb51126881139ad20d8e9e147800f278e3e213cec3c917c28277ea1bf2aefd9",
        chin: [815, 658],
        lip: [781, 540, 879, 581],
        fixed: [922, 603, 997, 706],
        fixed_label: "侧脸外侧衣领与背景",
    },
    Fixture {
        stem: "DSC02385",
        digest: "01f2acb90d46be8d0f4c6fee82ec57d17954e3f61dc012182bdfc535c953c6d5",
        chin: [501, 565],
        lip: [473, 494, 537, 511],
        fixed: [308, 505, 375, 590],
        fixed_label: "浅色头发外缘",
    },
    Fixture {
        stem: "DSC08829",
        digest: "7a4bccd35cac50e1866c16abb75c4aa37ae78dcec2d3f6269cb22f125f5f7e58",
        chin: [498, 693],
        lip: [458, 619, 522, 639],
        fixed: [600, 350, 800, 455],
        fixed_label: "红帽白色蕾丝",
    },
];

fn delta(a: &RgbaImage, b: &RgbaImage, [x0, y0, x1, y1]: Rect) -> usize {
    (y0..y1)
        .flat_map(|y| (x0..x1).map(move |x| (x, y)))
        .filter(|&(x, y)| (0..3).any(|i| a.get_pixel(x, y)[i].abs_diff(b.get_pixel(x, y)[i]) >= 3))
        .count()
}

fn gray(im: &RgbaImage, x: i32, y: i32) -> i32 {
    let [r, g, b, _] = im.get_pixel(x as u32, y as u32).0.map(i32::from);
    (r + 2 * g + b) / 4
}

// A 17x17 luminance tile on visible chin texture, tracked against the actual
// preview. The window does not extend into the microphone grille.
fn motion(a: &RgbaImage, b: &RgbaImage, x: i32, y: i32) -> ([i32; 2], f32, i32) {
    let mut lo = 255;
    let mut hi = 0;
    let mut block = [0; 17 * 17];
    for (index, pixel) in block.iter_mut().enumerate() {
        *pixel = gray(a, x + index as i32 % 17 - 8, y + index as i32 / 17 - 8);
        lo = lo.min(*pixel);
        hi = hi.max(*pixel);
    }
    let cost = |dx, dy| {
        block
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                (value
                    - gray(
                        b,
                        x + index as i32 % 17 - 8 + dx,
                        y + index as i32 / 17 - 8 + dy,
                    ))
                .abs()
            })
            .sum::<i32>()
    };
    let at_rest = cost(0, 0);
    let mut best = at_rest;
    let mut shift = [0, 0];
    for dy in -21..=21 {
        for dx in -5..=5 {
            let current = cost(dx, dy);
            if current < best {
                best = current;
                shift = [dx, dy];
            }
        }
    }
    (shift, best as f32 / at_rest.max(1) as f32, hi - lo)
}

fn board(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage, [x, y]: [i32; 2]) -> Result<String> {
    let rect = [x as u32 - 127, y as u32 - 140];
    let file = format!("{id}.png");
    RgbImage::from_fn(3 * 254, 246, |u, v| {
        let src = a.get_pixel(rect[0] + u % 254, rect[1] + v);
        let dst = b.get_pixel(rect[0] + u % 254, rect[1] + v);
        Rgb([0, 1, 2].map(|i| match u / 254 {
            0 => src[i],
            1 => dst[i],
            _ => src[i].abs_diff(dst[i]).saturating_mul(8),
        }))
    })
    .save(out.join(&file))?;
    Ok(file)
}

fn finger(out: &Path, id: &str, a: &RgbaImage, b: &RgbaImage) -> Result<()> {
    // The finger may translate. Match the nail in its moving frame to
    // constrain tearing without forcing the skin beside it to stay put.
    let mut best = f32::INFINITY;
    let mut shift = [0, 0];
    for dy in -5..=5 {
        for dx in -5..=5 {
            let mut sum = 0;
            for y in 587..=597 {
                for x in 436..=443 {
                    let before = a.get_pixel(x, y);
                    let after = b.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32);
                    for i in 0..3 {
                        sum += u32::from(before[i].abs_diff(after[i]));
                    }
                }
            }
            let error = sum as f32 / (11. * 8. * 3.);
            if error < best {
                best = error;
                shift = [dx, dy];
            }
        }
    }
    qa::record(
        out,
        &format!("{id}.finger"),
        "允许贴脸指尖随动，局部纹理保持",
        best <= 5.,
        json!({"motion_compensated_mae":best,"translation":shift}),
    )
}

// Both RBF controls use a signed quadratic degree. A single tick near zero
// contributes about 1e-4 of a full adjustment. It must not replace the mask
// already used by a full chin projection on the adjacent, visible jawline.
fn near_zero(out: &Path, s: &mut Session, projection: &RgbaImage) -> Result<()> {
    for tick in [-1, 1] {
        for param in ["chinLen", "chinSharp"] {
            let r: Recipe = serde_json::from_value(json!({
                "version":2,"params":{"dianxiaba":100,(param):tick}
            }))?;
            let frame = qa::preview(s, &r, EDGE)?;
            ensure!(frame.dimensions() == projection.dimensions());
            let area = [421, 575, 539, 658];
            let changed = delta(projection, &frame, area);
            let id = format!("DSC07526.full.{param}.{tick}");
            let board = board(out, &id, projection, &frame, [477, 624])?;
            qa::record(
                out,
                &id,
                "垫下巴叠加一格下巴长短或尖下巴，贴脸边缘无跳变",
                changed == 0,
                json!({"rgb_ge3":changed,"area":area,"board":board}),
            )?;
        }
    }
    Ok(())
}

fn scene(out: &Path, s: &mut Session, photo: &Fixture) -> Result<()> {
    let stem = photo.stem;
    let off = qa::preview(s, &Recipe::default(), EDGE)?;
    ensure!(off.width().max(off.height()) == EDGE && off.width().min(off.height()) >= 999);
    let [cx, cy] = photo.chin;
    let mut series = Vec::new();
    for amount in STEPS {
        let id = format!("{stem}.{amount}");
        let mut recipe = Recipe::default();
        recipe.params.dianxiaba = amount as f32;
        let on = qa::preview(s, &recipe, EDGE)?;
        ensure!(off.dimensions() == on.dimensions());
        let measures = [-10, 0, 10].map(|offset| motion(&off, &on, cx + offset, cy));
        let vertical = measures.map(|([_, dy], _, _)| dy);
        series.push(vertical[1]);
        let ok = measures.iter().all(|([_, dy], error, contrast)| {
            dy * amount.signum() > 0 && *contrast >= 20 && *error < 0.85 && dy.abs() < 21
        }) && vertical.windows(2).all(|v| v[0].abs_diff(v[1]) <= 2);
        let file = board(out, &id, &off, &on, photo.chin)?;
        qa::record(
            out,
            &format!("{id}.movement"),
            "下巴三处实物纹理正档下移、负档上移，指尖旁脸线连续",
            ok,
            json!({"center":photo.chin,"step_x":10,"motion_error_contrast":measures,"board":file,"difference_gain":8}),
        )?;
        let background = delta(&off, &on, [35, 305, 235, 675]);
        let lips = delta(&off, &on, photo.lip);
        let fixed = delta(&off, &on, photo.fixed);
        qa::record(
            out,
            &format!("{id}.guard"),
            &format!("嘴唇、远背景及{}保持", photo.fixed_label),
            lips == 0 && background == 0 && fixed == 0,
            json!({"lips_ge3":lips,"background_ge3":background,"object_ge3":fixed,"rect":photo.fixed,"board":file}),
        )?;
        if stem == "DSC07526" {
            finger(out, &id, &off, &on)?;
            if amount == 100 {
                near_zero(out, s, &on)?;
                qa::native_jaw_region(out, s, &recipe)?;
            }
        }
    }
    let reset = qa::preview(s, &Recipe::default(), EDGE)?;
    qa::record(
        out,
        &format!("{stem}.ramp"),
        "垫下巴八个档位依次增加，归零逐像素恢复",
        series.windows(2).all(|pair| pair[0] < pair[1])
            && series[0] <= -4
            && series[7] >= 4
            && reset == off,
        json!({"strength":STEPS,"chin_dy_px":series,"exact_reset":reset==off}),
    )
}

fn selected_faces(out: &Path, session: &mut Session) -> Result<()> {
    let path = qa::photo("383A0158.jpg")?;
    ensure!(
        format!("{:x}", Sha256::digest(std::fs::read(&path)?))
            == "807a9f181191a35a883070cc1298cb0229cea7c08922fa6b7d106604a57b8fbd",
        "changed input 383A0158"
    );
    session.open(&path)?;
    let base = qa::preview(session, &Recipe::default(), EDGE)?;
    let windows = [[205, 300, 395, 550], [520, 300, 746, 550]];
    for selected in 0..2 {
        let mut recipe = Recipe::default();
        recipe.params.active_face = selected as f32;
        recipe.params.dianxiaba = 100.;
        let on = qa::preview(session, &recipe, EDGE)?;
        ensure!(
            base.dimensions() == on.dimensions() && base.width() > 750 && base.height() == EDGE
        );
        let analysis = session
            .analysis_snapshot()
            .context("missing two-person analysis")?;
        ensure!(
            analysis.context.faces.len() == 2,
            "expected two detected faces"
        );
        let x = analysis.context.faces[selected].bbox[0] * base.width() as f32
            / analysis.source_width as f32;
        let slot = usize::from(x > 500.);
        let hits = windows.map(|area| delta(&base, &on, area));
        let id = format!("383A0158.selected.{selected}");
        let file = board(out, &id, &base, &on, [[297, 486], [623, 498]][slot])?;
        qa::record(
            out,
            &id,
            "双人照只有选中者的下巴改变",
            hits[slot] > 10 && hits[1 - slot] == 0,
            json!({"board":file,"selected_window":slot,"windows":windows,"rgb_ge3":hits}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local portraits, CPU ORT and wgpu"]
fn dianxiaba() -> Result<()> {
    qa::run("dianxiaba", |out| {
        let mut session = None;
        for photo in FIXTURES {
            let path = qa::photo(&format!("{}.jpg", photo.stem))?;
            ensure!(
                format!("{:x}", Sha256::digest(std::fs::read(&path)?)) == photo.digest,
                "changed input {}",
                photo.stem
            );
            if let Some(s) = session.as_mut() {
                Session::open(s, &path)?;
            } else {
                session = Some(qa::session(&path)?);
            }
            scene(out, session.as_mut().context("missing session")?, photo)?;
        }
        selected_faces(out, session.as_mut().context("missing session")?)
    })
}
