//! Check the nasal controls on a frontal portrait and a turned face.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

type Pt = [f32; 2];
const EDGE: u32 = 1500;
const CONTROLS: [&str; 8] = [
    "size", "height", "wing", "bridge", "tip", "root", "shift", "combined",
];

fn mix(a: Pt, b: Pt, t: f32) -> Pt {
    [0, 1].map(|i| a[i] + t * (b[i] - a[i]))
}

fn delta(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

// Evaluate the forward motion of a physical point, solving q + field(q) = p.
fn motion(field: &DenseWarpField, p: Pt) -> Result<Pt> {
    let mut q = p;
    for _ in 0..32 {
        let (dx, dy) = field.sample_at_source(q[0], q[1]);
        let next = [p[0] - dx, p[1] - dy];
        let [x, y] = delta(next, q);
        if x.hypot(y) < 0.005 {
            return Ok(delta(next, p));
        }
        q = mix(q, next, 0.6);
    }
    anyhow::bail!("inverse field failed to converge at {p:?}")
}

fn portrait(out: &Path, name: &str) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let neutral = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    // A neutral preview deliberately skips face detection. Exercise the first
    // actual recipe before requesting the installed geometry.
    let mut first = Recipe::default();
    first.params.nose_size = -100.;
    let mut primed = Some(qa::preview(&mut session, &first, EDGE)?);
    let a = session
        .analysis_snapshot()
        .context("missing production analysis")?;
    ensure!(a.context.faces.len() == 1, "expected one face on {name}");
    let face = &a.context.faces[0];
    let lm = &face.landmarks;
    let p = face
        .landmarks_194
        .as_deref()
        .context("missing 194 landmarks")?;
    ensure!(
        lm.len() == 106
            && p.len() == 194
            && face.pose_euler.is_some()
            && face.visibility_142.as_ref().is_some_and(|v| v.len() == 142),
        "incomplete face on {name}"
    );
    let [w, h] = [neutral.width(), neutral.height()];
    let scale = [
        w as f32 / a.source_width as f32,
        h as f32 / a.source_height as f32,
    ];
    let screen = |p: Pt| [0, 1].map(|i| ((p[i] + 0.5) * scale[i] - 0.5).round() as u32);
    let [x, y] = screen(p[56]);
    ensure!(
        x >= 170 && y >= 142 && x + 170 <= w && y + 142 <= h,
        "incomplete nose crop on {name}"
    );
    let [x0, y0] = [x - 170, y - 142];
    let [dx, dy] = delta(p[40], p[22]);
    let span = dx.hypot(dy);
    ensure!(
        span * scale[0] > 40.,
        "insufficient intercanthal distance on {name}"
    );
    let local = |[x, y]: Pt| [(x * dx + y * dy) / span, (y * dx - x * dy) / span];
    let files = [format!("{name}.png"), format!("{name}-half.png")];
    let mut boards = [(); 2].map(|_| RgbaImage::new(340 * 5, 284 * 8));
    for (i, key) in CONTROLS.iter().enumerate() {
        let mut full = [0.; 2];
        for sign in [-1.0_f32, 1., -0.5, 0.5] {
            let half = usize::from(sign.abs() < 1.);
            let file = &files[half];
            let board = &mut boards[half];
            let mut v = [0.; 7];
            if i == 7 {
                v = [-35., 35., -30., -40., -65., 50., 60.].map(|x| x * sign);
            } else {
                v[i] = 100. * sign;
            }
            let mut r = Recipe::default();
            let t = &mut r.params;
            [
                t.nose_size,
                t.nose_len,
                t.nose_wing,
                t.nose_bridge,
                t.nose_tip,
                t.nose_root,
                t.nose_shift,
            ] = v;
            let edited = match primed.take() {
                Some(frame) => frame,
                None => qa::preview(&mut session, &r, EDGE)?,
            };
            ensure!(
                edited.dimensions() == neutral.dimensions(),
                "changed preview dimensions"
            );
            let field = build_dense_warp_field(
                &a,
                &LiquifyParams {
                    nose_size: v[0],
                    nose_len: v[1],
                    nose_wing: v[2],
                    nose_bridge: v[3],
                    nose_tip: v[4],
                    nose_root: v[5],
                    nose_shift: v[6],
                    ..Default::default()
                },
                None,
            )?;
            let width = |l, r| -> Result<f32> {
                Ok(local(delta(motion(&field, r)?, motion(&field, l)?))[0])
            };
            let alar = width(p[62], p[69])?;
            let bridge = width(mix(p[56], p[60], 0.7), mix(p[56], p[67], 0.7))?;
            let tip = width(mix(p[57], p[62], 0.5), mix(p[57], p[69], 0.5))?;
            let radix = width(mix(lm[72], lm[39], 0.32), mix(lm[72], lm[89], 0.32))?;
            let [shift, down] = local(motion(&field, p[57])?);
            let signed = [alar, -down, alar, bridge, tip, -radix, shift, shift][i] * sign.signum();
            let side = usize::from(sign > 0.);
            if half == 0 {
                full[side] = signed;
            }
            // On these two unoccluded fixtures the shift uses the full inner
            // canthus baseline scaled by 0.30 * 0.85, with no pose reduction.
            let expected_shift = 0.18 * 0.30 * 0.85 * span * sign;
            let isolated = match i {
                2 => bridge.abs() <= 0.05 * alar.abs(),
                4 => alar.abs() <= 0.05 * tip.abs(),
                6 => (shift / expected_shift - 1.).abs() <= 0.05,
                7 => tip * sign < 0. && down * sign < 0.,
                _ => true,
            };
            let mut changed = 0;
            let mut outside = 0;
            let diff = |x, y| {
                let l = neutral.get_pixel(x, y);
                let r = edited.get_pixel(x, y);
                [0, 1, 2].map(|c| l[c].abs_diff(r[c]))
            };
            for v in 0..284 {
                for u in 0..340 {
                    let (x, y) = (x0 + u, y0 + v);
                    let d = diff(x, y);
                    let row = i as u32 * 284 + v;
                    let col = if sign < 0. { 0 } else { 2 };
                    board.put_pixel(u + 340, row, *neutral.get_pixel(x, y));
                    board.put_pixel(u + 340 * col, row, *edited.get_pixel(x, y));
                    let [r, g, b] = d.map(|c| c.saturating_mul(8));
                    board.put_pixel(u + 340 * (3 + col / 2), row, Rgba([r, g, b, 255]));
                    changed += usize::from(d.iter().any(|&c| c >= 3));
                }
            }
            let mut protected_px = 0.;
            for j in (18..26).chain(36..44).chain(73..95).chain(109..142) {
                let [a, b] = motion(&field, p[j])?;
                protected_px = a.hypot(b).max(protected_px);
                let [x, y] = screen(p[j]);
                outside += usize::from(diff(x, y).iter().any(|&c| c >= 3));
            }
            qa::record(
                out,
                &format!("{name}.{key}.{sign}"),
                "鼻部实渲有响应，方向正确且眼唇和脸缘固定",
                signed > 0.05
                    && changed >= 10
                    && outside == 0
                    && protected_px <= 0.05
                    && isolated
                    && (half == 0 || signed < full[side]),
                json!({"controls":v,"alar_width_px":alar,"bridge_width_px":bridge,"tip_width_px":tip,
                    "root_width_px":radix,"tip_shift_px":shift,"tip_down_px":down,"protected_motion_px":protected_px,
                    "shift_target_px":(i==6).then_some(expected_shift),"isolated":isolated,"signed_px":signed,"full_px":full[side],
                    "protected_rgb_ge3":outside,"changed_rgb_ge3":changed,"board":file,"row":i,
                    "columns":["negative","neutral","positive","negative x8","positive x8"]}),
            )?;
        }
    }
    for (board, file) in boards.into_iter().zip(files) {
        board.save(out.join(file))?;
    }
    let reset = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    qa::record(
        out,
        &format!("{name}.reset"),
        "归零后逐像素还原",
        reset == neutral,
        json!({"dimensions":[w,h]}),
    )
}

// Some detectors also report a face on the bow. Measure the real face and
// the embroidered accessory directly, independently of detection order.
fn headdress(out: &Path) -> Result<()> {
    let mut session = qa::session(&qa::photo("DSC08829.jpg")?)?;
    let neutral = qa::preview(&mut session, &Recipe::default(), EDGE)?;
    ensure!(
        neutral.dimensions() == (1000, EDGE),
        "unexpected bow fixture crop"
    );
    for key in ["shift", "root"] {
        let mut recipe = Recipe::default();
        if key == "shift" {
            recipe.params.nose_shift = 100.;
        } else {
            recipe.params.nose_root = 100.;
        }
        let frame = qa::preview(&mut session, &recipe, EDGE)?;
        let count = |[l, t, r, b]: [u32; 4]| {
            (t..b)
                .flat_map(|y| (l..r).map(move |x| (x, y)))
                .filter(|&(x, y)| {
                    let a = neutral.get_pixel(x, y);
                    let b = frame.get_pixel(x, y);
                    (0..3).any(|c| a[c].abs_diff(b[c]) >= 3)
                })
                .count()
        };
        let face = count([346, 383, 600, 695]);
        let bow = count([602, 249, 784, 461]);
        qa::record(
            out,
            &format!("DSC08829.{key}.headpiece"),
            "鼻部调整作用于真人，未带动头饰上的误检区域",
            face >= 10 && bow == 0,
            json!({"face_rgb_ge3":face,"bow_rgb_ge3":bow}),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn noseshape() -> Result<()> {
    qa::run("noseshape", |out| {
        for name in ["DSC01881", "DSC00393"] {
            portrait(out, name).with_context(|| name)?;
        }
        headdress(out)
    })
}
