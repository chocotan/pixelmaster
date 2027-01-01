//! Inspect Canonical UV shape directions, split controls and image support on real photos.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::RgbaImage;
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

type Pt = [f32; 2];

// A source mark appears where destination + backward field equals that mark.
// Damped iteration also handles the steep falloff near the lower jaw.
fn motion(field: &DenseWarpField, [x, y]: Pt, [u, v]: Pt) -> Result<Pt> {
    let (mut dx, mut dy) = (0., 0.);
    for _ in 0..60 {
        let (a, b) = field.sample_at_source(x + dx, y + dy);
        if (a + dx).hypot(b + dy) < 0.02 {
            let norm = 100. / (u * u + v * v);
            return Ok([(u * dx + v * dy) * norm, (u * dy - v * dx) * norm]);
        }
        dx -= 0.4 * (a + dx);
        dy -= 0.4 * (b + dy);
    }
    anyhow::bail!("cannot invert UV displacement at {x},{y}")
}

fn photo(out: &Path, name: &str, [l, t, w, h]: [u32; 4]) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    let crop = |img: &RgbaImage| image::imageops::crop_imm(img, l, t, w, h).to_image();
    crop(&base).save(out.join(format!("{name}.base.png")))?;
    let mut cases = Vec::new();
    macro_rules! sample {
        ($label:expr, $first:ident: $amount:expr $(, $field:ident: $val:expr)*) => {{
            let mut r = Recipe::default();
            r.params.$first = $amount;
            $(r.params.$field = $val;)*
            let p = LiquifyParams { $first: $amount, $($field: $val,)* ..Default::default() };
            cases.push(($label, r, p, p.$first.signum()));
        }};
    }
    for x in [-100., 100.] {
        sample!("v_face", v_face: x);
        sample!("v_left", v_face_left: x);
        sample!("v_right", v_face_right: x);
        sample!("short_face", short_face: x);
        sample!("chin_tuck", chin_tuck: x);
        sample!("philtrum", philtrum: x);
        sample!("mid_face", mid_face: x);
        sample!("lower_face", lower_face: x);
    }
    sample!("mouth_m", mouth_m: 100.);
    sample!("v_split", v_face: 50., v_face_left: -50., v_face_right: 50.);
    sample!("mixed", lower_face: -35., mid_face: -25., philtrum: -15., v_face: 50., mouth_m: 40.);
    let mut right = None;
    for (part, r, p, sign) in cases {
        let on = qa::preview(&mut session, &r, 1500)?;
        ensure!(
            on.dimensions() == base.dimensions(),
            "preview dimensions changed"
        );
        let a = session.analysis_snapshot().context("missing UV analysis")?;
        ensure!(a.context.faces.len() == 1, "{name} needs one detected face");
        let pts = a.context.faces[0]
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() == 194)
            .context("missing 194-point face")?;
        let field = build_dense_warp_field(&a, &p, None)?;
        let axis = [pts[141][0] - pts[109][0], pts[141][1] - pts[109][1]];
        ensure!(axis[0].hypot(axis[1]) > 32., "small face");
        let mut moves = Vec::new();
        for i in [120, 130, 125, 73, 78, 83, 58, 89] {
            moves.push(
                motion(&field, pts[i], axis)
                    .with_context(|| format!("{name} {part} lm194[{i}]"))?,
            );
        }
        let [left, right_jaw, tip, lc, lip, rc, nose, _] = moves[..] else {
            unreachable!()
        };
        let id = format!("{name}.{part}.{sign:+}");
        let file = format!("{id}.png");
        crop(&on).save(out.join(&file))?;
        // UV shape can move the nose and cheeks. Eyes and the far frame
        // are separate controls and should not receive visible changes.
        let mut live = 0;
        let mut far = 0;
        for (x, y, pixel) in base.enumerate_pixels() {
            let delta = (0..3)
                .map(|c| pixel[c].abs_diff(on.get_pixel(x, y)[c]))
                .max()
                .unwrap();
            if delta >= 3 {
                if x >= l && x < l + w && y >= t && y < t + h {
                    live += 1;
                }
                if y < 150 || y >= on.height() - 150 {
                    far += 1;
                }
            }
        }
        let mut eye = 0.0f32;
        for pt in &pts[18..54] {
            let (x, y) = field.sample_at_source(pt[0], pt[1]);
            eye = eye.max(x.hypot(y));
        }
        // The DSC01881 chin landmark falls on the microphone contact.
        // Measure both exposed flanks there and the centre on the clear face.
        let mic = name == "DSC01881";
        let chin = |dir: f32| {
            if mic {
                (left[1] * dir).min(right_jaw[1] * dir)
            } else {
                tip[1] * dir
            }
        };
        let direction = match part {
            "v_face" => {
                left[0] * sign > 0.2
                    && right_jaw[0] * sign < -0.2
                    && left[1] * sign < -0.5
                    && right_jaw[1] * sign < -0.5
                    && lip[1].abs() < 0.1
            }
            "v_left" => left[0] * sign > 0.2 && right_jaw[0].hypot(right_jaw[1]) < 0.1,
            "v_right" => {
                if sign > 0. {
                    right = Some(crop(&on));
                }
                right_jaw[0] * sign < -0.2 && left[0].hypot(left[1]) < 0.1
            }
            "v_split" => Some(crop(&on)) == right,
            "short_face" => chin(-sign) > 1. && lip[1] * sign < -0.5,
            "chin_tuck" => chin(sign) > 1. && lip[1].abs() < 0.1,
            "philtrum" => lip[1] * sign > 0.5 && chin(sign) > 0.5 && nose[1].abs() < 0.5,
            "mid_face" => nose[1] * sign > 0.5 && lip[1] * sign > 0.5 && chin(sign) > 0.5,
            "lower_face" => chin(sign) > 1. && lip[1] * sign > 0.5,
            "mouth_m" => lip[1] > 0.1 && lc[1] < -0.1 && rc[1] < -0.1 && tip[1].abs() < 0.1,
            "mixed" => chin(-1.) > 1. && lip[1] < -0.5 && left[0] > 0.1 && right_jaw[0] < -0.1,
            _ => unreachable!(),
        };
        if mic {
            let mut peak = 0;
            for y in 629..637 {
                for x in 480..501 {
                    for c in 0..3 {
                        peak = peak.max(base.get_pixel(x, y)[c].abs_diff(on.get_pixel(x, y)[c]));
                    }
                }
            }
            qa::record(
                out,
                &format!("{id}.mic"),
                "下巴前话筒网罩保持不动",
                peak < 3 && tip[1].abs() < 0.1,
                json!({"rect":[480,629,501,637],"peak":peak,"contact_dy_pct":tip[1]}),
            )?;
        }
        qa::record(
            out,
            &id,
            "面部比例方向、左右联动、实渲响应及眼部与远背景保护",
            direction && live >= 10 && far == 0 && eye < 0.5,
            json!({"direction":direction,"changed_rgb_ge3":live,"far_rgb_ge3":far,"eye_max_src_px":eye,
            "landmark_ids":[120,130,125,73,78,83,58,89],"motion_pct_fw":moves,"crop":[l,t,w,h],"image":file}),
        )?;
    }
    let reset = qa::preview(&mut session, &Recipe::default(), 1500)?;
    qa::record(
        out,
        &format!("{name}.reset"),
        "组合调整归零后全图逐像素还原",
        reset == base,
        json!({"preview":base.dimensions()}),
    )?;
    Ok(())
}

fn fingertip(out: &Path) -> Result<()> {
    let mut session = qa::session(&qa::photo("DSC07526.jpg")?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    ensure!(base.dimensions() == (999, 1500), "unexpected nail fixture");
    let mut board = RgbaImage::new(4 * 210, 220);
    image::imageops::replace(
        &mut board,
        &image::imageops::crop_imm(&base, 362, 470, 210, 220).to_image(),
        0,
        0,
    );
    for (i, (v, lower)) in [(100., 0.), (-100., 0.), (0., 100.)]
        .into_iter()
        .enumerate()
    {
        let mut recipe = Recipe::default();
        recipe.params.v_face_left = v;
        recipe.params.lower_face = lower;
        let on = qa::preview(&mut session, &recipe, 1500)?;
        image::imageops::replace(
            &mut board,
            &image::imageops::crop_imm(&on, 362, 470, 210, 220).to_image(),
            210 * (i as i64 + 1),
            0,
        );
        let analysis = session
            .analysis_snapshot()
            .context("missing hand analysis")?;
        let params = LiquifyParams {
            v_face_left: v,
            lower_face: lower,
            ..Default::default()
        };
        let field = build_dense_warp_field(&analysis, &params, None)?;
        let sx = field.source_width as f32 / 999.;
        let sy = field.source_height as f32 / 1500.;
        // Same independently located 6 x 12 px nail patch as the jaw regression.
        let point = |a: f32, b: f32| -> Result<Pt> {
            let x = 439.5 + (2. * a - b) / 5f32.sqrt();
            let y = 592. + (a + 2. * b) / 5f32.sqrt();
            let delta = motion(
                &field,
                [(x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5],
                [100., 0.],
            )?;
            Ok([x + delta[0] / sx, y + delta[1] / sy])
        };
        let (p, q, r, s) = (
            point(-3., -6.)?,
            point(3., -6.)?,
            point(-3., 6.)?,
            point(3., 6.)?,
        );
        let dist = |a: Pt, b: Pt| (a[0] - b[0]).hypot(a[1] - b[1]);
        let ratios = [
            dist(p, q) / 6.,
            dist(r, s) / 6.,
            dist(p, r) / 12.,
            dist(q, s) / 12.,
        ];
        let shear = ((q[0] - p[0]) * (r[0] - p[0]) + (q[1] - p[1]) * (r[1] - p[1])).abs()
            / (dist(p, q) * dist(p, r));
        let center = point(0., 0.)?;
        let moved = [center[0] - 439.5, center[1] - 592.];
        let mut sum = 0.;
        for y in 586..598 {
            for x in 435..446 {
                let (u, w) = (x as f32 - moved[0], y as f32 - moved[1]);
                let (ix, iy) = (u.floor() as u32, w.floor() as u32);
                for c in 0..3 {
                    let line = |j| {
                        (1. - u.fract()) * base.get_pixel(ix, j)[c] as f32
                            + u.fract() * base.get_pixel(ix + 1, j)[c] as f32
                    };
                    let expected = (1. - w.fract()) * line(iy) + w.fract() * line(iy + 1);
                    sum += (expected - on.get_pixel(x, y)[c] as f32).abs();
                }
            }
        }
        let mae = sum / (11. * 12. * 3.);
        let direction = if v != 0. {
            moved[0] * v.signum() > 0.5 && moved[1] * v.signum() < -0.5
        } else {
            moved[0].hypot(moved[1]) < 0.5
        };
        qa::record(
            out,
            &format!("DSC07526.finger.{i}"),
            "贴腮时指甲两轴、夹角和随动纹理保持",
            direction
                && ratios.iter().all(|r| (0.95..=1.05).contains(r))
                && shear <= 0.05
                && mae <= 5.,
            json!({"v_face_left":v,"lower_face":lower,"ratios":ratios,"shear":shear,"translation":moved,"motion_compensated_mae":mae,"board":"contact.png"}),
        )?;
    }
    board.save(out.join("contact.png"))?;
    Ok(())
}

#[test]
#[ignore = "requires local models and wgpu"]
fn uvshape() -> Result<()> {
    qa::run("uvshape", |out| {
        photo(out, "DSC02385", [320, 305, 375, 315])?;
        photo(out, "DSC01881", [300, 310, 400, 390])?;
        fingertip(out)?;
        Ok(())
    })
}
