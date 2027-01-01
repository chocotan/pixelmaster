//! Production preview + full-quality backward warp, with fixed image-space references.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::{build_dense_warp_field, DenseWarpField, LiquifyParams};
use pm_sdk::Recipe;
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
type Rect = [u32; 4]; // Half-open preview pixels, origin at top left.
const MIC: Rect = [480, 629, 501, 637];
const NAIL: Rect = [438, 589, 443, 595];

/// Hand-located strips across the cheek/hair boundary, independent of SDK landmarks.
/// Walk outwards from skin to the first dark pixel. Threshold is fixture-specific
/// red (u8). Left/right refer to image sides per FaceLift's split contract.
#[derive(Clone, Copy)]
struct Jaw {
    name: &'static str,
    strips: Rect, // x limits [left exterior, left interior, right interior, right exterior]
    rows: [u32; 2],
    red: u8,
    face: Rect, // independent person box, including both cheek edges
}

const FRONT: Jaw = Jaw {
    name: "front",
    strips: [350, 420, 570, 630],
    rows: [500, 541],
    red: 64,
    face: [313, 230, 680, 693],
};
const PAIR: [Jaw; 2] = [
    Jaw {
        name: "west",
        strips: [226, 285, 325, 375],
        rows: [453, 476],
        red: 63,
        face: [209, 325, 393, 553],
    },
    Jaw {
        name: "east",
        strips: [565, 599, 659, 701],
        rows: [445, 468],
        red: 85,
        face: [523, 310, 743, 544],
    },
];
const HAND: Jaw = Jaw {
    name: "hand",
    strips: [400, 448, 534, 614],
    rows: [528, 558],
    red: 145,
    face: [366, 364, 644, 685],
};

impl Jaw {
    fn edges(self, frame: &RgbaImage, y: u32) -> Option<[u32; 2]> {
        let [l, a, b, r] = self.strips;
        let dark = |x: &u32| frame.get_pixel(*x, y)[0] < self.red;
        let x = (l..=a).rev().find(dark)?;
        let z = (b..r).find(dark)?;
        (x < a && z > b).then_some([x, z])
    }
}

// A backward field stores src = dst + d, in source pixels. Project pixel centres,
// including the half-sample offset. Never infer visible direction from dx alone.
fn displacement(
    field: &DenseWarpField,
    frame: &RgbaImage,
    x: impl Into<f64>,
    y: impl Into<f64>,
) -> (f32, f32) {
    let (x, y) = (x.into() as f32, y.into() as f32);
    let s = (x + 0.5) * field.source_width as f32 / frame.width() as f32 - 0.5;
    let t = (y + 0.5) * field.source_height as f32 / frame.height() as f32 - 0.5;
    field.sample_at_source(s, t)
}

/// det(I + grad d) is affine within a bilinear cell. Inspect all four corners,
/// using the full-source spacing, so a narrow fold cannot hide in a central mean.
fn min_det(field: &DenseWarpField) -> f32 {
    let (w, h) = (field.width as usize, field.height as usize);
    let sx = field.width as f32 / field.source_width as f32;
    let sy = field.height as f32 / field.source_height as f32;
    let d = &field.xy;
    let mut low = 1.0_f32;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = 2 * (y * w + x);
            for a in [i, i + 2 * w] {
                let xx = 1.0 + (d[a + 2] - d[a]) * sx;
                let yx = (d[a + 3] - d[a + 1]) * sx;
                for b in [i, i + 2] {
                    let xy = (d[b + 2 * w] - d[b]) * sy;
                    let yy = 1.0 + (d[b + 2 * w + 1] - d[b + 1]) * sy;
                    let det = xx * yy - xy * yx;
                    if !det.is_finite() {
                        return f32::NAN;
                    }
                    low = low.min(det);
                }
            }
        }
    }
    low
}

fn protected(
    out: &Path,
    id: &str,
    label: &str,
    area: Rect,
    base: &RgbaImage,
    on: &RgbaImage,
    field: &DenseWarpField,
) -> Result<()> {
    let [l, t, r, b] = area;
    let mut altered = 0;
    let mut peak = 0;
    let mut motion = 0_f32;
    for y in t..b {
        for x in l..r {
            let (dx, dy) = displacement(field, on, x, y);
            motion = motion.max(dx.hypot(dy));
            let a = base.get_pixel(x, y);
            let o = on.get_pixel(x, y);
            let delta = (0..3).map(|c| a[c].abs_diff(o[c])).max().unwrap();
            peak = peak.max(delta);
            altered += u32::from(delta >= 3);
        }
    }
    let board = if area == MIC {
        // Show the measured interior separately from unprotected contact edges.
        let file = format!("{id}.png");
        let w = r - l + 56;
        let h = b - t + 56;
        let zoom = RgbaImage::from_fn(w * 3, h, |u, v| {
            let x = l - 28 + u % w;
            let y = t - 28 + v;
            let a = base.get_pixel(x, y);
            let o = on.get_pixel(x, y);
            match u / w {
                0 if (l - 1..=r).contains(&x)
                    && (t - 1..=b).contains(&y)
                    && (x == l - 1 || x == r || y == t - 1 || y == b) =>
                {
                    Rgba([0, 240, 220, 255])
                }
                0 => *a,
                1 => *o,
                _ => difference(a, o),
            }
        });
        image::imageops::resize(
            &zoom,
            w * 3 * 6,
            h * 6,
            image::imageops::FilterType::Nearest,
        )
        .save(out.join(&file))?;
        Some(file)
    } else {
        None
    };
    qa::record(
        out,
        id,
        label,
        altered == 0 && motion < 0.5,
        json!({
            "rect":area,"pixels":(r-l)*(b-t),"px_ge3":altered,"max_rgb_delta":peak,
            "max_motion_source_px":motion,"max_motion_exclusive":0.5,"board":board
        }),
    )
}

// The jaw takes priority at a point of contact. Test the shape in a local
// frame moving with the nail, since a fixed-pixel comparison penalizes even
// a perfect rigid translation. The two axis lengths are 6 and 12 preview px.
fn contact_shape(
    out: &Path,
    key: &str,
    base: &RgbaImage,
    on: &RgbaImage,
    field: &DenseWarpField,
) -> Result<()> {
    let project = |a: f32, b: f32| -> Result<[f32; 2]> {
        let ex = 1. / 5_f32.sqrt();
        let origin = [439.5 + (2. * a - b) * ex, 592. + (a + 2. * b) * ex];
        let mut dst = origin;
        for _ in 0..16 {
            let (u, v) = displacement(field, on, dst[0], dst[1]);
            dst = [
                origin[0] - u * on.width() as f32 / field.source_width as f32,
                origin[1] - v * on.height() as f32 / field.source_height as f32,
            ];
        }
        let (u, v) = displacement(field, on, dst[0], dst[1]);
        ensure!(
            (dst[0] - origin[0] + u * on.width() as f32 / field.source_width as f32).abs() < 0.01
                && (dst[1] - origin[1] + v * on.height() as f32 / field.source_height as f32).abs()
                    < 0.01,
            "unresolved finger trajectory"
        );
        Ok(dst)
    };
    let [p, q, r, s] = [
        project(-3., -6.)?,
        project(3., -6.)?,
        project(-3., 6.)?,
        project(3., 6.)?,
    ];
    let length = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let ratios = [
        length(p, q) / 6.,
        length(r, s) / 6.,
        length(p, r) / 12.,
        length(q, s) / 12.,
    ];
    let shear = ((q[0] - p[0]) * (r[0] - p[0]) + (q[1] - p[1]) * (r[1] - p[1])).abs()
        / (length(p, q) * length(p, r));
    let centre = project(0., 0.)?;
    let delta = [centre[0] - 439.5, centre[1] - 592.0];
    let mut error = 0.;
    let mut total = 0;
    // Independent photometric check: sample the original at the predicted
    // translation and verify the SDK moved the full contact patch coherently.
    for y in NAIL[1] - 3..NAIL[3] + 3 {
        for x in NAIL[0] - 3..NAIL[2] + 3 {
            let x1 = x as f32 - delta[0];
            let y1 = y as f32 - delta[1];
            let (ix, iy) = (x1.floor() as u32, y1.floor() as u32);
            let (fx, fy) = (x1.fract(), y1.fract());
            for c in 0..3 {
                let at = |j: u32| {
                    (1. - fx) * base.get_pixel(ix, j)[c] as f32
                        + fx * base.get_pixel(ix + 1, j)[c] as f32
                };
                let expected = at(iy) * (1. - fy) + at(iy + 1) * fy;
                error += (expected - on.get_pixel(x, y)[c] as f32).abs();
                total += 1;
            }
        }
    }
    let mae = error / total as f32;
    qa::record(
        out,
        &format!("{key}.finger"),
        "贴脸手指随动，指甲两轴与夹角保持",
        ratios.iter().all(|v| (0.95..=1.05).contains(v))
            && shear <= 0.05
            && mae <= 5.
            && delta[0] > 0.5
            && delta[0] < 9.,
        json!({"ratios":ratios,"shear":shear,"translation":delta,"motion_compensated_mae":mae,"rect":NAIL}),
    )?;
    Ok(())
}

fn difference(a: &Rgba<u8>, b: &Rgba<u8>) -> Rgba<u8> {
    let [r, g, b] = [0, 1, 2].map(|c| a[c].abs_diff(b[c]).saturating_mul(8));
    Rgba([r, g, b, 255])
}

fn measure(
    out: &Path,
    id: &str,
    jaw: Jaw,
    active: [bool; 2],
    base: &RgbaImage,
    on: &RgbaImage,
    field: &DenseWarpField,
) -> Result<[f32; 2]> {
    let [x0, y0, x1, y1] = jaw.face;
    let w = x1 - x0;
    // Exact preview samples | output | absolute RGB difference ×8 | edge guides.
    let mut board = RgbaImage::from_fn(w * 4, y1 - y0, |x, y| {
        let a = base.get_pixel(x0 + x % w, y0 + y);
        let b = on.get_pixel(x0 + x % w, y0 + y);
        match x / w {
            0 => *a,
            2 => difference(a, b),
            _ => *b,
        }
    });
    let mut n = 0;
    let mut visible = [0_f32; 2];
    let mut geometric = [0_f32; 2];
    let mut correct = [0; 2];
    for y in jaw.rows[0]..jaw.rows[1] {
        let (Some(src), Some(dst)) = (jaw.edges(base, y), jaw.edges(on, y)) else {
            continue;
        };
        n += 1;
        for k in 0..2 {
            board.put_pixel(3 * w + src[k] - x0, y - y0, Rgba([255, 180, 0, 255]));
            board.put_pixel(3 * w + dst[k] - x0, y - y0, Rgba([0, 240, 220, 255]));
            let sign = [1., -1.][k];
            let dx = displacement(field, on, dst[k], y).0;
            let shift = sign * (dst[k] as f32 - src[k] as f32);
            let inward = -sign * dx * on.width() as f32 / field.source_width as f32;
            visible[k] += shift;
            geometric[k] += inward;
            correct[k] += u32::from(if active[k] {
                shift > 0. && inward > 0.
            } else {
                shift.abs() <= 1. && inward.abs() <= 0.5
            });
        }
    }
    let evidence = format!("{id}.png");
    board.save(out.join(&evidence))?;
    let rows = jaw.rows[1] - jaw.rows[0];
    let count = n.max(1) as f32;
    visible = visible.map(|v| v / count);
    geometric = geometric.map(|v| v / count);
    let ok = (0..2).all(|k| {
        correct[k] * 10 >= 9 * rows
            && if active[k] {
                visible[k] >= 1. && geometric[k] >= 0.5
            } else {
                visible[k].abs() <= 0.5 && geometric[k].abs() <= 0.5
            }
    });
    qa::record(
        out,
        id,
        "瘦脸轮廓按指定侧向内移动，实渲与反向位移场一致",
        ok,
        json!({
            "image_side_active":active,"jaw":jaw.name,"rows":jaw.rows,"red_lt":jaw.red,"strips":jaw.strips,
            "valid_rows":n,"correct_rows":correct,"inward_preview_px":visible,"field_inward_preview_px":geometric,
            "width_drop_px":visible[0]+visible[1],"board":evidence
        }),
    )?;
    Ok(visible)
}

fn scene(out: &Path, sample: &str, width: u32, jaws: &[Jaw]) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{sample}.jpg"))?)?;
    let neutral = Recipe::default();
    let base = qa::preview(&mut session, &neutral, EDGE)?;
    ensure!(
        base.dimensions() == (width, EDGE),
        "unexpected {sample} geometry"
    );
    base.save(out.join(format!("{sample}-base.png")))?;
    let mut steps = vec![("both100", [100, 0, 0], None)];
    if sample == "DSC01881" {
        steps = vec![
            ("both25", [25, 0, 0], None),
            ("both50", [50, 0, 0], None),
            ("both75", [75, 0, 0], None),
            ("both100", [100, 0, 0], None),
            ("left", [0, 100, 0], None),
            ("right", [0, 0, 100], None),
        ];
    } else if jaws.len() == 2 {
        steps.extend([
            ("person0", [100, 0, 0], Some(0)),
            ("person1", [100, 0, 0], Some(1)),
        ]);
    }
    let mut series = vec![[0., 0.]];
    for (step, [amount, left, right], selected) in steps {
        let key = format!("{sample}.{step}");
        let mut recipe = Recipe::default();
        recipe.params.face_slim = amount as f32;
        recipe.params.face_slim_left = left as f32;
        recipe.params.face_slim_right = right as f32;
        recipe.params.active_face = selected.map_or(-1., |i| i as f32);
        let on = qa::preview(&mut session, &recipe, EDGE)?;
        ensure!(
            base.dimensions() == on.dimensions(),
            "changed {sample} geometry"
        );
        let analysis = session
            .analysis_snapshot()
            .context("missing production face analysis")?;
        let faces = &analysis.context.faces;
        if step == "both100" {
            on.save(out.join(format!("{sample}-on.png")))?;
            let xs: Vec<_> = faces
                .iter()
                .map(|f| {
                    (f.bbox[0] + f.bbox[2]) * 0.5 * width as f32 / analysis.source_width as f32
                })
                .collect();
            let matched = jaws.iter().all(|jaw| {
                xs.iter()
                    .filter(|&&x| (jaw.face[0] as f32..jaw.face[2] as f32).contains(&x))
                    .count()
                    == 1
            });
            qa::record(
                out,
                &format!("{sample}.detected"),
                "实拍检测人数与取景一致",
                faces.len() == jaws.len() && matched,
                json!({
                    "source":[analysis.source_width,analysis.source_height],"preview":base.dimensions(),"centres_preview_x":xs,
                    "faces":faces.iter().map(|f| json!({"bbox":f.bbox,"pose":f.pose_euler})).collect::<Vec<_>>()
                }),
            )?;
        }
        let field = build_dense_warp_field(
            &analysis,
            &LiquifyParams {
                face_slim: recipe.params.face_slim,
                face_slim_left: recipe.params.face_slim_left,
                face_slim_right: recipe.params.face_slim_right,
                ..Default::default()
            },
            selected,
        )?;
        let det = min_det(&field);
        qa::record(
            out,
            &format!("{key}.jacobian"),
            "全场无折叠或非有限值",
            det >= 0.20 && field.xy.iter().all(|x| x.is_finite()),
            json!({
                "field":[field.width,field.height],"min_det":det,"required_min":0.20
            }),
        )?;
        protected(
            out,
            &format!("{key}.background"),
            "远背景保护",
            [10, 120, width - 10, 210],
            &base,
            &on,
            &field,
        )?;
        for &jaw in jaws {
            let id = format!(
                "{key}.{}",
                if selected.is_some() {
                    "target"
                } else {
                    jaw.name
                }
            );
            if let Some(i) = selected {
                let f = faces.get(i).context("missing selected person")?;
                let cx =
                    (f.bbox[0] + f.bbox[2]) * 0.5 * width as f32 / analysis.source_width as f32;
                if !(jaw.face[0] as f32..jaw.face[2] as f32).contains(&cx) {
                    protected(
                        out,
                        &format!("{key}.unselected"),
                        "未选人物整脸保护",
                        jaw.face,
                        &base,
                        &on,
                        &field,
                    )?;
                    continue;
                }
            }
            let inward = measure(
                out,
                &id,
                jaw,
                [amount + left > 0, amount + right > 0],
                &base,
                &on,
                &field,
            )?;
            if sample == "DSC01881" && amount > 0 {
                series.push(inward);
            }
        }
        if sample == "DSC01881" {
            for (part, label, area) in [
                ("eye_left", "画面左眼保护", [409, 377, 460, 408]),
                ("eye_right", "画面右眼保护", [537, 382, 588, 411]),
                ("nose", "鼻部保护", [465, 445, 529, 483]),
                ("mouth", "唇齿保护", [453, 523, 534, 543]),
                ("mic", "下巴前话筒网罩保护", MIC),
            ] {
                protected(
                    out,
                    &format!("{key}.{part}"),
                    label,
                    area,
                    &base,
                    &on,
                    &field,
                )?;
            }
        } else if sample == "DSC07526" {
            contact_shape(out, &key, &base, &on, &field)?;
            if step == "both100" {
                qa::native_jaw_region(out, &mut session, &recipe)?;
            }
        }
    }
    if sample == "DSC01881" {
        let continuous = (0..2).all(|k| {
            series.windows(2).all(|p| {
                let step = p[1][k] - p[0][k];
                let total = series[4][k];
                step > 0. && (0.10..=0.45).contains(&(step / total))
            })
        });
        qa::record(
            out,
            "DSC01881.ramp",
            "左右轮廓逐档收窄，无停滞、反向或突跳",
            continuous,
            json!({
                "amount":[0,25,50,75,100],"inward_preview_px":series,"step_share":[0.10,0.45]
            }),
        )?;
    }
    let reset = qa::preview(&mut session, &neutral, EDGE)?;
    qa::record(
        out,
        &format!("{sample}.reset"),
        "归零后逐像素恢复",
        reset == base,
        json!({"preview":reset.dimensions()}),
    )
}

#[test]
#[ignore = "requires private fixtures and wgpu"]
fn face_slim() -> Result<()> {
    qa::run("face_slim", |out| {
        scene(out, "DSC01881", 1000, &[FRONT])?;
        scene(out, "383A0158", 1000, &PAIR)?;
        scene(out, "DSC07526", 999, &[HAND])
    })
}
