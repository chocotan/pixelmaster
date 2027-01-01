//! RemoveGingiva on real, independently located mouths. All boxes use 1500 px previews.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage};
use pm_ai::warp::gingiva::{native_inputs, prepare_face, FaceOutcome, Landmarks};
use pm_sdk::{GingivaInput, Recipe};
use serde_json::json;
use std::path::Path;

type Rect = [u32; 4];

fn recipe(left: u8, right: u8) -> Recipe {
    let mut r = Recipe::default();
    r.params.gum_reduce_left = left.into();
    r.params.gum_reduce_right = right.into();
    r
}

// Independent check on the two shared centres and the immobile lower arc,
// in source pixels along the actual opening direction (including head roll).
fn geometry(
    data: &Landmarks,
    size: [u32; 2],
    [left, right]: [u8; 2],
) -> Result<(bool, serde_json::Value)> {
    let [l, r] = [left, right].map(|v| f32::from(v) / 100.0);
    let mesh = match prepare_face(data, [l, r], size)? {
        FaceOutcome::Gated(reason) => return Ok((false, json!({"gated":reason}))),
        FaceOutcome::Drawable(mesh) => mesh,
    };
    let opening = [0, 1].map(|c| data.p[105][c] - data.p[99][c]);
    let motion =
        |i: usize| [0, 1].map(|c| (mesh.destination[i][c] - mesh.source[i][c]) * size[c] as f32);
    let fixed = (13..26).chain(43..90).all(|i| motion(i) == [0.0; 2]);
    let centre = (l + r) * 0.5;
    let expected = [
        (3, 0.3312 * l),
        (6, 0.3312 * centre),
        (9, 0.3312 * r),
        (34, 0.288 * centre),
    ];
    let err = expected
        .iter()
        .map(|&(i, k)| {
            let [x, y] = motion(i);
            (x - k * opening[0]).hypot(y - k * opening[1])
        })
        .fold(0.0_f32, f32::max);
    Ok((
        fixed && err < 0.002,
        json!({"opening":opening,"movement_px":([3,6,9,34].map(motion)),
        "fixed_lower_and_perimeter":fixed,"max_error_px":err,"triangles":mesh.indices.len()/3}),
    ))
}

fn scene(
    out: &Path,
    name: &str,
    roi: Rect,
    centre: u32,
    [core, nose, tooth_strip]: [Rect; 3],
    levels: &[[u8; 2]],
) -> Result<()> {
    let mut session = qa::session(&qa::photo(&format!("{name}.jpg"))?)?;
    let base = qa::preview(&mut session, &Recipe::default(), 1500)?;
    let [x0, y0, x1, y1] = roi;
    let [w, h] = [x1 - x0, y1 - y0];
    let mut board = RgbaImage::new(3 * w, levels.len() as u32 * h);
    let mut ramp = Vec::new();
    let mut quarter = None;
    let pair = name == "DSC09210";
    for (row, &[l, r]) in levels.iter().enumerate() {
        let mut control = recipe(l, r);
        if pair {
            control.params.active_face = 0.0;
        }
        let on = qa::preview(&mut session, &control, 1500)?;
        ensure!(
            base.dimensions() == on.dimensions(),
            "changed framing on {name}"
        );
        let analysis = session
            .analysis_snapshot()
            .context("missing native mouth analysis")?;
        let data = native_inputs(&analysis, 0)?;
        let size = [analysis.source_width, analysis.source_height];
        let (aligned, mesh) = geometry(&data, size, [l, r])?;
        let mut sides = [0usize; 2];
        let mut spill = 0;
        let mut core_peak = 0;
        let mut nose_peak = 0;
        let mut strip_peak = 0;
        let mut total = 0_u64;
        for (x, y, a) in base.enumerate_pixels() {
            let b = on.get_pixel(x, y);
            let diff = [0, 1, 2].map(|c| a[c].abs_diff(b[c]));
            let peak = *diff.iter().max().unwrap();
            if !(x0..x1).contains(&x) || !(y0..y1).contains(&y) {
                spill += usize::from(peak >= 3);
                continue;
            }
            let inside = |[l, t, r, b]: Rect| (l..r).contains(&x) && (t..b).contains(&y);
            if inside(core) {
                core_peak = core_peak.max(peak);
            }
            if inside(nose) {
                nose_peak = nose_peak.max(peak);
            }
            // The upper lip crosses some enamel at full strength. Log this
            // transition separately from the permanently visible tooth core.
            if inside(tooth_strip) {
                strip_peak = strip_peak.max(peak);
            }
            sides[usize::from(x >= centre)] += usize::from(peak >= 3);
            total += u64::from(peak);
            let [red, green, blue] = diff.map(|d| d.saturating_mul(8));
            let y = y - y0 + row as u32 * h;
            board.put_pixel(x - x0, y, *a);
            board.put_pixel(x - x0 + w, y, *b);
            board.put_pixel(x - x0 + 2 * w, y, Rgba([red, green, blue, 255]));
        }
        if l == r {
            ramp.push(total);
        }
        if [l, r] == [25, 25] {
            quarter = Some(on.clone());
        }
        let directed = match l.cmp(&r) {
            std::cmp::Ordering::Greater => sides[0] > sides[1],
            std::cmp::Ordering::Less => sides[1] > sides[0],
            std::cmp::Ordering::Equal => sides.iter().all(|&n| n > 0),
        };
        qa::record(
            out,
            &format!("{name}.l{l}.r{r}"),
            "露龈方向、中心幅度、齿面、鼻底和口周外保护",
            aligned && directed && spill == 0 && core_peak < 3 && nose_peak < 3,
            json!({"mesh":mesh,"changed_ge3":sides,"spill_ge3":spill,"core_peak":core_peak,"core":core,
                "nose":nose,"nose_peak":nose_peak,"tooth_strip":tooth_strip,"strip_peak":strip_peak,
                "roi":roi,"peak_sum":total,"sheet":format!("{name}.png"),"row":row,"selected":control.params.active_face}),
        )?;
        if name == "DSC01881" && l == 100 && r == 100 {
            let mut linked = Recipe::default();
            linked.params.gum_reduce = 100.0;
            qa::record(
                out,
                "linked",
                "主控和双侧满档同图一致",
                qa::preview(&mut session, &linked, 1500)? == on,
                json!({}),
            )?;
            // Keep the sliders and photo unchanged while replacing the role.
            // A stale mesh or an ignored role must not survive this transition.
            let mut role = control.clone();
            role.params.role_beauty_enabled = 1.0;
            role.params.face_role_overrides[0] = 2;
            let scaled = qa::preview(&mut session, &role, 1500)?;
            role.params.face_role_overrides[0] = 3;
            let protected = qa::preview(&mut session, &role, 1500)?;
            role.params.role_beauty_enabled = 0.0;
            role.params.active_role_filter = 1;
            role.params.upper_lip = 50.0;
            let excluded = qa::preview(&mut session, &role, 1500)?;
            let matches_quarter = quarter.as_ref() == Some(&scaled);
            qa::record(
                out,
                "roles",
                "角色强度、儿童保护和未选人群的上唇联动",
                matches_quarter && protected == base && excluded == base,
                json!({"male_matches_25":matches_quarter,"protected":protected==base,
                    "filter_excludes_both_passes":excluded==base}),
            )?;
            qa::preview(&mut session, &control, 1500)?;
            // Deliberately parallel Q axes in an otherwise unchanged verified
            // snapshot. P, the measured opening and the oral mask stay intact.
            let mut parallel = data.clone();
            parallel.q[96] = parallel.q[79];
            parallel.q[102] = parallel.q[90];
            let at = session.gingiva_snapshot()?;
            session.set_verified_gingiva_inputs(
                &at,
                vec![GingivaInput {
                    face_id: at.face_ids()[0],
                    data: parallel,
                }],
            )?;
            let result = qa::preview(&mut session, &control, 1500);
            qa::record(
                out,
                "parallel",
                "辅助轴平行时采用正面支撑，不中止渲染",
                result.as_ref().is_ok_and(|p| *p == on),
                json!({"error":result.err().map(|e| format!("{e:#}")),"fixture":"DSC01881 Q only"}),
            )?;
            let mut combined = control.clone();
            combined.params.upper_lip = 50.0;
            let both = qa::preview(&mut session, &combined, 1500)?;
            let mut lip = Recipe::default();
            lip.params.upper_lip = 50.0;
            let lip_only = qa::preview(&mut session, &lip, 1500)?;
            let replay = qa::preview(&mut session, &combined, 1500)?;
            qa::record(
                out,
                "combined",
                "丰上唇与露龈叠加，撤销后恢复相同结果",
                both != on && both != lip_only && both == replay,
                json!({"upper_lip":50,"gum":100}),
            )?;
        }
        if pair {
            let mut other = control.clone();
            other.params.active_face = 1.0;
            let gated = native_inputs(&analysis, 1)?;
            let gate = match prepare_face(&gated, [1.0, 1.0], size)? {
                FaceOutcome::Gated(s) => Some(s),
                FaceOutcome::Drawable(_) => None,
            };
            qa::record(
                out,
                "pair",
                "切换到低可见度人脸时撤销前一人效果",
                qa::preview(&mut session, &other, 1500)? == base
                    && gate == Some("more than 10 low visibility points"),
                json!({"gate":gate,"faces":analysis.context.faces.len()}),
            )?;
        }
    }
    board.save(out.join(format!("{name}.png")))?;
    if ramp.len() > 1 {
        qa::record(
            out,
            "ramp",
            "露龈联动逐档递增",
            ramp.windows(2).all(|v| v[1] > v[0]),
            json!({"peak_sums":ramp}),
        )?;
    }
    qa::record(
        out,
        &format!("{name}.reset"),
        "归零恢复整张原图",
        qa::preview(&mut session, &Recipe::default(), 1500)? == base,
        json!({"size":base.dimensions()}),
    )
}

#[test]
#[ignore = "requires local models and wgpu"]
fn gingiva() -> Result<()> {
    qa::run("gingiva", |out| {
        scene(
            out,
            "DSC01881",
            [385, 456, 605, 607],
            495,
            [
                [478, 539, 511, 542],
                [462, 484, 530, 502],
                [478, 539, 511, 542],
            ],
            &[[100, 0], [0, 100], [25, 25], [50, 50], [75, 75], [100, 100]],
        )?;
        scene(
            out,
            "DSC04303",
            [334, 357, 554, 501],
            447,
            [
                [450, 431, 455, 433],
                [421, 394, 450, 405],
                [450, 429, 455, 432],
            ],
            &[[100, 0], [100, 100]],
        )?;
        scene(
            out,
            "DSC09210",
            [522, 335, 742, 479],
            636,
            [
                [632, 417, 647, 420],
                [607, 373, 655, 390],
                [632, 415, 647, 418],
            ],
            &[[100, 100]],
        )?;
        let mut closed = qa::session(&qa::photo("383A0158.jpg")?)?;
        let base = qa::preview(&mut closed, &Recipe::default(), 1500)?;
        let on = qa::preview(&mut closed, &recipe(100, 100), 1500)?;
        let analysis = closed
            .analysis_snapshot()
            .context("missing closed-mouth analysis")?;
        let mut gates = Vec::new();
        for index in 0..analysis.context.faces.len() {
            let data = native_inputs(&analysis, index)?;
            if let FaceOutcome::Gated(reason) = prepare_face(
                &data,
                [1.0, 1.0],
                [analysis.source_width, analysis.source_height],
            )? {
                gates.push(reason);
            }
        }
        qa::record(
            out,
            "closed",
            "双人闭口满档保持原样",
            on == base && gates == ["closed mouth", "closed mouth"],
            json!({"gates":gates}),
        )
    })
}
