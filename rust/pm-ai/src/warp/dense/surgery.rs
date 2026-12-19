//! HeadNarrow owns V2 slot 5. Existing effects provide inverse maps on either
//! side of it; none of their protection or relaxation sees a native 222 delta.
use super::{
    execute, BodySupportReport, DenseWarpBuild, DenseWarpField, LiquifyParams, PhotoAnalysis,
    MAX_FIELD_EDGE,
};
use anyhow::{ensure, Result};
use pm_render_contract::geometry::{FaceSurgeryMesh, FaceSurgeryPlan};
use std::sync::atomic::{AtomicU64, Ordering};

/// `None` means no native draw. Old sessions with only 106 landmarks retain
/// their explicitly separate synthetic mesh and semantic protection.
pub fn prepare_face_surgery(
    analysis: &PhotoAnalysis,
    p: &LiquifyParams,
    active: Option<usize>,
) -> Result<Option<(FaceSurgeryPlan, BodySupportReport)>> {
    if p.face_small == 0.0 {
        return Ok(None);
    }
    ensure!(
        p.as_sig_vec().iter().all(|v| v.is_finite()),
        "non-finite reshape parameter"
    );
    let faces = &analysis.context.faces;
    if let Some(i) = active {
        ensure!(i < faces.len(), "HeadNarrow: invalid face index {i}");
    }
    if faces.is_empty() {
        return Ok(None);
    }
    let selected = || {
        faces
            .iter()
            .enumerate()
            .filter(|(i, _)| active.is_none_or(|j| j == *i))
    };
    if selected().all(|(_, f)| f.landmarks_194.is_none()) {
        eprintln!("[pm-ai] HeadNarrow: legacy 106-point compatibility path");
        return Ok(None);
    }
    ensure!(
        selected().all(|(_, f)| f.landmarks_194.is_some()),
        "HeadNarrow: incomplete native landmark batch"
    );
    let size = [analysis.source_width, analysis.source_height];
    let [w, h] = size.map(|v| v / 4);
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= (1 << 26),
        "unsupported HeadNarrow field {w}x{h}"
    );
    let meshes = crate::warp::head_narrow::build_meshes(
        faces,
        active.map_or(-1, |i| i as i32),
        (p.face_small / 100.).clamp(-1., 1.),
        size,
    )?;
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut plan = FaceSurgeryPlan {
        source_size: size,
        revision: NEXT.fetch_add(1, Ordering::Relaxed),
        before: None,
        meshes,
        after: None,
    };
    let mut refine = *p;
    refine.face_small = 0.;
    // Transfer ownership, including split controls, exactly once. Keep the
    // body program in the last pass, after the 3D mapping.
    macro_rules! take_batch {
        ($($key:ident),+) => { LiquifyParams { $($key: std::mem::take(&mut refine.$key),)+ ..Default::default() } };
    }
    let earlier = take_batch!(
        gum_reduce,
        gum_reduce_left,
        gum_reduce_right,
        upper_lip,
        face_fluency
    );
    let eyes = take_batch!(
        eye_size,
        eye_size_left,
        eye_size_right,
        pupil_size,
        pupil_size_left,
        pupil_size_right,
        eye_height,
        eye_height_left,
        eye_height_right,
        eye_width,
        eye_width_left,
        eye_width_right,
        eye_pos,
        eye_pos_left,
        eye_pos_right,
        eye_corner_in,
        eye_corner_in_left,
        eye_corner_in_right,
        eye_corner_out,
        eye_corner_out_left,
        eye_corner_out_right,
        eye_lid_down,
        eye_lid_down_left,
        eye_lid_down_right,
        eye_tilt,
        eye_tilt_left,
        eye_tilt_right
    );
    let mut v2 = take_batch!(
        v_face,
        v_face_left,
        v_face_right,
        philtrum,
        mid_face,
        lower_face,
        chin_tuck,
        short_face,
        face_slim,
        face_slim_left,
        face_slim_right
    );
    if refine.mouth_m > 0. {
        v2.mouth_m = std::mem::take(&mut refine.mouth_m);
    }
    let later = take_batch!(
        face3d_pitch,
        face3d_yaw,
        face3d_roll,
        smile_3d,
        body_slim,
        body_slim_inc,
        body_height,
        long_legs,
        little_head,
        neck_len,
        slim_neck,
        swan_neck,
        right_shoulder,
        slim_arm,
        slim_waist,
        hips,
        thigh,
        calf,
        pregnant_protect,
        body_fluency,
        chest_enlarge,
        chest_lift,
        shoulder_width,
        waist_len,
        upper_body_len,
        long_legs_thigh,
        long_legs_calf
    );
    for batch in [earlier, refine, eyes, v2] {
        if !batch.any_active() {
            continue;
        }
        let (field, _) =
            execute::build_face_only_dense_with_bounds(analysis, &batch, active, MAX_FIELD_EDGE);
        if field.is_identity() {
            continue;
        }
        let mut layer = normalized_layer(&field, w, h);
        if let Some(old) = plan.before.take() {
            compose_layer(&old, &mut layer, w, h);
        }
        plan.before = Some(layer);
    }
    let mut report = BodySupportReport::default();
    if later.any_active() {
        let built = super::build_dense_warp_with_report(analysis, &later, active, MAX_FIELD_EDGE)?;
        report = built.body_support;
        if !built.field.is_identity() {
            plan.after = Some(normalized_layer(&built.field, w, h));
        }
    }
    plan.validate().map_err(anyhow::Error::msg)?;
    Ok(Some((plan, report)))
}

fn normalized_layer(field: &DenseWarpField, w: u32, h: u32) -> Vec<f32> {
    let (sw, sh) = (field.source_width as f32, field.source_height as f32);
    let mut layer = Vec::with_capacity(w as usize * h as usize * 2);
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = field.sample_at_source(
                (x as f32 + 0.5) * sw / w as f32 - 0.5,
                (y as f32 + 0.5) * sh / h as f32 - 0.5,
            );
            layer.extend([dx / sw, dy / sh]);
        }
    }
    layer
}

fn sample(old: &[f32], w: u32, h: u32, uv: [f32; 2]) -> [f32; 2] {
    let axis = |v: f32, n: u32| {
        let p = (v * n as f32 - 0.5).clamp(0., (n - 1) as f32);
        (p as usize, (p as usize + 1).min(n as usize - 1), p.fract())
    };
    let (x, r, u) = axis(uv[0], w);
    let (y, b, v) = axis(uv[1], h);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    [0, 1].map(|c| {
        let row = |j: usize| {
            mix(
                old[2 * (j * w as usize + x) + c],
                old[2 * (j * w as usize + r) + c],
                u,
            )
        };
        mix(row(y), row(b), v)
    })
}

fn compose_layer(old: &[f32], layer: &mut [f32], w: u32, h: u32) {
    for (i, d) in layer.chunks_exact_mut(2).enumerate() {
        let q = [(i as u32 % w) as f32 + 0.5, (i as u32 / w) as f32 + 0.5];
        let prev = sample(old, w, h, [q[0] / w as f32 + d[0], q[1] / h as f32 + d[1]]);
        d[0] += prev[0];
        d[1] += prev[1];
    }
}

/// Device-free SDK replay. Each triangle reads the same previous texture.
fn draw(old: &[f32], mesh: &FaceSurgeryMesh, w: u32, h: u32) -> Vec<f32> {
    let mut next = old.to_vec();
    let edge = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    };
    for tri in mesh.indices.chunks_exact(3) {
        let ids = [0, 1, 2].map(|i| tri[i] as usize);
        let [a, b, c] = ids.map(|i| mesh.destination[i]);
        let [pa, pb, pc] = ids.map(|i| mesh.source[i]);
        let area = edge(a, b, c);
        let range = |axis: usize, n: u32| {
            let lo = a[axis].min(b[axis]).min(c[axis]);
            let hi = a[axis].max(b[axis]).max(c[axis]);
            (lo * n as f32) as u32..((hi * n as f32).ceil() as u32).min(n)
        };
        for y in range(1, h) {
            for x in range(0, w) {
                let q = [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32];
                let u = edge(b, c, q) / area;
                let v = edge(c, a, q) / area;
                let t = edge(a, b, q) / area;
                if u < 0. || v < 0. || t < 0. {
                    continue;
                }
                let ck = [0, 1].map(|j| pa[j] + v * (pb[j] - pa[j]) + t * (pc[j] - pa[j]));
                let atten = ck.map(|s| 2.49 - (4.98 * (s - 0.5)).abs());
                let k = atten[0].min(atten[1]).clamp(0., 1.);
                let b = [0, 1].map(|j| q[j] + (ck[j] - q[j]) * k);
                let prev = sample(old, w, h, b);
                let i = 2 * (y * w + x) as usize;
                for j in 0..2 {
                    next[i + j] = prev[j] + b[j] - q[j];
                }
            }
        }
    }
    next
}

pub(super) fn replay(
    plan: FaceSurgeryPlan,
    body_support: BodySupportReport,
) -> Result<DenseWarpBuild> {
    let [width, height] = plan.field_size();
    let [source_width, source_height] = plan.source_size;
    let mut xy = plan
        .before
        .clone()
        .unwrap_or_else(|| vec![0.; (width * height * 2) as usize]);
    let audit = |xy: &[f32]| {
        let rgba = xy
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[1], 0., 0.])
            .collect::<Vec<_>>();
        plan.validate_field(&rgba).map_err(anyhow::Error::msg)
    };
    if plan.before.is_some() {
        audit(&xy)?;
    }
    for m in &plan.meshes {
        xy = draw(&xy, m, width, height);
        audit(&xy)?;
    }
    if let Some(mut after) = plan.after.clone() {
        compose_layer(&xy, &mut after, width, height);
        xy = after;
        audit(&xy)?;
    }
    for d in xy.chunks_exact_mut(2) {
        d[0] *= source_width as f32;
        d[1] *= source_height as f32;
    }
    Ok(DenseWarpBuild {
        field: DenseWarpField {
            width,
            height,
            source_width,
            source_height,
            xy,
        },
        body_support,
    })
}
