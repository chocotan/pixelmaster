//! HeadNarrow owns V2 slot 5. Existing effects provide inverse maps on either
//! side of it; none of their protection or relaxation sees a native 222 delta.
use super::{
    execute, face_field_dims, BodySupportReport, DenseWarpBuild, DenseWarpField, LiftLimits,
    LiquifyParams, PhotoAnalysis, SemanticWarpGuard, MAX_FIELD_EDGE,
};
use anyhow::{ensure, Result};
use pm_render_contract::geometry::{FaceSurgeryMesh, FaceSurgeryPlan};
use std::sync::atomic::{AtomicU64, Ordering};
mod batches;
mod limits;
mod margin;
use limits::{ExcludedFaces, LiftComparison};
use margin::{accepts_after, field_passes_margin, MIN_CENTER};

/// `None` means no native draw. Old sessions with only 106 landmarks retain
/// their explicitly separate synthetic mesh and semantic protection.
pub fn prepare_face_surgery(
    analysis: &PhotoAnalysis,
    p: &LiquifyParams,
    active: Option<usize>,
) -> Result<Option<(FaceSurgeryPlan, BodySupportReport)>> {
    prepare_selected(analysis, p, active, None)
}

/// Composition can extend beyond the selected face even when no mesh for
/// the excluded neighbour was generated. Apply before the body backmap.
pub(super) fn protect_excluded_faces(
    analysis: &PhotoAnalysis,
    active: Option<usize>,
    scales: &[(usize, f32)],
    field: &mut DenseWarpField,
) {
    if let Some(excluded) = ExcludedFaces::new(analysis, active, Some(scales)) {
        excluded.protect_source_pixels(field);
    }
}

pub(super) fn prepare_selected(
    analysis: &PhotoAnalysis,
    p: &LiquifyParams,
    active: Option<usize>,
    scales: Option<&[(usize, f32)]>,
) -> Result<Option<(FaceSurgeryPlan, BodySupportReport)>> {
    if p.face_small == 0.0 {
        return Ok(None);
    }
    p.validate_reshape_sides()?;
    ensure!(
        p.as_sig_vec().iter().all(|v| v.is_finite()),
        "non-finite reshape parameter"
    );
    let faces = &analysis.context.faces;
    if let Some(i) = active {
        ensure!(i < faces.len(), "HeadNarrow: invalid face index {i}");
    }
    if faces.is_empty() || scales.is_some_and(|faces| faces.is_empty()) {
        return Ok(None);
    }
    // Choose compatibility mode from the effective targets. A native mesh
    // still validates all neighbours when it checks overlap below.
    let selected = || {
        faces
            .iter()
            .enumerate()
            .filter(|(i, _)| crate::warp::dense::face_participates(*i, active, scales))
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
    let selection = active.map_or(-1, |i| i as i32);
    let degree = (p.face_small / 100.).clamp(-1., 1.);
    let meshes = match scales {
        Some(_) => {
            crate::warp::head_narrow::build_selected_meshes(faces, selection, degree, size, scales)?
        }
        None => crate::warp::head_narrow::build_meshes(faces, selection, degree, size)?,
    };
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut plan = FaceSurgeryPlan {
        source_size: size,
        revision: NEXT.fetch_add(1, Ordering::Relaxed),
        before: None,
        meshes,
        after: None,
    };
    let batches = batches::partition(p);
    let append = |before: &mut Option<Vec<f32>>, batch: &LiquifyParams| -> Result<()> {
        if !batch.any_active() {
            return Ok(());
        }
        let field = match scales {
            Some(_) => {
                super::build_selected_warp(analysis, batch, active, scales, MAX_FIELD_EDGE)?.field
            }
            None => {
                execute::build_face_only_dense_with_bounds(analysis, batch, active, MAX_FIELD_EDGE)
                    .0
            }
        };
        if !field.is_identity() {
            let mut layer = normalized_layer(&field, w, h);
            if let Some(old) = before.take() {
                compose_layer(&old, &mut layer, w, h);
            }
            *before = Some(layer);
        }
        Ok(())
    };
    for batch in batches.prefix {
        append(&mut plan.before, &batch)?;
    }

    // Build the reference with only the three FaceLift inputs removed.
    // Both branches share the existing prefix and the same accepted 222 meshes.
    let guard = SemanticWarpGuard::from_analysis_cached(analysis, w as usize, h as usize, active);
    let mut contour = batches.contour;
    let has_lift = crate::warp::uv_mesh::face_slim_strengths(&contour) != (0., 0.);
    let shared_guard;
    let selected_limits;
    let lift = if has_lift && guard.is_some() {
        let mut requested = plan.before.clone();
        append(&mut requested, &contour)?;
        contour.face_slim = 0.;
        contour.face_slim_left = 0.;
        contour.face_slim_right = 0.;
        let (fw, fh) = face_field_dims(size[0], size[1], MAX_FIELD_EDGE);
        let limits = if scales.is_some() {
            // A role subset is absent from the guard cache key. Project its
            // jaw ribbons together, without changing the full scene's limits.
            selected_limits =
                LiftLimits::build_selected(analysis, fw as usize, fh as usize, active, scales);
            selected_limits.as_ref()
        } else {
            shared_guard =
                SemanticWarpGuard::from_analysis_cached(analysis, fw as usize, fh as usize, active);
            shared_guard
                .as_deref()
                .and_then(|g| LiftLimits::for_guard(g, analysis, active))
        };
        Some(LiftComparison::new(limits, [w, h], requested))
    } else {
        None
    };
    append(&mut plan.before, &contour)?;
    let mut report = BodySupportReport::default();
    if batches.post.any_active() {
        let built =
            super::build_selected_warp(analysis, &batches.post, active, scales, MAX_FIELD_EDGE)?;
        report = built.body_support;
        if !built.field.is_identity() {
            plan.after = Some(normalized_layer(&built.field, w, h));
        }
    }
    plan.validate().map_err(anyhow::Error::msg)?;
    let excluded = ExcludedFaces::new(analysis, active, scales);
    if let Some(g) = guard.as_deref() {
        if !plan.meshes.is_empty() || lift.is_some() {
            compose_guarded_meshes_into_before(&mut plan, g, excluded.as_ref(), lift)?;
        }
    } else if !plan.meshes.is_empty() {
        let mixed_slim = plan.before.is_some() && has_lift;
        let mixed_head = plan.after.is_some()
            && (p.little_head != 0.
                || p.face3d_yaw != 0.
                || p.face3d_pitch != 0.
                || p.face3d_roll != 0.);
        if mixed_slim || mixed_head {
            reserve_mixed_area(&mut plan, mixed_slim, mixed_head);
        }
        backoff_plan_meshes(&mut plan);
        if let Some(excluded) = excluded.as_ref() {
            // A landmarks-only replay has no owner-specific GPU mask. Seal
            // the checked field with a conservative bystander boundary.
            let mut base = plan
                .before
                .take()
                .unwrap_or_else(|| vec![0.; w as usize * h as usize * 2]);
            for mesh in std::mem::take(&mut plan.meshes) {
                base = draw(&base, &mesh, w, h);
            }
            excluded.protect(&mut base, [w, h]);
            plan.before = Some(base);
        }
    }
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
    draw_with_guard(old, mesh, w, h, None)
}

fn draw_with_guard(
    old: &[f32],
    mesh: &FaceSurgeryMesh,
    w: u32,
    h: u32,
    guard: Option<&SemanticWarpGuard>,
) -> Vec<f32> {
    let mut next = old.to_vec();
    let edge = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    };
    for tri in mesh.indices.chunks_exact(3) {
        let ids = [0, 1, 2].map(|i| tri[i] as usize);
        let [a, b, c] = ids.map(|i| mesh.destination[i]);
        let [pa, pb, pc] = ids.map(|i| mesh.source[i]);
        let area = edge(a, b, c);
        if area.abs() < 1e-12 {
            continue;
        }
        let range = |axis: usize, n: u32| {
            let lo = a[axis].min(b[axis]).min(c[axis]).clamp(0.0, 1.0);
            let hi = a[axis].max(b[axis]).max(c[axis]).clamp(0.0, 1.0);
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
                let mut k = atten[0].min(atten[1]).clamp(0., 1.);
                if let Some(g) = guard {
                    let fx = x as f32;
                    let fy = y as f32;
                    let dst_occ = (1.0 - g.solid_occ_at(fx, fy)).min(g.hand_occ_keep_at(fx, fy));
                    // The destination tapers into rigid contacts. Keep the
                    // source hand check, without applying the skin/hair mask
                    // a second time as the moving jaw crosses that boundary.
                    let dst_allow = g.head_narrow_keep_at(fx, fy) * dst_occ;
                    let sfx = (q[0] + (ck[0] - q[0]) * k * dst_allow) * w as f32 - 0.5;
                    let sfy = (q[1] + (ck[1] - q[1]) * k * dst_allow) * h as f32 - 0.5;
                    let src_allow =
                        (1.0 - g.solid_occ_at(sfx, sfy)).min(g.hand_occ_keep_at(sfx, sfy));
                    k *= (dst_allow * src_allow).clamp(0.0, 1.0);
                }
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

fn scaled_mesh(mesh: &FaceSurgeryMesh, scale: f32) -> FaceSurgeryMesh {
    let destination = mesh
        .source
        .iter()
        .zip(&mesh.destination)
        .map(|(&s, &d)| [s[0] + (d[0] - s[0]) * scale, s[1] + (d[1] - s[1]) * scale])
        .collect();
    FaceSurgeryMesh {
        face_index: mesh.face_index,
        source: mesh.source.clone(),
        destination,
        indices: mesh.indices.clone(),
    }
}

// A rigid contact can make a single triangle lose the area margin and force
// the whole face to a weaker setting. Limit the gradient of the added motion
// in lattice pixels, preserving direction and all existing zero displacements.
// Each component of grad(length) gets an equal share of the 1 - 0.31 budget.
// The full Jacobian checks still decide whether the composed field is usable.
fn taper_contact_motion(old: &[f32], next: &mut [f32], w: usize, h: usize, mesh: &FaceSurgeryMesh) {
    // Outside the draw bounds next == old. One fixed border cell is enough
    // to constrain the two passes, even for a small face in a group photo.
    let bounds = |axis: usize, n: usize| {
        let (lo, hi) = mesh
            .destination
            .iter()
            .fold((1.0_f32, 0.0_f32), |(a, b), p| {
                (a.min(p[axis]), b.max(p[axis]))
            });
        let start = ((lo.clamp(0.0, 1.0) * n as f32) as usize).saturating_sub(1);
        let end = ((hi.clamp(0.0, 1.0) * n as f32).ceil() as usize + 1).min(n);
        start..end
    };
    let xs = bounds(0, w);
    let ys = bounds(1, h);
    let stride = xs.len();
    let step = (1.0_f32 - MIN_CENTER) * std::f32::consts::FRAC_1_SQRT_2;
    let length = |a: &[f32], b: &[f32]| {
        let x = (a[0] - b[0]) * w as f32;
        let y = (a[1] - b[1]) * h as f32;
        (x * x + y * y).sqrt()
    };
    let mut limit = vec![0.0_f32; stride * ys.len()];
    for y in ys.clone() {
        for x in xs.clone() {
            let i = (y - ys.start) * stride + (x - xs.start);
            let j = 2 * (y * w + x);
            let mut cap = length(&next[j..], &old[j..]);
            if x > xs.start {
                cap = cap.min(limit[i - 1] + step);
            }
            if y > ys.start {
                cap = cap.min(limit[i - stride] + step);
            }
            limit[i] = cap;
        }
    }
    for y in ys.clone().rev() {
        for x in xs.clone().rev() {
            let i = (y - ys.start) * stride + (x - xs.start);
            if limit[i] == 0.0 {
                continue;
            }
            if x + 1 < xs.end {
                limit[i] = limit[i].min(limit[i + 1] + step);
            }
            if y + 1 < ys.end {
                limit[i] = limit[i].min(limit[i + stride] + step);
            }
            let j = 2 * (y * w + x);
            let len = length(&next[j..], &old[j..]);
            if len > limit[i] {
                let t = limit[i] / len;
                next[j] = old[j] + t * (next[j] - old[j]);
                next[j + 1] = old[j + 1] + t * (next[j + 1] - old[j + 1]);
            }
        }
    }
}

fn compose_guarded_meshes_into_before(
    plan: &mut FaceSurgeryPlan,
    guard: &SemanticWarpGuard,
    excluded: Option<&ExcludedFaces>,
    mut lift: Option<LiftComparison<'_>>,
) -> Result<()> {
    let [w, h] = plan.field_size();
    let (wu, hu) = (w as usize, h as usize);
    let mut xy = plan.before.take().unwrap_or_else(|| vec![0.0; wu * hu * 2]);
    if let Some(excluded) = excluded {
        excluded.protect(&mut xy, [w, h]);
    }
    for mesh in std::mem::take(&mut plan.meshes) {
        let mut accepted = false;
        for scale in [1.0_f32, 0.75, 0.50, 0.25] {
            let candidate = if scale == 1.0 {
                mesh.clone()
            } else {
                scaled_mesh(&mesh, scale)
            };
            let mut next = draw_with_guard(&xy, &candidate, w, h, Some(guard));
            taper_contact_motion(&xy, &mut next, wu, hu, &candidate);
            // Only retain the uncorrected draw when it may need to be
            // compared with the accepted reference below.
            let mut raw = (lift.is_some() && excluded.is_some()).then(|| next.clone());
            if let Some(excluded) = excluded {
                excluded.protect(&mut next, [w, h]);
            }
            if !field_passes_margin(&next, wu, hu) {
                let base = next.clone();
                project_layer(&mut next, &base, plan.source_size, None, 0.99);
                if lift.is_some() && raw.is_none() {
                    raw = Some(base);
                }
                if !field_passes_margin(&next, wu, hu) {
                    continue;
                }
            }
            // Reject this candidate when it would force attenuation of an
            // independent smile/body layer. Never scale the whole post map.
            if !accepts_after(&next, plan.after.as_deref(), [w, h]) {
                continue;
            }
            if let Some(lift) = &mut lift {
                lift.advance(raw.as_deref(), &next, &candidate, guard);
            }
            xy = next;
            accepted = true;
            break;
        }
        if !accepted {
            eprintln!(
                "[pm-ai] HeadNarrow: no safe mesh for face {}",
                mesh.face_index
            );
        }
    }
    if let Some(after) = plan.after.as_mut() {
        if !accepts_after(&xy, Some(after), [w, h]) {
            let original = after.clone();
            project_layer(after, &original, plan.source_size, Some(&xy), 1.5);
            ensure!(
                accepts_after(&xy, Some(after), [w, h]),
                "HeadNarrow: unable to preserve post-layer geometry within the fold margin"
            );
        }
    }
    if let Some(lift) = lift {
        xy = lift.finish(xy, plan.after.as_deref(), excluded)?;
    }
    plan.before = Some(xy);
    Ok(())
}

fn backoff_plan_meshes(plan: &mut FaceSurgeryPlan) {
    let [w, h] = plan.field_size();
    let (wu, hu) = (w as usize, h as usize);
    let mut xy = plan
        .before
        .clone()
        .unwrap_or_else(|| vec![0.0; wu * hu * 2]);
    let orig_meshes = std::mem::take(&mut plan.meshes);
    let mut kept = Vec::with_capacity(orig_meshes.len());
    for mesh in orig_meshes {
        for scale in [1.0_f32, 0.75, 0.50, 0.25] {
            let candidate = if scale == 1.0 {
                mesh.clone()
            } else {
                scaled_mesh(&mesh, scale)
            };
            let next = draw(&xy, &candidate, w, h);
            if field_passes_margin(&next, wu, hu) {
                xy = next;
                kept.push(candidate);
                break;
            }
        }
    }
    plan.meshes = kept;
}

fn composed_field(plan: &FaceSurgeryPlan) -> Result<Vec<f32>> {
    let [width, height] = plan.field_size();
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
    Ok(xy)
}

// Never modify an accepted field or a native mesh. Check every intermediate
// texture again after projecting the legacy layer, including the final draw.
fn reserve_mixed_area(plan: &mut FaceSurgeryPlan, slim: bool, head: bool) {
    if composed_field(plan).is_ok() {
        return;
    }
    let mut candidate = plan.clone();
    for (active, layer, original) in [
        (slim, &mut candidate.before, &plan.before),
        (head, &mut candidate.after, &plan.after),
    ] {
        if let (true, Some(xy), Some(base)) = (active, layer, original) {
            project_layer(xy, base, plan.source_size, None, 0.99);
        }
    }
    if composed_field(&candidate).is_ok() {
        plan.before = candidate.before;
        plan.after = candidate.after;
    } else if head {
        // A post-layer vertex directly controls the same output pixel. Retry
        // against the composed residual, with all pre-222 and 222 data frozen.
        let Some(base) = &plan.after else { return };
        candidate.before.clone_from(&plan.before);
        candidate.after = None;
        let Ok(prior) = composed_field(&candidate) else {
            return;
        };
        // Keep the post-layer correction inside half a field texel and 0.5%
        // of the shortest active face extent, excluding fixed outer anchors.
        let [sw, sh] = plan.source_size.map(|v| v as f32);
        let [w, h] = plan.field_size().map(|v| v as f32);
        let mut limit = 0.5 * (sw / w).min(sh / h);
        for mesh in &plan.meshes {
            for (axis, pixels) in [sw, sh].into_iter().enumerate() {
                let (lo, hi) = mesh
                    .source
                    .iter()
                    .take(101)
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                        (lo.min(p[axis]), hi.max(p[axis]))
                    });
                limit = limit.min((hi - lo) * pixels * 0.005);
            }
        }
        let mut after = base.clone();
        project_layer(&mut after, base, plan.source_size, Some(&prior), limit);
        candidate.after = Some(after);
        if composed_field(&candidate).is_ok() {
            plan.after = candidate.after;
        }
    }
}

// Bilinear cell determinants are affine. Project deficient corners along the
// area gradient in lattice pixels, keeping the frame and zero support pinned.
fn project_layer(
    xy: &mut [f32],
    base: &[f32],
    source: [u32; 2],
    prior: Option<&[f32]>,
    limit: f32,
) {
    let [w, h] = source.map(|n| (n / 4) as usize);
    let [sw, sh] = source.map(|n| n as f32);
    let step = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]];
    let mut composed = prior.map(|old| {
        let mut field = xy.to_vec();
        compose_layer(old, &mut field, w as u32, h as u32);
        field
    });
    // Reserve 25% contraction on a legacy layer. For measured residuals use
    // the actual audit bounds plus a small margin for raster rounding.
    let (passes, constraints, target) = if prior.is_some() {
        (24, 5, 0.204)
    } else {
        (8, 4, 0.40)
    };
    for _ in 0..passes {
        let mut changed = false;
        for y in 1..h.saturating_sub(2) {
            for x in 1..w.saturating_sub(2) {
                let i = 2 * (y * w + x);
                let ids = [i, i + 2, i + 2 * w + 2, i + 2 * w];
                if ids.iter().any(|&j| base[j] == 0. && base[j + 1] == 0.) {
                    continue;
                }
                for j in 0..constraints {
                    let field = composed.as_deref().unwrap_or(xy);
                    let edge = |o: usize, k: usize, s: [f32; 2], scale: f32| {
                        [
                            s[0] + (field[k] - field[o]) * w as f32 * scale,
                            s[1] + (field[k + 1] - field[o + 1]) * h as f32 * scale,
                        ]
                    };
                    let (deficit, grad) = if j == 4 {
                        let [ax, ay] = edge(i - 2, i + 2, step[0], 0.5);
                        let [bx, by] = edge(i - 2 * w, i + 2 * w, step[1], 0.5);
                        (
                            0.304 - (ax * by - ay * bx),
                            [
                                (i - 2, -0.5 * by, 0.5 * bx),
                                (i + 2, 0.5 * by, -0.5 * bx),
                                (i - 2 * w, 0.5 * ay, -0.5 * ax),
                                (i + 2 * w, -0.5 * ay, 0.5 * ax),
                            ],
                        )
                    } else {
                        let (o, a, b) = (ids[j], ids[(j + 1) % 4], ids[(j + 3) % 4]);
                        let [ax, ay] = edge(o, a, step[j], 1.);
                        let [bx, by] = edge(o, b, step[(j + 1) % 4], 1.);
                        (
                            target - (ax * by - ay * bx),
                            [
                                (o, ay - by, bx - ax),
                                (a, by, -bx),
                                (b, -ay, ax),
                                (o, 0., 0.),
                            ],
                        )
                    };
                    if deficit <= 0. {
                        continue;
                    }
                    let norm2: f32 = grad.iter().map(|(_, x, y)| x * x + y * y).sum();
                    if norm2 == 0. {
                        continue;
                    }
                    let t = deficit / norm2;
                    for (k, gx, gy) in grad {
                        if (gx == 0. && gy == 0.) || (base[k] == 0. && base[k + 1] == 0.) {
                            continue;
                        }
                        let (px, py) = (k / 2 % w, k / 2 / w);
                        if px == 0 || py == 0 || px + 1 == w || py + 1 == h {
                            continue;
                        }
                        let dx = xy[k] - base[k] + t * gx / w as f32;
                        let dy = xy[k + 1] - base[k + 1] + t * gy / h as f32;
                        // Bound the cumulative correction in full-source pixels across all passes.
                        let len2 = (dx * sw).powi(2) + (dy * sh).powi(2);
                        let scale = if len2 > limit * limit {
                            limit / len2.sqrt()
                        } else {
                            1.
                        };
                        xy[k] = base[k] + dx * scale;
                        xy[k + 1] = base[k + 1] + dy * scale;
                        if let (Some(old), Some(field)) = (prior, &mut composed) {
                            let uv = [
                                (px as f32 + 0.5) / w as f32 + xy[k],
                                (py as f32 + 0.5) / h as f32 + xy[k + 1],
                            ];
                            let mapped = sample(old, w as u32, h as u32, uv);
                            field[k] = mapped[0] + xy[k];
                            field[k + 1] = mapped[1] + xy[k + 1];
                        }
                    }
                    changed |= deficit > 1e-3;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Evaluate the immutable plan without a device, retaining it for publication.
pub fn replay_face_surgery(
    plan: &FaceSurgeryPlan,
    body_support: BodySupportReport,
) -> Result<DenseWarpBuild> {
    plan.validate().map_err(anyhow::Error::msg)?;
    let [width, height] = plan.field_size();
    let [source_width, source_height] = plan.source_size;
    let mut xy = composed_field(plan)?;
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
