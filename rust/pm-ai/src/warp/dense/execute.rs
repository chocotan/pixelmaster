use super::brow::BrowField;
use super::contour::CanonicalContourField;
use super::cranial::CranialArchField;
use super::forehead::ForeheadField;
use super::crown_mesh::CrownMeshField;
use super::hair_volume_mesh::HairVolumeMeshField;
use super::jacobian::{
    enforce_corner_fold_and_convergence_guard_with_pin, enforce_jacobian_safety_in_bbox_with_pin,
};
use super::organ::eval_mode_b_tables;
use super::small_face::SmallFaceField;
use super::symmetry::TpsSymmetryField;
use super::{face_field_dims, source_pixel_center, trace_prepare, DenseWarpField, SemanticWarpGuard};
use crate::analyzer::PhotoAnalysis;
use crate::warp::face::mouth::MouthField;
use crate::warp::face::nose::NoseField;
use crate::warp::face::smile::SmileField;
use crate::warp::uv_mesh::{neighbor_face_points, UvMeshField};
use crate::warp::{face, FaceFrame, LiquifyParams};
use crate::Face;

mod chin_width;
mod fluency;
use chin_width::ChinWidth;

// Existing Face algorithm and its border/cap/Jacobian policy remain face-only.
#[cfg(test)]
pub(super) fn build_face_only_dense(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> DenseWarpField {
    build_face_only_dense_with_bounds(analysis, liquify, active_face, max_edge).0
}

pub(super) fn build_face_only_dense_with_bounds(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> (DenseWarpField, [f32; 4]) {
    let sw = analysis.source_width;
    let sh = analysis.source_height;
    if sw == 0 || sh == 0 || !(liquify.contour_active() || liquify.organ_active()) {
        return (DenseWarpField::identity(sw, sh), [1.0, 1.0, 0.0, 0.0]);
    }

    let (field_w, field_h) = face_field_dims(sw, sh, max_edge);
    let fw = field_w as usize;
    let fh = field_h as usize;
    let sw_f = sw as f32;
    let sh_f = sh as f32;
    let fscale_x = fw as f32 / sw_f;
    let fscale_y = fh as f32 / sh_f;

    let mut trace = std::env::var_os("PM_WARP_PREPARE_TRACE").map(|_| std::time::Instant::now());
    // Reuse cached pixel-accurate semantic protection maps BEFORE building per-face fields so
    // `CranialArchField`, `UvMeshField`, and `CanonicalContourField` can gate with pixel-exact semantics.
    let guard = SemanticWarpGuard::from_analysis_cached(analysis, fw, fh, active_face);
    trace_prepare(&mut trace, "face.semantic_guard");

    // Collect active faces, their optional neural smooth-flow fields, conformal small-face fields,
    // cranial arch/dome fields, canonical UV-atlas fields, smooth contour fields, TPS symmetry
    // fields, and local organ tables.
    struct ActiveFaceEntry {
        small_face: Option<SmallFaceField>,
        smile: Option<SmileField>,
        cranial: Option<CranialArchField>,
        hair_volume: Option<HairVolumeMeshField>,
        crown: Option<CrownMeshField>,
        uv_mesh: Option<UvMeshField>,
        contour: Option<CanonicalContourField>,
        chin_width: Option<ChinWidth>,
        forehead: Option<ForeheadField>,
        brow_mesh: Option<BrowField>,
        mouth_mesh: Option<MouthField>,
        nose_mesh: Option<NoseField>,
        eye_mesh: Option<face::EyeField>,
        tps_sym: Option<TpsSymmetryField>,
        eye_sym_tables: Vec<[[f32; 4]; 64]>,
        organ_tables: Vec<[[f32; 4]; 64]>,
        organ_bounds: [f32; 4],
    }

    let fluency_t = (liquify.face_fluency / 100.0).clamp(0.0, 1.0);
    let fluency = fluency::Fluency::new(
        analysis, active_face, fluency_t, guard.as_deref(), [fscale_x, fscale_y],
    );

    let mut face_entries: Vec<ActiveFaceEntry> = Vec::new();
    for (idx, f) in analysis.context.faces.iter().enumerate() {
        if active_face.is_some_and(|sel| sel != idx) {
            continue;
        }
        let has_smooth_flow = fluency.owns(idx);
        let raw_frame = FaceFrame::from_face(f);
        let warped_for_fluency = has_smooth_flow.then(|| fluency.forward(f));
        let f_active: &Face = warped_for_fluency.as_ref().unwrap_or(f);
        let frame = if warped_for_fluency.is_some() {
            FaceFrame::from_face(f_active).or(raw_frame)
        } else {
            raw_frame
        };
        let neighbors = neighbor_face_points(&analysis.context.faces, idx);
        let small_face = frame.as_ref().and_then(|fr| {
            SmallFaceField::build(f_active, fr, liquify, guard.as_deref(), &neighbors, sw_f, sh_f, fw, fh)
        });
        let cranial = frame
            .as_ref()
            .and_then(|fr| CranialArchField::build(f_active, fr, liquify, guard.as_deref(), sw_f, sh_f));
        let hair_volume = HairVolumeMeshField::build(
            f_active,
            liquify,
            analysis,
            active_face,
            guard.as_deref(),
            &neighbors,
            [fw, fh],
        );
        let crown = CrownMeshField::build(f_active, liquify, guard.as_deref(), analysis, &neighbors, [fw, fh]);
        let uv_mesh = frame.as_ref().and_then(|fr| {
            UvMeshField::build(f_active, fr, liquify, guard.as_deref(), &neighbors, sw_f, sh_f, fw, fh)
        });
        let slim_handled = uv_mesh.as_ref().is_some_and(|u| u.has_face_lift);
        let forehead = frame
            .as_ref()
            .and_then(|fr| ForeheadField::build(f_active, fr, liquify, sw_f, sh_f));
        let mut contour_input = *liquify;
        let chin_width = frame.as_ref().and_then(|fr| {
            ChinWidth::take(f_active, fr, &mut contour_input, guard.as_deref(), [fscale_x, fscale_y])
        });
        let contour = frame.as_ref().and_then(|fr| {
            CanonicalContourField::build(
                f_active,
                fr,
                &contour_input,
                slim_handled,
                has_smooth_flow,
                guard.as_deref(),
                fscale_x,
                fscale_y,
            )
        });
        let tps_sym = frame
            .as_ref()
            .and_then(|fr| TpsSymmetryField::build(f_active, fr, liquify, &neighbors));
        let eye_sym_stats = if liquify.eye_sym > 0.01 {
            guard.as_deref().and_then(|g| g.eye_symmetry_stats(f_active, sw_f, sh_f))
        } else {
            None
        };
        // Each local mesh consumes its own controls once. The remaining controls
        // still use Mode B, including the 106-point compatibility path.
        let mut remaining = *liquify;
        let eye_mesh = frame.as_ref().and_then(|fr| {
            face::EyeField::take(f_active, fr, &mut remaining, [sw_f, sh_f])
        });
        let eye_centers = eye_mesh.as_ref().map(|field| field.centers);
        let nose_mesh = NoseField::take(
            f_active, frame.as_ref(), &mut remaining, [sw_f, sh_f], [fscale_x, fscale_y],
        );
        let mouth_mesh = MouthField::take(f_active, &mut remaining, analysis, idx);
        let brow_mesh = frame.as_ref().and_then(|fr| BrowField::take(f_active, fr, &mut remaining));
        // Fit expression and eye symmetry to the same post-TPS landmarks.
        let warped_face = tps_sym
            .as_ref()
            .filter(|_| liquify.eye_sym > 0.01 || liquify.smile > 0. || liquify.smile_3d > 0.)
            .map(|sym| sym.forward_warp_face(f_active, guard.as_deref(), fscale_x, fscale_y));
        let smile = SmileField::take(
            warped_face.as_ref().unwrap_or(f_active),
            &mut remaining,
            analysis,
            idx,
        );
        let eye_after_symmetry = warped_face.as_ref().filter(|_| liquify.eye_sym > 0.01);
        let (eye_sym_tables, organ_tables) = if let Some(warped_face) = eye_after_symmetry {
            let es_tables = face::build_eye_symmetry_geometry_tables(
                warped_face,
                liquify,
                sw,
                sh,
                eye_sym_stats,
            );
            remaining.eye_sym = 0.0;
            let org_tables = if remaining.organ_active() {
                face::build_organ_geometry_tables_with_eye_sym(f_active, &remaining, sw, sh, None, eye_centers)
            } else {
                Vec::new()
            };
            (es_tables, org_tables)
        } else if remaining.organ_active() {
            (
                Vec::new(),
                face::build_organ_geometry_tables_with_eye_sym(f_active, &remaining, sw, sh, eye_sym_stats, eye_centers),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let organ_bounds = if let Some(fr) = &frame {
            let r = fr.bw.max(fr.fh) * 1.15;
            [
                fr.face_center[0] - r,
                fr.face_center[1] - r,
                fr.face_center[0] + r,
                fr.face_center[1] + r,
            ]
        } else {
            [0.0, 0.0, sw_f, sh_f]
        };
        if has_smooth_flow
            || small_face.is_some()
            || smile.is_some()
            || cranial.is_some()
            || hair_volume.is_some()
            || crown.is_some()
            || uv_mesh.is_some()
            || contour.is_some()
            || chin_width.is_some()
            || forehead.is_some()
            || brow_mesh.is_some()
            || mouth_mesh.is_some()
            || nose_mesh.is_some()
            || eye_mesh.is_some()
            || tps_sym.is_some()
            || !eye_sym_tables.is_empty()
            || !organ_tables.is_empty()
        {
            face_entries.push(ActiveFaceEntry {
                small_face,
                smile,
                cranial,
                hair_volume,
                crown,
                uv_mesh,
                contour,
                chin_width,
                forehead,
                brow_mesh,
                mouth_mesh,
                nose_mesh,
                eye_mesh,
                tps_sym,
                eye_sym_tables,
                organ_tables,
                organ_bounds,
            });
        }
    }

    trace_prepare(&mut trace, "face.fields");
    if face_entries.is_empty() {
        return (DenseWarpField::identity(sw, sh), [1.0, 1.0, 0.0, 0.0]);
    }

    // Exact conservative union bounding box of all active face layers in source pixels.
    // Outside this box no layer can displace `(gx, gy)`, so displacement is identically `(0.0, 0.0)`.
    let mut ux0 = sw_f;
    let mut uy0 = sh_f;
    let mut ux1 = 0.0f32;
    let mut uy1 = 0.0f32;
    let mut extend_box = |b: [f32; 4]| {
        if b[0] <= b[2] && b[1] <= b[3] {
            ux0 = ux0.min(b[0]);
            uy0 = uy0.min(b[1]);
            ux1 = ux1.max(b[2]);
            uy1 = uy1.max(b[3]);
        }
    };
    for bounds in fluency.bounds() {
        extend_box(bounds);
    }
    for fe in &face_entries {
        if let Some(sf) = &fe.small_face {
            extend_box(sf.bounds());
        }
        if let Some(smile) = &fe.smile {
            extend_box(smile.bounds());
        }
        if let Some(cr) = &fe.cranial {
            extend_box(cr.bounds());
        }
        if let Some(hv) = &fe.hair_volume {
            extend_box(hv.bounds());
        }
        if let Some(cm) = &fe.crown {
            extend_box(cm.bounds());
        }
        if let Some(uvm) = &fe.uv_mesh {
            extend_box(uvm.bounds());
        }
        if let Some(width) = &fe.chin_width {
            extend_box(width.bounds());
        }
        if let Some(cf) = &fe.contour {
            extend_box(cf.bounds());
        }
        if let Some(fh) = &fe.forehead {
            extend_box(fh.bounds());
        }
        if let Some(brow) = &fe.brow_mesh {
            extend_box(brow.bounds());
        }
        if let Some(mouth) = &fe.mouth_mesh {
            extend_box(mouth.bounds());
        }
        if let Some(eyes) = &fe.eye_mesh {
            extend_box(eyes.bounds());
        }
        if let Some(nose) = &fe.nose_mesh {
            extend_box(nose.bounds());
        }
        if let Some(sym) = &fe.tps_sym {
            extend_box(sym.bounds());
        }
        if !fe.eye_sym_tables.is_empty() || !fe.organ_tables.is_empty() {
            extend_box(fe.organ_bounds);
        }
    }
    if ux0 > ux1 || uy0 > uy1 {
        return (DenseWarpField::identity(sw, sh), [1.0, 1.0, 0.0, 0.0]);
    }
    let gx0 = (((ux0 + 0.5) * fscale_x - 0.5).floor() as isize - 1).clamp(0, fw as isize - 1) as usize;
    let gy0 = (((uy0 + 0.5) * fscale_y - 0.5).floor() as isize - 1).clamp(0, fh as isize - 1) as usize;
    let gx1 = (((ux1 + 0.5) * fscale_x - 0.5).ceil() as isize + 1).clamp(0, fw as isize - 1) as usize;
    let gy1 = (((uy1 + 0.5) * fscale_y - 0.5).ceil() as isize + 1).clamp(0, fh as isize - 1) as usize;

    let min_ext = sw_f.min(sh_f);
    let border_band = (min_ext * 0.015).min(16.0).max(1.0);
    let max_move = (min_ext * 0.12).max(2.0);

    let mut xy = vec![0.0f32; fw * fh * 2];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let active_rows = gy1 - gy0 + 1;
    let rows_per_chunk = active_rows.div_ceil(n_threads).max(1);

    // Width is an independent contribution. Its moving contacts must not
    // switch off the constraints of e.g. a chin tuck in a mixed edit.
    let has_width = face_entries.iter().any(|fe| fe.chin_width.is_some());
    let mut protected = *liquify;
    if has_width {
        protected.shouxiaba = 0.0;
    }
    let width_only = has_width && !protected.contour_active() && !protected.organ_active();
    // Hold FaceLift's already tapered occluder cores through both relaxation passes.
    // Other macro contours have no equivalent pre-taper and retain their own policy.
    let slim_only = {
        let mut rest = protected;
        rest.face_slim = 0.0;
        rest.face_slim_left = 0.0;
        rest.face_slim_right = 0.0;
        !rest.contour_active() && !rest.organ_active()
    };
    let macro_contour_active = liquify.face_slim != 0.0
        || liquify.face_slim_left != 0.0
        || liquify.face_slim_right != 0.0
        || liquify.v_face != 0.0
        || liquify.v_face_left != 0.0
        || liquify.v_face_right != 0.0
        || liquify.quangu != 0.0
        || liquify.quangu_left != 0.0
        || liquify.quangu_right != 0.0
        || liquify.hegu != 0.0
        || liquify.hegu_left != 0.0
        || liquify.hegu_right != 0.0
        || liquify.face_width != 0.0
        || liquify.face_width_left != 0.0
        || liquify.face_width_right != 0.0;
    let pin_mask = if width_only {
        None
    } else if slim_only {
        guard.as_deref().map(SemanticWarpGuard::face_slim_pin_mask)
    } else if macro_contour_active {
        None
    } else {
        guard.as_deref().and_then(SemanticWarpGuard::hand_pin_mask)
    };
    // In a nose-only edit the inner eyes, lips and jaw must remain fixed
    // through relaxation. Mixed edits can intentionally move those regions.
    let mut nose_pins = None;
    if face_entries.iter().any(|fe| fe.nose_mesh.is_some()) && NoseField::exclusive(protected) {
        let mut pins = pin_mask.map_or_else(|| vec![0; fw * fh], <[u8]>::to_vec);
        for nose in face_entries.iter().filter_map(|fe| fe.nose_mesh.as_ref()) {
            nose.pin_samples(&mut pins, fw, fh);
        }
        nose_pins = Some(pins);
    }
    let pin_mask = nose_pins.as_deref().or(pin_mask);

    use rayon::prelude::*;
    let face_entries_ref = &face_entries;
    let guard_ref = guard.as_deref();
    xy[gy0 * fw * 2..(gy1 + 1) * fw * 2]
        .par_chunks_mut(rows_per_chunk * fw * 2)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let y_start = gy0 + chunk_idx * rows_per_chunk;
            let chunk_rows = chunk.len() / (fw * 2);
            for local_y in 0..chunk_rows {
                let y = y_start + local_y;
                let gy = source_pixel_center(y, sh, field_h);
                let edge_y = gy.min(sh_f - 1.0 - gy);
                let row_off = local_y * fw * 2;
                for x in gx0..=gx1 {
                    let gx = source_pixel_center(x, sw, field_w);
                    let pinned = pin_mask.is_some_and(|pin| pin[y * fw + x] != 0);
                    if pinned && !has_width {
                        continue; // untouched cells retain the initial zero displacement
                    }
                    // Each layer samples at the previous layer's displaced coordinates.
                    let mut px = gx;
                    let mut py = gy;
                    for fe in face_entries_ref {
                        if pinned {
                            if let (Some(width), Some(g)) = (&fe.chin_width, guard_ref) {
                                let [dx, dy] = width.eval([px, py], g);
                                px += dx;
                                py += dy;
                            }
                            continue;
                        }
                        // Layer 2.5: 125-vertex mesh (legacy `face_small` and signed 3D pose cells)
                        if let Some(sf) = &fe.small_face {
                            let (sdx, sdy) = sf.eval(px, py, fscale_x, fscale_y);
                            px += sdx;
                            py += sdy;
                        }
                        // Inverse lookup order is pose, expression, then symmetry.
                        if let Some(smile) = &fe.smile {
                            [px, py] = smile.eval(px, py, guard_ref, fscale_x, fscale_y);
                        }
                        // Layer 2.7: Semantic 27-ray Cranial Arch & Dome (`hairline`, `hair_crown`)
                        if let Some(cr) = &fe.cranial {
                            let g_fx = (px + 0.5) * fscale_x - 0.5;
                            let g_fy = (py + 0.5) * fscale_y - 0.5;
                            let (crx, cry) =
                                cr.eval(px, py, guard_ref, g_fx, g_fy, fscale_x, fscale_y);
                            px += crx;
                            py += cry;
                        }
                        // Layer 2.75: Landmark-driven 5-ring dynamic Delaunay hair-volume mesh
                        // (`hair_volume`, `hair_volume_left`, `hair_volume_right`); evaluated before
                        // Layer 2.8 in backward order so forward composition is crown -> volume.
                        if let Some(hv) = &fe.hair_volume {
                            let b = hv.bounds();
                            if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                let (hdx, hdy) = hv.eval(px, py, guard_ref, fscale_x, fscale_y);
                                px += hdx;
                                py += hdy;
                            }
                        }
                        // Layer 2.8: Landmark-driven radial crown mesh (`hair_crown`, `hair_crown_top`)
                        if let Some(cm) = &fe.crown {
                            let b = cm.bounds();
                            if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                let (cdx, cdy) = cm.eval(px, py, guard_ref, fscale_x, fscale_y);
                                px += cdx;
                                py += cdy;
                            }
                        }
                        // Layer 2.9: Canonical 526-vertex UV-Atlas Mesh (`v_face`, `short_face`, `chin_tuck`, `philtrum`, `mid_face`, `lower_face`, `mouth_m`)
                        if let Some(uvm) = &fe.uv_mesh {
                            let (udx, udy) = uvm.eval(px, py, fscale_x, fscale_y);
                            px += udx;
                            py += udy;
                        }
                        // Layer 3: Canonical smooth contour basis (`face_slim`, `quangu`, `hegu`, `temple`, `chin_len`, `chin_sharp`, `dianxiaba`, `shouxiaba`)
                        if let Some(cf) = &fe.contour {
                            let g_fx = (px + 0.5) * fscale_x - 0.5;
                            let g_fy = (py + 0.5) * fscale_y - 0.5;
                            let (cdx, cdy) =
                                cf.eval(px, py, guard_ref, g_fx, g_fy, fscale_x, fscale_y);
                            px += cdx;
                            py += cdy;
                        }
                        if let (Some(width), Some(g)) = (&fe.chin_width, guard_ref) {
                            let [dx, dy] = width.eval([px, py], g);
                            px += dx;
                            py += dy;
                        }
                        // F35–38 share one inverse lookup so width and height move the same vertices.
                        if let Some(fh) = &fe.forehead {
                            [px, py] = fh.eval(px, py, guard_ref, fscale_x, fscale_y);
                        }
                        // Layer 3.4: Post-symmetry eye harmonization (`eye_sym` computed on
                        // `tps_sym`-warped landmarks; backward-before-TPS == forward-after-TPS).
                        if !fe.eye_sym_tables.is_empty() {
                            let b = fe.organ_bounds;
                            if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                let (odx, ody) = eval_mode_b_tables(
                                    &fe.eye_sym_tables,
                                    px,
                                    py,
                                    sw_f,
                                    sh_f,
                                    guard_ref,
                                    fscale_x,
                                    fscale_y,
                                );
                                px += odx;
                                py += ody;
                            }
                        }
                        // Layer 3.5: Regularized Thin-Plate Spline Facial Symmetry (`sym_liquify`)
                        if let Some(sym) = &fe.tps_sym {
                            let g_fx = (px + 0.5) * fscale_x - 0.5;
                            let g_fy = (py + 0.5) * fscale_y - 0.5;
                            let (sdx, sdy) = sym.eval(px, py, guard_ref, g_fx, g_fy);
                            px += sdx;
                            py += sdy;
                        }
                        // Layer 4a: Analytic organ fine controls with semantic guard
                        if !fe.organ_tables.is_empty() {
                            let b = fe.organ_bounds;
                            if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                let (odx, ody) = eval_mode_b_tables(
                                    &fe.organ_tables,
                                    px,
                                    py,
                                    sw_f,
                                    sh_f,
                                    guard_ref,
                                    fscale_x,
                                    fscale_y,
                                );
                                px += odx;
                                py += ody;
                            }
                        }
                        // EyeRefine: invert tilt and movement after the liquid draws.
                        if let Some(eyes) = &fe.eye_mesh {
                            [px, py] = eyes.eval([px, py], true, guard_ref, fscale_x, fscale_y);
                        }
                        // F16, F15 and F14 inverse sampling precedes the earlier organ meshes.
                        if let Some(brow) = &fe.brow_mesh {
                            [px, py] = brow.eval(px, py, guard_ref, fscale_x, fscale_y);
                        }
                        if let Some(mouth) = &fe.mouth_mesh {
                            [px, py] = mouth.eval(px, py, guard_ref, fscale_x, fscale_y);
                        }
                        // F11 projects all six nose controls before one inverse lookup.
                        if let Some(nose) = &fe.nose_mesh {
                            [px, py] = nose.eval(px, py, guard_ref);
                        }
                        // F10 -> F6: whole-eye size, corners and lower lid.
                        if let Some(eyes) = &fe.eye_mesh {
                            [px, py] = eyes.eval([px, py], false, guard_ref, fscale_x, fscale_y);
                        }
                    }
                    let mut loc_dx = px - gx;
                    let mut loc_dy = py - gy;
                    // Pull back the merged fluency stage through the later edits.
                    // Add the displacement directly to preserve subpixel changes on
                    // large images, even at low slider strengths.
                    if !pinned && fluency_t > 0.0 {
                        let (sdx, sdy) = fluency.sample(px, py);
                        loc_dx += sdx;
                        loc_dy += sdy;
                    }

                    // Layer 5a: Face-only border fade and displacement cap.
                    let edge_x = gx.min(sw_f - 1.0 - gx);
                    let bt = (edge_x.min(edge_y) / border_band).clamp(0.0, 1.0);
                    let b_smooth = bt * bt * (3.0 - 2.0 * bt);
                    loc_dx *= b_smooth;
                    loc_dy *= b_smooth;
                    let mag = loc_dx.hypot(loc_dy);
                    if mag > max_move {
                        let s = max_move / mag;
                        loc_dx *= s;
                        loc_dy *= s;
                    }
                    // Preserve the positive-zero sum for bit-exact vertical displacements.
                    let total_dy = 0.0 + loc_dy;
                    let dst = row_off + x * 2;
                    chunk[dst] = if loc_dx.is_finite() { loc_dx } else { 0.0 };
                    chunk[dst + 1] = if total_dy.is_finite() { total_dy } else { 0.0 };
                }
            }
        });

    trace_prepare(&mut trace, "face.compose");
    // Layer 5b: Local Jacobian anti-fold relaxation + bilinear cell-corner convergence guard.
    let step_x = sw_f / fw as f32;
    let step_y = sh_f / fh as f32;
    enforce_jacobian_safety_in_bbox_with_pin(&mut xy, fw, fh, step_x, step_y, [gx0, gy0, gx1, gy1], pin_mask);
    enforce_corner_fold_and_convergence_guard_with_pin(&mut xy, fw, fh, step_x, step_y, pin_mask);
    trace_prepare(&mut trace, "face.jacobian");

    // Exact non-zero support bounding box of the final relaxed field (including Jacobian diffusion),
    // padded by 1 bilinear grid cell in source pixel space so boundary-clamped sampling is exact.
    let (min_gx, max_gx, min_gy, max_gy) = xy
        .par_chunks_exact(fw * 2)
        .enumerate()
        .fold(
            || (fw, 0usize, fh, 0usize),
            |mut acc, (y, row)| {
                let mut row_min = fw;
                let mut row_max = 0usize;
                for x in 0..fw {
                    let i = x * 2;
                    if row[i] != 0.0 || row[i + 1] != 0.0 {
                        if x < row_min { row_min = x; }
                        if x > row_max { row_max = x; }
                    }
                }
                if row_min <= row_max {
                    if row_min < acc.0 { acc.0 = row_min; }
                    if row_max > acc.1 { acc.1 = row_max; }
                    if y < acc.2 { acc.2 = y; }
                    if y > acc.3 { acc.3 = y; }
                }
                acc
            },
        )
        .reduce(
            || (fw, 0usize, fh, 0usize),
            |a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3)),
        );
    let active_src_bounds = if min_gx <= max_gx && min_gy <= max_gy {
        let cell_x = sw_f / fw as f32;
        let cell_y = sh_f / fh as f32;
        [
            ((min_gx as f32 - 1.5) * cell_x).max(0.0),
            ((min_gy as f32 - 1.5) * cell_y).max(0.0),
            ((max_gx as f32 + 2.5) * cell_x).min(sw_f),
            ((max_gy as f32 + 2.5) * cell_y).min(sh_f),
        ]
    } else {
        [1.0, 1.0, 0.0, 0.0]
    };

    (
        DenseWarpField {
            width: field_w,
            height: field_h,
            source_width: sw,
            source_height: sh,
            xy,
        },
        active_src_bounds,
    )
}
