use super::contour::CanonicalContourField;
use super::cranial::CranialArchField;
use super::jacobian::enforce_jacobian_safety;
use super::organ::eval_mode_b_tables;
use super::small_face::SmallFaceField;
use super::symmetry::TpsSymmetryField;
use super::{face_field_dims, trace_prepare, DenseWarpField, SemanticWarpGuard};
use crate::analyzer::PhotoAnalysis;
use crate::face_flow::FaceFlowField;
use crate::warp::uv_mesh::UvMeshField;
use crate::warp::{face, FaceFrame, LiquifyParams};

// Existing Face algorithm and its border/cap/Jacobian policy remain face-only.
pub(super) fn build_face_only_dense(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> DenseWarpField {
    let sw = analysis.source_width;
    let sh = analysis.source_height;
    if sw == 0 || sh == 0 || !(liquify.contour_active() || liquify.organ_active()) {
        return DenseWarpField::identity(sw, sh);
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

    // Collect active faces, their optional neural flow fields, conformal small-face fields,
    // cranial arch/dome fields, canonical UV-atlas fields, smooth contour fields, TPS symmetry
    // fields, and local organ tables.
    struct ActiveFaceEntry<'a> {
        flow: Option<&'a FaceFlowField>,
        flow_bounds: [f32; 4],
        smooth_flow: Option<FaceFlowField>,
        smooth_bounds: [f32; 4],
        frame_bw: f32,
        small_face: Option<SmallFaceField>,
        cranial: Option<CranialArchField>,
        uv_mesh: Option<UvMeshField>,
        contour: Option<CanonicalContourField>,
        tps_sym: Option<TpsSymmetryField>,
        organ_tables: Vec<[[f32; 4]; 64]>,
        organ_bounds: [f32; 4],
    }

    let slim_l_t = ((liquify.face_slim + liquify.face_slim_left) / 100.0).clamp(-1.0, 1.35);
    let slim_r_t = ((liquify.face_slim + liquify.face_slim_right) / 100.0).clamp(-1.0, 1.35);
    let slim_active = slim_l_t.abs() > 1e-4 || slim_r_t.abs() > 1e-4;
    let fluency_t = (liquify.face_fluency / 100.0).clamp(0.0, 1.0);
    let fluency_active = fluency_t > 1e-4;

    let mut face_entries: Vec<ActiveFaceEntry> = Vec::new();
    for (idx, f) in analysis.context.faces.iter().enumerate() {
        if active_face.is_some_and(|sel| sel != idx) {
            continue;
        }
        let flow = analysis
            .face_flows
            .get(idx)
            .and_then(|opt| opt.as_ref())
            .filter(|_| slim_active);
        let flow_bounds = flow.map_or([0.0; 4], FaceFlowField::source_bounds);
        let smooth_flow = analysis
            .face_smooth_flows
            .get(idx)
            .and_then(|opt| opt.as_ref())
            .filter(|_| fluency_active)
            .map(FaceFlowField::smoothed_residual_field);
        let smooth_bounds = smooth_flow
            .as_ref()
            .map_or([0.0; 4], FaceFlowField::source_bounds);
        let frame = FaceFrame::from_face(f);
        let frame_bw = frame.as_ref().map_or(sw_f * 0.28, |fr| fr.bw);
        let small_face = frame
            .as_ref()
            .and_then(|fr| SmallFaceField::build(f, fr, liquify, guard.as_deref(), sw_f, sh_f, fw, fh));
        let cranial = frame
            .as_ref()
            .and_then(|fr| CranialArchField::build(f, fr, liquify, guard.as_deref(), sw_f, sh_f));
        let uv_mesh = frame.as_ref().and_then(|fr| {
            UvMeshField::build(f, fr, liquify, guard.as_deref(), flow.is_some(), sw_f, sh_f, fw, fh)
        });
        let slim_handled = flow.is_some() || uv_mesh.as_ref().is_some_and(|u| u.has_face_lift);
        let contour = frame.as_ref().and_then(|fr| {
            CanonicalContourField::build(
                f,
                fr,
                liquify,
                slim_handled,
                smooth_flow.is_some(),
                guard.as_deref(),
                fscale_x,
                fscale_y,
            )
        });
        let tps_sym = frame
            .as_ref()
            .and_then(|fr| TpsSymmetryField::build(f, fr, liquify));
        let organ_tables = if liquify.organ_active() {
            face::build_organ_geometry_tables(f, liquify, sw, sh)
        } else {
            Vec::new()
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
        if flow.is_some()
            || smooth_flow.is_some()
            || small_face.is_some()
            || cranial.is_some()
            || uv_mesh.is_some()
            || contour.is_some()
            || tps_sym.is_some()
            || !organ_tables.is_empty()
        {
            face_entries.push(ActiveFaceEntry {
                flow,
                flow_bounds,
                smooth_flow,
                smooth_bounds,
                frame_bw,
                small_face,
                cranial,
                uv_mesh,
                contour,
                tps_sym,
                organ_tables,
                organ_bounds,
            });
        }
    }

    trace_prepare(&mut trace, "face.fields");
    if face_entries.is_empty() {
        return DenseWarpField::identity(sw, sh);
    }

    let min_ext = sw_f.min(sh_f);
    let border_band = (min_ext * 0.015).min(16.0).max(1.0);
    let max_move = (min_ext * 0.12).max(2.0);

    let mut xy = vec![0.0f32; fw * fh * 2];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let rows_per_chunk = fh.div_ceil(n_threads).max(1);

    std::thread::scope(|scope| {
        for (chunk_idx, chunk) in xy.chunks_mut(rows_per_chunk * fw * 2).enumerate() {
            let y_start = chunk_idx * rows_per_chunk;
            let face_entries_ref = &face_entries;
            let guard_ref = guard.as_deref();
            scope.spawn(move || {
                let chunk_rows = chunk.len() / (fw * 2);
                for local_y in 0..chunk_rows {
                    let y = y_start + local_y;
                    let gy = (y as f32 + 0.5) * sh_f / fh as f32 - 0.5;
                    let edge_y = gy.min(sh_f - 1.0 - gy);
                    let row_off = local_y * fw * 2;
                    for x in 0..fw {
                        let gx = (x as f32 + 0.5) * sw_f / fw as f32 - 0.5;
                        // Each layer samples at the previous layer's displaced coordinates.
                        let mut px = gx;
                        let mut py = gy;
                        for fe in face_entries_ref {
                            // Layer 1: Neural dense optical flow (`face_slim` + left/right split)
                            if let Some(flow) = fe.flow {
                                let b = fe.flow_bounds;
                                if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                    // Combine tempered neural slimming with canonical `Grid_2005` (`AtlasSlot::FaceLift`)
                                    // so lower-jaw and chin transitions remain smooth without mid-cheek hollowing.
                                    let (mut ndx, mut ndy) = flow.sample_source_displacement(
                                        px, py, slim_l_t * 0.35, slim_r_t * 0.35, 0.0,
                                    );
                                    if (ndx != 0.0 || ndy != 0.0) && guard_ref.is_some() {
                                        let g = guard_ref.unwrap();
                                        let g_fx = (px + 0.5) * fscale_x - 0.5;
                                        let g_fy = (py + 0.5) * fscale_y - 0.5;
                                        let keep_dst = g.contour_at(g_fx, g_fy)
                                            * (1.0 - 0.85 * g.organ_lock_at(g_fx, g_fy))
                                            * (1.0 - g.solid_occ_at(g_fx, g_fy));
                                        let sfx = (px + ndx * keep_dst + 0.5) * fscale_x - 0.5;
                                        let sfy = (py + ndy * keep_dst + 0.5) * fscale_y - 0.5;
                                        let keep = keep_dst
                                            * (1.0 - 0.85 * g.organ_lock_at(sfx, sfy))
                                            * (1.0 - g.solid_occ_at(sfx, sfy));
                                        ndx *= keep;
                                        ndy *= keep;
                                    }
                                    px += ndx;
                                    py += ndy;
                                }
                            }
                            // Layer 1b: Neural smooth flow (`face_fluency`) as a bounded, Gaussian-despiked
                            // local detail residual modulated inside unobstructed confident cheek zones.
                            if let Some(sflow) = &fe.smooth_flow {
                                let b = fe.smooth_bounds;
                                if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                    let (mut sdx, mut sdy) =
                                        sflow.sample_smooth_displacement(px, py, fluency_t);
                                    let smag = sdx.hypot(sdy);
                                    if smag > 1e-4 {
                                        let max_res = (0.038 * fe.frame_bw).max(2.0);
                                        if smag > 0.25 * max_res {
                                            let bounded = max_res * (smag / max_res).tanh();
                                            let s = bounded / smag;
                                            sdx *= s;
                                            sdy *= s;
                                        }
                                        if let Some(g) = guard_ref {
                                            let g_fx = (px + 0.5) * fscale_x - 0.5;
                                            let g_fy = (py + 0.5) * fscale_y - 0.5;
                                            let keep_dst = g.cheek_zone_at(g_fx, g_fy);
                                            let sfx = (px + sdx * keep_dst + 0.5) * fscale_x - 0.5;
                                            let sfy = (py + sdy * keep_dst + 0.5) * fscale_y - 0.5;
                                            let keep_src = g.cheek_zone_at(sfx, sfy);
                                            let keep = keep_dst * keep_src;
                                            sdx *= keep;
                                            sdy *= keep;
                                        }
                                    }
                                    px += sdx;
                                    py += sdy;
                                }
                            }
                            // Layer 2.5: 125-vertex Delaunay Mesh (`face_small`, split `face_width`, and `FaceWarp3D`)
                            if let Some(sf) = &fe.small_face {
                                let (sdx, sdy) = sf.eval(px, py, fscale_x, fscale_y);
                                px += sdx;
                                py += sdy;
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
                        }

                        let mut loc_dx = px - gx;
                        let mut loc_dy = py - gy;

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
        }
    });

    trace_prepare(&mut trace, "face.compose");
    // Layer 5b: Local Jacobian anti-fold relaxation (guarantees fold-free diffeomorphism det(J) >= 0.25).
    enforce_jacobian_safety(&mut xy, fw, fh, sw_f / fw as f32, sh_f / fh as f32);
    trace_prepare(&mut trace, "face.jacobian");

    DenseWarpField {
        width: field_w,
        height: field_h,
        source_width: sw,
        source_height: sh,
        xy,
    }
}
