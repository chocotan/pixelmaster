//! Relative UV displacement grid computation and CPU bilinear RGBA8 warping.

use super::mapper::OutputToSourceMapper;
use crate::masks::constants::{
    DRAG_FIELD_EDGE_MAX, DRAG_FIELD_EDGE_MIN, DRAG_GRID_EDGE_MAX, DRAG_GRID_EDGE_MIN,
    SUBCELL_IDENTICAL_SRC_EPS, SUBCELL_PROBE_LATTICE, SUBCELL_UNDERSAMPLE_MAX_PX,
    ZERO_REL_DISP_EPS,
};
use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;
use rayon::prelude::*;

#[inline]
fn clamp_grid_dims(grid_w: u32, grid_h: u32) -> (usize, usize) {
    (
        grid_w.clamp(DRAG_GRID_EDGE_MIN, DRAG_GRID_EDGE_MAX) as usize,
        grid_h.clamp(DRAG_GRID_EDGE_MIN, DRAG_GRID_EDGE_MAX) as usize,
    )
}

fn fill_relative_grid_nodes(
    out: &mut [f32],
    gw: usize,
    gh: usize,
    base: &OutputToSourceMapper,
    live: &OutputToSourceMapper,
    outside_err: &'static str,
    invert_err_prefix: &'static str,
) -> Result<()> {
    out.par_chunks_exact_mut(gw * 2)
        .enumerate()
        .try_for_each(|(gy_i, row)| -> Result<()> {
            let v = (gy_i as f64 + 0.5) / gh as f64;
            for gx_i in 0..gw {
                let u = (gx_i as f64 + 0.5) / gw as f64;
                let source = live.output_to_source_boundary([u, v]);
                anyhow::ensure!(
                    base.source_is_visible(source.map(|v| v as f32)),
                    "{outside_err}"
                );
                let (bu, bv) = base
                    .source_to_output_norm(source[0] as f32, source[1] as f32)
                    .map_err(|error| anyhow::anyhow!("{invert_err_prefix}: {error}"))?;
                row[gx_i * 2] = bu - u as f32;
                row[gx_i * 2 + 1] = bv - v as f32;
            }
            Ok(())
        })
}

/// Verify outer boundary edges stay visible in base geometry when crop or lens transforms
/// are active so bilinear edge clamping never fabricates cropped-away pixels.
fn verify_outer_boundary_visibility(
    base: &OutputToSourceMapper,
    live: &OutputToSourceMapper,
    gw: usize,
    gh: usize,
) -> Result<()> {
    if base.is_dense_only() && live.is_dense_only() {
        return Ok(());
    }
    for side in 0..4 {
        let steps = if side % 2 == 0 { gw } else { gh };
        for i in 0..=steps {
            let s = i as f64 / steps as f64;
            let uv = match side {
                0 => [s, 0.0],
                1 => [1.0, s],
                2 => [s, 1.0],
                _ => [0.0, s],
            };
            let src = live.output_to_source_boundary(uv);
            anyhow::ensure!(
                base.source_is_visible(src.map(|v| v as f32)),
                "relative preview boundary requires source pixels outside base geometry"
            );
        }
    }
    Ok(())
}

/// Sub-cell narrow-feature undersampling guard (using cached `16x16` displacement extrema):
/// if all four corners of a grid cell have zero relative displacement (`< ZERO_REL_DISP_EPS`)
/// while the underlying `16x16` displacement blocks are non-zero, probe a 3x3 interior lattice
/// and reject the coarse grid only if a genuine sub-cell relative shift fell between nodes.
fn verify_subcell_sampling(
    out: &[f32],
    gw: usize,
    gh: usize,
    base: &OutputToSourceMapper,
    live: &OutputToSourceMapper,
) -> Result<()> {
    if !base.is_dense_only() || !live.is_dense_only() {
        return Ok(());
    }
    let (live_sw, live_sh) = live.source_size();
    (0..gh.saturating_sub(1))
        .into_par_iter()
        .try_for_each(|gy| -> Result<()> {
            let v0 = (gy as f32 + 0.5) / gh as f32;
            let v1 = (gy as f32 + 1.5) / gh as f32;
            for gx in 0..gw.saturating_sub(1) {
                let i00 = (gy * gw + gx) * 2;
                let i10 = i00 + 2;
                let i01 = ((gy + 1) * gw + gx) * 2;
                let i11 = i01 + 2;
                let corner_sum = out[i00].abs()
                    + out[i00 + 1].abs()
                    + out[i10].abs()
                    + out[i10 + 1].abs()
                    + out[i01].abs()
                    + out[i01 + 1].abs()
                    + out[i11].abs()
                    + out[i11 + 1].abs();
                if !(corner_sum < ZERO_REL_DISP_EPS) {
                    continue;
                }
                let u0 = (gx as f32 + 0.5) / gw as f32;
                let u1 = (gx as f32 + 1.5) / gw as f32;
                if !(live.block_max_disp(u0, v0, u1, v1) > SUBCELL_UNDERSAMPLE_MAX_PX
                    || base.block_max_disp(u0, v0, u1, v1) > SUBCELL_UNDERSAMPLE_MAX_PX)
                {
                    continue;
                }
                // Probe a 3x3 interior lattice (0.25, 0.50, 0.75) inside active-block
                // zero-corner cells to catch narrow quarter-cell peaks and propagate any
                // visibility or inverse-mapping failure to exact rendering.
                for &fy in &SUBCELL_PROBE_LATTICE {
                    let vm = v0 as f64 + (v1 - v0) as f64 * fy;
                    for &fx in &SUBCELL_PROBE_LATTICE {
                        let um = u0 as f64 + (u1 - u0) as f64 * fx;
                        let src = live.output_to_source_boundary([um, vm]);
                        // Fast exact identity check: if `live` and `base` map `(um, vm)`
                        // to the exact same source point (e.g. unchanged body warp while
                        // dragging a face slider), `base^-1(src) == (um, vm)` with zero
                        // relative shift — skip redundant Newton inversion.
                        let base_src = base.output_to_source_boundary([um, vm]);
                        if (src[0] - base_src[0]).abs() <= SUBCELL_IDENTICAL_SRC_EPS
                            && (src[1] - base_src[1]).abs() <= SUBCELL_IDENTICAL_SRC_EPS
                        {
                            continue;
                        }
                        anyhow::ensure!(
                            base.source_is_visible(src.map(|v| v as f32)),
                            "relative preview sub-cell requires source pixels outside base geometry"
                        );
                        let (bu, bv) = base
                            .source_to_output_norm(src[0] as f32, src[1] as f32)
                            .map_err(|error| {
                                anyhow::anyhow!(
                                    "relative preview sub-cell inversion failed: {error}"
                                )
                            })?;
                        let dx_px = ((bu - um as f32) * live_sw).abs();
                        let dy_px = ((bv - vm as f32) * live_sh).abs();
                        anyhow::ensure!(
                            dx_px <= SUBCELL_UNDERSAMPLE_MAX_PX
                                && dy_px <= SUBCELL_UNDERSAMPLE_MAX_PX,
                            "relative preview grid undersamples sub-cell local displacement ({dx_px:.2}, {dy_px:.2}px); exact render required"
                        );
                    }
                }
            }
            Ok(())
        })
}

// A grid over an already-rendered frame can bend a stationary strand even
// when the true field pins it. Probe nonzero cells and the outer half cells.
#[derive(Clone, Copy)]
enum GridAccuracy {
    HeadNarrow,
    FaceLift,
}

fn guarded_lift(analysis: &PhotoAnalysis, base: &AdjustParams, live: &AdjustParams) -> bool {
    [base, live]
        .into_iter()
        .any(|p| p.face_slim != 0.0 || p.face_slim_left != 0.0 || p.face_slim_right != 0.0)
        && analysis.bank().is_some()
}

fn verify_composed_grid(
    out: &[f32],
    gw: usize,
    gh: usize,
    base: &OutputToSourceMapper,
    live: &OutputToSourceMapper,
    accuracy: GridAccuracy,
) -> Result<()> {
    let (sw, sh) = live.source_size();
    let sw_u = sw as usize;
    let sh_u = sh as usize;
    if sw_u == 0 || sh_u == 0 {
        return Ok(());
    }
    let axis = |p: f64, n: usize| {
        let t = (p * n as f64 - 0.5).clamp(0.0, (n - 1) as f64);
        (t as usize, (t as usize + 1).min(n - 1), t.fract())
    };
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    // The guarded jaw has a narrower transition. Preserve the existing
    // HeadNarrow tolerance; test FaceLift against the stationary-core limit.
    let (density, limit, label) = match accuracy {
        GridAccuracy::HeadNarrow => (2, 1.0, "HeadNarrow"),
        GridAccuracy::FaceLift => (4, 0.5, "FaceLift"),
    };
    let step_x = (sw_u / (gw * density).max(1)).max(1);
    let step_y = (sh_u / (gh * density).max(1)).max(1);
    let mut ys: Vec<usize> = (0..sh_u).step_by(step_y).collect();
    if *ys.last().unwrap() != sh_u - 1 {
        ys.push(sh_u - 1);
    }
    let mut xs: Vec<usize> = (0..sw_u).step_by(step_x).collect();
    if *xs.last().unwrap() != sw_u - 1 {
        xs.push(sw_u - 1);
    }
    ys.into_par_iter().try_for_each(|y| -> Result<()> {
        let v = (y as f64 + 0.5) / sh as f64;
        let (top, bottom, ty) = axis(v, gh);
        for &x in &xs {
            let u = (x as f64 + 0.5) / sw as f64;
            let (left, right, tx) = axis(u, gw);
            let delta = [0, 1].map(|c| {
                let row = |j: usize| {
                    mix(
                        out[2 * (j * gw + left) + c] as f64,
                        out[2 * (j * gw + right) + c] as f64,
                        tx,
                    )
                };
                mix(row(top), row(bottom), ty)
            });
            let uv = [u + delta[0], v + delta[1]];
            anyhow::ensure!(
                uv.iter().all(|s| (0.0..=1.0).contains(s)),
                "{label} grid leaves base at ({x},{y}); exact render required"
            );
            let a = base.output_to_source_boundary(uv);
            let b = live.output_to_source_boundary([u, v]);
            let error = (a[0] - b[0]).hypot(a[1] - b[1]);
            anyhow::ensure!(
                error < limit,
                "{label} grid error {error}px at ({x},{y}); exact render required"
            );
        }
        Ok(())
    })
}

/// Compute a compact `grid_w x grid_h` relative UV displacement field (`[du, dv]` pairs)
/// that warps an already-rendered `base_params` preview texture directly into `live_params`
/// in WebGL2 at 120 FPS without re-running ONNX or transferring full RGBA frames.
#[cfg(test)]
pub(crate) fn compute_relative_warp_grid(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<Vec<f32>> {
    Ok(
        compute_relative_warp_grid_with_support(
            analysis,
            base_params,
            live_params,
            grid_w,
            grid_h,
        )?
        .0,
    )
}

/// Return support from the same checked, drag-resolution live build as the grid.
pub(crate) fn compute_relative_warp_grid_with_support(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<(Vec<f32>, pm_ai::warp::BodySupportReport)> {
    compute_relative_warp_grid_with_support_and_optical(
        analysis,
        base_params,
        live_params,
        None,
        None,
        grid_w,
        grid_h,
    )
}

pub(crate) fn compute_relative_warp_grid_with_support_and_optical(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    base_optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
    live_optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
    grid_w: u32,
    grid_h: u32,
) -> Result<(Vec<f32>, pm_ai::warp::BodySupportReport)> {
    let (gw, gh) = clamp_grid_dims(grid_w, grid_h);
    // Hairline, crown and volume use narrow hair/occluder boundaries. Rebuilding those guards at
    // drag resolution shifts the silhouette, including when undoing an edit.
    // Sample the settled field at the requested grid nodes in both directions.
    let surgery = base_params.face_small != 0.0 || live_params.face_small != 0.0;
    let hair_shape = |p: &AdjustParams| {
        p.hairline != 0.0
            || p.hair_crown != 0.0
            || p.hair_crown_top != 0.0
            || p.hair_volume != 0.0
            || p.hair_volume_left != 0.0
            || p.hair_volume_right != 0.0
    };
    let lift = guarded_lift(analysis, base_params, live_params);
    let drag_edge = if surgery || lift || hair_shape(base_params) || hair_shape(live_params) {
        crate::masks::constants::CACHED_WARP_FIELD_EDGE
    } else {
        (gw.max(gh) as u32).clamp(DRAG_FIELD_EDGE_MIN, DRAG_FIELD_EDGE_MAX)
    };
    let base = OutputToSourceMapper::with_max_edge(analysis, base_params, drag_edge)?
        .with_optical(base_optical);
    let live = OutputToSourceMapper::with_max_edge(analysis, live_params, drag_edge)?
        .with_optical(live_optical);
    let mut out = vec![0.0f32; gw * gh * 2];
    if base.same_transform_as(&live) {
        return Ok((out, live.body_support()));
    }
    fill_relative_grid_nodes(
        &mut out,
        gw,
        gh,
        &base,
        &live,
        "relative preview requires source pixels outside the base geometry; exact render required",
        "relative preview cannot select a unique base pixel; exact render required",
    )?;
    if lift {
        verify_outer_boundary_visibility(&base, &live, gw, gh)?;
        verify_composed_grid(&out, gw, gh, &base, &live, GridAccuracy::FaceLift)?;
    } else if surgery {
        verify_composed_grid(&out, gw, gh, &base, &live, GridAccuracy::HeadNarrow)?;
    }
    Ok((out, live.body_support()))
}

/// Relative UV displacement grid over a rendered RGBA8 base. Reuse the
/// settled mappings, including the quarter-source HeadNarrow lattice.
#[allow(dead_code)]
pub(crate) fn compute_relative_warp_grid_cached_768(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<Vec<f32>> {
    compute_relative_warp_grid_cached_768_with_optical(
        analysis,
        base_params,
        live_params,
        None,
        grid_w,
        grid_h,
    )
}

pub(crate) fn compute_relative_warp_grid_cached_768_with_optical(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
    grid_w: u32,
    grid_h: u32,
) -> Result<Vec<f32>> {
    // A single UV grid cannot reconstruct newly visible background, or
    // undo the two-source mixture already present in the cached frame.
    for params in [base_params, live_params] {
        let controls = crate::masks::liquify_params_from_adjust(params);
        let selected = (params.active_face >= 0.).then_some(params.active_face as usize);
        let regions = pm_ai::warp::dense::body_subject_regions(analysis, &controls, selected)?;
        anyhow::ensure!(
            regions.is_empty(),
            "subject reconstruction requires an exact render"
        );
    }
    if base_params.face_small != 0.0 || live_params.face_small != 0.0 {
        let (grid, _) = compute_relative_warp_grid_with_support_and_optical(
            analysis,
            base_params,
            live_params,
            optical.clone(),
            optical,
            grid_w,
            grid_h,
        )?;
        return Ok(grid);
    }
    let (gw, gh) = clamp_grid_dims(grid_w, grid_h);
    let base = OutputToSourceMapper::new(analysis, base_params)?.with_optical(optical.clone());
    let live = OutputToSourceMapper::new(analysis, live_params)?.with_optical(optical);
    let mut out = vec![0.0f32; gw * gh * 2];
    if base.same_transform_as(&live) {
        return Ok(out);
    }
    verify_outer_boundary_visibility(&base, &live, gw, gh)?;
    fill_relative_grid_nodes(
        &mut out,
        gw,
        gh,
        &base,
        &live,
        "relative preview requires source pixels outside base geometry",
        "relative preview inversion failed",
    )?;
    verify_subcell_sampling(&out, gw, gh, &base, &live)?;
    if guarded_lift(analysis, base_params, live_params) {
        verify_composed_grid(&out, gw, gh, &base, &live, GridAccuracy::FaceLift)?;
    }
    Ok(out)
}

/// Bilinearly warp an RGBA8 frame using a normalized `[du, dv]` relative displacement grid.
/// Unmoved grid cells copy bytes verbatim without interpolation.
pub(crate) fn warp_rgba8_by_relative_grid(
    src_rgba: &[u8],
    width: u32,
    height: u32,
    grid: &[f32],
    grid_w: u32,
    grid_h: u32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let gw = grid_w as usize;
    let gh = grid_h as usize;
    if w == 0 || h == 0 || src_rgba.len() != w * h * 4 || grid.len() != gw * gh * 2 {
        return src_rgba.to_vec();
    }
    let wf = w as f32;
    let hf = h as f32;
    let gwf = gw as f32;
    let ghf = gh as f32;
    let inv_w = 1.0 / wf;
    let inv_h = 1.0 / hf;
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let mut out = vec![0u8; src_rgba.len()];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let v = (y as f32 + 0.5) * inv_h;
            let gv = (v * ghf - 0.5).clamp(0.0, (gh - 1) as f32);
            let gy0 = gv.floor() as usize;
            let gy1 = (gy0 + 1).min(gh - 1);
            let ty = gv - gy0 as f32;
            let g_row0 = gy0 * gw;
            let g_row1 = gy1 * gw;
            let src_same_row = &src_rgba[y * w * 4..(y + 1) * w * 4];
            for x in 0..w {
                let u = (x as f32 + 0.5) * inv_w;
                let gu = (u * gwf - 0.5).clamp(0.0, (gw - 1) as f32);
                let gx0 = gu.floor() as usize;
                let gx1 = (gx0 + 1).min(gw - 1);
                let i00 = (g_row0 + gx0) * 2;
                let i10 = (g_row0 + gx1) * 2;
                let i01 = (g_row1 + gx0) * 2;
                let i11 = (g_row1 + gx1) * 2;
                let u00 = grid[i00];
                let v00 = grid[i00 + 1];
                let u10 = grid[i10];
                let v10 = grid[i10 + 1];
                let u01 = grid[i01];
                let v01 = grid[i01 + 1];
                let u11 = grid[i11];
                let v11 = grid[i11 + 1];
                if (u00.abs()
                    + v00.abs()
                    + u10.abs()
                    + v10.abs()
                    + u01.abs()
                    + v01.abs()
                    + u11.abs()
                    + v11.abs())
                    < ZERO_REL_DISP_EPS
                {
                    let o = x * 4;
                    dst_row[o..o + 4].copy_from_slice(&src_same_row[o..o + 4]);
                    continue;
                }
                let tx = gu - gx0 as f32;
                let du = (u00 + (u10 - u00) * tx) * (1.0 - ty) + (u01 + (u11 - u01) * tx) * ty;
                let dv = (v00 + (v10 - v00) * tx) * (1.0 - ty) + (v01 + (v11 - v01) * tx) * ty;
                let sx = ((u + du) * wf - 0.5).clamp(0.0, max_x);
                let sy = ((v + dv) * hf - 0.5).clamp(0.0, max_y);
                let sx0 = sx.floor() as usize;
                let sy0 = sy.floor() as usize;
                let sx1 = (sx0 + 1).min(w - 1);
                let sy1 = (sy0 + 1).min(h - 1);
                let fx = sx - sx0 as f32;
                let fy = sy - sy0 as f32;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let p00 = (sy0 * w + sx0) * 4;
                let p10 = (sy0 * w + sx1) * 4;
                let p01 = (sy1 * w + sx0) * 4;
                let p11 = (sy1 * w + sx1) * 4;
                let o = x * 4;
                for c in 0..4 {
                    let val = src_rgba[p00 + c] as f32 * w00
                        + src_rgba[p10 + c] as f32 * w10
                        + src_rgba[p01 + c] as f32 * w01
                        + src_rgba[p11 + c] as f32 * w11;
                    dst_row[o + c] = (val + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}
