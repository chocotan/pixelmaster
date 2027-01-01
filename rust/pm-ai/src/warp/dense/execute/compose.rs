//! Evaluate the inverse map in source space. Each layer samples the
//! preceding result, including when two selected faces overlap.
use super::super::{organ::eval_mode_b_tables, source_pixel_center};
use super::{
    FaceGrid, FacePins, Fluency, OrganFields, OrganTable, PreparedFace, SemanticWarpGuard,
};
use rayon::prelude::*;

pub(super) fn rasterize(
    grid: FaceGrid,
    [gx0, gy0, gx1, gy1]: [usize; 4],
    faces: &[PreparedFace],
    pins: &FacePins<'_>,
    guard: Option<&SemanticWarpGuard>,
    fluency: Option<&Fluency<'_>>,
) -> Vec<f32> {
    let [sw, sh] = grid.source;
    let [fw, fh] = grid.size;
    let [field_w, field_h] = [fw as u32, fh as u32];
    let [sw_f, sh_f] = grid.source_px();
    let sampler = Sampler { grid, guard };
    let pin_mask = pins.mask.as_deref();
    let has_width = pins.has_width;
    let min_ext = sw_f.min(sh_f);
    let border_band = (min_ext * 0.015).min(16.0).max(1.0);
    let max_move = (min_ext * 0.12).max(2.0);

    let mut xy = vec![0.0f32; fw * fh * 2];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let active_rows = gy1 - gy0 + 1;
    let rows_per_chunk = active_rows.div_ceil(n_threads).max(1);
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
                    let mut mapped = [gx, gy];
                    for face in faces {
                        mapped = sampler.map_face(face, mapped, pinned);
                    }
                    let [px, py] = mapped;
                    let mut loc_dx = px - gx;
                    let mut loc_dy = py - gy;
                    // Pull back the merged fluency stage through the later edits.
                    // Add the displacement directly to preserve subpixel changes on
                    // large images, even at low slider strengths.
                    if let Some(fluency) = fluency.filter(|_| !pinned) {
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
    xy
}

struct Sampler<'a> {
    grid: FaceGrid,
    guard: Option<&'a SemanticWarpGuard>,
}

impl Sampler<'_> {
    #[inline]
    fn map_face(&self, face: &PreparedFace, [mut px, mut py]: [f32; 2], pinned: bool) -> [f32; 2] {
        if !pinned {
            [px, py] = self.map_shape(face, [px, py]);
        }
        // The chin-width contact can translate through a hand pin, even
        // when all other contributions are held fixed.
        if let (Some(width), Some(g)) = (&face.chin_width, self.guard) {
            let [dx, dy] = width.eval([px, py], g);
            px += dx;
            py += dy;
        }
        if pinned {
            return [px, py];
        }
        let [fscale_x, fscale_y] = self.grid.scale;
        if let Some(forehead) = &face.forehead {
            [px, py] = forehead.eval(px, py, self.guard, fscale_x, fscale_y);
        }

        // Eye harmonization was fitted on post-symmetry landmarks, so
        // inverse lookup must unwind it before the TPS correction.
        let organs = &face.organs;
        [px, py] = self.map_tables(&organs.eye_sym_tables, organs.organ_bounds, [px, py]);
        if let Some(sym) = &face.tps_sym {
            let g_fx = (px + 0.5) * fscale_x - 0.5;
            let g_fy = (py + 0.5) * fscale_y - 0.5;
            let (dx, dy) = sym.eval(px, py, self.guard, g_fx, g_fy);
            px += dx;
            py += dy;
        }
        [px, py] = self.map_tables(&organs.organ_tables, organs.organ_bounds, [px, py]);
        self.map_organs(organs, [px, py])
    }

    #[inline]
    fn map_shape(&self, fe: &PreparedFace, [mut px, mut py]: [f32; 2]) -> [f32; 2] {
        let [fscale_x, fscale_y] = self.grid.scale;
        let guard_ref = self.guard;
        // Layer 2.5: 125-vertex mesh (legacy `face_small` and signed 3D pose cells)
        if let Some(sf) = &fe.small_face {
            let (sdx, sdy) = sf.eval(px, py, fscale_x, fscale_y);
            px += sdx;
            py += sdy;
        }
        // Inverse lookup order is pose, expression, then symmetry.
        if let Some(smile) = &fe.organs.smile {
            [px, py] = smile.eval(px, py, guard_ref, fscale_x, fscale_y);
        }
        // Layer 2.7: Semantic 27-ray Cranial Arch & Dome (`hairline`, `hair_crown`)
        if let Some(cr) = &fe.cranial {
            let g_fx = (px + 0.5) * fscale_x - 0.5;
            let g_fy = (py + 0.5) * fscale_y - 0.5;
            let (crx, cry) = cr.eval(px, py, guard_ref, g_fx, g_fy, fscale_x, fscale_y);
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
        // The UV atlas includes the independently guarded FaceLift contribution.
        if let Some(uvm) = &fe.uv_mesh {
            let (udx, udy) = uvm.eval(px, py, fscale_x, fscale_y);
            px += udx;
            py += udy;
        }
        // The analytic contour owns only controls left by the meshes.
        if let Some(cf) = &fe.contour {
            let g_fx = (px + 0.5) * fscale_x - 0.5;
            let g_fy = (py + 0.5) * fscale_y - 0.5;
            let (cdx, cdy) = cf.eval(px, py, guard_ref, g_fx, g_fy, fscale_x, fscale_y);
            px += cdx;
            py += cdy;
        }
        [px, py]
    }

    #[inline]
    fn map_tables(&self, tables: &[OrganTable], bounds: [f32; 4], [px, py]: [f32; 2]) -> [f32; 2] {
        if !tables.is_empty()
            && px >= bounds[0]
            && px <= bounds[2]
            && py >= bounds[1]
            && py <= bounds[3]
        {
            let [sw_f, sh_f] = self.grid.source_px();
            let [fscale_x, fscale_y] = self.grid.scale;
            let (dx, dy) =
                eval_mode_b_tables(tables, px, py, sw_f, sh_f, self.guard, fscale_x, fscale_y);
            [px + dx, py + dy]
        } else {
            [px, py]
        }
    }

    #[inline]
    fn map_organs(&self, fe: &OrganFields, [mut px, mut py]: [f32; 2]) -> [f32; 2] {
        let [fscale_x, fscale_y] = self.grid.scale;
        let guard_ref = self.guard;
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
        [px, py]
    }
}
