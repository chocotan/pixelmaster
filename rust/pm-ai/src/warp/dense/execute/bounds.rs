//! Before composition use inclusive grid indices. After relaxation report
//! the nonzero support, with a bilinear margin, in original source pixels.
use super::{FaceGrid, Fluency, PreparedFace, EMPTY_BOUNDS};
use rayon::prelude::*;

impl PreparedFace {
    /// Presence and culling must agree. A flow-only face contributes its
    /// own bounds through Fluency, independently of this list.
    pub(super) fn layer_bounds(&self) -> impl Iterator<Item = [f32; 4]> {
        let organs = &self.organs;
        let has_analytic = !self.prefix.eye_warp.is_empty()
            || !organs.organ_warp.is_empty()
            || !organs.liquid_warp.is_empty();
        [
            self.small_face.as_ref().map(|f| f.bounds()),
            self.cranial.as_ref().map(|f| f.bounds()),
            self.hair_volume.as_ref().map(|f| f.bounds()),
            self.crown.as_ref().map(|f| f.bounds()),
            self.uv_mesh.as_ref().map(|f| f.bounds()),
            self.chin_width.as_ref().map(|f| f.bounds()),
            self.contour.as_ref().map(|f| f.bounds()),
            self.forehead.as_ref().map(|f| f.bounds()),
            organs.brow_mesh.as_ref().map(|f| f.bounds()),
            organs.mouth_mesh.as_ref().map(|f| f.bounds()),
            organs.eye_mesh.as_ref().map(|f| f.bounds()),
            organs.nose_mesh.as_ref().map(|f| f.bounds()),
            self.prefix.symmetry.as_ref().map(|f| f.bounds()),
            has_analytic.then_some(organs.organ_bounds),
            self.prefix.smile.as_ref().map(|f| f.bounds()),
            self.prefix.upper_lip.as_ref().map(|f| f.bounds()),
            organs.negative_m.as_ref().map(|f| f.bounds()),
            organs.eye_refine.as_ref().map(|f| f.bounds()),
        ]
        .into_iter()
        .flatten()
    }
}

pub(super) fn active_grid(
    grid: FaceGrid,
    faces: &[PreparedFace],
    fluency: &Fluency<'_>,
) -> Option<[usize; 4]> {
    if faces.is_empty() {
        return None;
    }
    let [fw, fh] = grid.size;
    let [sw_f, sh_f] = grid.source_px();
    let [fscale_x, fscale_y] = grid.scale;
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
    for face in faces {
        for bounds in face.layer_bounds() {
            extend_box(bounds);
        }
    }
    if ux0 > ux1 || uy0 > uy1 {
        return None;
    }
    let gx0 =
        (((ux0 + 0.5) * fscale_x - 0.5).floor() as isize - 1).clamp(0, fw as isize - 1) as usize;
    let gy0 =
        (((uy0 + 0.5) * fscale_y - 0.5).floor() as isize - 1).clamp(0, fh as isize - 1) as usize;
    let gx1 =
        (((ux1 + 0.5) * fscale_x - 0.5).ceil() as isize + 1).clamp(0, fw as isize - 1) as usize;
    let gy1 =
        (((uy1 + 0.5) * fscale_y - 0.5).ceil() as isize + 1).clamp(0, fh as isize - 1) as usize;
    Some([gx0, gy0, gx1, gy1])
}

pub(super) fn source_support(grid: FaceGrid, xy: &[f32]) -> [f32; 4] {
    let [fw, fh] = grid.size;
    let [sw_f, sh_f] = grid.source_px();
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
                        if x < row_min {
                            row_min = x;
                        }
                        if x > row_max {
                            row_max = x;
                        }
                    }
                }
                if row_min <= row_max {
                    if row_min < acc.0 {
                        acc.0 = row_min;
                    }
                    if row_max > acc.1 {
                        acc.1 = row_max;
                    }
                    if y < acc.2 {
                        acc.2 = y;
                    }
                    if y > acc.3 {
                        acc.3 = y;
                    }
                }
                acc
            },
        )
        .reduce(
            || (fw, 0usize, fh, 0usize),
            |a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3)),
        );
    if min_gx <= max_gx && min_gy <= max_gy {
        let cell_x = sw_f / fw as f32;
        let cell_y = sh_f / fh as f32;
        [
            ((min_gx as f32 - 1.5) * cell_x).max(0.0),
            ((min_gy as f32 - 1.5) * cell_y).max(0.0),
            ((max_gx as f32 + 2.5) * cell_x).min(sw_f),
            ((max_gy as f32 + 2.5) * cell_y).min(sh_f),
        ]
    } else {
        EMPTY_BOUNDS
    }
}
