//! 197-vertex 3-ring structured head scaling mesh (`little_head`) built directly from
//! 194-point facial & cranial landmarks.
//!
//! Layout:
//! - `0..77`   : inner facial core (`F0..26`, `F36..44`, `F54..94`)
//! - `77..117` : Ring 0 face + forehead contour (`F109..141` + 7 forehead arch anchors)
//! - `117..157`: Ring 1 outer head/hair envelope (extruded smoothly around jaw + crown arch)
//! - `157..197`: Ring 2 outer stationary boundary ring (zero displacement)
//!
//! All inner 157 vertices scale homothetically around nasal root `C = F54` at a clean natural
//! amplitude (~8% max at `±100`), with nearest-face attenuation, frame-edge tapering, and soft
//! hand-mask feathering so nearby fingers never tear the cheek.

use anyhow::Result;

use super::masks::BodyProtectMasks;
use crate::anatomy::lm194;
use crate::analyzer::PhotoAnalysis;
use crate::warp::neck_anchors::resolve_valid_lm194;

const FOREHEAD_RING_IDX: [usize; 7] = [144, 147, 150, 153, 156, 159, 162];
/// Crown arch anchors ordered right -> top -> left to match `FOREHEAD_RING_IDX`.
const CROWN_RING_IDX: [usize; 7] = [187, 184, 181, 177, 173, 170, 167];
const BIN_DIM: usize = 24;

#[derive(Clone, Copy)]
struct HeadTri {
    a: [f32; 2],
    v0: [f32; 2],
    v1: [f32; 2],
    inv_denom: f32,
    sa: [f32; 2],
    sv0: [f32; 2],
    sv1: [f32; 2],
}

struct SingleHeadMesh {
    bounds: [f32; 4],
    origin: [f32; 2],
    inv_cell: [f32; 2],
    tris: Vec<HeadTri>,
    bin_offsets: Vec<u32>,
    bin_items: Vec<u16>,
    /// Number of diffeomorphic composition substeps (`1` when clear of frame border & hands).
    substeps: u8,
}

pub(crate) struct StructuredHeadPass {
    sw: f32,
    sh: f32,
    heads: Vec<SingleHeadMesh>,
}

impl StructuredHeadPass {
    pub(crate) fn build(
        analysis: &PhotoAnalysis,
        raw_strength: f32,
        active_face: Option<usize>,
        masks: &BodyProtectMasks,
        mut forward: impl FnMut([f32; 2]) -> Result<Option<[f32; 2]>>,
    ) -> Result<(Option<Self>, bool, &'static str)> {
        let sw = analysis.source_width.max(1) as f32;
        let sh = analysis.source_height.max(1) as f32;

        // Resolve all valid 194-pt faces first so multi-face proximity attenuation is accurate.
        let mut resolved: Vec<(usize, [[f32; 2]; lm194::TOTAL], [f32; 2], f32)> = Vec::new();
        for (fi, face) in analysis.context.faces.iter().enumerate() {
            let Some(mut lm) = resolve_valid_lm194(face, sw, sh) else {
                continue;
            };
            let mut ok = true;
            for pt in &mut lm {
                match forward(*pt)? {
                    Some(mapped) if mapped[0].is_finite() && mapped[1].is_finite() => *pt = mapped,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for &p in &lm[lm194::OUTER_CONTOUR] {
                min_x = min_x.min(p[0]);
                min_y = min_y.min(p[1]);
                max_x = max_x.max(p[0]);
                max_y = max_y.max(p[1]);
            }
            let size_norm = ((max_x - min_x) / sw).max((max_y - min_y) / sh);
            if size_norm <= 1e-4 {
                continue;
            }
            let center_norm = [0.5 * (min_x + max_x) / sw, 0.5 * (min_y + max_y) / sh];
            resolved.push((fi, lm, center_norm, size_norm));
        }

        let selected: Vec<usize> = resolved
            .iter()
            .enumerate()
            .filter(|(_, (fi, _, _, _))| active_face.is_none_or(|af| af == *fi))
            .map(|(idx, _)| idx)
            .collect();

        if selected.is_empty() {
            return Ok((None, false, "requires valid Face106/194 landmarks"));
        }

        let s_raw = (raw_strength / 100.0).clamp(-1.0, 1.0);
        if s_raw.abs() < 1e-4 {
            return Ok((None, true, "available from 194-pt structured head mesh"));
        }

        let mut heads = Vec::with_capacity(selected.len());
        for &idx in &selected {
            let (_, lm, c_norm, s_i) = &resolved[idx];

            // Nearest-neighbor face attenuation keeps adjacent portraits from colliding.
            let mut neighbor_atten = 1.0_f32;
            for (j, (_, _, c_other, s_j)) in resolved.iter().enumerate() {
                if j == idx {
                    continue;
                }
                let d = (c_norm[0] - c_other[0]).hypot(c_norm[1] - c_other[1]);
                let denom = (*s_i + *s_j).max(1e-4);
                neighbor_atten = neighbor_atten.min((d / denom).clamp(0.15, 1.0));
            }

            // Reference amplitude: s = 0.8 * (raw/100), scale_k = 0.1 * s * sat(0.8 + 0.5*Cy).
            // Max shrink/enlarge is ~7.5%-8.0% — natural head proportion refinement, zero pinhead.
            let c = lm[54]; // Nasal root anchor
            let cy_norm = (c[1] / sh).clamp(0.0, 1.0);
            let y_factor = (0.8 + 0.5 * cy_norm).clamp(0.0, 1.0);
            // Gentle attenuation for extreme close-ups where head fills >55% of frame.
            let large_head_atten = if *s_i > 0.55 {
                (1.0 - (*s_i - 0.55) * 0.8).clamp(0.55, 1.0)
            } else {
                1.0
            };
            let scale_k = (0.10 * 0.80 * s_raw * y_factor * neighbor_atten * large_head_atten)
                .clamp(-0.095, 0.095);

            if let Some(mesh) = build_single_head_mesh(lm, c, scale_k, sw, sh, masks) {
                heads.push(mesh);
            }
        }

        if heads.is_empty() {
            return Ok((None, false, "degenerate 194-pt head mesh geometry"));
        }
        Ok((
            Some(Self { sw, sh, heads }),
            true,
            "197-vertex 3-ring structured head mesh",
        ))
    }

    /// Evaluate backward map `dst -> src` in 0-based source pixel centers.
    pub(crate) fn inverse(&self, dst: [f32; 2], masks: &BodyProtectMasks) -> [f32; 2] {
        let mut p = dst;
        for head in &self.heads {
            if !head.in_bounds(p) {
                continue;
            }
            if head.substeps <= 1 {
                if let Some(src) = head.sample_inverse(p) {
                    p = src;
                }
                continue;
            }
            for _ in 0..head.substeps {
                let Some(src) = head.sample_inverse(p) else {
                    break;
                };
                let dx = src[0] - p[0];
                let dy = src[1] - p[1];
                if dx.abs() <= 1e-6 && dy.abs() <= 1e-6 {
                    break;
                }
                // Evaluate border taper at `p` (not `src`) inside the multi-step diffeomorphic
                // composition so crowns near the frame edge and fingers near the cheek stay
                // strictly fold-free while preserving exact interior homothety.
                let edge = border_taper(p[0], p[1], self.sw, self.sh);
                let hand_keep = 1.0 - 0.82 * masks.hand_at(p[0], p[1]);
                let w = edge * hand_keep;
                if w <= 1e-6 {
                    break;
                }
                p = [p[0] + dx * w, p[1] + dy * w];
            }
        }
        p
    }

    /// Damped fixed-point forward inversion for forwarding landmarks/keypoints through the head pass.
    pub(crate) fn forward(&self, src: [f32; 2], masks: &BodyProtectMasks) -> [f32; 2] {
        let mut dst = src;
        let mut best_dst = dst;
        let mut best_err = f32::INFINITY;
        for _ in 0..12 {
            let mapped = self.inverse(dst, masks);
            let err_x = mapped[0] - src[0];
            let err_y = mapped[1] - src[1];
            let err = err_x.hypot(err_y);
            if err < best_err {
                best_err = err;
                best_dst = dst;
            }
            if err < 1e-3 {
                return dst;
            }
            let damp = if err > best_err * 1.05 { 0.5 } else { 0.9 };
            dst[0] -= err_x * damp;
            dst[1] -= err_y * damp;
        }
        best_dst
    }
}

fn build_single_head_mesh(
    lm: &[[f32; 2]; lm194::TOTAL],
    center: [f32; 2],
    scale_k: f32,
    sw: f32,
    sh: f32,
    masks: &BodyProtectMasks,
) -> Option<SingleHeadMesh> {
    let f_top = lm[lm194::FOREHEAD_TOP];
    let f_chin = lm[lm194::CHIN_TIP];
    let face_h = (f_top[0] - f_chin[0]).hypot(f_top[1] - f_chin[1]);
    if !face_h.is_finite() || face_h < 6.0 {
        return None;
    }
    let base_dist = 0.10 * face_h;
    let ring_center = [0.5 * (f_top[0] + f_chin[0]), 0.5 * (f_top[1] + f_chin[1])];

    // Assemble 197 source vertices:
    // 0..77: inner landmarks, 77..117: Ring 0 (40), 117..157: Ring 1 (40), 157..197: Ring 2 (40).
    let mut src = [[0.0_f32; 2]; 197];
    let mut k = 0usize;
    for i in 0..=26 {
        src[k] = lm[i];
        k += 1;
    }
    for i in 36..=44 {
        src[k] = lm[i];
        k += 1;
    }
    for i in 54..=94 {
        src[k] = lm[i];
        k += 1;
    }
    debug_assert_eq!(k, 77);

    // Ring 0 (40 pts): 33 jaw contour + 7 forehead arch points.
    for j in 0..33 {
        src[77 + j] = lm[109 + j];
    }
    for (j, &idx) in FOREHEAD_RING_IDX.iter().enumerate() {
        src[77 + 33 + j] = lm[idx];
    }

    // Ring 1 (middle, moving) & Ring 2 (outer, fixed).
    for j in 0..40 {
        let p0 = src[77 + j];
        let mut vx = p0[0] - ring_center[0];
        let mut vy = p0[1] - ring_center[1];
        let vlen = vx.hypot(vy).max(1e-4);
        vx /= vlen;
        vy /= vlen;

        if j < 33 {
            // Smooth chin attenuation so Ring 2 stays cleanly in upper neck rather than pulling deep chest.
            let chin_dist = ((j as f32 - 16.0).abs() / 16.0).clamp(0.0, 1.0);
            let jaw_r1 = 1.05 + 0.35 * chin_dist; // 1.05 at chin, 1.40 at temples
            let jaw_r2 = 2.80 + 0.60 * chin_dist; // 2.80 at chin, 3.40 at temples
            src[117 + j] = [p0[0] + vx * (jaw_r1 * base_dist), p0[1] + vy * (jaw_r1 * base_dist)];
            src[157 + j] = [p0[0] + vx * (jaw_r2 * base_dist), p0[1] + vy * (jaw_r2 * base_dist)];
        } else {
            // Top 7 points follow actual cranial crown arch so hair volume scales cleanly with the skull.
            let crown = lm[CROWN_RING_IDX[j - 33]];
            let mut cx = crown[0] - ring_center[0];
            let mut cy = crown[1] - ring_center[1];
            let clen = cx.hypot(cy).max(1e-4);
            cx /= clen;
            cy /= clen;
            src[117 + j] = [
                crown[0] + cx * (0.70 * base_dist),
                crown[1] + cy * (0.70 * base_dist),
            ];
            src[157 + j] = [
                crown[0] + cx * (2.80 * base_dist),
                crown[1] + cy * (2.80 * base_dist),
            ];
        }
    }

    // Ensure Ring 1 and Ring 2 radial ordering is strictly expanding around ring_center
    // even on unusual tilted/profile crown predictions.
    for j in 0..40 {
        let p0 = src[77 + j];
        let d0 = (p0[0] - ring_center[0]).hypot(p0[1] - ring_center[1]);
        let d1 = (src[117 + j][0] - ring_center[0]).hypot(src[117 + j][1] - ring_center[1]);
        let d2 = (src[157 + j][0] - ring_center[0]).hypot(src[157 + j][1] - ring_center[1]);
        let min_gap = 0.65 * base_dist;
        if d1 < d0 + min_gap {
            let ux = (p0[0] - ring_center[0]) / d0.max(1e-4);
            let uy = (p0[1] - ring_center[1]) / d0.max(1e-4);
            src[117 + j] = [
                ring_center[0] + ux * (d0 + min_gap),
                ring_center[1] + uy * (d0 + min_gap),
            ];
        }
        let d1_now = (src[117 + j][0] - ring_center[0]).hypot(src[117 + j][1] - ring_center[1]);
        if d2 < d1_now + 1.5 * base_dist {
            let ux = (src[117 + j][0] - ring_center[0]) / d1_now.max(1e-4);
            let uy = (src[117 + j][1] - ring_center[1]) / d1_now.max(1e-4);
            src[157 + j] = [
                ring_center[0] + ux * (d1_now + 1.8 * base_dist),
                ring_center[1] + uy * (d1_now + 1.8 * base_dist),
            ];
        }
    }

    // Determine conservative outer mesh bounds and peak backward displacement so we only use
    // multi-step diffeomorphic composition when the head envelope touches the border taper band
    // or overlaps a detected hand mask.
    let mut outer_b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for p in &src[157..197] {
        outer_b[0] = outer_b[0].min(p[0]);
        outer_b[1] = outer_b[1].min(p[1]);
        outer_b[2] = outer_b[2].max(p[0]);
        outer_b[3] = outer_b[3].max(p[1]);
    }
    let band = (0.04 * sw.min(sh)).max(4.0);
    let touches_border = outer_b[0] < band
        || outer_b[1] < band
        || outer_b[2] > sw - band
        || outer_b[3] > sh - band;
    let has_hand = masks.has_hand_in_bounds(outer_b);
    let substeps: u8 = if !touches_border && !has_hand {
        1
    } else {
        let inv_scale = (scale_k / (1.0 - scale_k)).abs();
        let max_r1 = src[117..157]
            .iter()
            .map(|p| (p[0] - center[0]).hypot(p[1] - center[1]))
            .fold(0.0_f32, f32::max);
        let max_disp = max_r1 * inv_scale;
        let grad_border = if touches_border { 1.5 / band } else { 0.0 };
        let grad_hand = if has_hand {
            0.82 * masks.max_grad_hand_in(outer_b)
        } else {
            0.0
        };
        let lip = max_disp * (grad_border + grad_hand);
        (lip / 0.40).ceil().clamp(2.0, 10.0) as u8
    };

    // Per-substep homothety factor: composing `substeps` times reproduces the EXACT uniform
    // homothety `(1 - scale_step)^K = (1 - scale_k)` everywhere inside the unprotected interior.
    let scale_step = if substeps <= 1 {
        scale_k
    } else {
        1.0 - (1.0 - scale_k).powf(1.0 / substeps as f32)
    };

    // Destination vertices: pure homothety around nasal root C = F54 for i < 157;
    // outer ring 157..197 remains strictly stationary.
    let mut dst = src;
    for i in 0..157 {
        dst[i] = [
            src[i][0] - (src[i][0] - center[0]) * scale_step,
            src[i][1] - (src[i][1] - center[1]) * scale_step,
        ];
    }

    // Build structured topology:
    // 1) Ring 0 -> Ring 1: 40 quads = 80 triangles
    // 2) Ring 1 -> Ring 2: 40 quads = 80 triangles
    // 3) Interior inside Ring 0: fan from nasal root (vertex idx 36 = F54) to all 40 Ring 0 edges!
    //    Because all vertices 0..157 undergo exact uniform homothety around C = F54, any linear
    //    interpolation across Ring 0 interior produces the EXACT same affine homothety everywhere
    //    inside the face with zero interior seam or fold!
    let mut tris_idx: Vec<[usize; 3]> = Vec::with_capacity(200);
    let center_vtx = 36usize; // index of F54 in src[0..77]
    for j in 0..40 {
        let jn = (j + 1) % 40;
        let r0a = 77 + j;
        let r0b = 77 + jn;
        let r1a = 117 + j;
        let r1b = 117 + jn;
        let r2a = 157 + j;
        let r2b = 157 + jn;
        // Interior fan inside Ring 0
        tris_idx.push([center_vtx, r0a, r0b]);
        // Ring 0 -> Ring 1 quad
        tris_idx.push([r0a, r1a, r1b]);
        tris_idx.push([r0a, r1b, r0b]);
        // Ring 1 -> Ring 2 quad
        tris_idx.push([r1a, r2a, r2b]);
        tris_idx.push([r1a, r2b, r1b]);
    }

    // Precompute spatial index over destination triangles.
    let mut b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let mut pre = Vec::with_capacity(tris_idx.len());
    let mut bboxes = Vec::with_capacity(tris_idx.len());
    for [i0, i1, i2] in tris_idx {
        let [a, p1, p2] = [dst[i0], dst[i1], dst[i2]];
        let v0 = [p1[0] - a[0], p1[1] - a[1]];
        let v1 = [p2[0] - a[0], p2[1] - a[1]];
        let denom = v0[0] * v1[1] - v1[0] * v0[1];
        if !denom.is_finite() || denom.abs() < 1e-4 {
            continue;
        }
        let [sa, sb, sc] = [src[i0], src[i1], src[i2]];
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        for p in [a, p1, p2] {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[1]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[1]);
        }
        pre.push(HeadTri {
            a,
            v0,
            v1,
            inv_denom: 1.0 / denom,
            sa,
            sv0: [sb[0] - sa[0], sb[1] - sa[1]],
            sv1: [sc[0] - sa[0], sc[1] - sa[1]],
        });
        bboxes.push((lo, hi));
    }
    if pre.is_empty() || !b[0].is_finite() {
        return None;
    }

    let bounds = [b[0] - 2.0, b[1] - 2.0, b[2] + 2.0, b[3] + 2.0];
    let cell_w = (bounds[2] - bounds[0]).max(1.0) / BIN_DIM as f32;
    let cell_h = (bounds[3] - bounds[1]).max(1.0) / BIN_DIM as f32;
    let inv_cell = [1.0 / cell_w, 1.0 / cell_h];
    let mut counts = vec![0u32; BIN_DIM * BIN_DIM];
    let mut ranges = Vec::with_capacity(bboxes.len());
    for &(lo, hi) in &bboxes {
        let bx0 = (((lo[0] - bounds[0]) * inv_cell[0]).floor() as isize).clamp(0, BIN_DIM as isize - 1)
            as usize;
        let by0 = (((lo[1] - bounds[1]) * inv_cell[1]).floor() as isize).clamp(0, BIN_DIM as isize - 1)
            as usize;
        let bx1 = (((hi[0] - bounds[0]) * inv_cell[0]).floor() as isize).clamp(0, BIN_DIM as isize - 1)
            as usize;
        let by1 = (((hi[1] - bounds[1]) * inv_cell[1]).floor() as isize).clamp(0, BIN_DIM as isize - 1)
            as usize;
        ranges.push((bx0, by0, bx1, by1));
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                counts[by * BIN_DIM + bx] += 1;
            }
        }
    }
    let mut bin_offsets = vec![0u32; BIN_DIM * BIN_DIM + 1];
    for i in 0..BIN_DIM * BIN_DIM {
        bin_offsets[i + 1] = bin_offsets[i] + counts[i];
    }
    let mut bin_items = vec![0u16; bin_offsets[BIN_DIM * BIN_DIM] as usize];
    let mut cursor = bin_offsets[..BIN_DIM * BIN_DIM].to_vec();
    for (ti, &(bx0, by0, bx1, by1)) in ranges.iter().enumerate() {
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                let bi = by * BIN_DIM + bx;
                bin_items[cursor[bi] as usize] = ti as u16;
                cursor[bi] += 1;
            }
        }
    }

    Some(SingleHeadMesh {
        bounds,
        origin: [bounds[0], bounds[1]],
        inv_cell,
        tris: pre,
        bin_offsets,
        bin_items,
        substeps,
    })
}

impl SingleHeadMesh {
    #[inline]
    fn in_bounds(&self, p: [f32; 2]) -> bool {
        p[0] >= self.bounds[0]
            && p[0] <= self.bounds[2]
            && p[1] >= self.bounds[1]
            && p[1] <= self.bounds[3]
    }

    #[inline]
    fn sample_inverse(&self, p: [f32; 2]) -> Option<[f32; 2]> {
        if !self.in_bounds(p) {
            return None;
        }
        let bx = (((p[0] - self.origin[0]) * self.inv_cell[0]).floor() as isize)
            .clamp(0, BIN_DIM as isize - 1) as usize;
        let by = (((p[1] - self.origin[1]) * self.inv_cell[1]).floor() as isize)
            .clamp(0, BIN_DIM as isize - 1) as usize;
        let bi = by * BIN_DIM + bx;
        let start = self.bin_offsets[bi] as usize;
        let end = self.bin_offsets[bi + 1] as usize;
        for &ti in &self.bin_items[start..end] {
            let tri = &self.tris[ti as usize];
            let px = p[0] - tri.a[0];
            let py = p[1] - tri.a[1];
            let u = (px * tri.v1[1] - tri.v1[0] * py) * tri.inv_denom;
            if u < -1e-4 {
                continue;
            }
            let v = (tri.v0[0] * py - px * tri.v0[1]) * tri.inv_denom;
            if v < -1e-4 || u + v > 1.0 + 1e-4 {
                continue;
            }
            return Some([
                tri.sa[0] + u * tri.sv0[0] + v * tri.sv1[0],
                tri.sa[1] + u * tri.sv0[1] + v * tri.sv1[1],
            ]);
        }
        None
    }
}

#[inline]
fn border_taper(x: f32, y: f32, sw: f32, sh: f32) -> f32 {
    let band = (0.04 * sw.min(sh)).max(4.0);
    let d = x.min(sw - x).min(y).min(sh - y).max(0.0);
    let t = (d / band).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
