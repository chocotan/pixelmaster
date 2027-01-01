//! 194-landmark 5-ring x 29-slot dynamic Delaunay hair-volume mesh (`hair_volume`,
//! `hair_volume_left`, and `hair_volume_right`).
//!
//! Builds a 173-vertex mesh directly from `Face::landmarks_194`:
//!   * 27 locked inner vertices (`v0..v1`, forehead arch `lm194[164..=142]`, `v25..v26`) stay fixed;
//!   * five concentric rings of 29 temple-to-temple slots (2-level left/right temple extensions +
//!     25-point crown arch `lm194[165..=189]`) grow radially away from the nasal root `lm194[54]`
//!     and expand/contract laterally from the glabella pole `lm194[190]` with zero central-apex
//!     weight so hair volume remains orthogonal to `hair_crown`;
//!   * vertex `172` anchors the nasal root `lm194[54]` inside the dynamic 2D Bowyer-Watson
//!     Delaunay triangulation (falling back to the static 279-triangle topology only on degenerate
//!     collinear inputs).
//!
//! Positive expansion and negative contraction use dedicated asymmetric ring/slot recipes and
//! compose backward in reverse order (negative pass first, then positive pass). Each pass applies
//! the 20.08% frame-edge taper, smoothly locks face-core skin/ears/eyeglasses, attenuates hats via
//! the dedicated `hat_mask`, and moderately tightens outer-ring spans over pure background.

use super::cranial_mesh_common::{
    binomial3, clamp_edge_factor, delaunay_2d_u16, face_core_keep, lerp, sub2, TriangleGridIndex,
    RINGS, RING_SCALE,
};
use super::crown_mesh::CrownClearance;
use super::{smoothstep, SemanticWarpGuard};
use crate::analyzer::PhotoAnalysis;
use crate::anatomy::lm194;
use crate::body_parser::LocalToneSemantic;
use crate::warp::LiquifyParams;
use crate::Face;
use image::{GrayImage, Luma};

const SLOTS: usize = 29;
const HALF_SLOT: usize = (SLOTS - 1) / 2;
const INNER: usize = 27;
const VERTS: usize = INNER + RINGS * SLOTS + 1;
const ROOT_VERTEX: usize = VERTS - 1;

/// Moderately compact outer-ring span over pure background to curb straight-line bending
/// while preserving smooth positive Jacobians across all head poses.
const RING_SCALE_TIGHT: [f32; RINGS] = [0.0, 0.26, 0.52, 0.80, 1.08];
/// Ring-1 attenuation ratio over pure background for positive (`0.32 -> 0.25`) and negative
/// (`-0.75 -> -0.65`) passes.
const RING1_TIGHT_POS: f32 = 0.25 / 0.32;
const RING1_TIGHT_NEG: f32 = 0.65 / 0.75;

const PARAMS_POS: [f32; RINGS] = [1.0, 0.32, 0.0, 0.0, 0.0];
const FACTORS_POS: [f32; SLOTS] = [
    0.00, 0.12, 0.20, 0.22, 0.26, 0.30, 0.28, 0.20, 0.16, 0.12, 0.06, 0.00, 0.00, 0.00, 0.00, 0.00,
    0.00, 0.00, 0.06, 0.12, 0.16, 0.20, 0.28, 0.30, 0.26, 0.22, 0.20, 0.12, 0.00,
];

const PARAMS_NEG: [f32; RINGS] = [-1.0, -0.75, 0.0, 0.0, 0.0];
const FACTORS_NEG: [f32; SLOTS] = [
    0.00, 0.07, 0.15, 0.22, 0.28, 0.28, 0.26, 0.24, 0.16, 0.08, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
    0.00, 0.00, 0.00, 0.08, 0.16, 0.24, 0.26, 0.28, 0.28, 0.22, 0.15, 0.07, 0.00,
];

/// Static 279-triangle fallback topology for the 173-vertex 5-ring x 29-slot hair-volume mesh,
/// used only if dynamic 2D Delaunay triangulation encounters degenerate collinear landmarks.
const VOLUME_FALLBACK_TRIANGLES: [[u16; 3]; 279] = [
    [143, 144, 114], [114, 144, 115], [114, 115, 85], [85, 115, 86], [85, 86, 56], [56, 86, 57],
    [56, 57, 27], [27, 57, 28], [27, 28, 0], [0, 28, 1], [54, 26, 25], [55, 26, 54],
    [83, 55, 54], [84, 55, 83], [112, 84, 83], [113, 84, 112], [142, 113, 141], [170, 142, 141],
    [171, 142, 170], [170, 140, 169], [141, 140, 170], [141, 111, 140], [112, 111, 141], [112, 82, 111],
    [83, 82, 112], [83, 53, 82], [54, 53, 83], [54, 25, 53], [25, 24, 53], [19, 18, 48],
    [49, 19, 48], [19, 49, 50], [20, 19, 50], [21, 20, 50], [21, 50, 51], [22, 21, 51],
    [52, 22, 51], [23, 22, 52], [24, 23, 52], [53, 24, 52], [53, 52, 82], [82, 52, 81],
    [82, 81, 111], [111, 81, 110], [111, 110, 140], [140, 110, 139], [140, 139, 169], [169, 139, 168],
    [168, 138, 167], [139, 138, 168], [139, 109, 138], [110, 109, 139], [110, 80, 109], [81, 80, 110],
    [81, 51, 80], [52, 51, 81], [51, 50, 80], [50, 79, 80], [50, 49, 79], [49, 78, 79],
    [49, 48, 78], [78, 48, 77], [78, 77, 107], [78, 107, 108], [79, 78, 108], [79, 108, 109],
    [80, 79, 109], [109, 108, 138], [108, 137, 138], [108, 107, 137], [107, 136, 137], [107, 106, 136],
    [107, 77, 106], [77, 76, 106], [77, 47, 76], [48, 47, 77], [48, 17, 47], [18, 17, 48],
    [47, 17, 16], [47, 16, 46], [47, 46, 76], [76, 46, 75], [76, 75, 105], [106, 76, 105],
    [106, 105, 135], [106, 135, 136], [136, 135, 165], [136, 165, 166], [137, 136, 166], [137, 166, 167],
    [138, 137, 167], [135, 164, 165], [135, 134, 164], [135, 105, 134], [105, 104, 134], [75, 104, 105],
    [75, 74, 104], [75, 45, 74], [46, 45, 75], [46, 15, 45], [46, 16, 15], [9, 38, 10],
    [9, 37, 38], [9, 36, 37], [36, 9, 8], [36, 8, 35], [36, 35, 64], [64, 65, 36],
    [64, 93, 65], [92, 93, 64], [92, 121, 93], [120, 121, 92], [120, 149, 121], [148, 149, 120],
    [144, 145, 116], [115, 144, 116], [115, 116, 87], [86, 115, 87], [86, 87, 58], [57, 86, 58],
    [57, 58, 29], [28, 57, 29], [1, 28, 29], [2, 1, 29], [2, 29, 30], [3, 2, 30],
    [3, 30, 4], [4, 30, 31], [5, 4, 31], [5, 32, 6], [31, 32, 5], [31, 60, 32],
    [59, 60, 31], [59, 88, 60], [87, 88, 59], [87, 116, 88], [116, 117, 88], [116, 145, 117],
    [145, 146, 117], [117, 146, 118], [117, 118, 89], [88, 117, 89], [88, 89, 60], [60, 89, 61],
    [60, 61, 32], [32, 61, 33], [6, 32, 33], [7, 6, 33], [6, 7, 8], [8, 7, 35],
    [35, 7, 34], [34, 63, 35], [62, 63, 34], [62, 91, 63], [90, 91, 62], [90, 119, 91],
    [118, 119, 90], [118, 147, 119], [146, 147, 118], [147, 148, 119], [119, 148, 120], [119, 120, 91],
    [91, 120, 92], [91, 92, 63], [63, 92, 64], [35, 63, 64], [89, 118, 90], [89, 90, 61],
    [61, 90, 62], [33, 61, 62], [34, 33, 62], [33, 34, 7], [58, 87, 59], [58, 59, 30],
    [29, 58, 30], [30, 59, 31], [149, 150, 121], [121, 150, 122], [121, 122, 93], [93, 122, 94],
    [93, 94, 65], [65, 94, 66], [65, 66, 37], [36, 65, 37], [37, 66, 67], [38, 37, 67],
    [38, 67, 39], [10, 38, 39], [10, 39, 40], [40, 11, 10], [12, 11, 40], [41, 12, 40],
    [42, 12, 41], [13, 12, 42], [43, 13, 42], [43, 14, 13], [44, 14, 43], [45, 14, 44],
    [45, 15, 14], [45, 44, 74], [74, 44, 73], [74, 73, 103], [104, 74, 103], [104, 103, 133],
    [104, 133, 134], [134, 133, 163], [134, 163, 164], [133, 162, 163], [133, 132, 162], [103, 132, 133],
    [103, 102, 132], [73, 102, 103], [73, 72, 102], [73, 43, 72], [44, 43, 73], [43, 42, 72],
    [42, 71, 72], [42, 41, 71], [41, 70, 71], [40, 70, 41], [40, 69, 70], [40, 39, 69],
    [39, 68, 69], [67, 68, 39], [67, 96, 68], [67, 66, 96], [66, 95, 96], [94, 95, 66],
    [94, 123, 95], [122, 123, 94], [122, 151, 123], [150, 151, 122], [151, 152, 123], [123, 152, 124],
    [123, 124, 95], [95, 124, 125], [96, 95, 125], [96, 125, 97], [96, 97, 68], [68, 97, 98],
    [69, 68, 98], [69, 98, 99], [69, 99, 70], [70, 99, 100], [71, 70, 100], [71, 100, 101],
    [72, 71, 101], [72, 101, 102], [102, 101, 131], [102, 131, 132], [132, 131, 161], [132, 161, 162],
    [131, 160, 161], [131, 130, 160], [101, 130, 131], [101, 100, 130], [100, 129, 130], [100, 99, 129],
    [99, 128, 129], [98, 128, 99], [98, 127, 128], [98, 97, 127], [97, 126, 127], [125, 126, 97],
    [125, 154, 126], [125, 124, 154], [124, 153, 154], [152, 153, 124], [154, 155, 126], [126, 155, 156],
    [127, 126, 156], [127, 156, 157], [127, 157, 128], [128, 157, 158], [129, 128, 158], [129, 158, 159],
    [130, 129, 159], [130, 159, 160], [141, 113, 112],
];

struct VolumeRecipe {
    deg_l: f32,
    deg_r: f32,
    params: [f32; RINGS],
    factors: [f32; SLOTS],
    ring1_tight_ratio: f32,
}

fn recipes(p: &LiquifyParams) -> Vec<VolumeRecipe> {
    let lv = ((p.hair_volume + p.hair_volume_left) / 100.0).clamp(-1.0, 1.0);
    let rv = ((p.hair_volume + p.hair_volume_right) / 100.0).clamp(-1.0, 1.0);
    let mut out = Vec::with_capacity(2);
    // Forward composition order: positive expansion first, negative contraction second.
    if lv > 1e-4 || rv > 1e-4 {
        out.push(VolumeRecipe {
            deg_l: lv.max(0.0),
            deg_r: rv.max(0.0),
            params: PARAMS_POS,
            factors: FACTORS_POS,
            ring1_tight_ratio: RING1_TIGHT_POS,
        });
    }
    if lv < -1e-4 || rv < -1e-4 {
        out.push(VolumeRecipe {
            deg_l: (-lv).max(0.0),
            deg_r: (-rv).max(0.0),
            params: PARAMS_NEG,
            factors: FACTORS_NEG,
            ring1_tight_ratio: RING1_TIGHT_NEG,
        });
    }
    out
}

/// Landmark-anchored 173-vertex hair-volume geometry shared by positive and negative passes.
struct VolumeAnchors {
    /// Nasal root `lm194[54]`.
    root: [f32; 2],
    /// Glabella `lm194[190]`, radial pole of the deformation.
    pole: [f32; 2],
    /// Locked inner ring `v[0..27]`.
    inner: [[f32; 2]; INNER],
    /// 29-slot base contour `[ext_L2, ext_L1, lm194[165..=189], ext_R1, ext_R2]`.
    base: [[f32; 2]; SLOTS],
}

impl VolumeAnchors {
    fn from_face(face: &Face) -> Option<Self> {
        let pts = face.landmarks_194.as_deref()?;
        if pts.len() != lm194::TOTAL || !pts.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let root = pts[lm194::NOSE.start];
        let crown = &pts[lm194::CROWN_ARCH];
        let last = crown.len() - 1;
        let dl = sub2(crown[0], crown[2]);
        let dr = sub2(crown[last], crown[last - 2]);
        let ext_l1 = [crown[0][0] + 0.5 * dl[0], crown[0][1] + 0.5 * dl[1]];
        let ext_l2 = [crown[0][0] + dl[0], crown[0][1] + dl[1]];
        let ext_r1 = [crown[last][0] + 0.5 * dr[0], crown[last][1] + 0.5 * dr[1]];
        let ext_r2 = [crown[last][0] + dr[0], crown[last][1] + dr[1]];

        let toward_root =
            |p: [f32; 2]| [p[0] + 0.2 * (root[0] - p[0]), p[1] + 0.2 * (root[1] - p[1])];

        let mut inner = [[0.0f32; 2]; INNER];
        inner[0] = toward_root(ext_l2);
        inner[1] = toward_root(ext_l1);
        for (i, slot) in inner[2..INNER - 2].iter_mut().enumerate() {
            *slot = pts[lm194::FOREHEAD_ARCH.end - 1 - i];
        }
        inner[INNER - 2] = toward_root(ext_r1);
        inner[INNER - 1] = toward_root(ext_r2);

        let mut base = [[0.0f32; 2]; SLOTS];
        base[0] = ext_l2;
        base[1] = ext_l1;
        base[2..SLOTS - 2].copy_from_slice(crown);
        base[SLOTS - 2] = ext_r1;
        base[SLOTS - 1] = ext_r2;

        Some(Self {
            root,
            pole: pts[lm194::GLABELLA_CENTER],
            inner,
            base,
        })
    }
}

/// 3x3 binomial stencil offsets & weights `(dx, dy, weight)` for resolution-invariant proxy sampling.
const STENCIL_3X3: [(f32, f32, f32); 9] = [
    (0.0, 0.0, 0.25),
    (-1.0, 0.0, 0.125),
    (1.0, 0.0, 0.125),
    (0.0, -1.0, 0.125),
    (0.0, 1.0, 0.125),
    (-1.0, -1.0, 0.0625),
    (1.0, -1.0, 0.0625),
    (-1.0, 1.0, 0.0625),
    (1.0, 1.0, 0.0625),
];

/// Adaptive per-slot headwear protection and pure-background tightening.
struct VolumeSlotGuards {
    /// Per-slot headwear keep scale in `[0, 1]` (`0` locks real hats/headdresses smoothly).
    slot_keep: [f32; SLOTS],
    /// Per-slot `[0, 1]` factor selecting the compact outer-ring span over pure background.
    tight: [f32; SLOTS],
}

impl VolumeSlotGuards {
    fn neutral() -> Self {
        Self {
            slot_keep: [1.0; SLOTS],
            tight: [0.0; SLOTS],
        }
    }

    /// Compute slot guards directly on `PhotoAnalysis`'s fixed proxy semantic buffers so
    /// interactive drag previews (192px) and full-quality dense fields (768px) build
    /// bit-identical 173-vertex meshes with zero threshold drift across resolutions.
    fn from_analysis(
        anchors: &VolumeAnchors,
        analysis: &PhotoAnalysis,
        active_face: Option<usize>,
        sw: f32,
        sh: f32,
    ) -> Self {
        let Some(bank) = analysis.bank() else {
            return Self::neutral();
        };
        let pw = analysis.proxy_width as usize;
        let ph = analysis.proxy_height as usize;
        let pn = pw * ph;
        let hat_buf = analysis.hat_mask.as_deref().filter(|m| m.len() == pn);
        let faces = analysis.slot_faces();
        let person_slots: Vec<_> = (0..bank.slots())
            .filter(|&s| active_face.is_none_or(|fi| usize::try_from(faces[s]) == Ok(fi)))
            .collect();
        if person_slots.is_empty() {
            return Self::neutral();
        }

        let inv255 = 1.0 / 255.0;
        let px_scale = pw as f32 / sw;
        let py_scale = ph as f32 / sh;
        let max_p = pw.max(ph) as f32;
        let pw_max = (pw - 1) as f32;
        let ph_max = (ph - 1) as f32;

        let sem_hair = LocalToneSemantic::Hair as usize;
        let sem_face = LocalToneSemantic::FaceSkin as usize;
        let sem_all_face = LocalToneSemantic::AllFace as usize;

        let bilerp_u8 = |px: f32, py: f32, read: &dyn Fn(usize) -> u8| -> f32 {
            let cx = px.clamp(0.0, pw_max);
            let cy = py.clamp(0.0, ph_max);
            let x0 = cx.floor() as usize;
            let y0 = cy.floor() as usize;
            let x1 = (x0 + 1).min(pw - 1);
            let y1 = (y0 + 1).min(ph - 1);
            let tx = cx - x0 as f32;
            let ty = cy - y0 as f32;
            let v00 = read(y0 * pw + x0) as f32;
            let v10 = read(y0 * pw + x1) as f32;
            let v01 = read(y1 * pw + x0) as f32;
            let v11 = read(y1 * pw + x1) as f32;
            let top = v00 + (v10 - v00) * tx;
            let bot = v01 + (v11 - v01) * tx;
            (top + (bot - top) * ty) * inv255
        };

        let read_hat = |idx: usize| -> u8 { hat_buf.map_or(0, |m| m[idx]) };
        let read_hair = |idx: usize| -> u8 {
            person_slots.iter().map(|&s| bank.slot(idx, s)[sem_hair]).max().unwrap_or(0)
        };
        let read_head = |idx: usize| -> u8 {
            let mut v = read_hat(idx);
            for &slot in &person_slots {
                let s = bank.slot(idx, slot);
                v = v.max(s[sem_hair]).max(s[sem_face]).max(s[sem_all_face]);
            }
            v
        };

        let sample_smooth = |p: [f32; 2], radius: f32, read: &dyn Fn(usize) -> u8| -> f32 {
            let cx = (p[0] + 0.5) * px_scale - 0.5;
            let cy = (p[1] + 0.5) * py_scale - 0.5;
            let mut acc = 0.0f32;
            for (ox, oy, w) in STENCIL_3X3 {
                acc += w * bilerp_u8(cx + ox * radius, cy + oy * radius, read);
            }
            acc
        };

        let ring_point = |j: usize, s: f32| {
            let b = anchors.base[j];
            [
                b[0] + s * (b[0] - anchors.root[0]),
                b[1] + s * (b[1] - anchors.root[1]),
            ]
        };

        let r_hat = (max_p * 0.0085).max(1.0);
        let r_env = (max_p * 0.0170).max(1.5);
        let mut raw_hat = [0.0f32; SLOTS];
        let mut bg_clear = [1.0f32; SLOTS];
        for j in 0..SLOTS {
            if hat_buf.is_some() {
                for s in [-0.15f32, 0.0, 0.3] {
                    let p = ring_point(j, s);
                    let hw = sample_smooth(p, r_hat, &read_hat);
                    let hr = sample_smooth(p, r_hat, &read_hair);
                    let dom = smoothstep(0.35, 0.65, hw) * smoothstep(-0.05, 0.15, hw - hr);
                    raw_hat[j] = raw_hat[j].max(dom);
                }
            }
            for s in [0.3f32, 0.6] {
                let p = ring_point(j, s);
                let head = sample_smooth(p, r_env, &read_head);
                bg_clear[j] = bg_clear[j].min(1.0 - smoothstep(0.05, 0.25, head));
            }
        }

        // Whole-crown and factor-weighted side hat dominance lock full-brim or angled-profile
        // hats/headdresses cleanly to 0.0 px with zero shear cliffs, while smoothed per-slot
        // damping protects partial hats without affecting uncovered portraits or thin ribbons.
        let crown_hat_cov = raw_hat[7..22].iter().sum::<f32>() / 15.0;
        let keep_crown = 1.0 - smoothstep(0.25, 0.50, crown_hat_cov);
        let side_keep = |range: std::ops::Range<usize>| -> f32 {
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for j in range {
                let w = FACTORS_POS[j];
                num += w * raw_hat[j];
                den += w;
            }
            let cov = if den > 1e-6 { num / den } else { 0.0 };
            1.0 - smoothstep(0.25, 0.50, cov)
        };
        let keep_l = side_keep(1..11);
        let keep_r = side_keep(18..28);

        let mut smooth_hat = raw_hat;
        binomial3(&mut smooth_hat, 3);
        let mut slot_keep = [1.0f32; SLOTS];
        for j in 0..SLOTS {
            let side = if j < HALF_SLOT { keep_l } else { keep_r };
            let local = 1.0 - smoothstep(0.25, 0.65, smooth_hat[j]);
            slot_keep[j] = (keep_crown * side * local).clamp(0.0, 1.0);
        }

        binomial3(&mut bg_clear, 3);
        Self {
            slot_keep,
            tight: bg_clear,
        }
    }

    fn any_active(&self) -> bool {
        self.slot_keep.iter().any(|&k| k > 1e-4)
    }
}

/// Distance to the portrait in field cells, cropped to the moving triangles.
/// A contraction needs a continuous transition on the newly exposed background.
struct ContractionEdge {
    origin: [f32; 2],
    width: usize,
    height: usize,
    distance: Vec<f32>,
}

impl ContractionEdge {
    fn build(bounds: [f32; 4], g: &SemanticWarpGuard, scale: [f32; 2]) -> Self {
        let start = |x: f32, s: f32, size: usize| {
            ((x + 0.5) * s - 1.5).floor().clamp(0., (size - 1) as f32)
        };
        let ox = start(bounds[0], scale[0], g.w);
        let oy = start(bounds[1], scale[1], g.h);
        let end = |x: f32, s: f32, start: f32, size: usize| {
            ((x + 0.5) * s + 1.5 - start).ceil().clamp(1., size as f32 - start) as usize
        };
        let width = end(bounds[2], scale[0], ox, g.w);
        let height = end(bounds[3], scale[1], oy, g.h);
        let mask = GrayImage::from_fn(width as u32, height as u32, |x, y| {
            let (u, v) = (x as f32 + ox, y as f32 + oy);
            let confidence = g.hair_at(u, v).max(g.face_fg_at(u, v));
            Luma([if confidence >= 0.5 { 255 } else { 0 }])
        });
        let mut distance = crate::geometry::edt_sq_2d(&mask);
        for d in &mut distance {
            *d = d.sqrt();
        }
        Self {
            origin: [ox, oy],
            width,
            height,
            distance,
        }
    }

    fn limit(&self, fx: f32, fy: f32, amount: f32) -> f32 {
        let x = (fx - self.origin[0]).clamp(0., (self.width - 1) as f32);
        let y = (fy - self.origin[1]).clamp(0., (self.height - 1) as f32);
        let row = |j: usize| {
            let i = j * self.width;
            lerp(
                self.distance[i + x as usize],
                self.distance[i + (x as usize + 1).min(self.width - 1)],
                x.fract(),
            )
        };
        let d = lerp(row(y as usize), row((y as usize + 1).min(self.height - 1)), y.fract());
        // The second ring already sheds up to 0.14 px of motion per radial
        // pixel (0.2 * 0.28 * 0.75 / 0.3). Limit the extra loss to 1/6 to
        // leave room for tangential changes without a fixed background halo.
        (1. - d / (6. * amount.max(1e-6))).clamp(0., 1.)
    }
}

/// One deformed hair-volume mesh layer (positive expansion or negative contraction).
struct VolumeLayer {
    grid: TriangleGridIndex,
    contracts: bool,
}

impl VolumeLayer {
    fn build(
        anchors: &VolumeAnchors,
        src: &[[f32; 2]; VERTS],
        tris: &[[u16; 3]],
        recipe: &VolumeRecipe,
        slots: &VolumeSlotGuards,
    ) -> Self {
        let mut dst = *src;
        let dl = 0.2 * recipe.deg_l;
        let dr = 0.2 * recipe.deg_r;
        for j in 0..SLOTS {
            let d_side = if j < HALF_SLOT { dl } else { dr };
            let factor = recipe.factors[j] * slots.slot_keep[j];
            if d_side.abs() < 1e-6 || factor.abs() < 1e-6 {
                continue;
            }
            let radial = sub2(anchors.base[j], anchors.pole);
            if radial[0].hypot(radial[1]) < 1e-5 {
                continue;
            }
            let drive = d_side * factor;
            let t = slots.tight[j];
            for r in 0..RINGS {
                let mut p_val = recipe.params[r];
                if p_val == 0.0 {
                    continue;
                }
                if r == 1 {
                    p_val *= lerp(1.0, recipe.ring1_tight_ratio, t);
                }
                let weight = p_val * drive;
                let v = INNER + r * SLOTS + j;
                dst[v] = [src[v][0] + weight * radial[0], src[v][1] + weight * radial[1]];
            }
        }
        let grid = TriangleGridIndex::build(src, &dst, tris, true);
        Self {
            grid,
            contracts: recipe.params[0] < 0.,
        }
    }

    #[inline]
    fn bounds(&self) -> [f32; 4] {
        self.grid.bounds()
    }

    #[inline]
    fn source_of(&self, px: f32, py: f32) -> Option<[f32; 2]> {
        self.grid.source_of(px, py)
    }
}

pub(super) struct HairVolumeMeshField {
    layers: Vec<VolumeLayer>,
    clearance: CrownClearance,
    edge: Option<ContractionEdge>,
    sw: f32,
    sh: f32,
    bounds: [f32; 4],
}

impl HairVolumeMeshField {
    pub(super) fn build(
        face: &Face,
        p: &LiquifyParams,
        analysis: &PhotoAnalysis,
        active_face: Option<usize>,
        guard: Option<&SemanticWarpGuard>,
        neighbors: &[[[f32; 2]; lm194::TOTAL]],
        field: [usize; 2],
    ) -> Option<Self> {
        let sw = analysis.source_width as f32;
        let sh = analysis.source_height as f32;
        let recipes = recipes(p);
        if recipes.is_empty() || sw < 1.0 || sh < 1.0 {
            return None;
        }
        let anchors = VolumeAnchors::from_face(face)?;
        let slots = if guard.is_some() {
            VolumeSlotGuards::from_analysis(&anchors, analysis, active_face, sw, sh)
        } else {
            VolumeSlotGuards::neutral()
        };
        if !slots.any_active() {
            return None;
        }

        let mut src = [[0.0f32; 2]; VERTS];
        src[..INNER].copy_from_slice(&anchors.inner);
        for j in 0..SLOTS {
            let base = anchors.base[j];
            let t = slots.tight[j];
            for r in 0..RINGS {
                let scale = lerp(RING_SCALE[r], RING_SCALE_TIGHT[r], t);
                src[INNER + r * SLOTS + j] = [
                    base[0] + scale * (base[0] - anchors.root[0]),
                    base[1] + scale * (base[1] - anchors.root[1]),
                ];
            }
        }
        src[ROOT_VERTEX] = anchors.root;

        // Dynamic 2D Bowyer-Watson Delaunay triangulation adapts cleanly to large yaw/roll
        // portraits; fall back to the static 279-triangle topology only if degenerate.
        let dyn_tris = delaunay_2d_u16(&src);
        let tris = if dyn_tris.len() >= 100 {
            dyn_tris
        } else {
            VOLUME_FALLBACK_TRIANGLES.to_vec()
        };

        let layers: Vec<VolumeLayer> = recipes
            .iter()
            .map(|recipe| VolumeLayer::build(&anchors, &src, &tris, recipe, &slots))
            .collect();
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for l in &layers {
            let b = l.bounds();
            if b[0] <= b[2] && b[1] <= b[3] {
                bounds = [
                    bounds[0].min(b[0]),
                    bounds[1].min(b[1]),
                    bounds[2].max(b[2]),
                    bounds[3].max(b[3]),
                ];
            }
        }
        if bounds[0] > bounds[2] || bounds[1] > bounds[3] {
            return None;
        }
        let scale = [field[0] as f32 / sw, field[1] as f32 / sh];
        let edge = guard.and_then(|g| {
            let layer = layers.iter().find(|l| l.contracts)?;
            Some(ContractionEdge::build(layer.bounds(), g, scale))
        });
        let clearance = CrownClearance::build(
            bounds,
            &anchors.inner,
            &anchors.base,
            anchors.pole,
            // All-face edits also move the neighboring silhouette. Only lock
            // unselected heads. Face cores stay locked in both modes.
            if active_face.is_some() { neighbors } else { &[] },
            guard,
            field,
            scale,
            None,
        );
        Some(Self {
            layers,
            clearance,
            edge,
            sw,
            sh,
            bounds,
        })
    }

    /// Whether the 173-vertex landmark-anchored hair-volume mesh replaces the legacy 106-point
    /// ray-cast fallback for `face`.
    pub(super) fn supports(face: &Face) -> bool {
        VolumeAnchors::from_face(face).is_some()
    }

    #[inline]
    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    /// Backward displacement at `(sx, sy)` (already displaced by preceding layers).
    pub(super) fn eval(
        &self,
        sx: f32,
        sy: f32,
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> (f32, f32) {
        let mut px = sx;
        let mut py = sy;
        // Forward order is positive then negative, so backward lookup runs reversed
        // (negative contraction first, then positive expansion).
        for layer in self.layers.iter().rev() {
            let Some(s) = layer.source_of(px, py) else {
                continue;
            };
            let cn = clamp_edge_factor(s[0], s[1], self.sw, self.sh);
            let mut dx = (s[0] - px) * cn;
            let mut dy = (s[1] - py) * cn;
            if let Some(g) = guard {
                let mut keep = face_core_keep(g, px, py, dx, dy, fscale_x, fscale_y);
                let g_fx = (px + 0.5) * fscale_x - 0.5;
                let g_fy = (py + 0.5) * fscale_y - 0.5;
                if layer.contracts {
                    if let Some(edge) = &self.edge {
                        keep *= edge.limit(g_fx, g_fy, (dx * fscale_x).hypot(dy * fscale_y));
                    }
                } else {
                    let s_fx = (px + dx * keep + 0.5) * fscale_x - 0.5;
                    let s_fy = (py + dy * keep + 0.5) * fscale_y - 0.5;
                    // A foreground label can also describe a hand, a prop or
                    // another person. Require hair at one end of the sample
                    // so gaps between those objects don't ripple on expansion.
                    let hair = g.hair_at(g_fx, g_fy).max(g.hair_at(s_fx, s_fy));
                    // Inside the silhouette a thin accessory can split the
                    // hair mask. Keep weak evidence there while requiring
                    // stronger coverage over exposed background.
                    let cutoff = 0.20 * g.pure_bg_at(g_fx, g_fy);
                    keep *= smoothstep(cutoff, cutoff + 0.30, hair);
                }
                dx *= keep;
                dy *= keep;
            }
            px += dx;
            py += dy;
        }
        let dx = px - sx;
        let dy = py - sy;
        if dx == 0.0 && dy == 0.0 {
            return (0.0, 0.0);
        }
        // Reserve the diagonal footprint of the bilinear field lookup.
        let keep = self.clearance.limit(
            (sx + 0.5) * fscale_x - 0.5,
            (sy + 0.5) * fscale_y - 0.5,
            (dx * fscale_x).hypot(dy * fscale_y) * std::f32::consts::SQRT_2,
        );
        (dx * keep, dy * keep)
    }
}
