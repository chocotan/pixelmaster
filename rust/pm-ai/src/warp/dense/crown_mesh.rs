//! 194-landmark cranial crown mesh (`hair_crown` and `hair_crown_top`).
//!
//! Builds a 160-vertex, 259-triangle mesh directly from `Face::landmarks_194`:
//!   * 25 locked inner vertices (`v0`, forehead arch `lm194[164..=142]`, `v24`) stay fixed;
//!   * five concentric rings of 27 crown vertices grow away from the nasal root `lm194[54]`
//!     and expand/compress radially from the glabella pole `lm194[190]`.
//!
//! The backward displacement of each layer is `S - P`, where `S` interpolates the undeformed
//! mesh inside the deformed triangle containing output pixel `P`.  It applies a 20.08% frame-edge
//! fade, locks forehead/temple face-core pixels smoothly, attenuates uniformly when a real hat or
//! hard headdress covers the crown arch, and tightens outer ring spans over pure background so
//! straight background lines bend less.

use super::cranial_mesh_common::{
    binomial3, clamp_edge_factor, face_core_keep, lerp, sub2, TriangleGridIndex, RINGS, RING_SCALE,
};
use super::crown_topology::CROWN_MESH_TRIANGLES;
use super::{smoothstep, SemanticWarpGuard};
use crate::anatomy::lm194;
use crate::warp::LiquifyParams;
use crate::Face;

const SLOTS: usize = 27;
const INNER: usize = 25;
const VERTS: usize = INNER + RINGS * SLOTS;

/// Compact outer-ring span used over pure background to curb background-line bending.
const RING_SCALE_TIGHT: [f32; RINGS] = [0.0, 0.20, 0.42, 0.65, 0.90];
/// Per-ring amplitude ratio of the compact profile `[.75, .38, .05, 0, 0]` to `[.75, .55, .09, 0, 0]`.
const RING_PARAM_TIGHT: [f32; RINGS] = [1.0, 0.38 / 0.55, 0.05 / 0.09, 1.0, 1.0];

/// Per-layer crown deformation profile.
struct CrownRecipe {
    degree: f32,
    params: [f32; RINGS],
    factors: [f32; SLOTS],
}

/// Broad double-shoulder U-shaped dome profile for `hair_crown`, shared by positive/negative signs.
const FACTORS_CROWN: [f32; SLOTS] = [
    0.00, 0.36, 0.47, 0.50, 0.65, 0.74, 0.79, 0.80, 0.80, 0.80, 0.77, 0.75, 0.72, 0.70, 0.72, 0.75,
    0.77, 0.80, 0.80, 0.80, 0.79, 0.74, 0.65, 0.50, 0.47, 0.36, 0.00,
];
const PARAMS_CROWN: [f32; RINGS] = [0.75, 0.55, 0.09, 0.0, 0.0];

/// Focused central-apex profile for `hair_crown_top`.
const FACTORS_CROWN_TOP_POS: [f32; SLOTS] = [
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.20, 0.36, 0.55, 0.65, 0.80, 0.90, 1.00, 1.00, 1.00, 0.90,
    0.81, 0.65, 0.55, 0.35, 0.20, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
];
const PARAMS_CROWN_TOP_POS: [f32; RINGS] = [0.80, 0.50, 0.20, 0.0, 0.0];
const FACTORS_CROWN_TOP_NEG: [f32; SLOTS] = [
    0.00, 0.00, 0.00, 0.00, 0.00, 0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.80, 0.80,
    0.70, 0.60, 0.50, 0.40, 0.25, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00,
];
const PARAMS_CROWN_TOP_NEG: [f32; RINGS] = [-0.80, -0.55, -0.09, 0.0, 0.0];
const DEGREE_CROWN_TOP: f32 = 1.3;

fn recipes(p: &LiquifyParams) -> Vec<CrownRecipe> {
    let mut out = Vec::with_capacity(2);
    let crown = (p.hair_crown / 100.0).clamp(-1.0, 1.0);
    if crown.abs() > 1e-4 {
        let sign = crown.signum();
        out.push(CrownRecipe {
            degree: crown.abs(),
            params: PARAMS_CROWN.map(|v| v * sign),
            factors: FACTORS_CROWN,
        });
    }
    let top = (p.hair_crown_top / 100.0).clamp(-1.0, 1.0);
    if top.abs() > 1e-4 {
        let (params, factors) = if top > 0.0 {
            (PARAMS_CROWN_TOP_POS, FACTORS_CROWN_TOP_POS)
        } else {
            (PARAMS_CROWN_TOP_NEG, FACTORS_CROWN_TOP_NEG)
        };
        out.push(CrownRecipe {
            degree: top.abs() * DEGREE_CROWN_TOP,
            params,
            factors,
        });
    }
    out
}

/// Piecewise-linear angular weight over the 27 crown slots with a halved upper slope.
#[inline]
fn angular_weight(j: usize) -> f32 {
    let t = (13.0 - (j as f32 - 13.0).abs()) / 13.0;
    if t > 0.5 {
        0.5 + 0.5 * (t - 0.5)
    } else {
        t
    }
}

/// Landmark-anchored crown geometry shared by every layer of one face.
struct CrownAnchors {
    /// Nasal root `lm194[54]`.
    root: [f32; 2],
    /// Glabella `lm194[190]`, radial pole of the deformation.
    pole: [f32; 2],
    /// Inner locked ring `v[0..25]`.
    inner: [[f32; 2]; INNER],
    /// Crown base `P[0..27] = [ext_L, lm194[165..=189], ext_R]`.
    base: [[f32; 2]; SLOTS],
}

impl CrownAnchors {
    fn from_face(face: &Face) -> Option<Self> {
        let pts = face.landmarks_194.as_deref()?;
        if pts.len() != lm194::TOTAL || !pts.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let root = pts[lm194::NOSE.start];
        let crown = &pts[lm194::CROWN_ARCH];
        let ext_l = [
            crown[0][0] + 0.5 * (crown[0][0] - crown[2][0]),
            crown[0][1] + 0.5 * (crown[0][1] - crown[2][1]),
        ];
        let last = crown.len() - 1;
        let ext_r = [
            crown[last][0] + 0.5 * (crown[last][0] - crown[last - 2][0]),
            crown[last][1] + 0.5 * (crown[last][1] - crown[last - 2][1]),
        ];
        let toward_root =
            |p: [f32; 2]| [p[0] + 0.2 * (root[0] - p[0]), p[1] + 0.2 * (root[1] - p[1])];

        let mut inner = [[0.0f32; 2]; INNER];
        inner[0] = toward_root(ext_l);
        for (i, slot) in inner[1..INNER - 1].iter_mut().enumerate() {
            *slot = pts[lm194::FOREHEAD_ARCH.end - 1 - i];
        }
        inner[INNER - 1] = toward_root(ext_r);

        let mut base = [[0.0f32; 2]; SLOTS];
        base[0] = ext_l;
        base[1..SLOTS - 1].copy_from_slice(crown);
        base[SLOTS - 1] = ext_r;
        Some(Self {
            root,
            pole: pts[lm194::GLABELLA_CENTER],
            inner,
            base,
        })
    }
}

/// Adaptive crown modulation derived from the semantic guard.
struct SlotGuards {
    /// Whole-crown scale in `[0, 1]`: `1` keeps full lift, `0` locks real hats/headdresses uniformly
    /// without carving local holes or tangential shear cliffs into hair.
    crown_keep: f32,
    /// Per-slot `[0, 1]` factor selecting the compact outer-ring span over pure background.
    tight: [f32; SLOTS],
}

impl SlotGuards {
    fn neutral() -> Self {
        Self {
            crown_keep: 1.0,
            tight: [0.0; SLOTS],
        }
    }

    fn from_guard(anchors: &CrownAnchors, g: &SemanticWarpGuard, fscale: [f32; 2]) -> Self {
        let sample = |chan: &dyn Fn(f32, f32) -> f32, p: [f32; 2]| {
            chan((p[0] + 0.5) * fscale[0] - 0.5, (p[1] + 0.5) * fscale[1] - 0.5)
        };
        let ring_point = |j: usize, s: f32| {
            let b = anchors.base[j];
            [
                b[0] + s * (b[0] - anchors.root[0]),
                b[1] + s * (b[1] - anchors.root[1]),
            ]
        };
        // Measure headwear dominance along the actual crown contour (s = -0.15, 0.0) across the
        // 21 active crown slots (3..24). Requiring headwear > hair avoids false triggers on hair
        // bows sticking above the skull, thin headbands, or partial segmentation noise.
        let mut hat_sum = 0.0f32;
        let mut bg_clear = [1.0f32; SLOTS];
        for j in 0..SLOTS {
            if (3..SLOTS - 3).contains(&j) {
                let mut slot_hat = 0.0f32;
                for s in [-0.15f32, 0.0] {
                    let p = ring_point(j, s);
                    let hw = sample(&|x, y| g.headwear_at(x, y), p);
                    let hr = sample(&|x, y| g.hair_at(x, y), p);
                    let dom = smoothstep(0.35, 0.65, hw) * smoothstep(-0.05, 0.15, hw - hr);
                    slot_hat = slot_hat.max(dom);
                }
                hat_sum += slot_hat;
            }
            for s in [0.3f32, 0.6] {
                let p = ring_point(j, s);
                let head = sample(&|x, y| g.head_allow_at(x, y), p)
                    .max(sample(&|x, y| g.hair_at(x, y), p))
                    .max(sample(&|x, y| g.headwear_at(x, y), p));
                bg_clear[j] = bg_clear[j].min(1.0 - smoothstep(0.02, 0.15, head));
            }
        }
        let hat_cov = hat_sum / (SLOTS - 6) as f32;
        let crown_keep = 1.0 - smoothstep(0.25, 0.50, hat_cov);
        binomial3(&mut bg_clear, 3);
        Self {
            crown_keep,
            tight: bg_clear,
        }
    }
}

/// One deformed crown mesh layer with a uniform-grid spatial index over destination triangles.
struct CrownLayer {
    grid: TriangleGridIndex,
}

impl CrownLayer {
    fn build(anchors: &CrownAnchors, recipe: &CrownRecipe, slots: &SlotGuards) -> Self {
        let mut src = [[0.0f32; 2]; VERTS];
        let mut dst = [[0.0f32; 2]; VERTS];
        src[..INNER].copy_from_slice(&anchors.inner);
        dst[..INNER].copy_from_slice(&anchors.inner);
        let scaled_degree = 0.2 * recipe.degree * slots.crown_keep;
        for j in 0..SLOTS {
            let base = anchors.base[j];
            let radial = sub2(base, anchors.pole);
            let drive = scaled_degree * angular_weight(j) * recipe.factors[j];
            for r in 0..RINGS {
                let t = slots.tight[j];
                let scale = lerp(RING_SCALE[r], RING_SCALE_TIGHT[r], t);
                let weight = recipe.params[r] * lerp(1.0, RING_PARAM_TIGHT[r], t) * drive;
                let v = INNER + r * SLOTS + j;
                let s = [
                    base[0] + scale * (base[0] - anchors.root[0]),
                    base[1] + scale * (base[1] - anchors.root[1]),
                ];
                src[v] = s;
                dst[v] = [s[0] + weight * radial[0], s[1] + weight * radial[1]];
            }
        }
        let grid = TriangleGridIndex::build(&src, &dst, &CROWN_MESH_TRIANGLES, false);
        Self { grid }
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

pub(super) struct CrownMeshField {
    layers: Vec<CrownLayer>,
    sw: f32,
    sh: f32,
    bounds: [f32; 4],
}

impl CrownMeshField {
    pub(super) fn build(
        face: &Face,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        sw: f32,
        sh: f32,
    ) -> Option<Self> {
        let recipes = recipes(p);
        if recipes.is_empty() || sw < 1.0 || sh < 1.0 {
            return None;
        }
        let anchors = CrownAnchors::from_face(face)?;
        let slots = guard.map_or_else(SlotGuards::neutral, |g| {
            SlotGuards::from_guard(&anchors, g, [g.w as f32 / sw, g.h as f32 / sh])
        });
        if slots.crown_keep <= 1e-4 {
            return None;
        }
        let layers: Vec<CrownLayer> = recipes
            .iter()
            .map(|recipe| CrownLayer::build(&anchors, recipe, &slots))
            .collect();
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for l in &layers {
            let b = l.bounds();
            bounds = [
                bounds[0].min(b[0]),
                bounds[1].min(b[1]),
                bounds[2].max(b[2]),
                bounds[3].max(b[3]),
            ];
        }
        Some(Self {
            layers,
            sw,
            sh,
            bounds,
        })
    }

    /// Whether the landmark-anchored crown mesh replaces the legacy ray-cast crown for `face`.
    pub(super) fn supports(face: &Face) -> bool {
        CrownAnchors::from_face(face).is_some()
    }

    #[inline]
    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    /// Backward displacement at `(sx, sy)` (already displaced by the preceding layers).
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
        // Layers compose forward (`hair_crown`, then `hair_crown_top`), so backward lookup runs reversed.
        for layer in self.layers.iter().rev() {
            let Some(s) = layer.source_of(px, py) else {
                continue;
            };
            let cn = clamp_edge_factor(s[0], s[1], self.sw, self.sh);
            let mut dx = (s[0] - px) * cn;
            let mut dy = (s[1] - py) * cn;
            if let Some(g) = guard {
                let keep = face_core_keep(g, px, py, dx, dy, fscale_x, fscale_y);
                dx *= keep;
                dy *= keep;
            }
            px += dx;
            py += dy;
        }
        (px - sx, py - sy)
    }
}
