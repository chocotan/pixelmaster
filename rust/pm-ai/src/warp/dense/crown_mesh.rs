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
use crate::analyzer::PhotoAnalysis;
use crate::anatomy::lm194;
use crate::body_parser::LocalToneSemantic;
use crate::warp::LiquifyParams;
use crate::Face;
use image::{GrayImage, Luma};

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

    fn from_guard(anchors: &CrownAnchors, g: &SemanticWarpGuard, analysis: &PhotoAnalysis) -> Self {
        let sw = analysis.source_width as f32;
        let sh = analysis.source_height as f32;
        let fscale = [g.w as f32 / sw, g.h as f32 / sh];
        let sample = |chan: &dyn Fn(f32, f32) -> f32, p: [f32; 2]| {
            chan(
                (p[0] + 0.5) * fscale[0] - 0.5,
                (p[1] + 0.5) * fscale[1] - 0.5,
            )
        };
        // The field's frame-sized blur can erase an entire small hat in a group.
        // Decide coverage before filtering, on the same proxy for drag and export.
        let bank = analysis.bank();
        let w = analysis.proxy_width as usize;
        let h = analysis.proxy_height as usize;
        let hat = analysis
            .hat_mask
            .as_deref()
            .filter(|m| w > 0 && h > 0 && m.len() == w * h);
        let dominance = |[x, y]: [f32; 2]| {
            let (Some(bank), Some(hat)) = (bank, hat) else {
                return 0.;
            };
            let x = ((x + 0.5) * w as f32 / sw - 0.5).clamp(0., (w - 1) as f32);
            let y = ((y + 0.5) * h as f32 / sh - 0.5).clamp(0., (h - 1) as f32);
            let read = |i: usize| {
                let hair = (0..bank.slots())
                    .map(|s| bank.slot(i, s)[LocalToneSemantic::Hair as usize])
                    .max()
                    .unwrap_or(0);
                [hat[i] as f32 / 255., hair as f32 / 255.]
            };
            let row = |j: usize| {
                let a = read(j * w + x as usize);
                let b = read(j * w + (x as usize + 1).min(w - 1));
                [0, 1].map(|c| lerp(a[c], b[c], x.fract()))
            };
            let a = row(y as usize);
            let b = row((y as usize + 1).min(h - 1));
            let [hw, hr] = [0, 1].map(|c| lerp(a[c], b[c], y.fract()));
            smoothstep(0.35, 0.65, hw) * smoothstep(-0.05, 0.15, hw - hr)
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
                    slot_hat = slot_hat.max(dominance(ring_point(j, s)));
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

/// Distance to stationary pixels, in dense-field cells. The semantic face mask
/// alone cannot protect another person's fringe or a face without a mask slot.
pub(super) struct CrownClearance {
    origin: [f32; 2],
    width: usize,
    height: usize,
    travel: Vec<f32>,
}

impl CrownClearance {
    pub(super) fn build(
        bounds: [f32; 4],
        inner: &[[f32; 2]],
        base: &[[f32; 2]],
        pole: [f32; 2],
        neighbors: &[[[f32; 2]; lm194::TOTAL]],
        guard: Option<&SemanticWarpGuard>,
        [fw, fh]: [usize; 2],
        scale: [f32; 2],
        drive: Option<f32>,
    ) -> Self {
        let to_grid = |[x, y]: [f32; 2]| [(x + 0.5) * scale[0] - 0.5, (y + 0.5) * scale[1] - 0.5];
        let [l, t] = to_grid([bounds[0], bounds[1]]);
        let [r, b] = to_grid([bounds[2], bounds[3]]);
        let ox = (l.floor() - 2.).clamp(0., (fw - 1) as f32);
        let oy = (t.floor() - 2.).clamp(0., (fh - 1) as f32);
        let width = (r.ceil() + 3. - ox).clamp(1., fw as f32 - ox) as usize;
        let height = (b.ceil() + 3. - oy).clamp(1., fh as f32 - oy) as usize;
        let [x, y] = to_grid(base[base.len() / 2]);
        let [cx, cy] = to_grid(pole);
        let radius = (x - cx).hypot(y - cy);
        let mut rigid = GrayImage::new(width as u32, height as u32);
        let mut hair = drive.map(|_| GrayImage::new(width as u32, height as u32));
        let mut hand = None;
        // Lateral volume moves at most 6% of a radius, less than half the
        // crown lift. Both keep a full bilinear footprint at the contact.
        let margin_ratio = if drive.is_some() { 0.04 } else { 0.02 };
        let hand_margin = (margin_ratio * radius).min(4.);
        if let Some(g) = guard {
            // A frame-sized dilation can cover the entire crest of a distant
            // head. Keep the raw contact, then add the margin in crown units.
            // For the same reason, don't pin a small crown to the faint tail
            // of the frame-wide headwear blur. Its raw coverage is checked above.
            let hat_threshold = if drive.is_some() {
                (0.5 * fw.max(fh) as f32 * 0.006 / radius.max(1.)).clamp(0.08, 0.5)
            } else {
                0.08
            };
            for (x, y, px) in rigid.enumerate_pixels_mut() {
                let (u, v) = (x as f32 + ox, y as f32 + oy);
                let h = g.hair_at(u, v);
                let headwear = g.headwear_at(u, v);
                let contact = g.hand_mask_at(u, v) > 0.15;
                if contact {
                    hand.get_or_insert_with(|| GrayImage::new(width as u32, height as u32))
                        .put_pixel(x, y, Luma([255]));
                }
                if headwear > hat_threshold.max(h)
                    || (drive.is_some() && g.face_core_lock_at(u, v) > 0.80)
                {
                    *px = Luma([255]);
                }
                if let Some(hair) = hair.as_mut() {
                    if h > 0.2 {
                        hair.put_pixel(x, y, Luma([255]));
                    }
                }
            }
        }
        // Walk from left temple around the jaw, then back over the crown.
        for n in neighbors {
            let mut polygon: Vec<_> = n[lm194::JAW]
                .iter()
                .chain(n[lm194::CROWN_ARCH].iter().rev())
                .copied()
                .map(to_grid)
                .collect();
            if drive.is_some() {
                // A profile can fold its far jaw back through the face. Cover
                // the convex silhouette plus the first compact background ring
                // so that adjacent hair does not drag the jaw or the hat brim.
                let center = to_grid(n[lm194::GLABELLA_CENTER]);
                let points: Vec<_> = polygon
                    .iter()
                    .map(|&[x, y]| delaunator::Point {
                        x: f64::from(x),
                        y: f64::from(y),
                    })
                    .collect();
                let hull = delaunator::triangulate(&points).hull;
                if hull.len() >= 3 {
                    polygon = hull
                        .into_iter()
                        .map(|i| {
                            [0, 1].map(|c| lerp(center[c], polygon[i][c], 1. + RING_SCALE_TIGHT[1]))
                        })
                        .collect();
                }
            }
            let mut intersections = Vec::with_capacity(4);
            for y in 0..height {
                let v = y as f32 + oy;
                intersections.clear();
                let mut a = polygon[polygon.len() - 1];
                for &b in &polygon {
                    if (a[1] > v) != (b[1] > v) {
                        intersections.push(lerp(a[0], b[0], (v - a[1]) / (b[1] - a[1])) - ox);
                    }
                    a = b;
                }
                intersections.sort_unstable_by(f32::total_cmp);
                for pair in intersections.chunks_exact(2) {
                    for x in (pair[0].floor() as usize)..(pair[1].ceil() as usize).min(width) {
                        rigid.put_pixel(x as u32, y as u32, Luma([255]));
                    }
                }
            }
        }
        let mut travel = crate::geometry::edt_sq_2d(&rigid);
        if let Some(hand) = hand {
            for (d, d_hand) in travel.iter_mut().zip(crate::geometry::edt_sq_2d(&hand)) {
                *d = d.min((d_hand.sqrt() - hand_margin).max(0.).powi(2));
            }
        }
        // Reserve a bilinear footprint and limit the rate of approach to a
        // stationary edge. A hard cut here creates a fold on the negative pass.
        for d in &mut travel {
            *d = 0.35 * (d.sqrt() - std::f32::consts::SQRT_2).max(0.);
        }
        // The inner ring is stationary at the vertices, but bilinear interpolation
        // across its boundary otherwise drags the hairline on small faces. Keep
        // this correction local so a compressed crown can still approach it.
        for &p in inner {
            let [x, y] = to_grid(p);
            let x = x - ox;
            let y = y - oy;
            for j in (y - 3.).ceil() as usize..((y + 3.).ceil() as usize).min(height) {
                for i in (x - 3.).ceil() as usize..((x + 3.).ceil() as usize).min(width) {
                    let d = (i as f32 - x).hypot(j as f32 - y);
                    let limit = 0.5 * (d - 1.).max(0.);
                    travel[j * width + i] = travel[j * width + i].min(limit);
                }
            }
        }
        if let (Some(drive), Some(mut hair)) =
            (drive, hair.filter(|h| h.as_raw().iter().any(|&x| x != 0)))
        {
            // Preserve the measured crown through holes in the hair parser.
            for edge in base.windows(2) {
                let [a, b] = [to_grid(edge[0]), to_grid(edge[1])];
                let n = (b[0] - a[0])
                    .abs()
                    .max((b[1] - a[1]).abs())
                    .ceil()
                    .clamp(1., fw.max(fh) as f32) as usize;
                for i in 0..=n {
                    let t = i as f32 / n as f32;
                    let x = lerp(a[0], b[0], t).round() - ox;
                    let y = lerp(a[1], b[1], t).round() - oy;
                    if x >= 0. && x < width as f32 && y >= 0. && y < height as f32 {
                        hair.put_pixel(x as u32, y as u32, Luma([255]));
                    }
                }
            }
            // A raised rim needs space for both the new silhouette and its
            // taper. On contraction leave a wider ramp to avoid folding.
            let slope = 0.35;
            // A crest close to the image boundary has already lost much of
            // its travel to the edge clamp. The background must follow that
            // reduction too, otherwise nearby straight lines still bow.
            let apex = base[base.len() / 2];
            let edge =
                clamp_edge_factor(apex[0], apex[1], fw as f32 / scale[0], fh as f32 / scale[1]);
            let halo = radius * (edge * (drive.max(0.) + drive.abs() / slope).max(0.2)).max(0.12);
            let full = smoothstep(0.25, 1., edge);
            let axis = [(x - cx) / radius.max(1.), (y - cy) / radius.max(1.)];
            let distance = crate::geometry::edt_sq_2d(&hair);
            for (i, (d, bg)) in travel.iter_mut().zip(distance).enumerate() {
                // The temple endpoints of both profiles are stationary. Limit
                // the background transition in that direction as well.
                let px = (i % width) as f32 + ox - cx;
                let py = (i / width) as f32 + oy - cy;
                let projection = px * axis[0] + py * axis[1];
                let along = projection / radius.max(1.);
                let cos2 = projection.max(0.).powi(2) / (px * px + py * py).max(1.);
                let span =
                    (1. + halo) * smoothstep(-0.1, 0.8, along) * lerp(cos2.min(1.), 1., full);
                *d = d.min((span - bg.sqrt()).max(0.) * slope);
            }
        }
        Self {
            origin: [ox, oy],
            width,
            height,
            travel,
        }
    }

    pub(super) fn limit(&self, fx: f32, fy: f32, amount: f32) -> f32 {
        let x = (fx - self.origin[0]).clamp(0., (self.width - 1) as f32);
        let y = (fy - self.origin[1]).clamp(0., (self.height - 1) as f32);
        let row = |j| {
            let k = j * self.width;
            lerp(
                self.travel[k + x as usize],
                self.travel[k + (x as usize + 1).min(self.width - 1)],
                x.fract(),
            )
        };
        let max = lerp(
            row(y as usize),
            row((y as usize + 1).min(self.height - 1)),
            y.fract(),
        );
        (max / amount.max(1e-6)).min(1.)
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
    clearance: CrownClearance,
    sw: f32,
    sh: f32,
    bounds: [f32; 4],
}

impl CrownMeshField {
    pub(super) fn build(
        face: &Face,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        analysis: &PhotoAnalysis,
        neighbors: &[[[f32; 2]; lm194::TOTAL]],
        field: [usize; 2],
    ) -> Option<Self> {
        let sw = analysis.source_width as f32;
        let sh = analysis.source_height as f32;
        let recipes = recipes(p);
        if recipes.is_empty() || sw < 1.0 || sh < 1.0 {
            return None;
        }
        let anchors = CrownAnchors::from_face(face)?;
        let slots = guard.map_or_else(SlotGuards::neutral, |g| {
            SlotGuards::from_guard(&anchors, g, analysis)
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
        let drive = recipes
            .iter()
            .map(|r| {
                0.2 * r.degree * angular_weight(SLOTS / 2) * r.factors[SLOTS / 2] * r.params[0]
            })
            .sum();
        let clearance = CrownClearance::build(
            bounds,
            &anchors.inner,
            &anchors.base,
            anchors.pole,
            neighbors,
            guard,
            field,
            [field[0] as f32 / sw, field[1] as f32 / sh],
            Some(drive),
        );
        Some(Self {
            layers,
            clearance,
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
        let dx = px - sx;
        let dy = py - sy;
        let keep = self.clearance.limit(
            (sx + 0.5) * fscale_x - 0.5,
            (sy + 0.5) * fscale_y - 0.5,
            (dx * fscale_x).hypot(dy * fscale_y),
        );
        (dx * keep, dy * keep)
    }
}
