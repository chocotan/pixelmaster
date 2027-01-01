//! Source-space evidence for the FaceLift contribution. The analysis owns
//! this immutable grid. Slider values and previously applied warps do not.
use super::SemanticWarpGuard;
use crate::analyzer::PhotoAnalysis;
use crate::anatomy::lm194;
use crate::body_parser::FineMasks;
use crate::geometry::edt_sq_2d;
use crate::warp::{uv_mesh::resolve_194_points, FaceFrame};
use image::GrayImage;
use pm_render_contract::semantics::{Bank, FineSemantic, LocalToneSemantic as Sem, PERSON_SLOTS};
use std::ops::Range;

pub(in crate::warp) struct LiftLimits {
    width: usize,
    height: usize,
    source_filter: f32,
    /// Euclidean distance in lattice cells to an independently visible
    /// strand, headwear or another person's hair.
    clearance: Vec<f32>,
}

/// A reservation is valid only for one moving face. A shared cell cannot
/// grant either face permission to pull the other person's hair.
const UNCLAIMED: u8 = 0;
const SHARED: u8 = u8::MAX;
const _: () = assert!(PERSON_SLOTS < SHARED as usize);

struct JawRegion {
    index: usize,
    /// First bank lane for this face, plus one. Multiple lanes can refer
    /// to the same face and analysis indices need not be consecutive.
    tag: Option<u8>,
    xs: Range<usize>,
    ys: Range<usize>,
}

/// Weak hair evidence still matters on thin strands. An unselected owner
/// or a global hat needs majority confidence to establish an occluder.
const STRAND_MIN: u8 = 32;
const OCCLUDER_MIN: u8 = 128;

/// A jaw segment in field coordinates.
/// Distances follow the actual projected rim, including roll and profile.
struct RimSegment {
    origin: [f32; 2],
    tangent: [f32; 2],
    inverse_length2: f32,
}

impl RimSegment {
    fn new(a: [f32; 2], b: [f32; 2]) -> Self {
        let tangent = [b[0] - a[0], b[1] - a[1]];
        let length2 = tangent[0] * tangent[0] + tangent[1] * tangent[1];
        Self {
            origin: a,
            tangent,
            inverse_length2: 1. / length2.max(f32::EPSILON),
        }
    }

    fn distance2(&self, x: f32, y: f32) -> f32 {
        let dx = x - self.origin[0];
        let dy = y - self.origin[1];
        let [tx, ty] = self.tangent;
        let t = ((dx * tx + dy * ty) * self.inverse_length2).clamp(0., 1.);
        (dx - t * tx).powi(2) + (dy - t * ty).powi(2)
    }

    fn reserve(&self, map: &mut GrayImage, radius: f32, tag: u8) {
        let bounds = |axis: usize, limit: u32| {
            let a = self.origin[axis];
            let b = a + self.tangent[axis];
            (a.min(b) - radius).floor() as u32..((a.max(b) + radius).ceil() as u32).min(limit)
        };
        let xs = bounds(0, map.width());
        for y in bounds(1, map.height()) {
            for x in xs.clone() {
                if self.distance2(x as f32, y as f32) < radius * radius {
                    let owner = &mut map.get_pixel_mut(x, y)[0];
                    if *owner == UNCLAIMED {
                        *owner = tag;
                    } else if *owner != tag {
                        *owner = SHARED;
                    }
                }
            }
        }
    }
}

impl LiftLimits {
    /// The complete bilinear cell around a projected core sample belongs
    /// to the protection. This is separate from the source texture radius.
    const INTERPOLATION_RADIUS: f32 = std::f32::consts::SQRT_2;
    const MAX_SLOPE: f32 = 0.68;
    // Cover the canonical 5.6%-width cheek sweep without exceeding the
    // slope budget. A small face still needs a few lattice samples between
    // the sampled rim and its stationary exterior.
    const RIM_RATIO: f32 = 0.085;
    const MIN_RIM_GRID_PX: f32 = 3.25;

    pub(in crate::warp) fn for_guard<'g>(
        guard: &'g SemanticWarpGuard,
        analysis: &PhotoAnalysis,
        selected: Option<usize>,
    ) -> Option<&'g Self> {
        guard
            .lift_limits
            .get_or_init(|| Self::build_selected(analysis, guard.w, guard.h, selected, None))
            .as_ref()
    }

    #[inline]
    fn room(&self, [x, y]: [f32; 2]) -> f32 {
        let gx = (x.round() as usize).min(self.width - 1);
        let gy = (y.round() as usize).min(self.height - 1);
        let distance = self.clearance[gy * self.width + gx];
        let subpixel = (x - gx as f32).abs() + (y - gy as f32).abs();
        // A rounded lookup overestimates the clearance of a fractional
        // baseline by at most the offset to that grid sample.
        distance - subpixel - Self::INTERPOLATION_RADIUS - self.source_filter
    }

    #[inline]
    pub(in crate::warp) fn pinned(&self, q: [f32; 2]) -> bool {
        self.room(q) <= 0.0
    }

    /// q is the baseline lookup and delta is the requested change to it,
    /// both in field pixels. Bound the complete segment by a ball free of
    /// protected samples, including thin strands between its midpoint and
    /// endpoint. Leave room for the 0.30 central Jacobian constraint.
    #[inline]
    pub(in crate::warp) fn limit(&self, q: [f32; 2], [dx, dy]: [f32; 2]) -> f32 {
        let available = self.room(q) * Self::MAX_SLOPE;
        if available <= 0.0 {
            return 0.0;
        }
        let length2 = dx * dx + dy * dy;
        if length2 <= available * available {
            1.0
        } else {
            available / length2.sqrt()
        }
    }

    pub(in crate::warp) fn grid_size(&self) -> [usize; 2] {
        [self.width, self.height]
    }

    /// Role-filtered selections must own their result. The shared guard
    /// cache is scoped to the photo and active face, but not role scales.
    pub(in crate::warp) fn build_selected(
        analysis: &PhotoAnalysis,
        width: usize,
        height: usize,
        selected: Option<usize>,
        scales: Option<&[(usize, f32)]>,
    ) -> Option<Self> {
        // The widest texture kernel in S1 covers two source pixels.
        let source_filter = 2.0
            * (width as f32 / analysis.source_width as f32)
                .max(height as f32 / analysis.source_height as f32);
        let mut result = Self {
            width,
            height,
            source_filter,
            clearance: Vec::new(),
        };
        let bank = analysis.bank()?;
        let owners = analysis.slot_faces();
        let mut ribbons = GrayImage::new(width as u32, height as u32);
        let mut regions = Vec::new();
        for (index, face) in analysis.context.faces.iter().enumerate() {
            if !crate::warp::dense::face_participates(index, selected, scales) {
                continue;
            }
            let Some(frame) = FaceFrame::from_face(face) else {
                continue;
            };
            // Resolve the same native or compatible 106-point topology as
            // the UV solver. A rejected neighbor remains an occluder.
            let Some(points) = resolve_194_points(face, Some(&frame)) else {
                continue;
            };
            let tag = owners[..bank.slots()]
                .iter()
                .position(|&id| usize::try_from(id) == Ok(index))
                .map(|slot| (slot + 1) as u8);
            if let Some(region) =
                result.jaw_region(analysis, index, &points[lm194::JAW], &mut ribbons, tag)
            {
                regions.push(region);
            }
        }
        if regions.is_empty() {
            return None;
        }
        let slots: Vec<_> = owners[..bank.slots()]
            .iter()
            .enumerate()
            .filter_map(|(slot, &face)| {
                let rect = bank.rect(slot);
                if !regions
                    .iter()
                    .any(|r| r.intersection(analysis, &ribbons, rect).is_some())
                {
                    return None;
                }
                let region = regions
                    .iter()
                    .find(|r| usize::try_from(face) == Ok(r.index));
                Some(HairSlot {
                    slot,
                    region,
                    fine: analysis.fine_masks.body_hair_owner(slot),
                })
            })
            .collect();
        let mut core = GrayImage::new(width as u32, height as u32);
        for region in &regions {
            region.project(analysis, bank, &slots, &ribbons, &mut core);
        }
        if !core.as_raw().iter().any(|&value| value != 0) {
            return None;
        }
        result.clearance = edt_sq_2d(&core);
        for d in &mut result.clearance {
            *d = d.sqrt();
        }
        Some(result)
    }

    fn jaw_region(
        &self,
        analysis: &PhotoAnalysis,
        index: usize,
        jaw: &[[f32; 2]],
        ribbons: &mut GrayImage,
        tag: Option<u8>,
    ) -> Option<JawRegion> {
        let sx = self.width as f32 / analysis.source_width as f32;
        let sy = self.height as f32 / analysis.source_height as f32;
        let jaw_width = ((jaw[32][0] - jaw[0][0]) * sx).hypot((jaw[32][1] - jaw[0][1]) * sy);
        if !jaw_width.is_finite()
            || jaw_width < f32::EPSILON
            || jaw.iter().flatten().any(|v| !v.is_finite())
        {
            return None;
        }
        let pad = (jaw_width * 0.30).max(4.0);
        let extent = |axis: usize, scale: f32, limit: usize| {
            let p = jaw.iter().map(|xy| (xy[axis] + 0.5) * scale - 0.5);
            let lo = p.clone().fold(f32::INFINITY, f32::min);
            let hi = p.fold(f32::NEG_INFINITY, f32::max);
            ((lo - pad).floor() as usize).min(limit)..((hi + pad).ceil() as usize).min(limit)
        };
        let xs = extent(0, sx, self.width);
        let ys = extent(1, sy, self.height);
        if xs.is_empty() || ys.is_empty() {
            return None;
        }
        let region = JawRegion { index, tag, xs, ys };
        let Some(tag) = tag else {
            // Still cover the moving face's area when searching for nearby
            // hair. Never grant an exemption to an unrelated semantic slot.
            return Some(region);
        };
        let to_grid = |[x, y]: [f32; 2]| [(x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5];
        let seam = (jaw_width * Self::RIM_RATIO).max(Self::MIN_RIM_GRID_PX)
            + Self::INTERPOLATION_RADIUS
            + self.source_filter;
        for pair in jaw.windows(2) {
            RimSegment::new(to_grid(pair[0]), to_grid(pair[1])).reserve(ribbons, seam, tag);
        }
        Some(region)
    }
}

struct HairSlot<'a> {
    slot: usize,
    /// None includes unselected faces, invalid geometry, and body-only slots.
    region: Option<&'a JawRegion>,
    fine: Option<&'a FineMasks>,
}

impl JawRegion {
    fn intersection(
        &self,
        analysis: &PhotoAnalysis,
        grid: &GrayImage,
        [left, top, right, bottom]: [usize; 4],
    ) -> Option<[usize; 4]> {
        let (width, height) = (grid.width() as usize, grid.height() as usize);
        let pw = analysis.proxy_width as usize;
        let ph = analysis.proxy_height as usize;
        let x0 = left.max(self.xs.start * pw / width);
        let x1 = right.min((self.xs.end * pw).div_ceil(width));
        let y0 = top.max(self.ys.start * ph / height);
        let y1 = bottom.min((self.ys.end * ph).div_ceil(height));
        (x0 < x1 && y0 < y1).then_some([x0, y0, x1, y1])
    }

    fn project(
        &self,
        analysis: &PhotoAnalysis,
        bank: Bank<'_>,
        slots: &[HairSlot<'_>],
        ribbons: &GrayImage,
        core: &mut GrayImage,
    ) {
        let (xs, ys) = (&self.xs, &self.ys);
        let (width, height) = (core.width() as usize, core.height() as usize);
        let core: &mut [u8] = core;
        let pw = analysis.proxy_width as usize;
        let ph = analysis.proxy_height as usize;
        let hat = analysis.hat_mask.as_deref().filter(|v| v.len() == pw * ph);
        // Keep both maxima over the same footprint. A lone fringe pixel
        // must not override the visible skin in the rest of a coarse cell.
        let mut owner_cell = vec![[0u8; 2]; xs.len() * ys.len()];
        for &HairSlot { slot, region, fine } in slots {
            let Some([x0, y0, x1, y1]) = self.intersection(analysis, ribbons, bank.rect(slot))
            else {
                continue;
            };
            let owner = region.is_some_and(|r| r.index == self.index);
            for y in y0..y1 {
                let gy = ((2 * y + 1) * height / (2 * ph)).clamp(ys.start, ys.end - 1);
                for x in x0..x1 {
                    let gx = ((2 * x + 1) * width / (2 * pw)).clamp(xs.start, xs.end - 1);
                    let pixel = y * pw + x;
                    let cell = gy * width + gx;
                    let claim = ribbons.as_raw()[cell];
                    if hat.is_some_and(|v| v[pixel] >= OCCLUDER_MIN)
                        && (claim == UNCLAIMED || claim == SHARED)
                    {
                        core[cell] = 255;
                    }
                    // A selected neighbor evaluates its own complete footprint.
                    // Inside another person's ribbon, retain the same strong
                    // occlusion evidence as when that person is edited alone.
                    let crossing = claim != UNCLAIMED && region.and_then(|r| r.tag) != Some(claim);
                    if !owner
                        && !crossing
                        && region.is_some_and(|r| r.xs.contains(&gx) && r.ys.contains(&gy))
                    {
                        continue;
                    }
                    let planes = bank.slot(pixel, slot);
                    let fused = planes[Sem::Hair as usize];
                    let body = fine.map_or(fused, |f| {
                        f.sample(x as u32, y as u32, FineSemantic::BodyHairOwner)
                    });
                    if crossing && body >= OCCLUDER_MIN {
                        core[cell] = 255;
                    } else if owner {
                        let [hair, skin] =
                            &mut owner_cell[(gy - ys.start) * xs.len() + gx - xs.start];
                        *hair = (*hair).max(fused).max(body);
                        *skin = (*skin).max(planes[Sem::FaceSkin as usize]);
                    } else if region.is_some() {
                        // The rest of a participating owner's hair may
                        // extend outside its own jaw window into this one.
                        let hair = fused.max(body);
                        if hair >= STRAND_MIN && hair > planes[Sem::FaceSkin as usize] {
                            core[cell] = 255;
                        }
                    } else if body >= OCCLUDER_MIN {
                        // Inactive and unlocatable owners have no ribbon.
                        // This decision is irreversible within this map.
                        core[cell] = 255;
                    }
                }
            }
        }
        for (i, [hair, skin]) in owner_cell.into_iter().enumerate() {
            if hair >= STRAND_MIN && hair > skin {
                let x = xs.start + i % xs.len();
                let y = ys.start + i / xs.len();
                let cell = y * width + x;
                if Some(ribbons.as_raw()[cell]) != self.tag {
                    core[cell] = 255;
                }
            }
        }
    }
}
