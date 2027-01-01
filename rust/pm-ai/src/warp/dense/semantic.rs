//! Immutable semantic views used by the face warp. Keep the materialization
//! order here, separate from each effect's spatial rules and the sample loop.
mod cache;
mod coverage;
mod evidence;
mod eyes;
mod features;
mod flow;
mod jaw;
mod sampling;

use super::filters::{box_blur_f32, dilate_max_f32};
use super::smoothstep;
use crate::analyzer::PhotoAnalysis;
use cache::Demand;
use std::sync::OnceLock;

#[cfg(test)]
pub(super) use pm_render_contract::semantics::BANK_STRIDE;

use coverage::{Feathered, WholeFace};
use evidence::{Evidence, Scale};
#[cfg(test)]
pub(super) use evidence::{
    SEM_BACKGROUND, SEM_BODY_SKIN, SEM_CLOTHES, SEM_EYES, SEM_FACE_SKIN, SEM_HAIR, SEM_LIPS,
    SEM_WHOLE_PERSON,
};
use features::{Eyewear, Head};
use flow::FlowMasks;
use jaw::{Jaw, JawSupport};

/// Per-face semantic eye-area and eyewear-overlap statistics for eye-symmetry gating.
#[derive(Clone, Copy, Debug)]
pub(in crate::warp) struct EyeSymSemanticStats {
    /// Left-eye semantic coverage integral normalized to canonical 768x768 uint8 sum units.
    pub sum_l_768: f32,
    /// Right-eye semantic coverage integral normalized to canonical 768x768 uint8 sum units.
    pub sum_r_768: f32,
    /// True when detected eyeglasses overlap either eye ROI above the suppression threshold.
    pub glass_overlap: bool,
}

/// Precomputed pixel-accurate semantic protection maps at dense warp field resolution.
pub(in crate::warp) struct SemanticWarpGuard {
    pub(super) w: usize,
    pub(super) h: usize,
    eyewear: Eyewear,
    /// `1.0` across the entire face (skin + eyes/brows/lips/teeth) for conformal `SmallFaceField`;
    /// gently feathers into near hairline/neck while locking background, clothes, and fingers/hands.
    small_face_allow: Vec<f32>,
    /// Crisp `1.0` on exposed teeth (`SEM_TEETH`) for open-mouth smile & mouth-width protection.
    teeth_lock: Vec<f32>,
    /// Dilated hand/finger occlusion guard; clothes are gated separately.
    solid_occ: Vec<f32>,
    /// Feathered pure scene background mask (`[0, 1]`, `bg_smooth`) outside `WholePerson`.
    bg_pure: Vec<f32>,
    /// Hard Dirichlet pin mask (`1` on confirmed hand/solid-occluder pixels) preventing Jacobian
    /// relaxation from diffusing neighbor displacement back into rigid fingers/hands.
    hand_pin_mask: Vec<u8>,
    /// True iff `hand_pin_mask` contains at least one pinned occluder pixel.
    has_hand_pin: bool,
    /// These views are absent only for the isolated smile kernels and their hand pins.
    shapes: Option<ShapeViews>,
    pub(super) lift_limits: OnceLock<Option<crate::warp::dense::execute::LiftLimits>>,
}

/// Additional shape materials. No field is initialized lazily during sampling.
struct ShapeViews {
    /// `1.0` on face/neck skin + narrow jaw silhouette feather; smoothly damped on clothes/hands/bg.
    contour_allow: Vec<f32>,
    jaw: Jaw,
    head: Head,
    cheek: FlowMasks,
    fluency: FlowMasks,
    /// Unblurred foreground person/face coverage (`max(whole_person, face_skin)`) for face-level
    /// foreground filtering of non-subject background detections.
    person_fg: Vec<f32>,
    /// `1.0` on eyes/brows/lips/teeth (feathered); `0.0` elsewhere.
    organ_lock: Vec<f32>,
    /// Smooth hair probability map `[0, 1]` for semantic hairline & cranial crown ray detection.
    hair_map: Vec<f32>,
    /// Crisp `1.0` on eyes/eyelids (`SEM_EYES`) for nasal-radix & brow protection.
    eye_lock: Vec<f32>,
    /// Unblurred area-preserving additive eye coverage (`sclera + iris`) for wink/occlusion gating.
    eyes_raw: Vec<f32>,
    /// Lightly dilated & feathered eyebrow lock (`[0, 1]`) keeping brow arches stationary under eye ops.
    brow_lock: Vec<f32>,
    /// Gentle pure-background damping (`[0, 0.85]`) without hair-gate cliffs near bangs.
    bg_lock: Vec<f32>,
    /// Pure smooth face-skin probability `[0, 1]` (`SEM_FACE_SKIN`) for cheek contour visibility tracing.
    face_skin_map: Vec<f32>,
    /// Chin-only protection, excluding the hand dilation halo on confident face skin.
    chin_occ: Vec<f32>,
    /// Rigid surfaces only, before hands are combined into the general occlusion map.
    chin_material: Vec<f32>,
    /// Face-width-proportional smooth hand/solid-occluder taper (`0.0` on hands/fingers, ramping
    /// smoothly to `1.0` across ~10% face width into adjacent cheek skin without step cliffs).
    hand_occ_keep: Vec<f32>,
    /// Source-ray safety mask for face slimming (`0.0` on clothes/collars, inner organs, and
    /// eyeglasses; `1.0` on cheek skin, cheek-hugging hair, and background).
    face_slim_src_keep: Vec<f32>,
    /// Soft foreground hand/body-skin occluder mask (`[0, 1]`) for hand-vs-background anti-bite.
    hand_soft: Vec<f32>,
    /// Dedicated head-wear semantic from `PhotoAnalysis::hat_mask` (`SOFT_HAT`, decoupled from
    /// body clothing) with scale-invariant feathering; holds hats rigid in cranial meshes.
    headwear: Vec<f32>,
}

impl SemanticWarpGuard {
    #[inline]
    fn shapes(&self) -> &ShapeViews {
        self.shapes
            .as_ref()
            .expect("shape sampling requires the complete guard plan")
    }

    fn from_analysis(
        analysis: &PhotoAnalysis,
        bank: pm_render_contract::semantics::Bank<'_>,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
        demand: Demand,
    ) -> Option<Self> {
        let mut raw = Evidence::project(analysis, bank, active_face, field_w, field_h, demand)?;
        let scale = Scale::measure(analysis, active_face, field_w, field_h);
        let soft = Feathered::build(&mut raw, scale);
        let whole = WholeFace::build(&raw, &soft, scale);
        features::feather_teeth(&mut raw, scale);
        let eyewear = Eyewear::build(&mut raw, scale);
        let solid_occ = features::solid_occlusion(&raw, scale);

        let shapes = if demand.complete() {
            let contour_allow = coverage::contour(&raw, &soft, scale);
            let support = JawSupport::build(&mut raw, scale, &soft, analysis, active_face);
            let jaw = support.destination(&raw, scale, &soft, &whole, analysis);
            let head = Head::build(&raw, &soft, scale);
            sampling::gaussian_blur_f32(&mut raw.hat_map, field_w, field_h, scale.max_dim * 0.006);
            features::feather_eyes(&mut raw, scale);
            let brow_lock = features::brows(&raw, scale);
            let bg_lock = features::background(&raw);
            let chin_occ = features::chin_occlusion(&mut raw, &solid_occ);
            let cheek = FlowMasks::cheek(&raw, scale);
            let (fluency, hand_soft) = FlowMasks::fluency(
                &raw,
                scale,
                &soft,
                &support.face_slim_bg_keep,
                &eyewear.glasses_lock,
            );
            let face_slim_src_keep = support.source(&raw, &soft, &eyewear.glasses_lock);
            features::feather_skin(&mut raw, scale);
            Some(ShapeViews {
                jaw,
                head,
                cheek,
                fluency,
                contour_allow,
                person_fg: raw.person_fg,
                organ_lock: raw.organ_lock,
                hair_map: soft.hair_smooth,
                eye_lock: raw.eye_lock,
                eyes_raw: raw.eyes_raw,
                brow_lock,
                bg_lock,
                face_skin_map: raw.face_skin_map,
                chin_occ,
                chin_material: raw.chin_material,
                hand_occ_keep: soft.hand_occ_keep,
                face_slim_src_keep,
                hand_soft,
                headwear: raw.hat_map,
            })
        } else {
            None
        };
        Some(Self {
            w: field_w,
            h: field_h,
            small_face_allow: whole.small_face_allow,
            teeth_lock: raw.teeth_lock,
            eyewear,
            solid_occ,
            bg_pure: raw.bg_smooth,
            hand_pin_mask: soft.hand_pin_mask,
            has_hand_pin: soft.has_hand_pin,
            shapes,
            lift_limits: OnceLock::new(),
        })
    }

    #[inline]
    fn sample_chan(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
        let cx = fx.clamp(0.0, (w - 1) as f32);
        let cy = fy.clamp(0.0, (h - 1) as f32);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;
        let top = buf[y0 * w + x0] + (buf[y0 * w + x1] - buf[y0 * w + x0]) * tx;
        let bot = buf[y1 * w + x0] + (buf[y1 * w + x1] - buf[y1 * w + x0]) * tx;
        top + (bot - top) * ty
    }

    #[inline]
    pub(in crate::warp) fn contour_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().contour_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn face_slim_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().jaw.face_slim_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn face_fg_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().person_fg, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn small_face_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.small_face_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn head_narrow_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().jaw.head_narrow_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn organ_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().organ_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn teeth_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.teeth_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn eye_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().eye_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn glasses_lock_at(&self, fx: f32, fy: f32) -> f32 {
        if !self.eyewear.has_glasses {
            return 0.0;
        }
        Self::sample_chan(&self.eyewear.glasses_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn eye_glasses_lock_at(&self, fx: f32, fy: f32) -> f32 {
        match self.eyewear.eye_glasses_lock.as_deref() {
            Some([]) => 0.0,
            Some(plane) => Self::sample_chan(plane, self.w, self.h, fx, fy),
            None => self.glasses_lock_at(fx, fy),
        }
    }

    #[inline]
    pub(super) fn brow_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().brow_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn bg_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().bg_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn hair_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().hair_map, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn face_core_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().head.face_core_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn head_allow_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().head.head_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn face_skin_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().face_skin_map, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn solid_occ_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.solid_occ, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn headwear_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().headwear, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn chin_material_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().chin_material, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn chin_occ_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().chin_occ, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn cheek_zone_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().cheek.allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn cheek_src_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().cheek.source_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn fluency_512_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().fluency.allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn fluency_512_src_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().fluency.source_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn hand_occ_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().hand_occ_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn face_slim_src_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().face_slim_src_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn hand_mask_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.shapes().hand_soft, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn pure_bg_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.bg_pure, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn glasses_lock_val_at(&self, fx: f32, fy: f32) -> f32 {
        self.glasses_lock_at(fx, fy)
    }

    #[inline]
    pub(super) fn hand_pin_mask(&self) -> Option<&[u8]> {
        self.has_hand_pin.then_some(self.hand_pin_mask.as_slice())
    }

    pub(in crate::warp) fn lift_contact_at(&self, x: f32, y: f32) -> f32 {
        let (i, j) = (
            (x.round() as usize).min(self.w - 1),
            (y.round() as usize).min(self.h - 1),
        );
        self.shapes().jaw.lift_contact[j * self.w + i] as f32 / 255.
    }

    pub(in crate::warp) fn jaw_keep_at(&self, x: f32, y: f32) -> f32 {
        self.jaw_keep(
            (x.round() as usize).min(self.w - 1),
            (y.round() as usize).min(self.h - 1),
        )
    }

    pub(in crate::warp) fn jaw_keep(&self, x: usize, y: usize) -> f32 {
        self.shapes().jaw.jaw_keep[y * self.w + x] as f32 / 255.
    }

    pub(super) fn face_slim_pin_mask(&self) -> &[u8] {
        &self.shapes().jaw.face_slim_pin
    }
}
