use super::*;
use anyhow::Context as _;
use pm_ai::{analyzer::PhotoAnalysis, retouch_endpoint::SourceMask};
#[cfg(test)]
use pm_engine::crop::CropFrame;
use pm_engine::crop::SourceSize;
use pm_render_contract::semantics::{BANK_STRIDE, DENSE_SLOTS, PERSON_SLOTS, SEMANTICS_PER_SLOT};

mod affine;
mod clothes;
pub(super) use clothes::{ClothesWrinkleStage, GarmentGuard};
mod cw_v6;
pub(super) use cw_v6::CwV6;
mod delta;
mod eyelid_v2;
pub(super) use eyelid_v2::EyelidV2;
mod flyaway;
mod glasses;
pub(super) use glasses::Glasses;
mod hair_bounds;
mod hair_gloss;
mod hair_gray;
mod hair_color_unify;
mod hair_part;
mod hair_smooth;
pub(super) use hair_smooth::HairSmooth;
mod jawline;
pub(super) use jawline::Jawline;
mod jw_v6;
pub(super) use jw_v6::JwV6;
mod hyq;
pub(super) use hyq::Hyq;
mod qyd;
pub(super) use qyd::Qyd;
mod qyg_v21;
pub(super) use qyg_v21::QygV21;
mod skin_db;
pub(super) use skin_db::SkinDbStage;
mod sxb_v2;
pub(super) use sxb_v2::SxbV2;
mod wrinkles_323;
pub(super) use wrinkles_323::{Wrinkle323Zone, Wrinkles323Stage};
pub(crate) use wrinkles_323::clear_shared_cache as clear_wrinkles323_shared_cache;
mod mask_cache;
mod occlusion;
pub(super) use flyaway::refine_flyaways;
pub(crate) mod preprocess;
mod resize;
mod rois;
mod source_crop;
mod stretch_marks;
mod tattoo;
mod teeth;
pub(super) use teeth::Teeth;
mod textured;
#[cfg(test)]
mod tests;

pub(super) use delta::{
    can_use_gpu512_for_stage, gpu512_deltas, sparse_deltas, sparse_deltas_from_cached,
    wrinkle_roi_key, wrinkle_stage_prefix_hash, CachedFeatureDelta512, QYG_GLINT_ACT_HI,
    QYG_GLINT_ACT_LO, QYG_GLINT_ATTENUATION,
};
#[allow(unused_imports)]
pub(super) use source_crop::{resize_base_roi, resized_source_for_stage};
pub(super) use textured::Textured;
use crate::retouch::registry::{is_tiled_stage, StageId};

fn makeup_field(
    analysis: &PhotoAnalysis,
    active_face: f32,
    decoded: Option<&pm_engine::DecodedImage>,
) -> Vec<f32> {
    let field = crate::retouch::makeup_protect::makeup_field(analysis, active_face, decoded);
    // Avoid a full CPU projection / GPU atlas for a certified empty plane.
    if decoded.is_some() && !field.iter().any(|&m| m > 0.) {
        Vec::new()
    } else {
        field
    }
}

/// The producer omits zero masks. Missing material is safe only with the same proof.
pub(super) fn empty_preview_roi(cache: &mut Cache, roi: Roi, edge: usize) -> Result<bool> {
    Ok(!mask_cache::roi_mask_cached_with_gate(cache, roi, roi.rect, edge, false)?.any_nonzero)
}

pub(crate) fn features_enabled_with_dir(p: &AdjustParams, dir: Option<&Path>) -> bool {
    released_degrees(p, dir)
        .iter()
        .enumerate()
        .any(|(i, &d)| d != 0.0 && !is_tiled_stage(i))
}
pub(super) fn shape_warp_active(p: &AdjustParams) -> bool {
    crate::masks::liquify_params_from_adjust(p).any_active()
        || p.long_legs != 0.0
        || p.body_height != 0.0
        || p.distortion != 0.0
        || p.keystone_v != 0.0
        || p.keystone_h != 0.0
}
/// Retain the public availability check; no controls currently require a geometry veto.
pub fn validate_feature_geometry(_p: &AdjustParams) -> Result<()> {
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::retouch) enum FootSide {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::retouch) enum MaskMode {
    Standard,
    StrictMole,
    BlemishVisibleEyeSafe,
    IncludeLips,
    TeethDilated(usize),
    HairDilated(usize),
    HairGloss,
    HairGray,
    HairColorUnify,
    HairHalo,
    HairPersonHalo,
    UpperEyelidOnly,
    EyeSclera,
    EyelidCrease,
    BodySkinFillInkHoles,
    BodyBlemish,
    StretchMarks,
    FaceSkinNoMakeupProtect,
    MakeupRemoval,
    NeckSkinClean,
    BodySkinClean,
    BodySkinUnify,
    FaceRefClean,
    FootLowerLegClean(FootSide),
    ArmpitFold,
    ClavicleChest,
}

impl MaskMode {
    pub(in crate::retouch) const fn encode_parts(self) -> (u8, u64) {
        match self {
            Self::Standard => (0, 0),
            Self::StrictMole => (1, 2), // Source-oriented mole inference.
            Self::BlemishVisibleEyeSafe => (14, 2), // Source-oriented inference and split masks.
            Self::IncludeLips => (2, 1),
            Self::TeethDilated(r) => (3, r as u64),
            Self::HairDilated(r) => (4, r as u64),
            Self::HairGloss => (19, 1),
            Self::HairGray => (20, 1),
            Self::HairColorUnify => (21, 2),
            Self::HairHalo => (5, 3), // Upright endpoints and complementary person split.
            Self::HairPersonHalo => (8, 3),
            Self::UpperEyelidOnly => (6, 0),
            Self::EyeSclera => (7, 1),
            Self::EyelidCrease => (9, 1),
            Self::BodySkinFillInkHoles => (10, 1),
            Self::BodyBlemish => (22, 1),
            Self::StretchMarks => (23, 1),
            Self::FaceSkinNoMakeupProtect => (12, 6), // Upright plump/unify, pigment and hand-edge protection.
            Self::MakeupRemoval => (13, 1), // Upright RGBM and protected occluders.
            Self::NeckSkinClean => (15, 0),
            Self::BodySkinClean => (16, 0),
            Self::BodySkinUnify => (24, 1), // Includes exposed neck, distinct from body smoothing.
            Self::FaceRefClean => (17, 0),
            Self::FootLowerLegClean(side) => (18, side as u64),
            Self::ArmpitFold => (26, 3),
            Self::ClavicleChest => (27, 1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct RoiMaskKey {
    rect: [u32; 4],
    edge: usize,
    slot: usize,
    semantic: usize,
    iris: bool,
    mode: MaskMode,
}

pub(super) struct CachedRoiMask {
    mask_512: SourceMask,
    preserved_512: Option<SourceMask>,
    any_nonzero: bool,
    /// Per-pixel allow gate (`1` = allowed, `0` = strictly protected) at exact ROI dimensions `(r-l)x(b-t)`.
    gate_roi: Vec<u8>,
    /// Shared counter follows the prepared Arc into the actual foreground cache-hit path.
    preprocess_hits: Option<Arc<std::sync::atomic::AtomicU64>>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Roi {
    pub(crate) rect: [u32; 4],
    pub(crate) slot: usize,
    pub(crate) semantic: usize,
    pub(crate) iris: bool,
    pub(in crate::retouch) mode: MaskMode,
}
// Context owns the analysis Arc, so retain validated offsets rather than a self-borrowing Bank.
struct SlotLayout {
    rect: [usize; 4],
    start: usize,
}

pub(crate) struct Context {
    pub(crate) analysis: Arc<PhotoAnalysis>,
    pub(in crate::retouch) slot_faces: [i32; PERSON_SLOTS],
    slots: Vec<SlotLayout>,
    background: Vec<u8>,
    #[cfg(test)]
    pub(crate) crop: CropFrame,
    // Keep the exact discrete transform separate from straighten and lens geometry.
    crop_orientation: (u8, bool, bool),
    pub(crate) canvas: (u32, u32),
    pub(crate) origin: [u32; 2],
    prepare_access: Option<preprocess::PrepareAccess>,
    prepare_geometry: [u8; 32],
    pub(crate) geometry: crate::masks::OutputToSourceMapper,
    projection_error: std::sync::Mutex<Option<String>>,
    makeup_protect: bool,
    makeup_proxy: Vec<f32>,
    warp_active: bool,
    heads: Vec<Roi>,
    blemish_visible_heads: std::sync::OnceLock<Vec<Roi>>,
    plump_heads: std::sync::OnceLock<Vec<Roi>>,
    makeup_removal_heads: std::sync::OnceLock<Vec<Roi>>,
    wrinkle_heads: std::sync::OnceLock<Vec<Roi>>,
    eye_face_heads: std::sync::OnceLock<Vec<Roi>>,
    sypt_heads: std::sync::OnceLock<Vec<Roi>>,
    quzhi_heads: std::sync::OnceLock<Vec<Roi>>,
    lip_heads: std::sync::OnceLock<Vec<Roi>>,
    teeth_heads: std::sync::OnceLock<Vec<Roi>>,
    mouth_teeth_rois: std::sync::OnceLock<Vec<Roi>>,
    full_heads: Vec<Roi>,
    neck_heads: std::sync::OnceLock<Vec<Roi>>,
    sxb_heads: std::sync::OnceLock<Vec<Roi>>,
    clavicles: std::sync::OnceLock<Vec<Roi>>,
    bodies: Vec<Roi>,
    body_macro_rois: std::sync::OnceLock<Vec<Roi>>,
    body_unify_rois: std::sync::OnceLock<Vec<Roi>>,
    body_blemish_rois: std::sync::OnceLock<Vec<Roi>>,
    body_blemish_skin: std::sync::OnceLock<Vec<Roi>>,
    body_medium_tile_rois: std::sync::OnceLock<Vec<Roi>>,
    tattoo_bodies: std::sync::OnceLock<Vec<Roi>>,
    tattoo_hands: std::sync::OnceLock<Vec<u8>>,
    upper_bodies: std::sync::OnceLock<Vec<Roi>>,
    hands: std::sync::OnceLock<Vec<Roi>>,
    feet: std::sync::OnceLock<Vec<Roi>>,
    stretch_marks: std::sync::OnceLock<stretch_marks::StretchMarks>,
    eyes: Vec<Roi>,
    undereye_rois: std::sync::OnceLock<Vec<Roi>>,
    eyelid_eyes: std::sync::OnceLock<Vec<Roi>>,
    eye_hxs_rois: std::sync::OnceLock<Vec<Roi>>,
    hairs: Vec<Roi>,
    hair_gloss: std::sync::OnceLock<hair_gloss::HairGloss>,
    hair_gray: std::sync::OnceLock<hair_gray::HairGray>,
    hair_color: std::sync::OnceLock<hair_color_unify::HairColor>,
    hair_parts: std::sync::OnceLock<Vec<Roi>>,
    hair_halos: std::sync::OnceLock<(Vec<Roi>, Vec<Roi>)>,
    raw_bounds: [[[usize; 4]; 4]; PERSON_SLOTS],
    active_face: Option<i32>,
    pub(in crate::retouch) role_policy: pm_ai::person_role::RoleBeautyPolicy,
    pub(in crate::retouch) face_roles: Vec<pm_ai::person_role::PersonRolePrediction>,
    clothes: std::sync::OnceLock<Vec<Roi>>,
    /// Background-built preview skin masks; consumed once by the matching foreground request.
    prebuilt_skin: std::sync::Mutex<Option<PrebuiltSkinMasks>>,
}

pub(super) struct PrebuiltSkinMasks {
    width: u32,
    height: u32,
    active_face_bits: u32,
    masks: [Option<Pixels>; 2],
}
impl Context {
    #[inline]
    fn orientation(&self) -> pm_render_contract::orientation::Orientation {
        pm_render_contract::orientation::Orientation::new(self.crop_orientation)
    }

    pub(in crate::retouch) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(in crate::retouch) fn face_selected(&self, face_id: i32) -> bool {
        crate::retouch::role_routing::face_selected(
            &self.role_policy,
            &self.face_roles,
            self.active_face,
            face_id,
        )
    }

    fn strip_landmarks(&self, id: i32, full: (u32, u32)) -> Result<Option<Vec<[f32; 2]>>> {
        let Some(lm) = self.analysis.context.faces.get(id as usize)
            .and_then(|f| f.landmarks_194.as_deref())
            .and_then(|p| p.get(..142))
        else {
            return Ok(None);
        };
        if !lm.iter().flatten().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let mut points = lm.to_vec();
        for p in &mut points {
            if self.geometry.is_identity() {
                p[0] *= full.0 as f32 / self.analysis.source_width.max(1) as f32;
                p[1] *= full.1 as f32 / self.analysis.source_height.max(1) as f32;
            } else {
                let (u, v) = self.geometry.source_to_output_norm(p[0] + 0.5, p[1] + 0.5)?;
                *p = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
            }
        }
        Ok(Some(points))
    }

    #[inline]
    pub(in crate::retouch) fn face_stage_scale(&self, face_id: i32, stage_id: StageId) -> f32 {
        crate::retouch::role_routing::face_stage_scale(
            &self.role_policy,
            &self.face_roles,
            self.active_face,
            face_id,
            stage_id,
        )
    }

    #[inline]
    pub(in crate::retouch) fn slot_stage_scale(&self, slot: usize, stage_id: StageId) -> f32 {
        let Some(&face_id) = self.slot_faces.get(slot) else {
            return 1.0;
        };
        self.face_stage_scale(face_id, stage_id)
    }

    #[inline]
    fn slot_pixel(&self, i: usize, slot: usize) -> &[u8] {
        let Some(layout) = self.slots.get(slot) else { return &[0; SEMANTICS_PER_SLOT] };
        let offset = if self.slots.len() == DENSE_SLOTS {
            i * BANK_STRIDE + slot * SEMANTICS_PER_SLOT
        } else {
            let [l, t, r, b] = layout.rect;
            let w = self.analysis.proxy_width as usize;
            let (x, y) = (i % w, i / w);
            if x < l || y < t || x >= r || y >= b {
                return &[0; SEMANTICS_PER_SLOT];
            }
            layout.start + ((y - t) * (r - l) + x - l) * SEMANTICS_PER_SLOT
        };
        &self.analysis.local_tone_bank.as_deref().unwrap()[offset..][..SEMANTICS_PER_SLOT]
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn new(
        analysis: Arc<PhotoAnalysis>,
        p: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Self> {
        Self::new_with_optical(analysis, p, canvas, None, None)
    }

    pub(super) fn new_with_optical(
        analysis: Arc<PhotoAnalysis>,
        p: &AdjustParams,
        canvas: (u32, u32),
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
        decoded: Option<&pm_engine::DecodedImage>,
    ) -> Result<Self> {
        validate_feature_geometry(p)?;
        let bank = analysis.bank().context("当前局部精修模型需要有效的人像语义蒙版，请重新执行AI分析")?;
        let w = analysis.proxy_width as usize;
        let slots = (0..bank.slots()).map(|slot| {
            let rect = bank.rect(slot);
            let start = bank.offset(rect[1] * w + rect[0], slot).unwrap_or_default();
            SlotLayout { rect, start }
        }).collect();
        let background = if bank.slots() > DENSE_SLOTS {
            (0..w * analysis.proxy_height as usize).map(|i| bank.background(i)).collect()
        } else {
            Vec::new()
        };
        let raw_bounds = Self::scan_semantic_bounds(bank, w, analysis.proxy_height as usize);
        let crop = p
            .crop
            .frame(SourceSize {
                width: analysis.source_width,
                height: analysis.source_height,
            })
            .map_err(|e| anyhow!(e))?;
        #[cfg(not(test))]
        let _ = crop;
        let makeup_protect = p.makeup_protect > 0.5;
        let makeup_proxy = if makeup_protect {
            makeup_field(&analysis, p.active_face, decoded)
        } else {
            Vec::new()
        };
        let optical_warp_active = optical.as_ref().is_some_and(|l| l.has_geometry_warp());
        let warp_active = shape_warp_active(p) || optical_warp_active;
        let geometry =
            crate::masks::OutputToSourceMapper::new(&analysis, p)?.with_optical(optical.clone());
        let prepare_geometry =
            preprocess::geometry_digest_with_optical(&analysis, p, optical.as_deref())?;
        let role_policy = crate::retouch::role_routing::policy_from_params(p);
        let face_roles = pm_ai::person_role::roles_for_analysis(&analysis);
        let mut context = Self {
            slot_faces: analysis.slot_faces(),
            slots,
            background,
            analysis,
            #[cfg(test)]
            crop,
            crop_orientation: (p.crop.quarter_turns, p.crop.flip_h, p.crop.flip_v),
            canvas,
            origin: [0, 0],
            prepare_access: None,
            prepare_geometry,
            geometry,
            projection_error: std::sync::Mutex::new(None),
            makeup_protect,
            makeup_proxy,
            warp_active,
            heads: vec![],
            blemish_visible_heads: std::sync::OnceLock::new(),
            plump_heads: std::sync::OnceLock::new(),
            makeup_removal_heads: std::sync::OnceLock::new(),
            wrinkle_heads: std::sync::OnceLock::new(),
            eye_face_heads: std::sync::OnceLock::new(),
            sypt_heads: std::sync::OnceLock::new(),
            quzhi_heads: std::sync::OnceLock::new(),
            lip_heads: std::sync::OnceLock::new(),
            teeth_heads: std::sync::OnceLock::new(),
            mouth_teeth_rois: std::sync::OnceLock::new(),
            full_heads: vec![],
            neck_heads: std::sync::OnceLock::new(),
            sxb_heads: std::sync::OnceLock::new(),
            clavicles: std::sync::OnceLock::new(),
            bodies: vec![],
            body_macro_rois: std::sync::OnceLock::new(),
            body_unify_rois: std::sync::OnceLock::new(),
            body_blemish_rois: std::sync::OnceLock::new(),
            body_blemish_skin: std::sync::OnceLock::new(),
            body_medium_tile_rois: std::sync::OnceLock::new(),
            tattoo_bodies: std::sync::OnceLock::new(),
            tattoo_hands: std::sync::OnceLock::new(),
            upper_bodies: std::sync::OnceLock::new(),
            hands: std::sync::OnceLock::new(),
            feet: std::sync::OnceLock::new(),
            stretch_marks: std::sync::OnceLock::new(),
            eyes: vec![],
            undereye_rois: std::sync::OnceLock::new(),
            eyelid_eyes: std::sync::OnceLock::new(),
            eye_hxs_rois: std::sync::OnceLock::new(),
            hairs: vec![],
            hair_gloss: std::sync::OnceLock::new(),
            hair_gray: std::sync::OnceLock::new(),
            hair_color: std::sync::OnceLock::new(),
            hair_parts: std::sync::OnceLock::new(),
            hair_halos: std::sync::OnceLock::new(),
            raw_bounds,
            active_face: (p.active_face >= 0.0).then_some(p.active_face as i32),
            role_policy,
            face_roles,
            clothes: std::sync::OnceLock::new(),
            prebuilt_skin: std::sync::Mutex::new(None),
        };
        let head_exp = if warp_active { 1.55 } else { 1.4 };
        let full_head_exp = if warp_active { 1.95 } else { 1.8 };
        let hair_exp = if warp_active { 1.45 } else { 1.35 };
        let body_exp = if warp_active { 1.2 } else { 1.1 };
        for slot in 0..context.slot_count() {
            let face_id = context.slot_faces[slot];
            if !context.face_selected(face_id) {
                continue;
            }
            if let Some(rect) = context.project_raw_bound(slot, 1, head_exp) {
                context.heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            if let Some(rect) = context.project_raw_bound(slot, 1, full_head_exp) {
                context.full_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 2,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            if let Some(rect) = context.project_raw_bound(slot, 3, hair_exp) {
                context.hairs.push(Roi {
                    rect,
                    slot,
                    semantic: 5,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            if let Some(rect) = context.project_raw_bound(slot, 2, body_exp) {
                context.bodies.push(Roi {
                    rect,
                    slot,
                    semantic: 4,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            if let Some(regions) = usize::try_from(face_id)
                .ok()
                .and_then(|id| context.analysis.context.faces.get(id))
                .and_then(|f| f.regions)
            {
                for [cx, cy, radius] in [regions.eye_l, regions.eye_r] {
                    if radius <= 0.0 {
                        continue;
                    }
                    // The current 106-landmark eye regions replace training's 68-point eye crop.
                    let r = radius as f64 * 2.0;
                    if let Some(rect) = context.project(
                        [
                            cx as f64 + 0.5 - r,
                            cy as f64 + 0.5 - r,
                            cx as f64 + 0.5 + r,
                            cy as f64 + 0.5 + r,
                        ],
                        1.0,
                    ) {
                        context.eyes.push(Roi {
                            rect,
                            slot,
                            semantic: 15,
                            iris: true,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
        }
        if warp_active {
            context.rois(StageId::BodyBlemish.index());
            context.rois(StageId::HairFlyaway.index());
        }
        context.check_projection()?;
        Ok(context)
    }
}

/// Area-project signed native deltas once, with the same sample grid for tiles and previews.
fn project_native<'a>(
    full: (u32, u32), patches: impl Iterator<Item = ([u32; 4], &'a [i16])>,
    frame: &mut Frame, canvas: [u32; 2], origin: [u32; 2], cancel: &CancellationToken,
) -> Result<()> {
    let sx = full.0 as f64 / canvas[0] as f64;
    let sy = full.1 as f64 / canvas[1] as f64;
    let stride = frame.width as usize;
    let exact = canvas == [full.0, full.1];
    for (rect, delta) in patches {
        cancel.check()?;
        let [l, t, r, b] = rect;
        let left = origin[0].max((l as f64 / sx).floor() as u32);
        let right = (origin[0] + frame.width).min((r as f64 / sx).ceil() as u32);
        let top = origin[1].max((t as f64 / sy).floor() as u32);
        let bottom = (origin[1] + frame.height).min((b as f64 / sy).ceil() as u32);
        if right <= left || bottom <= top {
            continue;
        }
        let rw = (r - l) as usize;
        let y_start = (top - origin[1]) as usize;
        let row_count = (bottom - top) as usize;
        let rgba_slice = &mut frame.rgba[y_start * stride * 4..(y_start + row_count) * stride * 4];
        if exact {
            rgba_slice
                .par_chunks_exact_mut(stride * 4)
                .enumerate()
                .for_each(|(dy, row)| {
                    let y = top + dy as u32;
                    let row_q = (y - t) as usize * rw;
                    for x in left..right {
                        let j = (x - origin[0]) as usize * 4;
                        let q = (row_q + (x - l) as usize) * 3;
                        for c in 0..3 {
                            row[j + c] = (row[j + c] as i16 + delta[q + c]).clamp(0, 255) as u8;
                        }
                    }
                });
            continue;
        }
        let x_cols: Vec<(usize, std::ops::Range<u32>, Vec<f64>)> = (left..right)
            .map(|x| {
                let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
                let px0 = l.max(x0 as u32);
                let px1 = r.min(x1.ceil() as u32);
                let wxs = (px0..px1)
                    .map(|px| x1.min((px + 1) as f64) - x0.max(px as f64))
                    .collect();
                ((x - origin[0]) as usize * 4, px0..px1, wxs)
            })
            .collect();
        rgba_slice
            .par_chunks_exact_mut(stride * 4)
            .enumerate()
            .for_each(|(dy, row)| {
                let y = top + dy as u32;
                let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
                let py0 = t.max(y0 as u32);
                let py1 = b.min(y1.ceil() as u32);
                let wys: Vec<f64> = (py0..py1)
                    .map(|py| y1.min((py + 1) as f64) - y0.max(py as f64))
                    .collect();
                for (j, px_range, wxs) in &x_cols {
                    let mut sum = [0.; 3];
                    for (yi, py) in (py0..py1).enumerate() {
                        let wy = wys[yi];
                        let row_q = (py - t) as usize * rw;
                        for (xi, px) in px_range.clone().enumerate() {
                            let weight = wy * wxs[xi];
                            let q = (row_q + (px - l) as usize) * 3;
                            for c in 0..3 {
                                sum[c] += weight * delta[q + c] as f64;
                            }
                        }
                    }
                    for c in 0..3 {
                        row[j + c] =
                            (row[j + c] as f64 + (sum[c] / (sx * sy)).round()) as u8;
                    }
                }
            });
    }
    Ok(())
}

/// Area-project signed native deltas into an interleaved f32 `[0, 1]` RGB buffer
/// covering `height` rows starting at `origin[1] + y_offset` with row width `width`.
pub(in crate::retouch) fn project_native_rgb_f32<'a>(
    full: (u32, u32),
    patches: impl Iterator<Item = ([u32; 4], &'a [i16])>,
    rgb: &mut [f32],
    width: usize,
    y_offset: usize,
    height: usize,
    canvas: [u32; 2],
    origin: [u32; 2],
) {
    let sx = full.0 as f64 / canvas[0].max(1) as f64;
    let sy = full.1 as f64 / canvas[1].max(1) as f64;
    let inv255 = 1.0_f32 / 255.0;
    let inv_area = 1.0 / (sx * sy);
    let row_origin = origin[1].saturating_add(y_offset as u32);
    let exact = canvas == [full.0, full.1];
    for (rect, delta) in patches {
        let [l, t, r, b] = rect;
        if r <= l || b <= t || delta.is_empty() {
            continue;
        }
        let left = origin[0].max((l as f64 / sx).floor() as u32);
        let right = (origin[0] + width as u32).min((r as f64 / sx).ceil() as u32);
        let top = row_origin.max((t as f64 / sy).floor() as u32);
        let bottom = (row_origin + height as u32).min((b as f64 / sy).ceil() as u32);
        if right <= left || bottom <= top {
            continue;
        }
        let rw = (r - l) as usize;
        let y_start = (top - row_origin) as usize;
        let row_count = (bottom - top) as usize;
        let rgb_slice = &mut rgb[y_start * width * 3..(y_start + row_count) * width * 3];
        if exact {
            rgb_slice
                .par_chunks_exact_mut(width * 3)
                .enumerate()
                .for_each(|(dy, row)| {
                    let y = top + dy as u32;
                    let row_q = (y - t) as usize * rw;
                    for x in left..right {
                        let j = (x - origin[0]) as usize * 3;
                        let q = (row_q + (x - l) as usize) * 3;
                        for c in 0..3 {
                            row[j + c] =
                                (row[j + c] + delta[q + c] as f32 * inv255).clamp(0.0, 1.0);
                        }
                    }
                });
            continue;
        }
        let x_cols: Vec<(usize, std::ops::Range<u32>, Vec<f64>)> = (left..right)
            .map(|x| {
                let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
                let px0 = l.max(x0 as u32);
                let px1 = r.min(x1.ceil() as u32);
                let wxs = (px0..px1)
                    .map(|px| x1.min((px + 1) as f64) - x0.max(px as f64))
                    .collect();
                ((x - origin[0]) as usize * 3, px0..px1, wxs)
            })
            .collect();
        rgb_slice
            .par_chunks_exact_mut(width * 3)
            .enumerate()
            .for_each(|(dy, row)| {
                let y = top + dy as u32;
                let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
                let py0 = t.max(y0 as u32);
                let py1 = b.min(y1.ceil() as u32);
                let wys: Vec<f64> = (py0..py1)
                    .map(|py| y1.min((py + 1) as f64) - y0.max(py as f64))
                    .collect();
                for (j, px_range, wxs) in &x_cols {
                    let mut sum = [0.; 3];
                    for (yi, py) in (py0..py1).enumerate() {
                        let wy = wys[yi];
                        let row_q = (py - t) as usize * rw;
                        for (xi, px) in px_range.clone().enumerate() {
                            let weight = wy * wxs[xi];
                            let q = (row_q + (px - l) as usize) * 3;
                            for c in 0..3 {
                                sum[c] += weight * delta[q + c] as f64;
                            }
                        }
                    }
                    for c in 0..3 {
                        let d = (sum[c] * inv_area).round() as f32 * inv255;
                        row[j + c] = (row[j + c] + d).clamp(0.0, 1.0);
                    }
                }
            });
    }
}
