use super::*;
use anyhow::Context as _;
use pm_ai::{analyzer::PhotoAnalysis, retouch_endpoint::SourceMask};
use pm_engine::crop::{CropFrame, SourceSize};
use pm_render_contract::semantics::{BANK_STRIDE, DENSE_SLOTS, PERSON_SLOTS, SEMANTICS_PER_SLOT};

mod delta;
mod flyaway;
mod mask_cache;
pub(super) use flyaway::refine_flyaways;
pub(crate) mod preprocess;
mod rois;
mod source_crop;
#[cfg(test)]
mod tests;

pub(super) use delta::{
    can_use_gpu512_for_stage, gpu512_deltas, sparse_deltas, sparse_deltas_from_cached,
    wrinkle_roi_key, wrinkle_stage_prefix_hash, CachedFeatureDelta512, QYG_GLINT_ACT_HI,
    QYG_GLINT_ACT_LO, QYG_GLINT_ATTENUATION,
};
#[allow(unused_imports)]
pub(super) use source_crop::{compose_hd_running_roi, resize_base_roi, resized_source_for_stage};
use crate::retouch::makeup_protect::build_makeup_protect_proxy;
use crate::retouch::registry::{is_tiled_stage, StageId};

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
/// Check unsupported controls before model lookup or cache reuse on non-neutral renders.
pub fn validate_feature_geometry(p: &AdjustParams) -> Result<()> {
    anyhow::ensure!(
        p.retouch_foot_veins == 0.0,
        "foot_veins is unavailable: the dedicated foot and leg pipeline is not installed. Set retouchFootVeins to 0 (脚部美化 → 脚部祛青筋 → 归零复位)."
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::retouch) enum MaskMode {
    Standard,
    StrictMole,
    BlemishEyeSafe,
    IncludeLips,
    TeethDilated(usize),
    HairDilated(usize),
    HairHalo,
    HairPersonHalo,
    UpperEyelidOnly,
    EyeSclera,
    EyelidCrease,
    BodySkinFillInkHoles,
    FaceSkinNoMakeupProtect,
    MakeupRemoval,
}

impl MaskMode {
    pub(in crate::retouch) const fn encode_parts(self) -> (u8, u64) {
        match self {
            Self::Standard => (0, 0),
            Self::StrictMole => (1, 1),
            Self::BlemishEyeSafe => (11, 1),
            Self::IncludeLips => (2, 1),
            Self::TeethDilated(r) => (3, r as u64),
            Self::HairDilated(r) => (4, r as u64),
            Self::HairHalo => (5, 2),
            Self::HairPersonHalo => (8, 2),
            Self::UpperEyelidOnly => (6, 0),
            Self::EyeSclera => (7, 1),
            Self::EyelidCrease => (9, 1),
            Self::BodySkinFillInkHoles => (10, 1),
            Self::FaceSkinNoMakeupProtect => (12, 0),
            Self::MakeupRemoval => (13, 0),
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
    pub(crate) crop: CropFrame,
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
    blemish_heads: std::sync::OnceLock<Vec<Roi>>,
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
    body_blemish_rois: std::sync::OnceLock<Vec<Roi>>,
    body_medium_tile_rois: std::sync::OnceLock<Vec<Roi>>,
    tattoo_bodies: std::sync::OnceLock<Vec<Roi>>,
    upper_bodies: std::sync::OnceLock<Vec<Roi>>,
    hands: std::sync::OnceLock<Vec<Roi>>,
    #[allow(dead_code)]
    stretch_mark_rois: std::sync::OnceLock<Vec<Roi>>,
    eyes: Vec<Roi>,
    undereye_rois: std::sync::OnceLock<Vec<Roi>>,
    eyelid_eyes: std::sync::OnceLock<Vec<Roi>>,
    eye_hxs_rois: std::sync::OnceLock<Vec<Roi>>,
    hairs: Vec<Roi>,
    hair_gloss_rois: std::sync::OnceLock<Vec<Roi>>,
    hair_parts: std::sync::OnceLock<Vec<Roi>>,
    hair_halos: std::sync::OnceLock<(Vec<Roi>, Vec<Roi>)>,
    raw_bounds: [[[usize; 4]; 4]; PERSON_SLOTS],
    active_face: Option<i32>,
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
    pub(in crate::retouch) fn slot_count(&self) -> usize {
        self.slots.len()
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
        Self::new_with_optical(analysis, p, canvas, None)
    }

    pub(super) fn new_with_optical(
        analysis: Arc<PhotoAnalysis>,
        p: &AdjustParams,
        canvas: (u32, u32),
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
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
        let makeup_protect = p.makeup_protect > 0.5;
        let makeup_proxy = if makeup_protect {
            build_makeup_protect_proxy(&analysis, p.active_face)
        } else {
            Vec::new()
        };
        let optical_warp_active = optical.as_ref().is_some_and(|l| l.has_geometry_warp());
        let warp_active = shape_warp_active(p) || optical_warp_active;
        let geometry =
            crate::masks::OutputToSourceMapper::new(&analysis, p)?.with_optical(optical.clone());
        let prepare_geometry =
            preprocess::geometry_digest_with_optical(&analysis, p, optical.as_deref())?;
        let mut context = Self {
            slot_faces: analysis.slot_faces(),
            slots,
            background,
            analysis,
            crop,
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
            blemish_heads: std::sync::OnceLock::new(),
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
            body_blemish_rois: std::sync::OnceLock::new(),
            body_medium_tile_rois: std::sync::OnceLock::new(),
            tattoo_bodies: std::sync::OnceLock::new(),
            upper_bodies: std::sync::OnceLock::new(),
            hands: std::sync::OnceLock::new(),
            stretch_mark_rois: std::sync::OnceLock::new(),
            eyes: vec![],
            undereye_rois: std::sync::OnceLock::new(),
            eyelid_eyes: std::sync::OnceLock::new(),
            eye_hxs_rois: std::sync::OnceLock::new(),
            hairs: vec![],
            hair_gloss_rois: std::sync::OnceLock::new(),
            hair_parts: std::sync::OnceLock::new(),
            hair_halos: std::sync::OnceLock::new(),
            raw_bounds,
            active_face: (p.active_face >= 0.0).then_some(p.active_face as i32),
            clothes: std::sync::OnceLock::new(),
            prebuilt_skin: std::sync::Mutex::new(None),
        };
        let head_exp = if warp_active { 1.55 } else { 1.4 };
        let full_head_exp = if warp_active { 1.95 } else { 1.8 };
        let hair_exp = if warp_active { 1.45 } else { 1.35 };
        let body_exp = if warp_active { 1.2 } else { 1.1 };
        for slot in 0..context.slot_count() {
            let face_id = context.slot_faces[slot];
            if p.active_face >= 0.0 && face_id != p.active_face as i32 {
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
            context.rois(StageId::Qsf.index());
        }
        context.check_projection()?;
        Ok(context)
    }
}
