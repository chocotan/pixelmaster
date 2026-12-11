use super::*;
use anyhow::Context as _;
use pm_ai::{analyzer::PhotoAnalysis, retouch_endpoint::SourceMask};
use pm_engine::crop::{CropFrame, SourceSize};

mod delta;
mod mask_cache;
pub(crate) mod preprocess;
mod rois;
#[cfg(test)]
mod tests;

pub(super) use delta::{
    can_use_gpu512_for_stage, gpu512_deltas, sparse_deltas, sparse_deltas_from_cached,
    wrinkle_roi_key, wrinkle_stage_prefix_hash, CachedFeatureDelta512,
};
use crate::retouch::makeup_protect::build_makeup_protect_proxy;
use crate::retouch::registry::{is_tiled_stage, StageId};

pub(crate) fn features_enabled_with_dir(p: &AdjustParams, dir: Option<&Path>) -> bool {
    degrees_with_dir(p, dir)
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
pub(crate) fn validate_feature_geometry(_p: &AdjustParams) -> Result<()> {
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::retouch) enum MaskMode {
    Standard,
    StrictMole,
    IncludeLips,
    TeethDilated,
    HairDilated(usize),
    HairHalo,
    HairPersonHalo,
    UpperEyelidOnly,
    EyeSclera,
}

impl MaskMode {
    pub(in crate::retouch) const fn encode_parts(self) -> (u8, u64) {
        match self {
            Self::Standard => (0, 0),
            Self::StrictMole => (1, 0),
            Self::IncludeLips => (2, 0),
            Self::TeethDilated => (3, 0),
            Self::HairDilated(r) => (4, r as u64),
            Self::HairHalo => (5, 2),
            Self::HairPersonHalo => (8, 1),
            Self::UpperEyelidOnly => (6, 0),
            Self::EyeSclera => (7, 1),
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
pub(crate) struct Context {
    pub(crate) analysis: Arc<PhotoAnalysis>,
    pub(crate) crop: CropFrame,
    pub(crate) canvas: (u32, u32),
    pub(crate) origin: [u32; 2],
    prepare_access: Option<preprocess::PrepareAccess>,
    prepare_geometry: [u8; 32],
    pub(crate) geometry: crate::masks::OutputToSourceMapper,
    projection_error: std::sync::Mutex<Option<String>>,
    makeup_protect: bool,
    makeup_proxy: Vec<f32>,
    heads: Vec<Roi>,
    eye_face_heads: Vec<Roi>,
    sypt_heads: Vec<Roi>,
    quzhi_heads: Vec<Roi>,
    lip_heads: Vec<Roi>,
    teeth_heads: Vec<Roi>,
    full_heads: Vec<Roi>,
    neck_heads: Vec<Roi>,
    sxb_heads: Vec<Roi>,
    clavicles: Vec<Roi>,
    bodies: Vec<Roi>,
    body_blemish_rois: std::sync::OnceLock<Vec<Roi>>,
    upper_bodies: Vec<Roi>,
    hands: Vec<Roi>,
    eyes: Vec<Roi>,
    eye_hxs_rois: Vec<Roi>,
    hairs: Vec<Roi>,
    hair_parts: Vec<Roi>,
    hair_halos: std::sync::OnceLock<(Vec<Roi>, Vec<Roi>)>,
    raw_bounds: [[[usize; 4]; 4]; 4],
    active_face: Option<i32>,
    clothes: Vec<Roi>,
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
    pub(super) fn new(
        analysis: Arc<PhotoAnalysis>,
        p: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Self> {
        validate_feature_geometry(p)?;
        let expected = analysis.proxy_width as usize * analysis.proxy_height as usize * 68;
        anyhow::ensure!(
            expected > 0
                && analysis
                    .local_tone_bank
                    .as_ref()
                    .is_some_and(|b| b.len() == expected),
            "当前局部精修模型需要有效的人像语义蒙版，请重新执行AI分析"
        );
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
        let warp_active = shape_warp_active(p);
        let geometry = crate::masks::OutputToSourceMapper::new(&analysis, p)?;
        let prepare_geometry = preprocess::geometry_digest(&analysis, p)?;
        let mut context = Self {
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
            heads: vec![],
            eye_face_heads: vec![],
            sypt_heads: vec![],
            quzhi_heads: vec![],
            lip_heads: vec![],
            teeth_heads: vec![],
            full_heads: vec![],
            neck_heads: vec![],
            sxb_heads: vec![],
            clavicles: vec![],
            bodies: vec![],
            body_blemish_rois: std::sync::OnceLock::new(),
            upper_bodies: vec![],
            hands: vec![],
            eyes: vec![],
            eye_hxs_rois: vec![],
            hairs: vec![],
            hair_parts: vec![],
            hair_halos: std::sync::OnceLock::new(),
            raw_bounds: [[[0; 4]; 4]; 4],
            active_face: (p.active_face >= 0.0).then_some(p.active_face as i32),
            clothes: vec![],
            prebuilt_skin: std::sync::Mutex::new(None),
        };
        let head_exp = if warp_active { 1.55 } else { 1.4 };
        let full_head_exp = if warp_active { 1.95 } else { 1.8 };
        let hair_exp = if warp_active { 1.45 } else { 1.35 };
        let body_exp = if warp_active { 1.2 } else { 1.1 };
        // Single-pass scan over the semantic bank for all 4 slots and 4 needed classes (1,3,4,5),
        // replacing up to 28 redundant full-bank scans (~2.5 GB -> ~100 MB memory traffic).
        let raw_bounds = context.scan_semantic_bounds();
        context.raw_bounds = raw_bounds;
        let project_raw = |ctx: &Context, slot: usize, cls_idx: usize, exp: f64| -> Option<[u32; 4]> {
            let [l, t, r, b] = raw_bounds[slot][cls_idx];
            if r <= l || b <= t {
                return None;
            }
            let a = &ctx.analysis;
            let (w, h) = (a.proxy_width as f64, a.proxy_height as f64);
            ctx.project(
                [
                    l as f64 * a.source_width as f64 / w,
                    t as f64 * a.source_height as f64 / h,
                    r as f64 * a.source_width as f64 / w,
                    b as f64 * a.source_height as f64 / h,
                ],
                exp,
            )
        };
        for slot in 0..4 {
            let face_id = context.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
            if p.active_face >= 0.0 && face_id != p.active_face as i32 {
                continue;
            }
            if let Some(rect) = project_raw(&context, slot, 1, head_exp) {
                context.heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::Standard,
                });
                context.eye_face_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 12,
                    iris: false,
                    mode: MaskMode::Standard,
                });
                context.sypt_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::UpperEyelidOnly,
                });
                context.quzhi_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::StrictMole,
                });
                context.lip_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 3,
                    iris: false,
                    mode: MaskMode::IncludeLips,
                });
                context.teeth_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 9,
                    iris: false,
                    mode: MaskMode::TeethDilated,
                });
            }
            if let Some(rect) = project_raw(&context, slot, 1, full_head_exp) {
                context.full_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 2,
                    iris: false,
                    mode: MaskMode::Standard,
                });
                // Dedicated strict neck-only mask (`SEM_NECK_SKIN = 13`) for `StageId::Jw`
                // so `jw_v2` erases neck creases with 0.0000 facial leakage.
                context.neck_heads.push(Roi {
                    rect,
                    slot,
                    semantic: 13,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            // Dedicated tighter submental ROI for double-chin (`sxb`, stage 22) matching FFHQ crop scale
            // (~1.42x centered slightly below FaceSkin so jawline + under-chin fill the 512x512 network).
            {
                let [l, t, r, b] = raw_bounds[slot][1];
                if r > l && b > t {
                    let a = &context.analysis;
                    let (pw, ph) = (a.proxy_width as f64, a.proxy_height as f64);
                    let sl = l as f64 * a.source_width as f64 / pw;
                    let st = t as f64 * a.source_height as f64 / ph;
                    let sr = r as f64 * a.source_width as f64 / pw;
                    let sb = b as f64 * a.source_height as f64 / ph;
                    let shift_y = (sb - st) * 0.12;
                    let sxb_exp = if warp_active { 1.52 } else { 1.42 };
                    if let Some(rect) = context.project([sl, st + shift_y, sr, sb + shift_y], sxb_exp)
                    {
                        context.sxb_heads.push(Roi {
                            rect,
                            slot,
                            semantic: 2,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                    // Clavicle ROI (#37a) centered directly below chin, matching gen_clavicle_full_dataset.py 1:1
                    let fw = (sr - sl).max(1.0);
                    let fh = (sb - st).max(1.0);
                    let cx = (sl + sr) * 0.5;
                    let side = fw.max(fh) * 2.2;
                    let cy0 = (sb - fh * 0.15).max(0.0);
                    if let Some(rect) = context.project([cx - side * 0.5, cy0, cx + side * 0.5, cy0 + side], 1.0)
                    {
                        context.clavicles.push(Roi {
                            rect,
                            slot,
                            semantic: 4,
                            iris: false,
                            mode: MaskMode::Standard,
                        });
                    }
                }
            }
            if let Some(rect) = project_raw(&context, slot, 3, hair_exp) {
                context.hairs.push(Roi {
                    rect,
                    slot,
                    semantic: 5,
                    iris: false,
                    mode: MaskMode::Standard,
                });
                context.hair_parts.push(Roi {
                    rect,
                    slot,
                    semantic: 5,
                    iris: false,
                    mode: MaskMode::HairDilated(4),
                });
            }
            if let Some(rect) = project_raw(&context, slot, 0, body_exp) {
                context.clothes.push(Roi {
                    rect,
                    slot,
                    semantic: 1,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            let body_rect = project_raw(&context, slot, 2, body_exp);
            if let Some(rect) = body_rect {
                context.bodies.push(Roi {
                    rect,
                    slot,
                    semantic: 4,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            let armpit_rects = context.armpit_rois_for_slot(slot, face_id);
            if !armpit_rects.is_empty() {
                for rect in armpit_rects {
                    context.upper_bodies.push(Roi {
                        rect,
                        slot,
                        semantic: 4,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            } else if let Some(rect) = body_rect {
                // Fallback when no pose shoulders are detected (e.g. tight close-up without head/pose).
                let bh = rect[3].saturating_sub(rect[1]);
                let upper_bottom =
                    (rect[1] + ((bh as f64 * 0.55).ceil() as u32).max(64)).min(rect[3]);
                context.upper_bodies.push(Roi {
                    rect: [rect[0], rect[1], rect[2], upper_bottom],
                    slot,
                    semantic: 4,
                    iris: false,
                    mode: MaskMode::Standard,
                });
            }
            let hand_rects = context.hand_rois_for_slot(slot, face_id);
            if !hand_rects.is_empty() {
                for rect in hand_rects {
                    context.hands.push(Roi {
                        rect,
                        slot,
                        semantic: 4,
                        iris: false,
                        mode: MaskMode::Standard,
                    });
                }
            } else if let Some(rect) = body_rect {
                context.hands.push(Roi {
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
                    // `eye_hxs.onnx` was trained on a 2.6x eye_radius aligned single-eye box.
                    let r_hxs = radius as f64 * 2.6;
                    if let Some(rect) = context.project(
                        [
                            cx as f64 + 0.5 - r_hxs,
                            cy as f64 + 0.5 - r_hxs,
                            cx as f64 + 0.5 + r_hxs,
                            cy as f64 + 0.5 + r_hxs,
                        ],
                        1.0,
                    ) {
                        context.eye_hxs_rois.push(Roi {
                            rect,
                            slot,
                            semantic: 15,
                            iris: true,
                            mode: MaskMode::EyeSclera,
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
