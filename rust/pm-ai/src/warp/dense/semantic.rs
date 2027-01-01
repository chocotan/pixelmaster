use super::filters::{box_blur_f32, dilate_max_f32};
use super::identity::warp_analysis_identity;
use super::smoothstep;
use crate::anatomy::lm194;
use crate::analyzer::PhotoAnalysis;
use crate::body_parser::LocalToneSemantic;
use crate::Face;
use pm_cache::SmallLru;
use pm_render_contract::semantics::FineSemantic;
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(test)]
pub(super) use pm_render_contract::semantics::BANK_STRIDE;
pub(super) const SEM_WHOLE_PERSON: usize = LocalToneSemantic::WholePerson as usize;
pub(super) const SEM_CLOTHES: usize = LocalToneSemantic::Clothes as usize;
pub(super) const SEM_FACE_SKIN: usize = LocalToneSemantic::FaceSkin as usize;
pub(super) const SEM_BODY_SKIN: usize = LocalToneSemantic::BodySkin as usize;
pub(super) const SEM_HAIR: usize = LocalToneSemantic::Hair as usize;
const SEM_BROWS: usize = LocalToneSemantic::Brows as usize;
pub(super) const SEM_EYES: usize = LocalToneSemantic::Eyes as usize;
pub(super) const SEM_LIPS: usize = LocalToneSemantic::Lips as usize;
const SEM_TEETH: usize = LocalToneSemantic::Teeth as usize;
const SEM_MOUTH: usize = LocalToneSemantic::Mouth as usize;
#[cfg(test)]
pub(super) const SEM_BACKGROUND: usize = LocalToneSemantic::Background as usize;
const SEM_ALL_FACE: usize = LocalToneSemantic::AllFace as usize;
const SEM_NECK_SKIN: usize = LocalToneSemantic::NeckSkin as usize;
const SEM_ORAL_CAVITY: usize = LocalToneSemantic::OralCavity as usize;
const SEM_EYE_WHITE: usize = LocalToneSemantic::EyeWhite as usize;
const SEM_IRIS: usize = LocalToneSemantic::Iris as usize;
const SEM_FACE_FEATURES: [usize; 8] = [
    SEM_BROWS,
    SEM_EYES,
    SEM_LIPS,
    SEM_TEETH,
    SEM_MOUTH,
    SEM_ORAL_CAVITY,
    SEM_EYE_WHITE,
    SEM_IRIS,
];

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

/// Half-face 15-vertex eye-mask split polygons on 194-point facial landmarks.
const HALF_FACE_POLY_L: [usize; 15] = [163, 1, 2, 3, 4, 190, 54, 55, 56, 57, 58, 64, 115, 165, 166];
const HALF_FACE_POLY_R: [usize; 15] = [143, 10, 11, 12, 13, 190, 54, 55, 56, 57, 58, 71, 135, 189, 188];
const GLASSES_BIN_THRESH: f32 = 20.0 / 255.0;
const GLASSES_OVERLAP_THRESH: f32 = 0.001;

/// Precomputed pixel-accurate semantic protection maps at dense warp field resolution.
pub(in crate::warp) struct SemanticWarpGuard {
    pub(super) w: usize,
    pub(super) h: usize,
    /// `1.0` on face/neck skin + narrow jaw silhouette feather; smoothly damped on clothes/hands/bg.
    contour_allow: Vec<f32>,
    /// Face-slimming allow map: keeps face, neck and cheek-hugging hair deforming together while
    /// damping pure background outside the silhouette, real hand occluders and inner facial organs.
    face_slim_allow: Vec<f32>,
    /// Rigid occluder cores, including the bilinear footprint at a contact edge.
    face_slim_pin: Vec<u8>,
    jaw_keep: Vec<u8>,
    /// Distance to a verified hand contact, normalized to a small band near the jaw.
    lift_contact: Vec<u8>,
    /// Quarter-resolution HeadNarrow support, with hand and neck-contact
    /// clearance but without the jaw's organ and eyewear locks.
    head_narrow_keep: Vec<f32>,
    /// Unblurred foreground person/face coverage (`max(whole_person, face_skin)`) for face-level
    /// foreground filtering of non-subject background detections.
    person_fg: Vec<f32>,
    /// `1.0` across the entire face (skin + eyes/brows/lips/teeth) for conformal `SmallFaceField`;
    /// gently feathers into near hairline/neck while locking background, clothes, and fingers/hands.
    small_face_allow: Vec<f32>,
    /// `1.0` on eyes/brows/lips/teeth (feathered); `0.0` elsewhere.
    organ_lock: Vec<f32>,
    /// Smooth hair probability map `[0, 1]` for semantic hairline & cranial crown ray detection.
    hair_map: Vec<f32>,
    /// Smooth `1.0` on face skin + inner features (zero on hair/bg); locks forehead during crown lift.
    face_core_lock: Vec<f32>,
    /// Smooth `1.0` on face + hair with strict background/clothes shield; locks bg during hairline shift.
    head_allow: Vec<f32>,
    /// Crisp `1.0` on exposed teeth (`SEM_TEETH`) for open-mouth smile & mouth-width protection.
    teeth_lock: Vec<f32>,
    /// Crisp `1.0` on eyes/eyelids (`SEM_EYES`) for nasal-radix & brow protection.
    eye_lock: Vec<f32>,
    /// Unblurred area-preserving additive eye coverage (`sclera + iris`) for wink/occlusion gating.
    eyes_raw: Vec<f32>,
    /// True iff any field pixel carries eyewear coverage above `GLASSES_BIN_THRESH`.
    has_glasses: bool,
    /// Binary eyewear coverage (`> 20/255`) for per-eye ROI overlap testing.
    glasses_bin: Vec<f32>,
    /// Smooth feathered eyewear lock (`[0, 1]`) protecting frames and lenses from bending.
    glasses_lock: Vec<f32>,
    /// Eye geometry uses the explicit eyewear plane when available. The
    /// AllFace residual also contains lashes deliberately removed from FaceSkin.
    eye_glasses_lock: Option<Vec<f32>>,
    /// Lightly dilated & feathered eyebrow lock (`[0, 1]`) keeping brow arches stationary under eye ops.
    brow_lock: Vec<f32>,
    /// Gentle pure-background damping (`[0, 0.85]`) without hair-gate cliffs near bangs.
    bg_lock: Vec<f32>,
    /// Pure smooth face-skin probability `[0, 1]` (`SEM_FACE_SKIN`) for cheek contour visibility tracing.
    face_skin_map: Vec<f32>,
    /// Dilated hand/finger occlusion guard; clothes are gated separately.
    solid_occ: Vec<f32>,
    /// Chin-only protection, excluding the hand dilation halo on confident face skin.
    chin_occ: Vec<f32>,
    /// Rigid surfaces only, before hands are combined into the general occlusion map.
    chin_material: Vec<f32>,
    /// Smooth, face-width-proportional unobstructed cheek zone mask for legacy 256² `face_smooth_flow`.
    cheek_zone_allow: Vec<f32>,
    /// Source-side occluder/organ lock for legacy 256² `face_smooth_flow`.
    cheek_src_keep: Vec<f32>,
    /// Foreground-continuous contour-smoothing allow mask for 512² `face_fluency_flow`:
    /// keeps cheek skin, neck, and cheek-hugging hair continuous along the jawline while strictly
    /// locking hands/fingers, clothes/collars, inner organs, eyeglasses, and pure background.
    fluency_512_allow: Vec<f32>,
    /// Source-ray occluder/organ lock for 512² `face_fluency_flow`.
    fluency_512_src_keep: Vec<f32>,
    /// Face-width-proportional smooth hand/solid-occluder taper (`0.0` on hands/fingers, ramping
    /// smoothly to `1.0` across ~10% face width into adjacent cheek skin without step cliffs).
    hand_occ_keep: Vec<f32>,
    /// Source-ray safety mask for face slimming (`0.0` on clothes/collars, inner organs, and
    /// eyeglasses; `1.0` on cheek skin, cheek-hugging hair, and background).
    face_slim_src_keep: Vec<f32>,
    /// Soft foreground hand/body-skin occluder mask (`[0, 1]`) for hand-vs-background anti-bite.
    hand_soft: Vec<f32>,
    /// Feathered pure scene background mask (`[0, 1]`, `bg_smooth`) outside `WholePerson`.
    bg_pure: Vec<f32>,
    /// Hard Dirichlet pin mask (`1` on confirmed hand/solid-occluder pixels) preventing Jacobian
    /// relaxation from diffusing neighbor displacement back into rigid fingers/hands.
    hand_pin_mask: Vec<u8>,
    /// True iff `hand_pin_mask` contains at least one pinned occluder pixel.
    has_hand_pin: bool,
    /// Dedicated head-wear semantic from `PhotoAnalysis::hat_mask` (`SOFT_HAT`, decoupled from
    /// body clothing) with scale-invariant feathering; holds hats rigid in cranial meshes.
    headwear: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GuardCacheKey {
    analysis_id: [u64; 2],
    proxy_width: u32,
    proxy_height: u32,
    field_w: usize,
    field_h: usize,
    active_face: Option<usize>,
}

impl SemanticWarpGuard {
    pub(super) fn from_analysis_cached(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
    ) -> Option<Arc<Self>> {
        let bank = analysis.bank()?;
        let key = GuardCacheKey {
            analysis_id: warp_analysis_identity(analysis),
            proxy_width: analysis.proxy_width,
            proxy_height: analysis.proxy_height,
            field_w,
            field_h,
            active_face,
        };
        const GUARD_CACHE_CAPACITY: usize = 6;
        static CACHE: OnceLock<Mutex<SmallLru<GuardCacheKey, Option<Arc<SemanticWarpGuard>>>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(GUARD_CACHE_CAPACITY)));
        SmallLru::get_or_insert_with(cache, key, || {
            Self::from_analysis(analysis, bank, field_w, field_h, active_face).map(Arc::new)
        })
    }

    fn from_analysis(
        analysis: &PhotoAnalysis,
        bank: pm_render_contract::semantics::Bank<'_>,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
    ) -> Option<Self> {
        let pw = analysis.proxy_width as usize;
        let ph = analysis.proxy_height as usize;
        // A scene guard includes headless owners. A selected face must never borrow slot zero.
        let faces = analysis.slot_faces();
        let slots: Vec<_> = (0..bank.slots())
            .filter(|&s| active_face.is_none_or(|fi| usize::try_from(faces[s]) == Ok(fi)))
            .map(|s| (s, bank.rect(s)))
            .collect();
        if slots.is_empty() {
            return None;
        }

        // Pre-aggregate per-proxy-pixel semantic floats once, then bilinearly upsample to
        // `(field_w, field_h)` so segmentation edges never introduce stair-step jaggies ("毛刺").
        let pn = pw * ph;
        let mut p_face = vec![0.0f32; pn];
        let mut p_neck = vec![0.0f32; pn];
        let mut p_body = vec![0.0f32; pn];
        let mut p_hair = vec![0.0f32; pn];
        let mut p_clothes = vec![0.0f32; pn];
        let mut p_organs = vec![0.0f32; pn];
        let mut p_eyes = vec![0.0f32; pn];
        let mut p_eyes_area = vec![0.0f32; pn];
        let mut p_brows = vec![0.0f32; pn];
        let mut p_glasses = vec![0.0f32; pn];
        let mut p_teeth = vec![0.0f32; pn];
        let mut p_feat = vec![0.0f32; pn];
        let mut p_all_face = vec![0.0f32; pn];
        let mut p_face_core = vec![0.0f32; pn];
        let mut p_person = vec![0.0f32; pn];
        let mut p_bg = vec![0.0f32; pn];
        let mut p_true_hand = vec![0.0f32; pn];
        let mut p_ear = vec![0.0f32; pn];
        let inv255 = 1.0 / 255.0;
        let p_hat: Option<Vec<f32>> = analysis
            .hat_mask
            .as_deref()
            .filter(|m| m.len() == pn)
            .map(|m| m.iter().map(|&v| v as f32 * inv255).collect());

        // Pre-collect active fine-mask ROIs for true hand/forearm and eyewear coverage.
        let fine_rois: Vec<&crate::body_parser::FineMasks> = slots
            .iter()
            .filter_map(|&(slot, _)| analysis.fine_masks.get(slot).and_then(|o| o.as_deref()))
            .collect();
        let mut p_eye_glasses = (!fine_rois.is_empty()).then(|| vec![0.0f32; pn]);
        let has_local_hand = analysis
            .body_shaping_materials
            .iter()
            .any(|m| m.local_mask.is_some());
        let src_per_px_x = analysis.source_width as f32 / pw.max(1) as f32;
        let src_per_px_y = analysis.source_height as f32 / ph.max(1) as f32;

        for idx in 0..pn {
            let (x, y) = (idx % pw, idx / pw);
            let mut face_skin = 0u8;
            let mut neck_skin = 0u8;
            let mut body_skin = 0u8;
            let mut hair = 0u8;
            let mut clothes = 0u8;
            let mut organs = 0u8;
            let mut eyes_only = 0u8;
            let mut eyes_area = 0u8;
            let mut brows_only = 0u8;
            let mut glasses_only = 0u8;
            let mut fine_glasses = 0u8;
            let mut legacy_glasses = 0u8;
            let mut true_hand = 0u8;
            let mut teeth_only = 0u8;
            let mut face_feat = 0u8;
            let mut all_face = 0u8;
            let mut person = 0u8;
            let (xu, yu) = (x as u32, y as u32);
            for fm in &fine_rois {
                let [x0, y0, x1, y1] = fm.rect;
                if xu < x0 || xu >= x1 || yu < y0 || yu >= y1 {
                    continue;
                }
                let h = fm
                    .sample(xu, yu, FineSemantic::LeftHand)
                    .max(fm.sample(xu, yu, FineSemantic::RightHand))
                    .max(fm.sample(xu, yu, FineSemantic::LeftLowArm))
                    .max(fm.sample(xu, yu, FineSemantic::RightLowArm));
                true_hand = true_hand.max(h);
                fine_glasses = fine_glasses.max(fm.sample(xu, yu, FineSemantic::EyeGlasses));
            }
            if has_local_hand && true_hand < 200 {
                let sx = (x as f32 + 0.5) * src_per_px_x - 0.5;
                let sy = (y as f32 + 0.5) * src_per_px_y - 0.5;
                for mat in &analysis.body_shaping_materials {
                    if let Some(lm) = &mat.local_mask {
                        if lm.is_protected_at_source(sx, sy).unwrap_or(false) {
                            true_hand = 255;
                            break;
                        }
                    }
                }
            }
            for &(slot, [x0, y0, x1, y1]) in &slots {
                if x < x0 || x >= x1 || y < y0 || y >= y1 {
                    continue;
                }
                let s = bank.slot(idx, slot);
                let s_face_skin = s[SEM_FACE_SKIN];
                let s_brows = s[SEM_BROWS];
                let s_eyes = s[SEM_EYES];
                let s_eye_white = s[SEM_EYE_WHITE];
                let s_iris = s[SEM_IRIS];
                let s_lips = s[SEM_LIPS];
                let s_oral = s[SEM_ORAL_CAVITY];
                let s_teeth = s[SEM_TEETH];
                let s_all_face = s[SEM_ALL_FACE];

                face_skin = face_skin.max(s_face_skin);
                neck_skin = neck_skin.max(s[SEM_NECK_SKIN]);
                body_skin = body_skin.max(s[SEM_BODY_SKIN]);
                hair = hair.max(s[SEM_HAIR]);
                clothes = clothes.max(s[SEM_CLOTHES]);
                eyes_only = eyes_only.max(s_eyes).max(s_eye_white).max(s_iris);
                let slot_eye_sum = (s_eyes as u16).max(s_eye_white as u16 + s_iris as u16);
                eyes_area = eyes_area.max(slot_eye_sum.min(255) as u8);
                brows_only = brows_only.max(s_brows);
                // `AllFace` partitions into FaceSkin + Brows + Eyes + Lips + OralCavity
                // + Teeth + EyeGlasses (+ optional Ears); subtract non-eyewear planes per slot.
                let non_glass = s_face_skin as u16
                    + s_brows as u16
                    + slot_eye_sum
                    + s_lips as u16
                    + s_oral as u16
                    + s_teeth as u16;
                let slot_glasses = (s_all_face as u16).saturating_sub(non_glass).min(255) as u8;
                glasses_only = glasses_only.max(slot_glasses);
                if slot_glasses != 0 && p_eye_glasses.is_some() {
                    let covered = analysis.fine_masks[slot].as_ref().is_some_and(|fm| {
                        let [l, t, r, b] = fm.rect;
                        (l..r).contains(&xu) && (t..b).contains(&yu)
                            && fm.pixel_stride().is_some()
                    });
                    if !covered {
                        legacy_glasses = legacy_glasses.max(slot_glasses);
                    }
                }
                teeth_only = teeth_only.max(s_teeth).max(s_oral);
                organs = organs.max(s_brows).max(s_eyes).max(s_lips).max(s_teeth);
                for &ch in &SEM_FACE_FEATURES {
                    face_feat = face_feat.max(s[ch]);
                }
                all_face = all_face.max(s_all_face);
                person = person.max(s[SEM_WHOLE_PERSON]);
            }
            glasses_only = glasses_only.max(fine_glasses);
            // Outer ear helices appear in `AllFace` outside `FaceSkin`/`Organs`/`FineGlasses`
            // or in `BodySkin` outside `FaceSkin`/`NeckSkin`. Keep `ear_f = 0` on confident cheek skin.
            let ear_from_all_face = glasses_only.saturating_sub(fine_glasses);
            let ear_from_body = body_skin
                .saturating_sub(face_skin.saturating_add(neck_skin))
                .saturating_sub(true_hand);
            let ear_u8 = if face_skin < 50 && neck_skin < 50 {
                ear_from_all_face.max(ear_from_body)
            } else {
                0
            };
            p_face[idx] = face_skin as f32 * inv255;
            p_neck[idx] = neck_skin as f32 * inv255;
            p_body[idx] = body_skin as f32 * inv255;
            p_hair[idx] = hair as f32 * inv255;
            p_clothes[idx] = clothes as f32 * inv255;
            p_organs[idx] = organs as f32 * inv255;
            p_eyes[idx] = eyes_only as f32 * inv255;
            p_eyes_area[idx] = eyes_area as f32 * inv255;
            p_brows[idx] = brows_only as f32 * inv255;
            p_glasses[idx] = glasses_only as f32 * inv255;
            if let Some(plane) = p_eye_glasses.as_mut() {
                plane[idx] = legacy_glasses.max(fine_glasses) as f32 * inv255;
            }
            p_teeth[idx] = teeth_only as f32 * inv255;
            p_feat[idx] = face_feat as f32 * inv255;
            p_all_face[idx] = all_face as f32 * inv255;
            p_face_core[idx] = p_face[idx].max(p_feat[idx]).max(p_all_face[idx]);
            p_person[idx] = person as f32 * inv255;
            p_bg[idx] = bank.background(idx) as f32 * inv255;
            p_true_hand[idx] = true_hand as f32 * inv255;
            p_ear[idx] = ear_u8 as f32 * inv255;
        }

        let n = field_w * field_h;
        let mut skin_map = vec![0.0f32; n];
        let face_core_map = resample_area_or_bilerp(&p_face_core, pw, ph, field_w, field_h);
        let hair_map = resample_area_or_bilerp(&p_hair, pw, ph, field_w, field_h);
        let eyes_raw = resample_area_or_bilerp(&p_eyes_area, pw, ph, field_w, field_h);
        let brows_map = resample_area_or_bilerp(&p_brows, pw, ph, field_w, field_h);
        let glasses_map = resample_area_or_bilerp(&p_glasses, pw, ph, field_w, field_h);
        let true_hand_map = resample_area_or_bilerp(&p_true_hand, pw, ph, field_w, field_h);
        let ear_map = resample_area_or_bilerp(&p_ear, pw, ph, field_w, field_h);
        let hat_map = p_hat
            .as_deref()
            .map_or_else(|| vec![0.0f32; n], |m| resample_area_or_bilerp(m, pw, ph, field_w, field_h));
        let mut solid_guard_map = vec![0.0f32; n];
        let mut clothes_map = vec![0.0f32; n];
        let mut chin_material = vec![0.0f32; n];
        let mut bg_map = vec![0.0f32; n];
        let mut organ_lock = vec![0.0f32; n];
        let mut eye_lock = vec![0.0f32; n];
        let mut teeth_lock = vec![0.0f32; n];
        let mut person_allow = vec![0.0f32; n];
        let mut person_fg = vec![0.0f32; n];

        let sx_scale = pw as f32 / field_w as f32;
        let sy_scale = ph as f32 / field_h as f32;
        let mut face_skin_map = vec![0.0f32; n];
        let mut neck_map = vec![0.0f32; n];
        let mut bg_smooth = vec![0.0f32; n];
        for fy in 0..field_h {
            let py_f = ((fy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (ph - 1) as f32);
            let y0 = py_f.floor() as usize;
            let y1 = (y0 + 1).min(ph - 1);
            let ty = py_f - y0 as f32;
            let row0 = y0 * pw;
            let row1 = y1 * pw;
            for fx in 0..field_w {
                let px_f = ((fx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (pw - 1) as f32);
                let x0 = px_f.floor() as usize;
                let x1 = (x0 + 1).min(pw - 1);
                let tx = px_f - x0 as f32;
                let bilerp = |buf: &[f32]| -> f32 {
                    let top = buf[row0 + x0] + (buf[row0 + x1] - buf[row0 + x0]) * tx;
                    let bot = buf[row1 + x0] + (buf[row1 + x1] - buf[row1 + x0]) * tx;
                    top + (bot - top) * ty
                };
                let face_f = bilerp(&p_face);
                let neck_f = bilerp(&p_neck);
                let body_f = bilerp(&p_body);
                let clothes_f = bilerp(&p_clothes);
                let bg_f = bilerp(&p_bg);
                let idx = fy * field_w + fx;
                // `FaceParser` writes neck coverage into `SEM_NECK_SKIN`, whereas `body_parsing_v5`
                // writes neck+torso into `SEM_BODY_SKIN` with slightly different jaw boundaries.
                // Subtract combined head skin (`face_f + neck_f`) so jaw-transition mismatches never
                // create fake hand-occlusion islands while true fingers/hands stay hard-locked.
                let head_skin_f = (face_f + neck_f).clamp(0.0, 1.0);
                let non_neck_body_f = (body_f - (head_skin_f * 1.15).clamp(0.0, 1.0)).clamp(0.0, 1.0);

                skin_map[idx] = face_f.max(neck_f * 0.90).clamp(0.0, 1.0);
                face_skin_map[idx] = face_f;
                neck_map[idx] = neck_f;
                solid_guard_map[idx] = (non_neck_body_f * 0.95).max(true_hand_map[idx]);
                clothes_map[idx] = clothes_f;
                chin_material[idx] = smoothstep(0.08, 0.20, bg_f.max(clothes_f));
                bg_map[idx] = bg_f
                    .max(clothes_f * 0.90)
                    .max(non_neck_body_f * 0.85)
                    .max(true_hand_map[idx]);
                bg_smooth[idx] = bg_f;
                organ_lock[idx] = bilerp(&p_organs);
                eye_lock[idx] = bilerp(&p_eyes);
                teeth_lock[idx] = bilerp(&p_teeth);
                let person_f = bilerp(&p_person);
                person_fg[idx] = person_f.max(face_f);
                person_allow[idx] = person_fg[idx].max(neck_f);
            }
        }

        // Only activate semantic guard if the bank actually contains non-empty portrait coverage.
        if skin_map.iter().all(|&v| v < 0.05) && person_allow.iter().all(|&v| v < 0.05) {
            return None;
        }

        // Scale guard feather radii proportionally to primary face width so mid-shot braids never
        // inherit close-up blur extents and collars feather softly without creating under-chin shadows.
        let max_dim = field_w.max(field_h) as f32;
        let src_w_safe = (analysis.source_width as f32).max(1.0);
        let fscale_from_src = field_w as f32 / src_w_safe;
        let mut face_bw_sum = 0.0f32;
        let mut face_bw_min = f32::INFINITY;
        let mut face_bw_cnt = 0usize;
        for (idx, f) in analysis.context.faces.iter().enumerate() {
            if active_face.is_some_and(|sel| sel != idx) {
                continue;
            }
            let w_f = (f.bbox[2] - f.bbox[0]).max(0.0) * fscale_from_src;
            if w_f > 4.0 {
                face_bw_sum += w_f;
                face_bw_min = face_bw_min.min(w_f);
                face_bw_cnt += 1;
            }
        }
        let face_ref_px = if face_bw_cnt > 0 {
            (face_bw_sum / face_bw_cnt as f32).clamp(max_dim * 0.14, max_dim * 0.85)
        } else {
            max_dim * 0.45
        };
        let slim_ref_px = if face_bw_cnt > 0 {
            face_bw_min
        } else {
            max_dim * 0.25
        };

        let skin_r = ((face_ref_px * 0.028)
            .clamp(max_dim * 0.006, max_dim * 0.015)
            .round() as usize)
            .clamp(2, 8);
        let mut skin_env = skin_map.clone();
        box_blur_f32(&mut skin_env, field_w, field_h, skin_r);
        box_blur_f32(&mut skin_env, field_w, field_h, skin_r);

        let tight_r = ((face_ref_px * 0.018)
            .clamp(max_dim * 0.004, max_dim * 0.008)
            .round() as usize)
            .clamp(1, 5);
        let mut skin_tight_env = skin_map.clone();
        box_blur_f32(&mut skin_tight_env, field_w, field_h, tight_r);

        let solid_r = ((max_dim * 0.010).round() as usize).clamp(2, 9);
        let mut solid_blur = solid_guard_map.clone();
        box_blur_f32(&mut solid_blur, field_w, field_h, solid_r);
        box_blur_f32(&mut solid_blur, field_w, field_h, solid_r);

        // Dedicated true-hand/forearm shield from `fine_masks` + `local_mask` (classes 5/6):
        // never cancelled by `face_core_map` so fingers resting on cheeks stay strictly rigid.
        let true_hand_dil_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
        let mut true_hand_blur = dilate_max_f32(&true_hand_map, field_w, field_h, true_hand_dil_r);
        let true_hand_blur_r = ((max_dim * 0.006).round() as usize).clamp(1, 5);
        box_blur_f32(&mut true_hand_blur, field_w, field_h, true_hand_blur_r);

        // Face-width-proportional smooth hand/solid-occluder pre-taper (`hand_occ_keep`):
        // Never cancelled by `face_core_map` so adjacent cheek displacement decays C1-smoothly
        // to 0 BEFORE reaching the hand boundary (`|du/dx| < 0.65`), preventing both source-side
        // finger pull-in and sharp Jacobian fold cliffs.
        let hand_occ_dil_r = ((slim_ref_px * 0.016).round() as usize).clamp(1, 5);
        let hand_occ_sigma = (slim_ref_px * 0.064).clamp(2.5, 26.0);
        let mut hand_occ_blur = dilate_max_f32(&solid_guard_map, field_w, field_h, hand_occ_dil_r);
        gaussian_blur_f32(&mut hand_occ_blur, field_w, field_h, hand_occ_sigma);
        let mut hand_occ_keep = vec![1.0f32; n];
        let mut hand_pin_mask = vec![0u8; n];
        let mut has_hand_pin = false;
        for i in 0..n {
            if solid_guard_map[i] > 0.15 || true_hand_map[i] > 0.15 {
                hand_occ_keep[i] = 0.0;
                hand_pin_mask[i] = 1;
                has_hand_pin = true;
            } else {
                hand_occ_keep[i] = (1.0 - smoothstep(0.02, 0.46, hand_occ_blur[i])).clamp(0.0, 1.0);
            }
        }

        // Dilated outer-ear rim guard so cheekbone/temple contour ops never pull exposed ears.
        let ear_dil_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
        let mut ear_blur = dilate_max_f32(&ear_map, field_w, field_h, ear_dil_r);
        box_blur_f32(&mut ear_blur, field_w, field_h, 2);

        let clothes_r = ((face_ref_px * 0.065)
            .clamp(max_dim * 0.010, max_dim * 0.025)
            .round() as usize)
            .clamp(2, 13);
        let mut clothes_soft = clothes_map.clone();
        box_blur_f32(&mut clothes_soft, field_w, field_h, clothes_r);
        box_blur_f32(&mut clothes_soft, field_w, field_h, clothes_r);

        let mut hair_smooth = hair_map.clone();
        gaussian_blur_f32(&mut hair_smooth, field_w, field_h, max_dim * 0.006);

        let bg_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        box_blur_f32(&mut bg_smooth, field_w, field_h, bg_r);

        let mut headwear = hat_map;
        gaussian_blur_f32(&mut headwear, field_w, field_h, max_dim * 0.006);

        let mut contour_allow = vec![0.0f32; n];
        for i in 0..n {
            let near_skin = (skin_env[i] * 2.3).clamp(0.0, 1.0);
            let hair_pure =
                (hair_map[i] * (1.0 - (face_skin_map[i] * 2.0).clamp(0.0, 1.0))).clamp(0.0, 1.0);
            let hair_gate = 1.0 - smoothstep(0.08, 0.46, hair_pure);
            let collar_keep = 1.0 - smoothstep(0.30, 0.85, clothes_soft[i]);
            let near_hair_halo = hair_map[i]
                * (1.0 - solid_blur[i]).clamp(0.0, 1.0)
                * collar_keep
                * (skin_tight_env[i] * 1.4).clamp(0.0, 1.0)
                * 0.16;
            let carry = (near_skin * hair_gate).max(near_hair_halo);
            let bg_damp = 1.0 - 0.92 * smoothstep(0.35, 0.85, bg_smooth[i]);
            let ear_shield =
                1.0 - 0.94 * smoothstep(0.12, 0.55, ear_blur[i]) * (1.0 - (face_skin_map[i] * 2.0).clamp(0.0, 1.0));
            let clothes_shield = 1.0
                - 0.96 * smoothstep(0.20, 0.84, clothes_soft[i]) * (1.0 - face_core_map[i] * 0.85);
            contour_allow[i] =
                (carry * bg_damp * ear_shield * clothes_shield).clamp(0.0, 1.0);
        }
        let ca_smooth_r = ((face_ref_px * 0.018)
            .clamp(max_dim * 0.004, max_dim * 0.008)
            .round() as usize)
            .clamp(1, 5);
        box_blur_f32(&mut contour_allow, field_w, field_h, ca_smooth_r);
        box_blur_f32(&mut contour_allow, field_w, field_h, ca_smooth_r);

        // Dedicated smooth allow mask for conformal `SmallFaceField` and `UvMeshField::WholeFace`:
        // extend smoothly into upper neck below chin (`neck_map * 0.72`) while gating pure braids
        // and fading smoothly across clothes collars with zero forehead/hair triangle seams.
        let sf_r = ((face_ref_px * 0.048)
            .clamp(max_dim * 0.009, max_dim * 0.022)
            .round() as usize)
            .clamp(2, 14);
        let mut face_env: Vec<f32> = (0..n)
            .map(|i| face_core_map[i].max(neck_map[i] * 0.72).clamp(0.0, 1.0))
            .collect();
        box_blur_f32(&mut face_env, field_w, field_h, sf_r);
        box_blur_f32(&mut face_env, field_w, field_h, sf_r);

        let mut face_tight_env = face_core_map.clone();
        box_blur_f32(&mut face_tight_env, field_w, field_h, tight_r);

        let mut small_face_allow = vec![0.0f32; n];
        for i in 0..n {
            let core = face_core_map[i];
            let near_face = (face_env[i] * 2.2).clamp(0.0, 1.0);
            let hair_pure =
                (hair_map[i] * (1.0 - (face_skin_map[i] * 2.0).clamp(0.0, 1.0))).clamp(0.0, 1.0);
            let hair_gate = 1.0 - smoothstep(0.08, 0.48, hair_pure);
            let collar_keep = 1.0 - smoothstep(0.30, 0.85, clothes_soft[i]);
            let near_hair_halo = hair_map[i]
                * (1.0 - solid_blur[i]).clamp(0.0, 1.0)
                * collar_keep
                * (face_tight_env[i] * 1.4).clamp(0.0, 1.0)
                * 0.16;
            let allow_region = (core * hair_gate).max(near_face * hair_gate).max(near_hair_halo);
            let bg_damp = 1.0 - 0.90 * smoothstep(0.35, 0.85, bg_smooth[i]) * (1.0 - near_face * hair_gate);
            let generic_hand_shield = 1.0 - 0.96 * smoothstep(0.14, 0.68, solid_blur[i]) * (1.0 - core);
            let true_hand_shield = 1.0 - 0.99 * smoothstep(0.08, 0.45, true_hand_blur[i]);
            let hand_shield = generic_hand_shield.min(true_hand_shield).min(hand_occ_keep[i]);
            let clothes_shield =
                1.0 - 0.96 * smoothstep(0.20, 0.84, clothes_soft[i]) * (1.0 - core * 0.85);
            small_face_allow[i] =
                (allow_region * bg_damp * hand_shield * clothes_shield).clamp(0.0, 1.0);
        }
        let sf_smooth_r = ((face_ref_px * 0.018)
            .clamp(max_dim * 0.004, max_dim * 0.008)
            .round() as usize)
            .clamp(2, 6);
        box_blur_f32(&mut small_face_allow, field_w, field_h, sf_smooth_r);
        box_blur_f32(&mut small_face_allow, field_w, field_h, sf_smooth_r);
        // Keep pure unoccluded face interior locked at 1.0 so inner organs remain strictly conformal,
        // without re-sharpening edges bordering hair bangs, fingers/hands, or shirt collars.
        for i in 0..n {
            if face_core_map[i] > 0.85
                && hair_smooth[i] < 0.08
                && clothes_soft[i] < 0.12
                && true_hand_blur[i] < 0.06
                && hand_occ_keep[i] > 0.94
            {
                small_face_allow[i] = small_face_allow[i].max(face_core_map[i]);
            }
        }

        // Crisp 1px-feathered organ lock for face slimming so small/medium faces never lose jaw
        // amplitude while eyes, brows, lips and teeth remain pinned.
        let mut organ_slim = organ_lock.clone();
        box_blur_f32(&mut organ_slim, field_w, field_h, 1);
        for i in 0..n {
            organ_slim[i] = organ_lock[i].max(organ_slim[i]).clamp(0.0, 1.0);
        }

        // Soft feather on organ lock so eyes/brows/lips/teeth stay 100% locked with zero hard crease.
        let org_r = ((max_dim * 0.008).round() as usize).clamp(2, 7);
        let mut org_blur = organ_lock.clone();
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        for i in 0..n {
            organ_lock[i] = organ_lock[i].max(org_blur[i] * 1.35).clamp(0.0, 1.0);
        }

        // Face-slimming allow: cheek-hugging hair and neck follow the jaw smoothly while pure
        // background outside the foreground silhouette, real hand occluders and inner organs are
        // damped without hard cliffs or small-face jaw shrinkage.
        let mut fg_bin = vec![0.0f32; n];
        for i in 0..n {
            let fg_any = person_fg[i].max(face_core_map[i]).max(neck_map[i]).max(hair_map[i]);
            fg_bin[i] = smoothstep(0.15, 0.55, fg_any);
        }

        // Scale the silhouette halo proportionally to the smallest face width (without the large
        // `face_ref_px` floor) so small faces and bare 3/4 cheeks keep nearby straight window
        // frames/walls razor-straight while large close-ups transition smoothly without folding.
        let bg_dil_r = if slim_ref_px >= 110.0 {
            1
        } else {
            0
        };
        let bg_blur_r = if slim_ref_px >= 90.0 {
            2
        } else {
            1
        };
        let mut face_slim_bg_keep = dilate_max_f32(&fg_bin, field_w, field_h, bg_dil_r);
        box_blur_f32(&mut face_slim_bg_keep, field_w, field_h, bg_blur_r);
        box_blur_f32(&mut face_slim_bg_keep, field_w, field_h, bg_blur_r);

        // A fingertip touching the jaw may be classified as a sleeve, and an object
        // in front of the neck as background. Keep the unblurred evidence near neck
        // skin, without freezing the bare cheek/background silhouette or adjacent hair.
        let neck_reach = (slim_ref_px * 0.035).round().clamp(2.0, 6.0) as usize;
        let neck_neighbor = dilate_max_f32(&neck_map, field_w, field_h, neck_reach);
        let mut neck_bg = image::GrayImage::new(field_w as u32, field_h as u32);
        // A bare cheek meeting the neck in profile is not a foreground
        // object. Background locks belong under the central chin, not at the
        // outer jaw angle. Restrict them to that neighborhood in face space.
        let chin_zones: Vec<_> = analysis.context.faces.iter().enumerate().filter_map(|(slot, face)| {
            if active_face.is_some_and(|selected| selected != slot) { return None; }
            let chin = face.landmarks_194.as_ref().and_then(|p| p.get(lm194::CHIN_TIP))
                .or_else(|| face.landmarks.get(crate::anatomy::lm106::CHIN_TIP))?;
            let r = (face.bbox[2] - face.bbox[0]) * fscale_from_src * 0.23;
            Some((chin[0]*fscale_from_src,chin[1]*field_h as f32/analysis.source_height.max(1) as f32,r*r))
        }).collect();
        let rigid = image::GrayImage::from_fn(field_w as u32, field_h as u32, |x, y| {
            let i = y as usize * field_w + x as usize;
            let contact = neck_neighbor[i] > 0.25 && face_skin_map[i] < 0.40 && hair_map[i] < 0.30;
            // Clothing and neck often overlap at a collar or beside the hair.
            // Only use that ambiguous class to extend an observed hand, not
            // to introduce a new pin in the middle of an exposed cheek.
            let object = contact && true_hand_blur[i] > 0.02
                && (clothes_map[i] > 0.3 || solid_guard_map[i] > 0.3);
            if contact && true_hand_blur[i] < 0.02 && bg_map[i] > 0.30 && chin_zones.iter().any(|&(cx,cy,r2)|
                (x as f32-cx).powi(2)+(y as f32-cy).powi(2)<=r2) {
                neck_bg.put_pixel(x, y, image::Luma([255]));
            }
            image::Luma([if true_hand_map[i] > 0.15 || object { 255 } else { 0 }])
        });
        // Smooth decay before the contact is important. A hard cut in the middle of
        // a full-strength jaw vector can fold the field or produce a visible notch.
        let clearance = crate::inpaint::edt_sq_2d(&rigid);
        let bg_clearance = crate::inpaint::edt_sq_2d(&neck_bg);
        let pin_radius = (slim_ref_px * 0.025).clamp(1.5, 3.0);
        // A fingertip has a narrow convex tip. Give it twice the transition width
        // of the neck silhouette so a tapered cheek does not reverse direction.
        let taper = (slim_ref_px * 0.22).clamp(2.0, 36.0);
        let mut face_slim_pin = vec![0u8; n];
        let mut jaw_keep = vec![0u8; n];
        let mut lift_contact = vec![0u8; n];
        let fcore_ref_px = if face_bw_cnt > 0 {
            face_bw_sum / face_bw_cnt as f32
        } else {
            max_dim * 0.25
        };
        let mut head_narrow_keep = if field_w == (analysis.source_width / 4) as usize
            && field_h == (analysis.source_height / 4) as usize
        {
            // The 222 radius can change by 10%. Use the width-relative
            // face feather here, without the frame-relative lower bound
            // that would also damp the eyes of small, distant subjects.
            let radius = sf_r.min((fcore_ref_px * 0.048).round().max(1.0) as usize);
            let mut allowed = small_face_allow.clone();
            box_blur_f32(&mut allowed, field_w, field_h, radius);
            box_blur_f32(&mut allowed, field_w, field_h, radius);
            allowed
        } else {
            Vec::new()
        };
        let mut face_slim_allow = vec![0.0f32; n];
        for i in 0..n {
            let clothes_shield =
                1.0 - 0.92 * smoothstep(0.22, 0.80, clothes_soft[i]) * (1.0 - face_core_map[i] * 0.85);
            let pure_bg_damp = 1.0
                - 0.94
                    * smoothstep(0.45, 0.88, bg_smooth[i])
                    * (1.0 - (face_skin_map[i] * 2.0).clamp(0.0, 1.0));
            let distance = clearance[i].sqrt();
            let background_distance = bg_clearance[i].sqrt();
            face_slim_pin[i] = u8::from(background_distance <= pin_radius);
            lift_contact[i] = (255. * (1. - smoothstep(0., pin_radius + 0.055 * slim_ref_px, distance))).round() as u8;
            let keep = smoothstep(pin_radius, pin_radius + taper, distance)
                .min(smoothstep(pin_radius, pin_radius + taper * 0.5, background_distance));
            let jaw_clear = smoothstep(pin_radius, pin_radius + 0.30*slim_ref_px, distance)
                .min(smoothstep(pin_radius, pin_radius + 0.23*slim_ref_px, background_distance));
            if let Some(k) = head_narrow_keep.get_mut(i) {
                // Limit the softened halo to the existing footprint, so
                // pure background and previously pinned cells stay fixed.
                // A gridded foreground object can be labelled as background
                // at its rim and neck through the holes. Carry the contact
                // across the non-face interior without pinning exposed skin.
                let clear = smoothstep(
                    pin_radius + 0.23 * slim_ref_px,
                    pin_radius + 0.30 * slim_ref_px,
                    background_distance,
                );
                let head = smoothstep(0.05, 0.40, face_tight_env[i].max(hair_smooth[i]));
                *k = k
                    .min(jaw_clear)
                    .min(2.0 * small_face_allow[i])
                    .min(head.max(clear));
            }
            let lift_clear = smoothstep(pin_radius, pin_radius + 0.23 * slim_ref_px, background_distance);
            jaw_keep[i] = (255. * lift_clear * (1. - organ_slim[i]) * (1. - glasses_map[i])).round() as u8;
            face_slim_allow[i] = (keep
                * clothes_shield
                * (1.0 - organ_slim[i])
                * face_slim_bg_keep[i]
                * pure_bg_damp)
                .clamp(0.0, 1.0);
        }

        // Compute C1-smooth forehead/face-core lock (including ears and eyeglasses via `AllFace`)
        // with continuous resolution-proportional Gaussian blur so preview drag grids (192px) and
        // full-quality dense fields (768px) stay tightly aligned with zero ear-edge shear cliffs.
        let fcore_sigma = (fcore_ref_px * 0.056).clamp(max_dim * 0.003, max_dim * 0.028);
        let mut face_core_lock = face_core_map.clone();
        gaussian_blur_f32(&mut face_core_lock, field_w, field_h, fcore_sigma);
        for v in &mut face_core_lock {
            *v = ((*v - 0.01) / 0.28).clamp(0.0, 1.0);
        }

        let mut head_allow = vec![0.0f32; n];
        for i in 0..n {
            let head_raw = face_core_map[i].max(hair_map[i]);
            let bg_shield =
                1.0 - smoothstep(0.15, 0.70, bg_map[i].max(solid_blur[i]).max(clothes_soft[i]));
            head_allow[i] = (head_raw * (0.20 + 0.80 * bg_shield)).clamp(0.0, 1.0);
        }
        let ha_r = ((max_dim * 0.009).round() as usize).clamp(2, 7);
        box_blur_f32(&mut head_allow, field_w, field_h, ha_r);
        box_blur_f32(&mut head_allow, field_w, field_h, ha_r);
        for i in 0..n {
            let pure_bg = smoothstep(0.45, 0.90, bg_map[i]) * (1.0 - hair_smooth[i]) * (1.0 - face_core_map[i]);
            head_allow[i] *= (1.0 - pure_bg).clamp(0.0, 1.0);
        }

        let teeth_r = ((max_dim * 0.008).round() as usize).clamp(2, 6);
        let mut teeth_blur = teeth_lock.clone();
        box_blur_f32(&mut teeth_blur, field_w, field_h, teeth_r);
        box_blur_f32(&mut teeth_blur, field_w, field_h, teeth_r);
        for i in 0..n {
            teeth_lock[i] = teeth_lock[i].max(teeth_blur[i] * 1.85).clamp(0.0, 1.0);
        }

        let eye_r = ((max_dim * 0.007).round() as usize).clamp(2, 5);
        let mut eye_blur = eye_lock.clone();
        box_blur_f32(&mut eye_blur, field_w, field_h, eye_r);
        for i in 0..n {
            eye_lock[i] = eye_lock[i].max(eye_blur[i] * 1.55).clamp(0.0, 1.0);
        }

        // Resolution-proportional feathered eyewear lock (`> 20/255` core + smooth Gaussian halo)
        // so eyeglasses rims and lenses stay rigid across both interactive drag and full-res fields.
        let eyewear = |map: &[f32]| {
            let bin: Vec<f32> = map.iter().map(|&v| f32::from(v > GLASSES_BIN_THRESH)).collect();
            if !bin.contains(&1.0) {
                return (bin, Vec::new());
            }
            let radius = ((max_dim * 0.004).round() as usize).clamp(1, 3);
            let mut blur = dilate_max_f32(&bin, field_w, field_h, radius);
            gaussian_blur_f32(&mut blur, field_w, field_h, max_dim * 0.0085);
            for (v, &core) in blur.iter_mut().zip(&bin) {
                *v = (core * 0.99).max(*v * 1.25).clamp(0.0, 1.0);
            }
            (bin, blur)
        };
        let (mut glasses_bin, glasses_lock) = eyewear(&glasses_map);
        let has_glasses = !glasses_lock.is_empty();
        // Preserve the conservative residual for non-eye consumers and old
        // analyses. Avoid suppressing a makeup edge as a spectacle frame.
        let eye_glasses_lock = p_eye_glasses.map(|plane| {
            let map = resample_area_or_bilerp(&plane, pw, ph, field_w, field_h);
            let (bin, lock) = eyewear(&map);
            glasses_bin = bin;
            lock
        });

        // Lightly dilated and feathered eyebrow lock so eye-symmetry ops never drag brow arches.
        let brow_dil_r = ((max_dim * 0.0026).round() as usize).clamp(1, 3);
        let mut brow_lock = dilate_max_f32(&brows_map, field_w, field_h, brow_dil_r);
        let brow_blur_r = ((max_dim * 0.0026).round() as usize).clamp(1, 3);
        box_blur_f32(&mut brow_lock, field_w, field_h, brow_blur_r);

        let bg_lock: Vec<f32> = bg_smooth
            .iter()
            .map(|&v| 0.85 * smoothstep(0.35, 0.85, v))
            .collect();

        // Strict dilated occlusion map for hands/fingers (`solid_occ`) and smooth
        // unobstructed cheek-zone confidence mask (`cheek_zone_allow`) for neural detail residual.
        let solid_dil_r = ((max_dim * 0.008).round() as usize).clamp(1, 6);
        let solid_dil = dilate_max_f32(&solid_guard_map, field_w, field_h, solid_dil_r);
        let mut solid_occ = solid_dil;
        let solid_occ_blur_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        box_blur_f32(&mut solid_occ, field_w, field_h, solid_occ_blur_r);
        let mut chin_occ = skin_map;
        for i in 0..n {
            solid_occ[i] = smoothstep(0.08, 0.52, solid_occ[i].max(solid_guard_map[i]));
            // A frame-sized dilation can cover the entire chin on small faces. Keep the
            // measured occluder and collar locked even where the face parser overlaps.
            let visible = smoothstep(0.55, 0.90, face_skin_map[i]);
            let blocker = solid_guard_map[i].max(clothes_map[i]).max(bg_map[i]);
            chin_occ[i] = (solid_occ[i] * (1.0 - visible)).max(smoothstep(0.08, 0.20, blocker));
        }

        // Face-width-proportional cheek-zone mask (`cheek_zone_allow`) & source-occluder guard
        // (`cheek_src_keep`) for `face_smooth_flow`:
        // - Preserves strong, smooth amplitude across cheek/jaw skin and immediate contour edge
        //   without `contour_allow * hair_smooth` double-damping.
        // - Uses unblurred pure-hair/pure-bg gating (before and outside a tight face-proportional
        //   feather ring after `cz_sigma`) so far hair and background stay strictly 0% leak while
        //   widened `cheek_solid_blur` / `cheek_clothes_blur` keep occluders smooth and fold-free.
        let cheek_skin_sigma = (slim_ref_px * 0.018).clamp(0.90, 3.0);
        let mut cheek_env = face_skin_map.clone();
        gaussian_blur_f32(&mut cheek_env, field_w, field_h, cheek_skin_sigma);

        let cheek_solid_dil_r = ((slim_ref_px * 0.032).round() as usize).clamp(2, 6);
        let cheek_solid_sigma = (slim_ref_px * 0.040).clamp(2.2, 6.5);
        let mut cheek_solid_blur =
            dilate_max_f32(&solid_guard_map, field_w, field_h, cheek_solid_dil_r);
        gaussian_blur_f32(&mut cheek_solid_blur, field_w, field_h, cheek_solid_sigma);

        let cheek_clothes_dil_r = ((slim_ref_px * 0.020).round() as usize).clamp(1, 4);
        let cheek_clothes_sigma = (slim_ref_px * 0.030).clamp(1.5, 5.0);
        let mut cheek_clothes_blur =
            dilate_max_f32(&clothes_map, field_w, field_h, cheek_clothes_dil_r);
        gaussian_blur_f32(&mut cheek_clothes_blur, field_w, field_h, cheek_clothes_sigma);

        let mut cheek_src_keep = vec![0.0f32; n];
        let mut cheek_zone_allow = vec![0.0f32; n];
        for i in 0..n {
            let solid_keep = if solid_guard_map[i] > 0.15 {
                0.0
            } else {
                1.0 - smoothstep(0.02, 0.65, cheek_solid_blur[i])
            };
            let clothes_keep = if clothes_map[i] > 0.20 {
                0.0
            } else {
                1.0 - smoothstep(0.04, 0.65, cheek_clothes_blur[i])
            };
            let organ_keep = 1.0 - smoothstep(0.18, 0.68, organ_lock[i]);
            let src_k = (solid_keep * clothes_keep * organ_keep).clamp(0.0, 1.0);
            cheek_src_keep[i] = src_k;

            if src_k <= 1e-4 {
                continue;
            }
            let face_shield = (face_skin_map[i] * 2.5).clamp(0.0, 1.0);
            let hair_pure = (hair_map[i] * (1.0 - face_shield)).clamp(0.0, 1.0);
            let bg_pure = (bg_map[i] * (1.0 - face_shield)).clamp(0.0, 1.0);
            let hair_keep = 1.0 - smoothstep(0.15, 0.55, hair_pure);
            let bg_keep = 1.0 - smoothstep(0.25, 0.70, bg_pure);
            let env_k = ((cheek_env[i] - 0.06) / 0.74).clamp(0.0, 1.0);
            let skin_k = env_k.max(smoothstep(0.18, 0.65, face_skin_map[i]));
            cheek_zone_allow[i] = (skin_k * hair_keep * bg_keep * src_k).clamp(0.0, 1.0);
        }
        let cz_sigma = (slim_ref_px * 0.015).clamp(0.80, 2.4);
        gaussian_blur_f32(&mut cheek_zone_allow, field_w, field_h, cz_sigma);
        let ring_r = ((slim_ref_px * 0.016).round() as usize).clamp(1, 3);
        let face_ring = dilate_max_f32(&face_skin_map, field_w, field_h, ring_r);
        for i in 0..n {
            if solid_guard_map[i] > 0.15 || clothes_map[i] > 0.20 {
                cheek_zone_allow[i] = 0.0;
                continue;
            }
            let ring_shield = (face_ring[i] * 2.5).clamp(0.0, 1.0);
            let hair_far = (hair_map[i] * (1.0 - ring_shield)).clamp(0.0, 1.0);
            let bg_far = (bg_map[i] * (1.0 - ring_shield)).clamp(0.0, 1.0);
            let far_keep = (1.0 - smoothstep(0.15, 0.55, hair_far))
                * (1.0 - smoothstep(0.25, 0.70, bg_far));
            cheek_zone_allow[i] *= far_keep;
        }

        // Foreground-continuous contour-smoothing allow mask for 512² `face_fluency_flow`:
        // keeps cheek/jaw skin, neck, and the immediately adjacent hairline (~10–14 px around
        // `face_core_map`) movable so the jawline transitions cleanly with zero tearing/haloing,
        // while smoothly decaying pure outer hair beyond ~14 px to 0.0 and strictly locking
        // hands/fingers, collars/clothes, inner organs, eyeglasses, and pure background.
        let mut f512_solid_raw = vec![0.0f32; n];
        for i in 0..n {
            f512_solid_raw[i] = solid_guard_map[i].max(true_hand_map[i]);
        }
        let f512_solid_dil_r = ((slim_ref_px * 0.014).round() as usize).clamp(1, 3);
        let f512_solid_sigma = (slim_ref_px * 0.024).clamp(1.2, 5.0);
        let mut f512_solid_blur =
            dilate_max_f32(&f512_solid_raw, field_w, field_h, f512_solid_dil_r);
        gaussian_blur_f32(&mut f512_solid_blur, field_w, field_h, f512_solid_sigma);

        let f512_clothes_dil_r = ((slim_ref_px * 0.010).round() as usize).clamp(1, 3);
        let f512_clothes_sigma = (slim_ref_px * 0.018).clamp(1.0, 3.5);
        let mut f512_clothes_blur =
            dilate_max_f32(&clothes_map, field_w, field_h, f512_clothes_dil_r);
        gaussian_blur_f32(&mut f512_clothes_blur, field_w, field_h, f512_clothes_sigma);

        let f512_hair_dil_r = ((slim_ref_px * 0.035).round() as usize).clamp(1, 6);
        let f512_hair_sigma = (slim_ref_px * 0.032).clamp(1.2, 5.5);
        let mut f512_near_face =
            dilate_max_f32(&face_core_map, field_w, field_h, f512_hair_dil_r);
        gaussian_blur_f32(&mut f512_near_face, field_w, field_h, f512_hair_sigma);

        let mut fluency_512_src_keep = vec![0.0f32; n];
        let mut fluency_512_allow = vec![0.0f32; n];
        for i in 0..n {
            let solid_k = if solid_guard_map[i] > 0.15 || true_hand_map[i] > 0.15 {
                0.0
            } else {
                1.0 - smoothstep(0.02, 0.55, f512_solid_blur[i])
            };
            let clothes_k = if clothes_map[i] > 0.25 {
                0.0
            } else {
                1.0 - smoothstep(0.06, 0.65, f512_clothes_blur[i])
            };
            let organ_k = 1.0 - smoothstep(0.18, 0.68, organ_lock[i]);
            let glass_k = if has_glasses {
                1.0 - glasses_lock[i]
            } else {
                1.0
            };
            let src_k = (solid_k * clothes_k * organ_k * glass_k).clamp(0.0, 1.0);
            fluency_512_src_keep[i] = src_k;
            if src_k <= 1e-4 {
                continue;
            }
            let pure_bg_damp = 1.0
                - 0.94
                    * smoothstep(0.45, 0.88, bg_smooth[i])
                    * (1.0 - (face_skin_map[i] * 2.0).clamp(0.0, 1.0));
            let face_or_neck = (face_skin_map[i] * 2.0)
                .max(face_core_map[i] * 1.5)
                .max(neck_map[i] * 1.5)
                .clamp(0.0, 1.0);
            let hair_outer_raw =
                (hair_map[i].max(hair_smooth[i]) * (1.0 - face_or_neck)).clamp(0.0, 1.0);
            let near_hair_keep = smoothstep(0.06, 0.55, f512_near_face[i]);
            let hair_outer_damp =
                1.0 - smoothstep(0.15, 0.55, hair_outer_raw) * (1.0 - near_hair_keep);
            fluency_512_allow[i] =
                (face_slim_bg_keep[i] * pure_bg_damp * hair_outer_damp * src_k).clamp(0.0, 1.0);
        }

        let mut face_slim_src_keep = vec![1.0f32; n];
        for i in 0..n {
            let clothes_src_k = if clothes_map[i] > 0.22 {
                0.0
            } else {
                1.0 - smoothstep(0.08, 0.68, clothes_soft[i])
            };
            let organ_src_k = 1.0 - smoothstep(0.12, 0.55, organ_slim[i]);
            let glass_src_k = if has_glasses {
                1.0 - glasses_lock[i]
            } else {
                1.0
            };
            let source_clear = smoothstep(0.0, pin_radius, clearance[i].min(bg_clearance[i]).sqrt());
            face_slim_src_keep[i] =
                (source_clear * clothes_src_k * organ_src_k * glass_src_k).clamp(0.0, 1.0);
        }

        let face_skin_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
        box_blur_f32(&mut face_skin_map, field_w, field_h, face_skin_r);

        Some(Self {
            w: field_w,
            h: field_h,
            contour_allow,
            face_slim_allow,
            face_slim_pin,
            jaw_keep,
            lift_contact,
            head_narrow_keep,
            person_fg,
            small_face_allow,
            organ_lock,
            hair_map: hair_smooth,
            face_core_lock,
            head_allow,
            teeth_lock,
            eye_lock,
            eyes_raw,
            has_glasses,
            glasses_bin,
            glasses_lock,
            eye_glasses_lock,
            brow_lock,
            bg_lock,
            face_skin_map,
            solid_occ,
            chin_occ,
            chin_material,
            cheek_zone_allow,
            cheek_src_keep,
            fluency_512_allow,
            fluency_512_src_keep,
            hand_occ_keep,
            face_slim_src_keep,
            hand_soft: f512_solid_raw,
            bg_pure: bg_smooth,
            hand_pin_mask,
            has_hand_pin,
            headwear,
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
        Self::sample_chan(&self.contour_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn face_slim_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.face_slim_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn face_fg_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.person_fg, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn small_face_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.small_face_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn head_narrow_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.head_narrow_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn organ_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.organ_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn teeth_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.teeth_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn eye_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.eye_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn glasses_lock_at(&self, fx: f32, fy: f32) -> f32 {
        if !self.has_glasses {
            return 0.0;
        }
        Self::sample_chan(&self.glasses_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn eye_glasses_lock_at(&self, fx: f32, fy: f32) -> f32 {
        match self.eye_glasses_lock.as_deref() {
            Some([]) => 0.0,
            Some(plane) => Self::sample_chan(plane, self.w, self.h, fx, fy),
            None => self.glasses_lock_at(fx, fy),
        }
    }

    #[inline]
    pub(super) fn brow_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.brow_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn bg_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.bg_lock, self.w, self.h, fx, fy)
    }

    /// Compute canonical 768x768 left/right eye semantic coverage sums (for wink/occlusion/FP gating)
    /// and per-eye eyewear ROI overlap for one face.
    pub(in crate::warp) fn eye_symmetry_stats(
        &self,
        face: &Face,
        sw: f32,
        sh: f32,
    ) -> Option<EyeSymSemanticStats> {
        if sw < 2.0 || sh < 2.0 || self.w == 0 || self.h == 0 {
            return None;
        }
        let fscale_x = self.w as f32 / sw;
        let fscale_y = self.h as f32 / sh;
        let cell_src_area = (sw / self.w as f32) * (sh / self.h as f32);

        let lm194 = face
            .landmarks_194
            .as_deref()
            .filter(|pts| pts.len() == lm194::TOTAL && pts.iter().flatten().all(|v| v.is_finite()));

        let (s768, sum_l_raw, sum_r_raw, eye_l_c, eye_r_c) = if let Some(p194) = lm194 {
            let d = (p194[125][0] - p194[54][0]).hypot(p194[125][1] - p194[54][1]);
            if !d.is_finite() || d < 1.0 {
                return None;
            }
            let s768 = (12.0 / 19.0) * (768.0 / d);
            let poly_l: [[f32; 2]; 15] = std::array::from_fn(|i| {
                let p = p194[HALF_FACE_POLY_L[i]];
                [(p[0] + 0.5) * fscale_x - 0.5, (p[1] + 0.5) * fscale_y - 0.5]
            });
            let poly_r: [[f32; 2]; 15] = std::array::from_fn(|i| {
                let p = p194[HALF_FACE_POLY_R[i]];
                [(p[0] + 0.5) * fscale_x - 0.5, (p[1] + 0.5) * fscale_y - 0.5]
            });
            let sum_l = self.integrate_poly(&self.eyes_raw, &poly_l);
            let sum_r = self.integrate_poly(&self.eyes_raw, &poly_r);
            (s768, sum_l, sum_r, p194[lm194::LEFT_EYE_ANCHOR], p194[lm194::RIGHT_EYE_ANCHOR])
        } else {
            if face.landmarks.len() != 106 {
                return None;
            }
            let lm = &face.landmarks;
            let d = (lm[0][0] - lm[72][0]).hypot(lm[0][1] - lm[72][1]);
            if !d.is_finite() || d < 1.0 {
                return None;
            }
            let s768 = (12.0 / 19.0) * (768.0 / d);
            let le = lm[38];
            let re = lm[88];
            let iod = (re[0] - le[0]).hypot(re[1] - le[1]).max(2.0);
            let ex = [(re[0] - le[0]) / iod, (re[1] - le[1]) / iod];
            let mid = [0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1])];
            let rad = 0.48 * iod;
            let sum_l = self.integrate_eye_disk(&self.eyes_raw, le, rad, mid, ex, -1.0, sw, sh);
            let sum_r = self.integrate_eye_disk(&self.eyes_raw, re, rad, mid, ex, 1.0, sw, sh);
            (s768, sum_l, sum_r, le, re)
        };

        let scale_to_768 = 255.0 * cell_src_area * s768 * s768;
        let sum_l_768 = sum_l_raw * scale_to_768;
        let sum_r_768 = sum_r_raw * scale_to_768;

        let has_eyewear = self.eye_glasses_lock.as_ref().map_or(self.has_glasses, |m| !m.is_empty());
        let glass_overlap = if has_eyewear {
            let half_roi_src = 175.0 / s768;
            let cov_l = self.roi_glasses_fraction(eye_l_c, half_roi_src, fscale_x, fscale_y);
            let cov_r = self.roi_glasses_fraction(eye_r_c, half_roi_src, fscale_x, fscale_y);
            cov_l.max(cov_r) > GLASSES_OVERLAP_THRESH
        } else {
            false
        };

        Some(EyeSymSemanticStats {
            sum_l_768,
            sum_r_768,
            glass_overlap,
        })
    }

    fn integrate_poly(&self, buf: &[f32], poly: &[[f32; 2]]) -> f32 {
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for &[px, py] in poly {
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
        }
        let x0 = (min_x.floor() as isize).clamp(0, self.w as isize - 1) as usize;
        let x1 = (max_x.ceil() as isize).clamp(0, self.w as isize - 1) as usize;
        let y0 = (min_y.floor() as isize).clamp(0, self.h as isize - 1) as usize;
        let y1 = (max_y.ceil() as isize).clamp(0, self.h as isize - 1) as usize;
        let mut acc = 0.0f64;
        for y in y0..=y1 {
            let fy = y as f32;
            let row = y * self.w;
            for x in x0..=x1 {
                if point_in_poly(x as f32, fy, poly) {
                    acc += buf[row + x] as f64;
                }
            }
        }
        acc as f32
    }

    #[allow(clippy::too_many_arguments)]
    fn integrate_eye_disk(
        &self,
        buf: &[f32],
        center: [f32; 2],
        rad_src: f32,
        mid: [f32; 2],
        ex: [f32; 2],
        side_sign: f32,
        sw: f32,
        sh: f32,
    ) -> f32 {
        let fscale_x = self.w as f32 / sw;
        let fscale_y = self.h as f32 / sh;
        let x0 = (((center[0] - rad_src) * fscale_x).floor() as isize).clamp(0, self.w as isize - 1)
            as usize;
        let x1 = (((center[0] + rad_src) * fscale_x).ceil() as isize).clamp(0, self.w as isize - 1)
            as usize;
        let y0 = (((center[1] - rad_src) * fscale_y).floor() as isize).clamp(0, self.h as isize - 1)
            as usize;
        let y1 = (((center[1] + rad_src) * fscale_y).ceil() as isize).clamp(0, self.h as isize - 1)
            as usize;
        let r2 = rad_src * rad_src;
        let step_x = sw / self.w as f32;
        let step_y = sh / self.h as f32;
        let mut acc = 0.0f64;
        for y in y0..=y1 {
            let sy = (y as f32 + 0.5) * step_y - 0.5;
            let dy = sy - center[1];
            let row = y * self.w;
            for x in x0..=x1 {
                let sx = (x as f32 + 0.5) * step_x - 0.5;
                let dx = sx - center[0];
                if dx * dx + dy * dy <= r2 {
                    let proj = (sx - mid[0]) * ex[0] + (sy - mid[1]) * ex[1];
                    if proj * side_sign >= 0.0 {
                        acc += buf[row + x] as f64;
                    }
                }
            }
        }
        acc as f32
    }

    fn roi_glasses_fraction(
        &self,
        center_src: [f32; 2],
        half_roi_src: f32,
        fscale_x: f32,
        fscale_y: f32,
    ) -> f32 {
        let x0 = (((center_src[0] - half_roi_src) * fscale_x).floor() as isize)
            .clamp(0, self.w as isize - 1) as usize;
        let x1 = (((center_src[0] + half_roi_src) * fscale_x).ceil() as isize)
            .clamp(0, self.w as isize - 1) as usize;
        let y0 = (((center_src[1] - half_roi_src) * fscale_y).floor() as isize)
            .clamp(0, self.h as isize - 1) as usize;
        let y1 = (((center_src[1] + half_roi_src) * fscale_y).ceil() as isize)
            .clamp(0, self.h as isize - 1) as usize;
        if x1 < x0 || y1 < y0 {
            return 0.0;
        }
        let mut hits = 0usize;
        let mut total = 0usize;
        for y in y0..=y1 {
            let row = y * self.w;
            for x in x0..=x1 {
                total += 1;
                if self.glasses_bin[row + x] > 0.5 {
                    hits += 1;
                }
            }
        }
        hits as f32 / total.max(1) as f32
    }

    #[inline]
    pub(super) fn hair_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.hair_map, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn face_core_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.face_core_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn head_allow_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.head_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn face_skin_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.face_skin_map, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn solid_occ_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.solid_occ, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn headwear_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.headwear, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn chin_material_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.chin_material, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn chin_occ_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.chin_occ, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn cheek_zone_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.cheek_zone_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn cheek_src_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.cheek_src_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn fluency_512_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.fluency_512_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(super) fn fluency_512_src_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.fluency_512_src_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn hand_occ_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.hand_occ_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn face_slim_src_keep_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.face_slim_src_keep, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(in crate::warp) fn hand_mask_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.hand_soft, self.w, self.h, fx, fy)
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

    pub(in crate::warp) fn lift_contact_at(&self, x:f32, y:f32)->f32 {
        let (i,j)=((x.round() as usize).min(self.w-1),(y.round() as usize).min(self.h-1));
        self.lift_contact[j*self.w+i] as f32 / 255.
    }

    pub(in crate::warp) fn jaw_keep_at(&self, x:f32, y:f32)->f32 {
        self.jaw_keep((x.round() as usize).min(self.w-1), (y.round() as usize).min(self.h-1))
    }

    pub(in crate::warp) fn jaw_keep(&self, x: usize, y: usize) -> f32 {
        self.jaw_keep[y*self.w+x] as f32 / 255.
    }

    pub(super) fn face_slim_pin_mask(&self) -> &[u8] {
        &self.face_slim_pin
    }
}

/// Anti-aliased box-area resampling when downsampling (`sw > dw` or `sh > dh`) via a 2D
/// summed-area table, falling back to bilinear interpolation when upsampling.
/// Eliminates Nyquist aliasing on thin hats, eyeglasses, and narrow hair strands across
/// interactive drag (192px) and full-quality (768px) dense warp lattices.
fn resample_area_or_bilerp(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    if sw > dw || sh > dh {
        let sat_w = sw + 1;
        let mut sat = vec![0.0f64; sat_w * (sh + 1)];
        for y in 0..sh {
            let mut row_acc = 0.0f64;
            let src_row = &src[y * sw..(y + 1) * sw];
            let prev_off = y * sat_w;
            let cur_off = (y + 1) * sat_w;
            for x in 0..sw {
                row_acc += src_row[x] as f64;
                sat[cur_off + x + 1] = sat[prev_off + x + 1] + row_acc;
            }
        }
        let sx = sw as f64 / dw as f64;
        let sy = sh as f64 / dh as f64;
        for fy in 0..dh {
            let y0 = ((fy as f64 * sy).floor() as usize).min(sh - 1);
            let y1 = (((fy + 1) as f64 * sy).ceil() as usize).clamp(y0 + 1, sh);
            let r0 = y0 * sat_w;
            let r1 = y1 * sat_w;
            let out_row = &mut out[fy * dw..(fy + 1) * dw];
            for fx in 0..dw {
                let x0 = ((fx as f64 * sx).floor() as usize).min(sw - 1);
                let x1 = (((fx + 1) as f64 * sx).ceil() as usize).clamp(x0 + 1, sw);
                let area = ((x1 - x0) * (y1 - y0)) as f64;
                let sum = sat[r1 + x1] - sat[r0 + x1] - sat[r1 + x0] + sat[r0 + x0];
                out_row[fx] = (sum / area) as f32;
            }
        }
        return out;
    }
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for fy in 0..dh {
        let py_f = ((fy as f32 + 0.5) * sy - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = py_f.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = py_f - y0 as f32;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let out_row = &mut out[fy * dw..(fy + 1) * dw];
        for fx in 0..dw {
            let px_f = ((fx as f32 + 0.5) * sx - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = px_f.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = px_f - x0 as f32;
            let top = src[row0 + x0] + (src[row0 + x1] - src[row0 + x0]) * tx;
            let bot = src[row1 + x0] + (src[row1 + x1] - src[row1 + x0]) * tx;
            out_row[fx] = top + (bot - top) * ty;
        }
    }
    out
}

/// Separable continuous-sigma Gaussian blur with clamped edge replication.
/// Unlike integer-radius box blurs, continuous `sigma` scales proportionally across
/// interactive drag-preview (192px) and full-quality (768px) dense warp lattices.
fn gaussian_blur_f32(buf: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.1 || w < 2 || h < 2 {
        return;
    }
    let radius = ((2.5 * sigma).ceil() as usize).max(1);
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut half_k = Vec::with_capacity(radius + 1);
    let mut weight_sum = 1.0f32;
    half_k.push(1.0f32);
    for i in 1..=radius {
        let w_i = (-(i as f32 * i as f32) * inv_2s2).exp();
        half_k.push(w_i);
        weight_sum += 2.0 * w_i;
    }
    let inv_sum = 1.0 / weight_sum;
    for k in &mut half_k {
        *k *= inv_sum;
    }

    use rayon::prelude::*;
    let mut tmp = vec![0.0f32; w * h];
    let src_ref: &[f32] = buf;
    let k_ref: &[f32] = &half_k;
    let w_max = w - 1;
    let h_max = h - 1;

    // Horizontal pass
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let row = &src_ref[y * w..(y + 1) * w];
        let k0 = k_ref[0];
        for x in 0..w {
            let mut acc = row[x] * k0;
            for d in 1..=radius {
                let xl = x.saturating_sub(d);
                let xr = (x + d).min(w_max);
                acc += (row[xl] + row[xr]) * k_ref[d];
            }
            out_row[x] = acc;
        }
    });

    // Vertical pass (cache-friendly row-major accumulation)
    let tmp_ref: &[f32] = &tmp;
    buf.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let k0 = k_ref[0];
        let center = &tmp_ref[y * w..(y + 1) * w];
        for x in 0..w {
            out_row[x] = center[x] * k0;
        }
        for d in 1..=radius {
            let kd = k_ref[d];
            let yt = y.saturating_sub(d);
            let yb = (y + d).min(h_max);
            let top = &tmp_ref[yt * w..(yt + 1) * w];
            let bot = &tmp_ref[yb * w..(yb + 1) * w];
            for x in 0..w {
                out_row[x] += (top[x] + bot[x]) * kd;
            }
        }
    });
}

#[inline]
fn point_in_poly(px: f32, py: f32, poly: &[[f32; 2]]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        let crosses = (yi > py) != (yj > py);
        if crosses {
            let denom = yj - yi;
            if denom.abs() > 1e-8 && px < (xj - xi) * (py - yi) / denom + xi {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}
