use super::filters::{box_blur_f32, dilate_max_f32};
use super::smoothstep;
use crate::analyzer::PhotoAnalysis;
use std::sync::{Arc, Mutex, OnceLock};

/// Person-major `local_tone_bank` channel indices (4 slots × 17 semantics = 68 bytes/px).
pub(super) const BANK_STRIDE: usize = 68;
pub(super) const SEM_WHOLE_PERSON: usize = 0;
pub(super) const SEM_CLOTHES: usize = 1;
pub(super) const SEM_FACE_SKIN: usize = 3;
pub(super) const SEM_BODY_SKIN: usize = 4;
pub(super) const SEM_HAIR: usize = 5;
const SEM_BROWS: usize = 6;
pub(super) const SEM_EYES: usize = 7;
pub(super) const SEM_LIPS: usize = 8;
const SEM_TEETH: usize = 9;
pub(super) const SEM_BACKGROUND: usize = 11;
const SEM_NECK_SKIN: usize = 13;
const SEM_FACE_FEATURES: [usize; 8] = [6, 7, 8, 9, 10, 14, 15, 16];

/// Precomputed pixel-accurate semantic protection maps at dense warp field resolution.
pub(in crate::warp) struct SemanticWarpGuard {
    pub(super) w: usize,
    pub(super) h: usize,
    /// `1.0` on face/neck skin + narrow jaw silhouette feather; smoothly damped on clothes/hands/bg.
    contour_allow: Vec<f32>,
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
    /// Pure smooth face-skin probability `[0, 1]` (`SEM_FACE_SKIN`) for cheek contour visibility tracing.
    face_skin_map: Vec<f32>,
    /// Dilated hand/finger occlusion guard; clothes are gated separately.
    solid_occ: Vec<f32>,
    /// Smooth, eroded unobstructed confident cheek zone mask for modulating `face_smooth_flow` residual.
    cheek_zone_allow: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GuardCacheKey {
    bank_ptr: usize,
    bank_len: usize,
    fingerprint: u64,
    field_w: usize,
    field_h: usize,
    active_face: Option<usize>,
}

fn bank_fingerprint(analysis: &PhotoAnalysis, bank: &[u8]) -> u64 {
    let mut h: u64 = (analysis.source_width as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (analysis.source_height as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (bank.len() as u64)
        ^ ((analysis.context.faces.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    for f in &analysis.context.faces {
        for v in f.bbox {
            h = h.rotate_left(9) ^ (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        for pt in f.landmarks.iter().step_by(17) {
            h = h.rotate_left(7)
                ^ (pt[0].to_bits() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (pt[1].to_bits() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
    }
    for &sf in &analysis.slot_faces {
        h = h.rotate_left(5) ^ (sf as u64);
    }
    let pixels = bank.len() / BANK_STRIDE;
    if pixels > 0 {
        let step = (pixels / 256).max(1);
        for px in (0..pixels).step_by(step) {
            let base = px * BANK_STRIDE;
            // Sample active slot-0 semantic planes (face skin, hair, clothes, eyes, bg)
            let w = (bank[base + SEM_FACE_SKIN] as u64)
                | ((bank[base + SEM_HAIR] as u64) << 8)
                | ((bank[base + SEM_CLOTHES] as u64) << 16)
                | ((bank[base + SEM_EYES] as u64) << 24)
                | ((bank[base + SEM_BACKGROUND] as u64) << 32)
                | ((bank[base + SEM_BODY_SKIN] as u64) << 40)
                | ((bank[base + SEM_WHOLE_PERSON] as u64) << 48);
            h = h.rotate_left(11) ^ w.wrapping_mul(0x94D0_49BB_1331_11EB);
        }
    }
    h
}

impl SemanticWarpGuard {
    pub(super) fn from_analysis_cached(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
    ) -> Option<Arc<Self>> {
        let bank = analysis.local_tone_bank.as_deref()?;
        if analysis.proxy_width == 0
            || analysis.proxy_height == 0
            || bank.len() != (analysis.proxy_width as usize) * (analysis.proxy_height as usize) * BANK_STRIDE
        {
            return None;
        }
        let key = GuardCacheKey {
            bank_ptr: bank.as_ptr() as usize,
            bank_len: bank.len(),
            fingerprint: bank_fingerprint(analysis, bank),
            field_w,
            field_h,
            active_face,
        };
        static CACHE: OnceLock<Mutex<Vec<(GuardCacheKey, Option<Arc<SemanticWarpGuard>>)>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(6)));
        if let Ok(mut guard) = cache.lock() {
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                let entry = guard.remove(pos);
                let res = entry.1.clone();
                guard.push(entry);
                return res;
            }
        }
        let built = Self::from_analysis(analysis, field_w, field_h, active_face).map(Arc::new);
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 6 {
                guard.remove(0);
            }
            guard.push((key, built.clone()));
        }
        built
    }

    fn from_analysis(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
    ) -> Option<Self> {
        let bank = analysis.local_tone_bank.as_deref()?;
        let pw = analysis.proxy_width as usize;
        let ph = analysis.proxy_height as usize;
        if pw == 0 || ph == 0 || bank.len() != pw * ph * BANK_STRIDE {
            return None;
        }
        // Determine which person slot(s) to read from the 4-slot semantic bank.
        let mut slots = Vec::with_capacity(4);
        for (slot, &face_idx) in analysis.slot_faces.iter().enumerate() {
            if face_idx >= 0 {
                if active_face.is_none() || active_face == Some(face_idx as usize) {
                    slots.push(slot);
                }
            }
        }
        if slots.is_empty() {
            slots.push(0);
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
        let mut p_teeth = vec![0.0f32; pn];
        let mut p_feat = vec![0.0f32; pn];
        let mut p_person = vec![0.0f32; pn];
        let mut p_bg = vec![0.0f32; pn];
        let inv255 = 1.0 / 255.0;

        for idx in 0..pn {
            let base = idx * BANK_STRIDE;
            let mut face_skin = 0u8;
            let mut neck_skin = 0u8;
            let mut body_skin = 0u8;
            let mut hair = 0u8;
            let mut clothes = 0u8;
            let mut organs = 0u8;
            let mut eyes_only = 0u8;
            let mut teeth_only = 0u8;
            let mut face_feat = 0u8;
            let mut person = 0u8;
            let mut bg_min = 255u8;
            for &slot in &slots {
                let s = base + slot * 17;
                face_skin = face_skin.max(bank[s + SEM_FACE_SKIN]);
                neck_skin = neck_skin.max(bank[s + SEM_NECK_SKIN]);
                body_skin = body_skin.max(bank[s + SEM_BODY_SKIN]);
                hair = hair.max(bank[s + SEM_HAIR]);
                clothes = clothes.max(bank[s + SEM_CLOTHES]);
                eyes_only = eyes_only
                    .max(bank[s + SEM_EYES])
                    .max(bank[s + 15])
                    .max(bank[s + 16]);
                teeth_only = teeth_only
                    .max(bank[s + SEM_TEETH])
                    .max(bank[s + 14]);
                organs = organs
                    .max(bank[s + SEM_BROWS])
                    .max(bank[s + SEM_EYES])
                    .max(bank[s + SEM_LIPS])
                    .max(bank[s + SEM_TEETH]);
                for &ch in &SEM_FACE_FEATURES {
                    face_feat = face_feat.max(bank[s + ch]);
                }
                person = person.max(bank[s + SEM_WHOLE_PERSON]);
                bg_min = bg_min.min(bank[s + SEM_BACKGROUND]);
            }
            p_face[idx] = face_skin as f32 * inv255;
            p_neck[idx] = neck_skin as f32 * inv255;
            p_body[idx] = body_skin as f32 * inv255;
            p_hair[idx] = hair as f32 * inv255;
            p_clothes[idx] = clothes as f32 * inv255;
            p_organs[idx] = organs as f32 * inv255;
            p_eyes[idx] = eyes_only as f32 * inv255;
            p_teeth[idx] = teeth_only as f32 * inv255;
            p_feat[idx] = face_feat as f32 * inv255;
            p_person[idx] = person as f32 * inv255;
            p_bg[idx] = bg_min as f32 * inv255;
        }

        let n = field_w * field_h;
        let mut skin_map = vec![0.0f32; n];
        let mut face_core_map = vec![0.0f32; n];
        let mut hair_map = vec![0.0f32; n];
        let mut solid_guard_map = vec![0.0f32; n];
        let mut clothes_map = vec![0.0f32; n];
        let mut bg_map = vec![0.0f32; n];
        let mut organ_lock = vec![0.0f32; n];
        let mut eye_lock = vec![0.0f32; n];
        let mut teeth_lock = vec![0.0f32; n];
        let mut person_allow = vec![0.0f32; n];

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
                let hair_f = bilerp(&p_hair);
                let clothes_f = bilerp(&p_clothes);
                let feat_f = bilerp(&p_feat);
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
                face_core_map[idx] = face_f.max(feat_f);
                hair_map[idx] = hair_f;
                solid_guard_map[idx] = non_neck_body_f * 0.95;
                clothes_map[idx] = clothes_f;
                bg_map[idx] = bg_f.max(clothes_f * 0.90).max(non_neck_body_f * 0.85);
                bg_smooth[idx] = bg_f;
                organ_lock[idx] = bilerp(&p_organs);
                eye_lock[idx] = bilerp(&p_eyes);
                teeth_lock[idx] = bilerp(&p_teeth);
                person_allow[idx] = bilerp(&p_person).max(face_f).max(neck_f);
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
        let mut face_bw_cnt = 0usize;
        for (idx, f) in analysis.context.faces.iter().enumerate() {
            if active_face.is_some_and(|sel| sel != idx) {
                continue;
            }
            let w_f = (f.bbox[2] - f.bbox[0]).max(0.0) * fscale_from_src;
            if w_f > 4.0 {
                face_bw_sum += w_f;
                face_bw_cnt += 1;
            }
        }
        let face_ref_px = if face_bw_cnt > 0 {
            (face_bw_sum / face_bw_cnt as f32).clamp(max_dim * 0.14, max_dim * 0.85)
        } else {
            max_dim * 0.45
        };

        let skin_r = ((face_ref_px * 0.045)
            .clamp(max_dim * 0.008, max_dim * 0.020)
            .round() as usize)
            .clamp(2, 12);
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

        let clothes_r = ((face_ref_px * 0.065)
            .clamp(max_dim * 0.010, max_dim * 0.025)
            .round() as usize)
            .clamp(2, 13);
        let mut clothes_soft = clothes_map.clone();
        box_blur_f32(&mut clothes_soft, field_w, field_h, clothes_r);
        box_blur_f32(&mut clothes_soft, field_w, field_h, clothes_r);

        let mut hair_smooth = hair_map.clone();
        let hair_r = ((max_dim * 0.005).round() as usize).clamp(1, 4);
        box_blur_f32(&mut hair_smooth, field_w, field_h, hair_r);

        let bg_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        box_blur_f32(&mut bg_smooth, field_w, field_h, bg_r);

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
            let hand_shield =
                1.0 - 0.96 * smoothstep(0.14, 0.68, solid_blur[i]) * (1.0 - face_core_map[i]);
            let clothes_shield = 1.0
                - 0.96 * smoothstep(0.20, 0.84, clothes_soft[i]) * (1.0 - face_core_map[i] * 0.85);
            contour_allow[i] = (carry * bg_damp * hand_shield * clothes_shield).clamp(0.0, 1.0);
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
            let hand_shield = 1.0 - 0.96 * smoothstep(0.14, 0.68, solid_blur[i]) * (1.0 - core);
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
        // without re-sharpening edges bordering hair bangs or shirt collars.
        for i in 0..n {
            if face_core_map[i] > 0.85 && hair_smooth[i] < 0.08 && clothes_soft[i] < 0.12 {
                small_face_allow[i] = small_face_allow[i].max(face_core_map[i]);
            }
        }

        // Soft feather on organ lock so eyes/brows/lips/teeth stay 100% locked with zero hard crease.
        let org_r = ((max_dim * 0.008).round() as usize).clamp(2, 7);
        let mut org_blur = organ_lock.clone();
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        for i in 0..n {
            organ_lock[i] = organ_lock[i].max(org_blur[i] * 1.35).clamp(0.0, 1.0);
        }

        // Compute forehead/face-core lock and head-only (face + hair) allow map
        // for semantically guarded hairline arch & cranial crown dome sculpting.
        let fcore_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        let mut face_core_lock = face_core_map.clone();
        box_blur_f32(&mut face_core_lock, field_w, field_h, fcore_r);
        for i in 0..n {
            face_core_lock[i] = face_core_map[i].max(face_core_lock[i] * 1.15).clamp(0.0, 1.0);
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

        // Strict dilated occlusion map for hands/fingers (`solid_occ`) and smooth
        // unobstructed cheek-zone confidence mask (`cheek_zone_allow`) for neural detail residual.
        let solid_dil_r = ((max_dim * 0.008).round() as usize).clamp(1, 6);
        let solid_dil = dilate_max_f32(&solid_guard_map, field_w, field_h, solid_dil_r);
        let mut solid_occ = solid_dil;
        let solid_occ_blur_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        box_blur_f32(&mut solid_occ, field_w, field_h, solid_occ_blur_r);
        for i in 0..n {
            solid_occ[i] = smoothstep(0.08, 0.52, solid_occ[i].max(solid_guard_map[i]));
        }

        let face_skin_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
        box_blur_f32(&mut face_skin_map, field_w, field_h, face_skin_r);

        // Keep solid occluders (fingers/hands) strongly dilated + clothes gently guarded while
        // preserving the outer cheek contour envelope so `face_smooth_flow` works naturally.
        let occ_margin_r = ((max_dim * 0.008).round() as usize).clamp(1, 6);
        let mut solid_dil = dilate_max_f32(&solid_guard_map, field_w, field_h, occ_margin_r);
        let occ_blur_r = ((max_dim * 0.010).round() as usize).clamp(2, 8);
        box_blur_f32(&mut solid_dil, field_w, field_h, occ_blur_r);
        box_blur_f32(&mut solid_dil, field_w, field_h, occ_blur_r);
        box_blur_f32(&mut solid_dil, field_w, field_h, occ_blur_r);

        let mut cheek_zone_allow = vec![0.0f32; n];
        for i in 0..n {
            if solid_guard_map[i] > 0.20 || clothes_map[i] > 0.25 {
                continue;
            }
            let solid_keep = 1.0 - smoothstep(0.02, 0.55, solid_dil[i].max(clothes_soft[i]));
            let hair_keep = 1.0 - smoothstep(0.20, 0.65, hair_smooth[i]);
            let organ_keep = 1.0 - smoothstep(0.18, 0.68, organ_lock[i]);
            let bg_keep = 1.0 - smoothstep(0.42, 0.88, bg_smooth[i]);
            cheek_zone_allow[i] =
                (contour_allow[i] * bg_keep * solid_keep * hair_keep * organ_keep * (1.0 - solid_occ[i]))
                    .clamp(0.0, 1.0);
        }
        let cz_blur_r = ((max_dim * 0.012).round() as usize).clamp(2, 9);
        box_blur_f32(&mut cheek_zone_allow, field_w, field_h, cz_blur_r);
        box_blur_f32(&mut cheek_zone_allow, field_w, field_h, cz_blur_r);
        // Re-clamp hard solid occlusion core (fingers/clothes) strictly to 0.0.
        for i in 0..n {
            if solid_guard_map[i] > 0.35 || clothes_map[i] > 0.40 {
                cheek_zone_allow[i] = 0.0;
            }
        }

        Some(Self {
            w: field_w,
            h: field_h,
            contour_allow,
            small_face_allow,
            organ_lock,
            hair_map: hair_smooth,
            face_core_lock,
            head_allow,
            teeth_lock,
            eye_lock,
            face_skin_map,
            solid_occ,
            cheek_zone_allow,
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
    pub(in crate::warp) fn small_face_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.small_face_allow, self.w, self.h, fx, fy)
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
    pub(super) fn cheek_zone_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.cheek_zone_allow, self.w, self.h, fx, fy)
    }
}
