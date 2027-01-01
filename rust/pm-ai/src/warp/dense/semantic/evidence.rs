//! Aggregate by owner in proxy space, then project each channel with its original kernel.
use super::sampling::resample_area_or_bilerp;
use super::{smoothstep, Demand, PhotoAnalysis};
use crate::body_parser::LocalToneSemantic;
use pm_render_contract::semantics::{Bank, FineSemantic};

pub(in crate::warp::dense) const SEM_WHOLE_PERSON: usize = LocalToneSemantic::WholePerson as usize;
pub(in crate::warp::dense) const SEM_CLOTHES: usize = LocalToneSemantic::Clothes as usize;
pub(in crate::warp::dense) const SEM_FACE_SKIN: usize = LocalToneSemantic::FaceSkin as usize;
pub(in crate::warp::dense) const SEM_BODY_SKIN: usize = LocalToneSemantic::BodySkin as usize;
pub(in crate::warp::dense) const SEM_HAIR: usize = LocalToneSemantic::Hair as usize;
const SEM_BROWS: usize = LocalToneSemantic::Brows as usize;
pub(in crate::warp::dense) const SEM_EYES: usize = LocalToneSemantic::Eyes as usize;
pub(in crate::warp::dense) const SEM_LIPS: usize = LocalToneSemantic::Lips as usize;
const SEM_TEETH: usize = LocalToneSemantic::Teeth as usize;
const SEM_MOUTH: usize = LocalToneSemantic::Mouth as usize;
#[cfg(test)]
pub(in crate::warp::dense) const SEM_BACKGROUND: usize = LocalToneSemantic::Background as usize;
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

/// Raw evidence, before any effect-specific dilation, feather or source veto.
pub(super) struct Evidence {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) demand: Demand,
    pub(super) proxy_size: [usize; 2],
    pub(super) eye_glasses_proxy: Option<Vec<f32>>,
    pub(super) skin_map: Vec<f32>,
    pub(super) face_core_map: Vec<f32>,
    pub(super) hair_map: Vec<f32>,
    pub(super) eyes_raw: Vec<f32>,
    pub(super) brows_map: Vec<f32>,
    pub(super) glasses_map: Vec<f32>,
    pub(super) true_hand_map: Vec<f32>,
    pub(super) ear_map: Vec<f32>,
    pub(super) hat_map: Vec<f32>,
    pub(super) solid_guard_map: Vec<f32>,
    pub(super) clothes_map: Vec<f32>,
    pub(super) chin_material: Vec<f32>,
    pub(super) bg_map: Vec<f32>,
    pub(super) organ_lock: Vec<f32>,
    pub(super) eye_lock: Vec<f32>,
    pub(super) teeth_lock: Vec<f32>,
    pub(super) person_fg: Vec<f32>,
    pub(super) face_skin_map: Vec<f32>,
    pub(super) neck_map: Vec<f32>,
    pub(super) bg_smooth: Vec<f32>,
}

struct ProxyPlanes {
    pw: usize,
    ph: usize,
    p_eye_glasses: Option<Vec<f32>>,
    p_hat: Option<Vec<f32>>,
    p_face: Vec<f32>,
    p_neck: Vec<f32>,
    p_body: Vec<f32>,
    p_hair: Vec<f32>,
    p_clothes: Vec<f32>,
    p_organs: Vec<f32>,
    p_eyes: Vec<f32>,
    p_eyes_area: Vec<f32>,
    p_brows: Vec<f32>,
    p_glasses: Vec<f32>,
    p_teeth: Vec<f32>,
    p_face_core: Vec<f32>,
    p_person: Vec<f32>,
    p_bg: Vec<f32>,
    p_true_hand: Vec<f32>,
    p_ear: Vec<f32>,
}

impl ProxyPlanes {
    fn aggregate(
        analysis: &PhotoAnalysis,
        bank: Bank<'_>,
        active_face: Option<usize>,
        demand: Demand,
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

        // Aggregate a channel before resampling. Merging resampled slots changes boundary values.
        const EAR_SKIN_LIMIT_U8: u8 = 50;
        let pn = pw * ph;
        let shape_len = if demand.complete() { pn } else { 0 };
        let mut p_face = vec![0.0f32; pn];
        let mut p_neck = vec![0.0f32; pn];
        let mut p_body = vec![0.0f32; pn];
        let mut p_hair = vec![0.0f32; pn];
        let mut p_clothes = vec![0.0f32; pn];
        let mut p_organs = vec![0.0f32; shape_len];
        let mut p_eyes = vec![0.0f32; shape_len];
        let mut p_eyes_area = vec![0.0f32; shape_len];
        let mut p_brows = vec![0.0f32; shape_len];
        let mut p_glasses = vec![0.0f32; pn];
        let mut p_teeth = vec![0.0f32; pn];
        let mut p_face_core = vec![0.0f32; pn];
        let mut p_person = vec![0.0f32; pn];
        let mut p_bg = vec![0.0f32; pn];
        let mut p_true_hand = vec![0.0f32; pn];
        let mut p_ear = vec![0.0f32; shape_len];
        let inv255 = 1.0 / 255.0;
        let p_hat: Option<Vec<f32>> = analysis
            .hat_mask
            .as_deref()
            .filter(|m| demand.complete() && m.len() == pn)
            .map(|m| m.iter().map(|&v| v as f32 * inv255).collect());

        // Pre-collect active fine-mask ROIs for true hand/forearm and eyewear coverage.
        let fine_rois: Vec<&crate::body_parser::FineMasks> = slots
            .iter()
            .filter_map(|&(slot, _)| analysis.fine_masks.get(slot).and_then(|o| o.as_deref()))
            .collect();
        let mut p_eye_glasses =
            (demand.complete() && !fine_rois.is_empty()).then(|| vec![0.0f32; pn]);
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
                        (l..r).contains(&xu) && (t..b).contains(&yu) && fm.pixel_stride().is_some()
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
            if demand.complete() {
                // Outer ear helices appear in `AllFace` outside `FaceSkin`/`Organs`/`FineGlasses`
                // or in `BodySkin` outside `FaceSkin`/`NeckSkin`. Keep `ear_f = 0` on confident cheek skin.
                let ear_from_all_face = glasses_only.saturating_sub(fine_glasses);
                let ear_from_body = body_skin
                    .saturating_sub(face_skin.saturating_add(neck_skin))
                    .saturating_sub(true_hand);
                let ear_u8 = if face_skin < EAR_SKIN_LIMIT_U8 && neck_skin < EAR_SKIN_LIMIT_U8 {
                    ear_from_all_face.max(ear_from_body)
                } else {
                    0
                };
                p_ear[idx] = ear_u8 as f32 * inv255;
            }
            p_face[idx] = face_skin as f32 * inv255;
            p_neck[idx] = neck_skin as f32 * inv255;
            p_body[idx] = body_skin as f32 * inv255;
            p_hair[idx] = hair as f32 * inv255;
            p_clothes[idx] = clothes as f32 * inv255;
            if demand.complete() {
                p_organs[idx] = organs as f32 * inv255;
                p_eyes[idx] = eyes_only as f32 * inv255;
                p_eyes_area[idx] = eyes_area as f32 * inv255;
                p_brows[idx] = brows_only as f32 * inv255;
            }
            p_glasses[idx] = glasses_only as f32 * inv255;
            if let Some(plane) = p_eye_glasses.as_mut() {
                plane[idx] = legacy_glasses.max(fine_glasses) as f32 * inv255;
            }
            p_teeth[idx] = teeth_only as f32 * inv255;
            let feature = face_feat as f32 * inv255;
            let all_face = all_face as f32 * inv255;
            p_face_core[idx] = p_face[idx].max(feature).max(all_face);
            p_person[idx] = person as f32 * inv255;
            p_bg[idx] = bank.background(idx) as f32 * inv255;
            p_true_hand[idx] = true_hand as f32 * inv255;
        }

        Some(Self {
            pw,
            ph,
            p_eye_glasses,
            p_hat,
            p_face,
            p_neck,
            p_body,
            p_hair,
            p_clothes,
            p_organs,
            p_eyes,
            p_eyes_area,
            p_brows,
            p_glasses,
            p_teeth,
            p_face_core,
            p_person,
            p_bg,
            p_true_hand,
            p_ear,
        })
    }
}

impl Evidence {
    pub(super) fn project(
        analysis: &PhotoAnalysis,
        bank: Bank<'_>,
        active_face: Option<usize>,
        field_w: usize,
        field_h: usize,
        demand: Demand,
    ) -> Option<Self> {
        let ProxyPlanes {
            pw,
            ph,
            p_eye_glasses,
            p_hat,
            p_face,
            p_neck,
            p_body,
            p_hair,
            p_clothes,
            p_organs,
            p_eyes,
            p_eyes_area,
            p_brows,
            p_glasses,
            p_teeth,
            p_face_core,
            p_person,
            p_bg,
            p_true_hand,
            p_ear,
        } = ProxyPlanes::aggregate(analysis, bank, active_face, demand)?;
        let n = field_w * field_h;
        let shape_len = if demand.complete() { n } else { 0 };
        let project_shape = |plane: &[f32]| {
            if demand.complete() {
                resample_area_or_bilerp(plane, pw, ph, field_w, field_h)
            } else {
                Vec::new()
            }
        };
        let mut skin_map = vec![0.0f32; shape_len];
        let face_core_map = resample_area_or_bilerp(&p_face_core, pw, ph, field_w, field_h);
        let hair_map = resample_area_or_bilerp(&p_hair, pw, ph, field_w, field_h);
        let eyes_raw = project_shape(&p_eyes_area);
        let brows_map = project_shape(&p_brows);
        let glasses_map = resample_area_or_bilerp(&p_glasses, pw, ph, field_w, field_h);
        let true_hand_map = resample_area_or_bilerp(&p_true_hand, pw, ph, field_w, field_h);
        let ear_map = project_shape(&p_ear);
        let hat_map = p_hat.as_deref().map_or_else(
            || vec![0.0f32; shape_len],
            |m| resample_area_or_bilerp(m, pw, ph, field_w, field_h),
        );
        let mut solid_guard_map = vec![0.0f32; n];
        let mut clothes_map = vec![0.0f32; n];
        let mut chin_material = vec![0.0f32; shape_len];
        let mut bg_map = vec![0.0f32; shape_len];
        let mut organ_lock = vec![0.0f32; shape_len];
        let mut eye_lock = vec![0.0f32; shape_len];
        let mut teeth_lock = vec![0.0f32; n];
        let mut has_coverage = false;
        let mut person_fg = vec![0.0f32; shape_len];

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
                let non_neck_body_f =
                    (body_f - (head_skin_f * 1.15).clamp(0.0, 1.0)).clamp(0.0, 1.0);

                let skin = face_f.max(neck_f * 0.90).clamp(0.0, 1.0);
                let person = bilerp(&p_person).max(face_f);
                has_coverage |= skin >= 0.05 || person.max(neck_f) >= 0.05;
                face_skin_map[idx] = face_f;
                neck_map[idx] = neck_f;
                solid_guard_map[idx] = (non_neck_body_f * 0.95).max(true_hand_map[idx]);
                clothes_map[idx] = clothes_f;
                if demand.complete() {
                    skin_map[idx] = skin;
                    person_fg[idx] = person;
                    chin_material[idx] = smoothstep(0.08, 0.20, bg_f.max(clothes_f));
                    bg_map[idx] = bg_f
                        .max(clothes_f * 0.90)
                        .max(non_neck_body_f * 0.85)
                        .max(true_hand_map[idx]);
                    organ_lock[idx] = bilerp(&p_organs);
                    eye_lock[idx] = bilerp(&p_eyes);
                }
                bg_smooth[idx] = bg_f;
                teeth_lock[idx] = bilerp(&p_teeth);
            }
        }

        // Only activate semantic guard if the bank actually contains non-empty portrait coverage.
        if !has_coverage {
            return None;
        }

        Some(Self {
            width: field_w,
            height: field_h,
            demand,
            proxy_size: [pw, ph],
            eye_glasses_proxy: p_eye_glasses,
            skin_map,
            face_core_map,
            hair_map,
            eyes_raw,
            brows_map,
            glasses_map,
            true_hand_map,
            ear_map,
            hat_map,
            solid_guard_map,
            clothes_map,
            chin_material,
            bg_map,
            organ_lock,
            eye_lock,
            teeth_lock,
            person_fg,
            face_skin_map,
            neck_map,
            bg_smooth,
        })
    }
}

/// Face widths in field pixels. The average and the smallest face have distinct uses.
#[derive(Clone, Copy)]
pub(super) struct Scale {
    pub(super) max_dim: f32,
    pub(super) face_ref_px: f32,
    pub(super) slim_ref_px: f32,
    pub(super) fcore_ref_px: f32,
    pub(super) fscale_from_src: f32,
}

impl Scale {
    pub(super) fn measure(
        analysis: &PhotoAnalysis,
        active_face: Option<usize>,
        field_w: usize,
        field_h: usize,
    ) -> Self {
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
        let fcore_ref_px = if face_bw_cnt > 0 {
            face_bw_sum / face_bw_cnt as f32
        } else {
            max_dim * 0.25
        };

        Self {
            max_dim,
            face_ref_px,
            slim_ref_px,
            fcore_ref_px,
            fscale_from_src,
        }
    }
}
