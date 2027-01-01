//! Content identity and weak-handle caching for `PhotoAnalysis`.

use crate::analyzer::PhotoAnalysis;
use crate::body_shaping_v1::BodyShapingFlowField;
use crate::face_flow::FaceFlowField;
use std::sync::{Arc, Mutex, OnceLock, Weak};

struct WarpHasher {
    h0: u64,
    h1: u64,
}

impl WarpHasher {
    #[inline]
    fn new() -> Self {
        Self {
            h0: 0x243F_6A88_85A3_08D3,
            h1: 0x1319_8A2E_0370_7344,
        }
    }

    #[inline]
    fn mix(&mut self, v: u64) {
        self.h0 = self.h0.rotate_left(13) ^ v.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.h1 = self.h1.rotate_left(29)
            ^ v.wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(self.h0);
    }

    fn mix_f32_slice(&mut self, s: &[f32]) {
        self.mix(s.len() as u64);
        for &v in s {
            self.mix(v.to_bits() as u64);
        }
    }

    fn mix_bytes(&mut self, b: &[u8]) {
        self.mix(b.len() as u64);
        let mut chunks = b.chunks_exact(8);
        for ch in &mut chunks {
            self.mix(u64::from_le_bytes(ch.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_le_bytes(tail));
        }
    }

    fn mix_flow_slots(&mut self, slots: &[Option<FaceFlowField>]) {
        self.mix(slots.len() as u64);
        for (slot_idx, opt) in slots.iter().enumerate() {
            self.mix(slot_idx as u64);
            if let Some(flow) = opt {
                self.mix(1);
                self.mix(flow.width as u64);
                self.mix(flow.height as u64);
                self.mix_f32_slice(&flow.flow_from_source);
                self.mix_f32_slice(&flow.source_from_flow_rot);
                self.mix_f32_slice(&flow.primary_xy);
                self.mix_f32_slice(&flow.subtle_xy);
            } else {
                self.mix(0);
            }
        }
    }

    fn mix_body_shaping_field(&mut self, f: &BodyShapingFlowField) {
        self.mix(((f.width as u64) << 32) | (f.height as u64));
        self.mix(f.condition as u64);
        self.mix_f32_slice(&f.flow_from_source);
        self.mix_f32_slice(&f.source_from_flow);
        self.mix_f32_slice(&f.interleaved_xy);
    }
}

/// Full-content digest of the `PhotoAnalysis` fields consumed by face/body warps
/// and local body-shaping controls (zero sub-sampling, safe iteration, tagged `Option` slots).
pub(crate) fn compute_full_warp_analysis_identity(analysis: &PhotoAnalysis) -> [u64; 2] {
    let mut h = WarpHasher::new();
    h.mix(analysis.source_width as u64);
    h.mix(analysis.source_height as u64);
    h.mix(analysis.proxy_width as u64);
    h.mix(analysis.proxy_height as u64);
    // An unassigned body can still shield a neighboring cheek.
    h.mix(analysis.person_count as u64);
    for s in analysis.slot_faces() {
        h.mix(s as i64 as u64);
    }
    h.mix(analysis.context.faces.len() as u64);
    for f in &analysis.context.faces {
        h.mix(f.score.to_bits() as u64);
        for &b in &f.bbox {
            h.mix(b.to_bits() as u64);
        }
        for kp in &f.kps {
            h.mix(kp[0].to_bits() as u64);
            h.mix(kp[1].to_bits() as u64);
        }
        if let Some(euler) = f.pose_euler {
            h.mix(1);
            for v in euler {
                h.mix(v.to_bits() as u64);
            }
        } else {
            h.mix(0);
        }
        // Nasal mesh attenuation depends on landmark visibility independently
        // of the point coordinates and Euler angles.
        if let Some(visibility) = f.visibility_142.as_deref() {
            h.mix(1);
            h.mix_f32_slice(visibility);
        } else {
            h.mix(0);
        }
        if let Some(r) = f.regions {
            h.mix(1);
            for v in r.eye_l.into_iter().chain(r.eye_r).chain(r.mouth) {
                h.mix(v.to_bits() as u64);
            }
        } else {
            h.mix(0);
        }
        h.mix(f.landmarks.len() as u64);
        for pt in &f.landmarks {
            h.mix(pt[0].to_bits() as u64);
            h.mix(pt[1].to_bits() as u64);
        }
        for &c in &f.skin_tone {
            h.mix(c.to_bits() as u64);
        }
        h.mix(f.person_id.map_or(u64::MAX, u64::from));
        if let Some(lm194) = &f.landmarks_194 {
            h.mix(1);
            h.mix(lm194.len() as u64);
            for pt in lm194 {
                h.mix(pt[0].to_bits() as u64);
                h.mix(pt[1].to_bits() as u64);
            }
        } else {
            h.mix(0);
        }
    }
    h.mix_flow_slots(&analysis.face_smooth_flows);
    h.mix(analysis.context.poses.len() as u64);
    for (i, p) in analysis.context.poses.iter().enumerate() {
        h.mix(analysis.owner_for_pose(i).map_or(u64::MAX, |s| s as u64));
        h.mix(p.score.to_bits() as u64);
        h.mix(p.reliability.to_bits() as u64);
        h.mix(p.face_index.map_or(u64::MAX, |i| i as u64));
        for &b in &p.bbox {
            h.mix(b.to_bits() as u64);
        }
        for kp in &p.keypoints {
            h.mix(kp[0].to_bits() as u64);
            h.mix(kp[1].to_bits() as u64);
            h.mix(kp[2].to_bits() as u64);
        }
    }
    h.mix(analysis.body_shaping_materials.len() as u64);
    for m in &analysis.body_shaping_materials {
        h.mix(m.pose_index as u64);
        h.mix(m.normal_condition.map_or(u64::MAX, |c| c as u64));
        for &b in &m.source_bbox {
            h.mix(b.to_bits() as u64);
        }
        for &b in &m.proxy_bbox {
            h.mix(b.to_bits() as u64);
        }
        if let Some(bf) = &m.base_fields {
            h.mix(1);
            for f in bf {
                h.mix_body_shaping_field(f);
            }
        } else {
            h.mix(0);
        }
        h.mix(m.feedback_scopes.len() as u64);
        for fb in &m.feedback_scopes {
            h.mix(fb.key.pose_indices.len() as u64);
            for &pi in &fb.key.pose_indices {
                h.mix(pi as u64);
            }
            h.mix(fb.key.condition_codes.len() as u64);
            h.mix_bytes(&fb.key.condition_codes);
            h.mix_bytes(fb.key.source_rgb_sha256.as_bytes());
            h.mix_bytes(fb.stage_rgb_sha256.as_bytes());
            h.mix_body_shaping_field(&fb.field);
        }
        if let Some(lm) = &m.local_mask {
            h.mix(1);
            h.mix(lm.width as u64);
            h.mix(lm.height as u64);
            h.mix(lm.roi_origin[0].to_bits() as u64);
            h.mix(lm.roi_origin[1].to_bits() as u64);
            h.mix(lm.source_from_mask[0].to_bits() as u64);
            h.mix(lm.source_from_mask[1].to_bits() as u64);
            h.mix(lm.source_width as u64);
            h.mix(lm.source_height as u64);
            h.mix_bytes(&lm.encoded_labels);
        } else {
            h.mix(0);
        }
    }
    if let Some(bank) = &analysis.local_tone_bank {
        h.mix(1);
        h.mix_bytes(bank);
    } else {
        h.mix(0);
    }
    // Fine ROIs can change independently of the coarse bank. Both hand
    // occlusion and the explicit eyewear plane affect the dense field.
    for mask in analysis.fine_masks.iter() {
        if let Some(mask) = mask {
            h.mix(1);
            for v in mask.rect {
                h.mix(v as u64);
            }
            h.mix_bytes(&mask.data);
        } else {
            h.mix(0);
        }
    }
    if let Some(hat) = &analysis.hat_mask {
        h.mix(1);
        h.mix_bytes(hat);
    } else {
        h.mix(0);
    }
    [h.h0, h.h1]
}

type WeakAnalysisIdentities = Vec<(Weak<PhotoAnalysis>, [u64; 2])>;
static ANALYSIS_WARP_IDS: OnceLock<Mutex<WeakAnalysisIdentities>> = OnceLock::new();

/// Register an immutable `Arc<PhotoAnalysis>` so repeated warp/body-control builds hit its exact
/// full-content 128-bit identity in O(1) via `Weak::upgrade` + `ptr::eq` (immune to ABA and mutation).
pub fn register_analysis_warp_identity(analysis: &Arc<PhotoAnalysis>) -> [u64; 2] {
    if let Some(id) = lookup_registered_warp_identity(analysis) {
        return id;
    }
    let id = compute_full_warp_analysis_identity(analysis);
    if let Ok(mut guard) = ANALYSIS_WARP_IDS.get_or_init(Default::default).lock() {
        guard.retain(|(w, _)| w.strong_count() > 0);
        if guard.len() >= 16 {
            guard.remove(0);
        }
        guard.push((Arc::downgrade(analysis), id));
    }
    id
}

fn lookup_registered_warp_identity(analysis: &PhotoAnalysis) -> Option<[u64; 2]> {
    let mut guard = ANALYSIS_WARP_IDS.get_or_init(Default::default).lock().ok()?;
    guard.retain(|(w, _)| w.strong_count() > 0);
    guard.iter().find_map(|(w, id)| {
        w.upgrade()
            .filter(|a| std::ptr::eq(a.as_ref(), analysis))
            .map(|_| *id)
    })
}

pub(crate) fn warp_analysis_identity(analysis: &PhotoAnalysis) -> [u64; 2] {
    lookup_registered_warp_identity(analysis)
        .unwrap_or_else(|| compute_full_warp_analysis_identity(analysis))
}
