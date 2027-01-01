//! Canonical analysis identity and prefix reuse for immutable live payloads.
use super::SessionCacheHub;
use std::sync::Arc;

pub(super) struct LiveAnalysisDigest {
    digest: [u8; 32],
    through_bank: sha2::Sha256,
    bank_fold: Option<u64>,
}

impl SessionCacheHub {
    /// Weak ownership keeps the version identity alive without retaining analysis buffers.
    pub fn analysis_component_digest_cached(
        &self,
        analysis: &Arc<pm_ai::analyzer::PhotoAnalysis>,
    ) -> [u8; 32] {
        self.analysis_digests_cached(analysis, None).0
    }

    /// `cloned_from` is only supplied for the analyzer's exact Base clone, never a rebuilt plan.
    pub(crate) fn analysis_digests_cached(
        &self,
        analysis: &Arc<pm_ai::analyzer::PhotoAnalysis>,
        cloned_from: Option<&Arc<pm_ai::analyzer::PhotoAnalysis>>,
    ) -> ([u8; 32], Option<u64>) {
        let prefix = {
            let mut live = self.live_analysis_digest.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = live.get(analysis) {
                return (entry.digest, entry.bank_fold);
            }
            cloned_from.and_then(|base| live.get(base))
                .map(|entry| (entry.through_bank.clone(), entry.bank_fold))
        };
        let (through_bank, bank_fold) = prefix.unwrap_or_else(|| analysis_prefix(analysis, true));
        let digest = finish_analysis_digest(analysis, through_bank.clone());
        self.live_analysis_digest.lock().unwrap_or_else(|p| p.into_inner())
            .insert(analysis, LiveAnalysisDigest { digest, through_bank, bank_fold });
        (digest, bank_fold)
    }
}

fn feed_opt_bytes(hasher: &mut sha2::Sha256, bytes: Option<&[u8]>) {
    use sha2::Digest;
    match bytes {
        None => hasher.update([0u8]),
        Some(slice) => {
            hasher.update([1u8]);
            hasher.update((slice.len() as u64).to_le_bytes());
            hasher.update(slice);
        }
    }
}

fn feed_quantized_flow(hasher: &mut sha2::Sha256, values: &[f32]) {
    use sha2::Digest;
    const FLOW_QUANT_SCALE: f32 = 128.0;
    hasher.update((values.len() as u64).to_le_bytes());
    let mut buf = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let q = (v * FLOW_QUANT_SCALE)
            .round()
            .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    hasher.update(&buf);
}

fn feed_flow_list(
    hasher: &mut sha2::Sha256,
    flows: &[Option<pm_ai::face_flow::FaceFlowField>],
    with_subtle: bool,
) {
    use sha2::Digest;
    hasher.update((flows.len() as u32).to_le_bytes());
    for flow_opt in flows {
        match flow_opt {
            None => hasher.update([0u8]),
            Some(flow) => {
                hasher.update([1u8]);
                hasher.update(flow.width.to_le_bytes());
                hasher.update(flow.height.to_le_bytes());
                for v in flow.flow_from_source {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                for v in flow.source_from_flow_rot {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                feed_quantized_flow(hasher, &flow.primary_xy);
                if with_subtle {
                    feed_quantized_flow(hasher, &flow.subtle_xy);
                }
            }
        }
    }
}

fn feed_body_field(hasher: &mut sha2::Sha256, field: &pm_ai::body_shaping_v1::BodyShapingFlowField) {
    use sha2::Digest;
    hasher.update(field.width.to_le_bytes());
    hasher.update(field.height.to_le_bytes());
    hasher.update(field.condition.to_le_bytes());
    for v in &field.flow_from_source {
        hasher.update(v.to_bits().to_le_bytes());
    }
    for v in &field.source_from_flow {
        hasher.update(v.to_bits().to_le_bytes());
    }
    hasher.update((field.interleaved_xy.len() as u64).to_le_bytes());
    for v in &field.interleaved_xy {
        hasher.update(v.to_bits().to_le_bytes());
    }
}

/// Canonical persistence-invariant digest of `PhotoAnalysis`:
/// matches identically before AND after `PMAIC12` (`analysis_cache`) disk serialization,
/// including i16 flow quantization and empty preview canonicalization, eliminating false misses
/// across Session 1 (analyze in RAM) and Session 2 (restored from `PMAIC12` after restart).
pub(crate) fn compute_analysis_component_digest(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
) -> [u8; 32] {
    finish_analysis_digest(analysis, analysis_prefix(analysis, false).0)
}

fn analysis_prefix(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
    fold_payload: bool,
) -> (sha2::Sha256, Option<u64>) {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    hasher.update(b"render-owners50-v1\0");
    hasher.update(pm_ai::analyzer::MODEL_REVISION.as_bytes());
    hasher.update([0u8]);
    hasher.update(pm_ai::analysis_cache::MODELSET_SALT);

    if let Ok(ctx_json) = serde_json::to_vec(&analysis.context) {
        hasher.update((ctx_json.len() as u64).to_le_bytes());
        hasher.update(&ctx_json);
    }

    hasher.update(analysis.source_width.to_le_bytes());
    hasher.update(analysis.source_height.to_le_bytes());
    hasher.update(analysis.proxy_width.to_le_bytes());
    hasher.update(analysis.proxy_height.to_le_bytes());
    hasher.update(analysis.person_count.to_le_bytes());
    for s in analysis.slot_faces() {
        hasher.update(s.to_le_bytes());
    }

    feed_opt_bytes(&mut hasher, analysis.face_mask_rgba.as_deref());
    let bank = analysis.local_tone_bank.as_deref();
    let fold = if let Some(bytes) = bank.filter(|b| fold_payload && b.len() > crate::snapshot::DIRECT_BYTES) {
        // Same tag and length as feed_opt_bytes; feed both algorithms while each chunk is hot.
        hasher.update([1]);
        hasher.update((bytes.len() as u64).to_le_bytes());
        Some(crate::snapshot::fold_bytes(bytes, |chunk| hasher.update(chunk)))
    } else {
        feed_opt_bytes(&mut hasher, bank);
        None
    };
    (hasher, fold)
}

fn finish_analysis_digest(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
    mut hasher: sha2::Sha256,
) -> [u8; 32] {
    use sha2::Digest;
    feed_opt_bytes(&mut hasher, analysis.hat_mask.as_deref());
    for slot in analysis.fine_masks.iter() {
        for coord in slot.as_ref().map_or([0; 4], |m| m.rect) {
            hasher.update(coord.to_le_bytes());
        }
        feed_opt_bytes(&mut hasher, slot.as_ref().map(|m| m.data.as_slice()));
    }

    hasher.update((analysis.retouch_patches.len() as u32).to_le_bytes());
    for patch in &analysis.retouch_patches {
        for c in patch.source_rect {
            hasher.update(c.to_le_bytes());
        }
        hasher.update((patch.rgba.len() as u64).to_le_bytes());
        hasher.update(&patch.rgba);
    }

    for preview in analysis.previews() {
        let bytes = preview.as_deref().unwrap_or(&[]);
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }

    feed_flow_list(&mut hasher, &analysis.face_smooth_flows, false);

    hasher.update((analysis.body_shaping_materials.len() as u32).to_le_bytes());
    for m in &analysis.body_shaping_materials {
        hasher.update((m.pose_index as u32).to_le_bytes());
        for v in m.source_bbox {
            hasher.update(v.to_bits().to_le_bytes());
        }
        for v in m.proxy_bbox {
            hasher.update(v.to_bits().to_le_bytes());
        }
        let cond_tag = match m.normal_condition {
            None => 0u8,
            Some(0) => 1u8,
            Some(1) => 2u8,
            Some(_) => 255u8,
        };
        hasher.update([cond_tag]);
        match &m.base_fields {
            None => hasher.update([0u8]),
            Some(fields) => {
                hasher.update([1u8]);
                for f in fields {
                    feed_body_field(&mut hasher, f);
                }
            }
        }
        hasher.update((m.feedback_scopes.len() as u32).to_le_bytes());
        for fb in &m.feedback_scopes {
            hasher.update((fb.key.pose_indices.len() as u32).to_le_bytes());
            for &pi in &fb.key.pose_indices {
                hasher.update((pi as u32).to_le_bytes());
            }
            hasher.update(&fb.key.condition_codes);
            hasher.update(fb.key.source_rgb_sha256.as_bytes());
            hasher.update(fb.stage_rgb_sha256.as_bytes());
            feed_body_field(&mut hasher, &fb.field);
        }
        match &m.local_mask {
            None => hasher.update([0u8]),
            Some(mask) => {
                hasher.update([1u8]);
                hasher.update(mask.width.to_le_bytes());
                hasher.update(mask.height.to_le_bytes());
                hasher.update(mask.source_width.to_le_bytes());
                hasher.update(mask.source_height.to_le_bytes());
                for v in mask.roi_origin {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                for v in mask.source_from_mask {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                hasher.update((mask.encoded_labels.len() as u64).to_le_bytes());
                hasher.update(&mask.encoded_labels);
            }
        }
    }

    hasher.finalize().into()
}
