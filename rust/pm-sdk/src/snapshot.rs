//! SDK snapshots compose backend-atomic state while the caller exclusively owns Session.
use crate::*;
use std::{collections::hash_map::DefaultHasher, fmt::Write, hash::Hasher};

// A content key is an identity, not a revision counter or a full transaction witness.
struct ContentKey(DefaultHasher);
impl std::fmt::Write for ContentKey {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.write(s.as_bytes());
        Ok(())
    }
}
pub(crate) fn content_key(value: &impl std::fmt::Debug) -> String {
    let mut key = ContentKey(DefaultHasher::new());
    write!(&mut key, "{value:?}").expect("hash writer cannot fail");
    format!("{:016x}", key.0.finish())
}

#[cfg(test)]
thread_local! { static ANALYSIS_PAYLOAD_WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
pub(crate) fn analysis_payload_walks() -> usize {
    ANALYSIS_PAYLOAD_WALKS.with(|count| count.get())
}
struct HashWriter<'a>(&'a mut DefaultHasher);
impl std::fmt::Write for HashWriter<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.write(s.as_bytes());
        Ok(())
    }
}

pub(crate) const DIRECT_BYTES: usize = 4096;

fn mix_bytes(hasher: &mut DefaultHasher, bytes: &[u8]) {
    hasher.write_usize(bytes.len());
    if bytes.len() <= DIRECT_BYTES {
        hasher.write(bytes);
    } else {
        hasher.write_u64(fold_bytes(bytes, |_| {}));
    }
}

pub(crate) fn fold_bytes(bytes: &[u8], mut visit: impl FnMut(&[u8])) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut acc = bytes.len() as u64;
    let mut tail = [0u8; 8];
    // Whole-word blocks: only the last can have a remainder. Always fold one padded tail.
    for block in bytes.chunks(16 * 1024) {
        visit(block);
        let mut words = block.chunks_exact(8);
        for word in &mut words {
            let word = u64::from_le_bytes(word.try_into().expect("8-byte chunk"));
            acc = (acc.rotate_left(5) ^ word).wrapping_mul(K);
        }
        let rem = words.remainder();
        tail[..rem.len()].copy_from_slice(rem);
    }
    (acc.rotate_left(5) ^ u64::from_le_bytes(tail)).wrapping_mul(K)
}

fn hash_opt_bytes(hasher: &mut DefaultHasher, bytes: Option<&[u8]>) {
    match bytes {
        None => hasher.write_u8(0),
        Some(slice) => {
            hasher.write_u8(1);
            mix_bytes(hasher, slice);
        }
    }
}

fn hash_f32_slice(hasher: &mut DefaultHasher, values: &[f32]) {
    hasher.write_usize(values.len());
    const K: u64 = 0x517cc1b727220a95;
    let mut acc = values.len() as u64;
    let mut chunks = values.chunks_exact(2);
    for pair in &mut chunks {
        let word = (pair[0].to_bits() as u64) | ((pair[1].to_bits() as u64) << 32);
        acc = (acc.rotate_left(5) ^ word).wrapping_mul(K);
    }
    if let [last] = chunks.remainder() {
        acc = (acc.rotate_left(5) ^ (last.to_bits() as u64)).wrapping_mul(K);
    }
    hasher.write_u64(acc);
}

fn hash_flow_vec(hasher: &mut DefaultHasher, flows: &[Option<pm_ai::face_flow::FaceFlowField>]) {
    hasher.write_usize(flows.len());
    for entry in flows {
        match entry {
            None => hasher.write_u8(0),
            Some(f) => {
                hasher.write_u8(1);
                hasher.write_u32(f.width);
                hasher.write_u32(f.height);
                for v in f.flow_from_source {
                    hasher.write_u32(v.to_bits());
                }
                for v in f.source_from_flow_rot {
                    hasher.write_u32(v.to_bits());
                }
                hash_f32_slice(hasher, &f.primary_xy);
                hash_f32_slice(hasher, &f.subtle_xy);
            }
        }
    }
}

fn hash_body_field(hasher: &mut DefaultHasher, field: &pm_ai::body_shaping_v1::BodyShapingFlowField) {
    hasher.write_u32(field.width);
    hasher.write_u32(field.height);
    hasher.write_i64(field.condition);
    hash_f32_slice(hasher, &field.flow_from_source);
    hash_f32_slice(hasher, &field.source_from_flow);
    hash_f32_slice(hasher, &field.interleaved_xy);
}

const ANALYSIS_PAYLOAD_KEY_CACHE_LIMIT: usize = 16;

#[derive(Clone)]
struct WeakAnalysisKey {
    ptr: usize,
    weak: std::sync::Weak<PhotoAnalysis>,
}

impl WeakAnalysisKey {
    fn from_arc(analysis: &Arc<PhotoAnalysis>) -> Self {
        Self {
            ptr: Arc::as_ptr(analysis) as usize,
            weak: Arc::downgrade(analysis),
        }
    }

    fn is_dead(&self) -> bool {
        self.weak.strong_count() == 0
    }

    fn matches(&self, analysis: &PhotoAnalysis) -> bool {
        self.ptr == (analysis as *const PhotoAnalysis as usize)
            && self
                .weak
                .upgrade()
                .is_some_and(|live| std::ptr::eq(live.as_ref(), analysis))
    }
}

impl PartialEq for WeakAnalysisKey {
    fn eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr && self.weak.ptr_eq(&other.weak)
    }
}

type AnalysisPayloadKeys = pm_cache::SmallLru<WeakAnalysisKey, String>;
static ANALYSIS_PAYLOAD_KEYS: std::sync::OnceLock<std::sync::Mutex<AnalysisPayloadKeys>> =
    std::sync::OnceLock::new();

fn analysis_payload_key_cache() -> &'static std::sync::Mutex<AnalysisPayloadKeys> {
    ANALYSIS_PAYLOAD_KEYS.get_or_init(|| {
        std::sync::Mutex::new(pm_cache::SmallLru::new(ANALYSIS_PAYLOAD_KEY_CACHE_LIMIT))
    })
}

fn prune_dead_analysis_keys(guard: &mut AnalysisPayloadKeys) -> Vec<String> {
    if !guard.iter().any(|(owner, _)| owner.is_dead()) {
        return Vec::new();
    }
    let dead_keys: Vec<WeakAnalysisKey> = guard
        .iter()
        .filter(|(owner, _)| owner.is_dead())
        .map(|(owner, _)| owner.clone())
        .collect();
    let mut pruned = Vec::with_capacity(dead_keys.len());
    for dead in &dead_keys {
        if let Some(val) = guard.remove(dead) {
            pruned.push(val);
        }
    }
    pruned
}

pub(crate) fn cached_analysis_payload_key(analysis: &PhotoAnalysis) -> Option<String> {
    let (hit, pruned) = {
        let mut keys = analysis_payload_key_cache()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let pruned = prune_dead_analysis_keys(&mut keys);
        let matched = keys
            .iter()
            .find(|(owner, _)| owner.matches(analysis))
            .map(|(owner, _)| owner.clone());
        let hit = matched.and_then(|key| keys.get(&key).cloned());
        (hit, pruned)
    };
    drop(pruned);
    hit
}

/// Weak ownership prevents in-place Arc mutation and address reuse without retaining pixel banks.
pub(crate) fn analysis_payload_key_for_handle(analysis: &Arc<PhotoAnalysis>) -> String {
    analysis_payload_key_with_bank_fold(analysis, None)
}

pub(crate) fn analysis_payload_key_with_bank_fold(
    analysis: &Arc<PhotoAnalysis>,
    bank_fold: Option<u64>,
) -> String {
    pm_ai::warp::register_analysis_warp_identity(analysis);
    crate::overlays::register_analysis_handle(analysis);
    if let Some(key) = cached_analysis_payload_key(analysis) {
        return key;
    }
    let key = payload_key(analysis, bank_fold);
    let owner_key = WeakAnalysisKey::from_arc(analysis);
    let (result, pruned, evicted) = {
        let mut keys = analysis_payload_key_cache()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let pruned = prune_dead_analysis_keys(&mut keys);
        if let Some(existing) = keys.get(&owner_key).cloned() {
            (existing, pruned, None)
        } else {
            let evicted = keys.insert(owner_key, key.clone());
            (key, pruned, evicted)
        }
    };
    drop(pruned);
    drop(evicted);
    result
}

pub(crate) fn analysis_payload_key(analysis: &PhotoAnalysis) -> String {
    cached_analysis_payload_key(analysis).unwrap_or_else(|| compute_analysis_payload_key(analysis))
}

fn compute_analysis_payload_key(analysis: &PhotoAnalysis) -> String {
    payload_key(analysis, None)
}

fn payload_key(analysis: &PhotoAnalysis, bank_fold: Option<u64>) -> String {
    #[cfg(test)]
    ANALYSIS_PAYLOAD_WALKS.with(|count| count.set(count.get() + 1));
    let mut hasher = DefaultHasher::new();
    hasher.write(b"payload-owners50-v1\0");
    write!(&mut HashWriter(&mut hasher), "{:?}", analysis.context)
        .expect("hash writer cannot fail");
    hasher.write_u32(analysis.source_width);
    hasher.write_u32(analysis.source_height);
    hasher.write_u32(analysis.proxy_width);
    hasher.write_u32(analysis.proxy_height);
    hasher.write_u32(analysis.person_count);
    for slot in analysis.slot_faces() {
        hasher.write_i32(slot);
    }
    hash_opt_bytes(&mut hasher, analysis.face_mask_rgba.as_deref());
    if let (Some(bank), Some(fold)) = (&analysis.local_tone_bank, bank_fold) {
        hasher.write_u8(1);
        hasher.write_usize(bank.len());
        hasher.write_u64(fold);
    } else {
        hash_opt_bytes(&mut hasher, analysis.local_tone_bank.as_deref());
    }
    hash_opt_bytes(&mut hasher, analysis.hat_mask.as_deref());
    for slot in analysis.fine_masks.iter() {
        for coord in slot.as_ref().map_or([0; 4], |m| m.rect) {
            hasher.write_u32(coord);
        }
        hash_opt_bytes(&mut hasher, slot.as_ref().map(|m| m.data.as_slice()));
    }
    hasher.write_usize(analysis.retouch_patches.len());
    for patch in &analysis.retouch_patches {
        for coord in patch.source_rect {
            hasher.write_u32(coord);
        }
        mix_bytes(&mut hasher, &patch.rgba);
    }
    for preview in analysis.previews() {
        hash_opt_bytes(&mut hasher, preview.as_deref());
    }
    hash_flow_vec(&mut hasher, &analysis.face_flows);
    hash_flow_vec(&mut hasher, &analysis.face_smooth_flows);
    hash_flow_vec(&mut hasher, &analysis.body_slim_flows);
    hasher.write_usize(analysis.body_shaping_materials.len());
    for material in &analysis.body_shaping_materials {
        hasher.write_usize(material.pose_index);
        hash_f32_slice(&mut hasher, &material.source_bbox);
        hash_f32_slice(&mut hasher, &material.proxy_bbox);
        hasher.write_u8(u8::from(material.normal_condition.is_some()));
        if let Some(condition) = material.normal_condition {
            hasher.write_u8(condition);
        }
        hasher.write_u8(u8::from(material.base_fields.is_some()));
        if let Some(fields) = &material.base_fields {
            for field in fields { hash_body_field(&mut hasher, field); }
        }
        hasher.write_usize(material.feedback_scopes.len());
        for feedback in &material.feedback_scopes {
            hasher.write_usize(feedback.key.pose_indices.len());
            for &index in &feedback.key.pose_indices { hasher.write_usize(index); }
            mix_bytes(&mut hasher, &feedback.key.condition_codes);
            mix_bytes(&mut hasher, feedback.key.source_rgb_sha256.as_bytes());
            mix_bytes(&mut hasher, feedback.stage_rgb_sha256.as_bytes());
            hash_body_field(&mut hasher, &feedback.field);
        }
        hasher.write_u8(u8::from(material.local_mask.is_some()));
        if let Some(mask) = &material.local_mask {
            hasher.write_u32(mask.width);
            hasher.write_u32(mask.height);
            hasher.write_u32(mask.source_width);
            hasher.write_u32(mask.source_height);
            hash_f32_slice(&mut hasher, &mask.roi_origin);
            hash_f32_slice(&mut hasher, &mask.source_from_mask);
            mix_bytes(&mut hasher, &mask.encoded_labels);
        }
    }
    format!("{:016x}", hasher.finish())
}

/// Retains the exact immutable analysis handle as well as the public scoped readout.
/// No ticket registry: verification compares against this Session's existing owners.
pub struct RevisionWitness {
    pub snapshot: SessionRevisionSnapshot,
    analysis: Option<PhotoAnalysisHandle>,
    pub(crate) export_uses_analysis: bool,
}
impl Session {
    /// No source returns None without creating a GPU, worker, model or analysis.
    /// Capture after prepare; verify immediately before publication/encoding/commit.
    pub fn revision_snapshot(&self) -> Result<Option<SessionRevisionSnapshot>> {
        if self.doc.decoded.is_none() {
            return Ok(None);
        }
        let backend = self
            .engine
            .as_ref()
            .map(|e| e.revision_snapshot())
            .transpose()?
            .flatten();
        Ok(Some(SessionRevisionSnapshot {
            backend,
            sdk: self.sdk_owned_snapshot(),
        }))
    }
    fn sdk_owned_snapshot(&self) -> SdkOwnedSnapshot {
        SdkOwnedSnapshot {
            scope: "sdk-session-owned".into(),
            source_path: self.doc.path.clone(),
            source_stamp: self.doc.source_stamp,
            analysis_payload_key: self.doc.analysis_payload_key.clone(),
            retouch_revision: self.retouch_revision.load(Ordering::Acquire),
            manual_repair_revision: self.tools.repair.revision(),
            manual_liquify_revision: self.tools.liquify.revision(),
            retouch: self.retouch.published_snapshot(),
            #[cfg(feature = "wgpu-backend")]
            raw: self.sync.raw_owned.accepted_snapshot(),
            #[cfg(not(feature = "wgpu-backend"))]
            raw: None,
        }
    }
    pub fn capture_revision_witness(&self) -> Result<Option<RevisionWitness>> {
        Ok(self.revision_snapshot()?.map(|snapshot| RevisionWitness {
            snapshot,
            analysis: self.doc.analysis.clone(),
            export_uses_analysis: false,
        }))
    }
    pub fn verify_revision_witness(&self, witness: &RevisionWitness) -> Result<()> {
        self.verify_sdk_revision_witness(witness)?;
        anyhow::ensure!(
            self.revision_snapshot()?.as_ref() == Some(&witness.snapshot),
            "stale backend/source/SDK-owned revision witness"
        );
        Ok(())
    }
    /// Safe while BackendState/Inner/bridge are already held: reads SDK owners only.
    /// Backend must compare its captured native witness under its own existing lock.
    pub fn verify_sdk_revision_witness(&self, witness: &RevisionWitness) -> Result<()> {
        let same_analysis = match (&witness.analysis, &self.doc.analysis) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        anyhow::ensure!(
            same_analysis && self.sdk_owned_snapshot() == witness.snapshot.sdk,
            "stale SDK-owned revision witness"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "snapshot/warp_performance_tests.rs"]
mod warp_performance_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use pm_ai::{body_shaping_local_v1::LocalBodyShapingMask, body_shaping_materials::{BodyShapingPersonMaterial, ScopedBodyFeedback}, body_shaping_scene::SceneKey, body_shaping_v1::BodyShapingFlowField};

    pub(super) fn analysis() -> PhotoAnalysis {
        let fields = || std::array::from_fn(|condition| BodyShapingFlowField {
            width: 256, height: 256, condition: condition as i64,
            flow_from_source: [1.0, 0.0, 0.25, 0.0, 1.0, 0.25],
            source_from_flow: [1.0, 0.0, 0.0, 1.0],
            interleaved_xy: vec![0.12345679; 256 * 256 * 2],
        });
        PhotoAnalysis {
            context: Default::default(), source_width: 640, source_height: 480,
            proxy_width: 320, proxy_height: 240, person_count: 0,
            face_mask_rgba: None, local_tone_bank: None, hat_mask: None, fine_masks: Default::default(), retouch_patches: Vec::new(),
            slot_faces: [-1; 4], person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(), face_smooth_flows: Vec::new(), body_slim_flows: Vec::new(),
            body_shaping_materials: vec![BodyShapingPersonMaterial {
                pose_index: 0, source_bbox: [1.0, 2.0, 101.0, 202.0], proxy_bbox: [0.5, 1.0, 50.5, 101.0],
                normal_condition: None,
                base_fields: Some(fields()), feedback_scopes: vec![ScopedBodyFeedback {
                    key: SceneKey { pose_indices: vec![0], condition_codes: vec![2], source_rgb_sha256: "a".repeat(64) },
                    stage_rgb_sha256: "b".repeat(64), field: fields()[2].clone(),
                }],
                local_mask: Some(LocalBodyShapingMask {
                    width: 2, height: 3, source_width: 640, source_height: 480,
                    encoded_labels: vec![0, 10, 50, 60, 90, 100],
                    roi_origin: [1.0, 2.0], source_from_mask: [50.0, 66.66667],
                }),
            }],
        }
    }

    fn changed_key(original: &PhotoAnalysis, mutate: impl FnOnce(&mut PhotoAnalysis)) {
        let mut changed = original.clone();
        mutate(&mut changed);
        assert_ne!(analysis_payload_key(original), analysis_payload_key(&changed));
    }

    #[test]
    fn body_material_snapshot_hash_covers_all_conditions_components_and_matrices() {
        let original = analysis();
        assert_eq!(analysis_payload_key(&original), analysis_payload_key(&original.clone()));
        for feedback in [false, true] {
            for condition in 0..if feedback { 1 } else { 3 } {
                let change_field = |mutate: &dyn Fn(&mut BodyShapingFlowField)| {
                    changed_key(&original, |analysis| {
                        let material = &mut analysis.body_shaping_materials[0];
                        let field = if feedback { &mut material.feedback_scopes[0].field }
                            else { &mut material.base_fields.as_mut().unwrap()[condition] };
                        mutate(field);
                    });
                };
                for index in [0, 1, 256 * 256 * 2 - 2, 256 * 256 * 2 - 1] {
                    change_field(&|field| field.interleaved_xy[index] += 0.00001);
                }
                for index in 0..6 {
                    change_field(&|field| field.flow_from_source[index] += 0.125);
                }
                for index in 0..4 {
                    change_field(&|field| field.source_from_flow[index] += 0.125);
                }
                change_field(&|field| field.condition += 1);
                change_field(&|field| field.width += 1);
                change_field(&|field| field.height += 1);
            }
        }
    }

    #[test]
    fn ordinary_body_condition_snapshot_hash_distinguishes_absent_zero_and_one() {
        let mut original = analysis();
        for condition in [None, Some(0), Some(1)] {
            original.body_shaping_materials[0].normal_condition = condition;
            for other in [None, Some(0), Some(1)] {
                if other != condition {
                    changed_key(&original, |a| a.body_shaping_materials[0].normal_condition = other);
                }
            }
        }
    }

    #[test]
    fn body_material_snapshot_hash_covers_source_geometry_labels_and_optional_states() {
        let original = analysis();
        changed_key(&original, |a| a.body_shaping_materials.clear());
        changed_key(&original, |a| a.body_shaping_materials[0].pose_index += 1);
        changed_key(&original, |a| a.body_shaping_materials[0].base_fields = None);
        changed_key(&original, |a| a.body_shaping_materials[0].feedback_scopes.clear());
        changed_key(&original, |a| a.body_shaping_materials[0].feedback_scopes[0].key.pose_indices[0] = 1);
        changed_key(&original, |a| a.body_shaping_materials[0].feedback_scopes[0].key.pose_indices.push(1));
        changed_key(&original, |a| a.body_shaping_materials[0].feedback_scopes[0].key.condition_codes[0] = 0);
        changed_key(&original, |a| a.body_shaping_materials[0].feedback_scopes[0].key.condition_codes.clear());
        changed_key(&original, |a| a.body_shaping_materials[0].feedback_scopes[0].key.source_rgb_sha256 = "c".repeat(64));
        changed_key(&original, |a| a.body_shaping_materials[0].feedback_scopes[0].stage_rgb_sha256 = "c".repeat(64));
        changed_key(&original, |a| a.body_shaping_materials[0].local_mask = None);
        for index in 0..4 {
            changed_key(&original, |a| a.body_shaping_materials[0].source_bbox[index] += 1.0);
            changed_key(&original, |a| a.body_shaping_materials[0].proxy_bbox[index] += 1.0);
        }
        let change_mask = |mutate: &dyn Fn(&mut LocalBodyShapingMask)| {
            changed_key(&original, |a| mutate(a.body_shaping_materials[0].local_mask.as_mut().unwrap()));
        };
        for index in 0..6 {
            change_mask(&|mask| mask.encoded_labels[index] = (mask.encoded_labels[index] + 10) % 110);
        }
        for axis in 0..2 {
            change_mask(&|mask| mask.roi_origin[axis] += 1.0);
            change_mask(&|mask| mask.source_from_mask[axis] += 1.0);
        }
        change_mask(&|mask| mask.width += 1);
        change_mask(&|mask| mask.height += 1);
        change_mask(&|mask| mask.source_width += 1);
        change_mask(&|mask| mask.source_height += 1);
    }
}
