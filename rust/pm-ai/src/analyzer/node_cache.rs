//! Node-level analysis result cache with per-node model/input content keys.
//!
//! Each DAG port depends strictly on:
//! - source/proxy content identity + proxy dimensions
//! - execution device, device generation, ORT runtime fingerprint, and EP policy of ONLY its own models
//! - active model `FileStamp` digests (graph + declared external weights) of ONLY its own models
//! - exact IEEE-754 / byte digests of its direct upstream ports
//!
//! Unrelated model changes or single-branch invalidations leave unaffected nodes cached in RAM
//! and (for compact verified ports) in the optional persistent blob store.

use crate::{
    analysis_models::AnalysisModelKind,
    body_condition_v1::BodyConditionPrediction,
    body_parser,
    body_shaping_materials::BodyShapingPersonMaterial,
    face_flow::FaceFlowField,
    model_paths::ModelCatalogSnapshot,
    portrait_trace as trace,
    person_detector::{DetectionSource, PersonBox, MAX_DETECTIONS},
    pose::PoseInstance,
    Face, FaceRegions,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    collections::{HashMap, VecDeque},
    io::{Cursor, Read, Write},
    path::Path,
    sync::{Arc, Mutex},
};

const NODE_KEY_MAGIC: &[u8] = b"pm-analysis-node-key-v3-area-rgb8\0";
const NODE_BLOB_MAGIC: &[u8] = b"PMANOD01";
const MAX_NODE_BLOB_BYTES: usize = 256 * 1024 * 1024;
const MAX_FACES: usize = 256;
const MAX_POSES: usize = 256;

thread_local! {
    static NODE_FELL_BACK: Cell<bool> = const { Cell::new(false) };
}

/// Mark that the currently executing analysis node on this thread experienced a transient
/// EP fallback or optional model failure and must not publish into the node cache.
pub fn mark_current_node_fallback() {
    NODE_FELL_BACK.set(true);
}

pub(crate) struct NodeFallbackGuard {
    prev: bool,
}

impl NodeFallbackGuard {
    pub(crate) fn enter() -> Self {
        Self {
            prev: NODE_FELL_BACK.replace(false),
        }
    }

    pub(crate) fn fell_back(&self) -> bool {
        NODE_FELL_BACK.get()
    }
}

impl Drop for NodeFallbackGuard {
    fn drop(&mut self) {
        let cur = NODE_FELL_BACK.get();
        NODE_FELL_BACK.set(self.prev || cur);
    }
}

/// Optional content-addressed persistent storage backing node-level artifacts across restarts.
pub trait AnalysisNodeBlobStore: Send + Sync {
    fn read_blob(&self, blob_key: &str) -> Option<Vec<u8>>;
    fn write_blob(&self, blob_key: &str, payload: &[u8]);
}

/// Per-request identity & storage contract bound to an `AnalysisNodeCache` lookup.
#[derive(Clone)]
pub struct AnalysisNodeCacheContext {
    pub source_identity: [u8; 32],
    pub device_identity: String,
    pub device_generation: u64,
    pub runtime_fingerprint: String,
    pub cpu_only: bool,
    pub refresh_generation: u64,
    pub allow_read: bool,
    pub allow_write: bool,
    pub blob_store: Option<Arc<dyn AnalysisNodeBlobStore>>,
}

#[derive(Clone)]
pub(crate) enum NodePayload {
    Faces(Vec<Face>),
    PersonBoxes(Vec<PersonBox>),
    Subjects(super::subjects::Subjects),
    People(Vec<Face>, Vec<PoseInstance>),
    Poses(Vec<PoseInstance>),
    Bank {
        pixels: Option<Vec<u8>>,
        hat_mask: Option<Vec<u8>>,
        fine_masks: body_parser::FineMaskSlots,
        slots: [i32; 4],
    },
    Conditions(Vec<Option<BodyConditionPrediction>>),
    Flows(Vec<Option<FaceFlowField>>),
    Materials(Vec<BodyShapingPersonMaterial>),
}

impl NodePayload {
    fn resident_bytes(&self) -> u64 {
        let face_bytes = |faces: &[Face]| {
            faces.len() * 2048 + faces.iter().filter_map(|f| f.visibility_142.as_ref())
                .map(|v| v.capacity() * std::mem::size_of::<f32>()).sum::<usize>()
        };
        match self {
            Self::Subjects(v) => (face_bytes(&v.faces) + v.bodies.len() * 64 + 128) as u64,
            Self::People(f, p) => (face_bytes(f) + p.len() * 512 + 64) as u64,
            Self::Faces(faces) => face_bytes(faces).max(256) as u64,
            Self::PersonBoxes(boxes) => std::mem::size_of_val(boxes.as_slice()).max(64) as u64,
            Self::Poses(poses) => (poses.len() * 512).max(256) as u64,
            Self::Bank {
                pixels, hat_mask, fine_masks, ..
            } => {
                pixels.as_ref().map_or(0, |p| p.len() as u64)
                    + hat_mask.as_ref().map_or(0, |h| h.len() as u64)
                    + fine_masks.iter().flatten().map(|m| m.data.len() as u64).sum::<u64>()
                    + 64
            }
            Self::Conditions(conds) => (conds.len() * 16).max(64) as u64,
            Self::Flows(flows) => flows
                .iter()
                .flatten()
                .map(|f| ((f.primary_xy.len() + f.subtle_xy.len()) * 4 + 128) as u64)
                .sum::<u64>()
                .max(64),
            Self::Materials(mats) => mats
                .iter()
                .map(|m| {
                    let base = m.base_fields.as_ref().map_or(0, |fs| {
                        fs.iter().map(|f| f.interleaved_xy.len() * 4).sum::<usize>()
                    });
                    let fb: usize = m
                        .feedback_scopes
                        .iter()
                        .map(|s| s.field.interleaved_xy.len() * 4 + 128)
                        .sum();
                    let local = m.local_mask.as_ref().map_or(0, |l| l.encoded_labels.len());
                    (base + fb + local + 256) as u64
                })
                .sum::<u64>()
                .max(64),
        }
    }
}

#[derive(Default)]
struct NodeLru {
    entries: HashMap<[u8; 32], (NodePayload, u64)>,
    order: VecDeque<[u8; 32]>,
    used_bytes: u64,
}

impl NodeLru {
    fn touch(&mut self, key: [u8; 32]) {
        if let Some(pos) = self.order.iter().position(|k| *k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<NodePayload> {
        let payload = self.entries.get(key)?.0.clone();
        self.touch(*key);
        Some(payload)
    }

    fn insert(&mut self, key: [u8; 32], payload: NodePayload, max_bytes: u64) {
        let bytes = payload.resident_bytes();
        if bytes > max_bytes {
            return;
        }
        if let Some((_, old_bytes)) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            self.order.retain(|k| *k != key);
        }
        while self.used_bytes.saturating_add(bytes) > max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, old_bytes)) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            }
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(key, (payload, bytes));
        self.order.push_back(key);
    }
}

/// Process-shared bounded RAM LRU + optional persistent blob store for analysis DAG ports.
pub struct AnalysisNodeCache {
    max_bytes: u64,
    lru: Mutex<NodeLru>,
}

impl AnalysisNodeCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes: max_bytes.max(16 * 1024 * 1024),
            lru: Mutex::new(NodeLru::default()),
        }
    }

    pub(crate) fn compute_key(
        port: &'static str,
        producer_version: &'static str,
        models: &[AnalysisModelKind],
        upstream_digests: &[[u8; 32]],
        proxy_dims: (u32, u32),
        catalog: &ModelCatalogSnapshot,
        models_dir: &Path,
        ctx: &AnalysisNodeCacheContext,
    ) -> Option<[u8; 32]> {
        let mut h = Sha256::new();
        h.update(NODE_KEY_MAGIC);
        h.update(port.as_bytes());
        h.update([0]);
        h.update(producer_version.as_bytes());
        h.update([0]);
        h.update(ctx.source_identity);
        h.update(proxy_dims.0.to_le_bytes());
        h.update(proxy_dims.1.to_le_bytes());
        h.update(ctx.device_identity.as_bytes());
        h.update([0]);
        h.update(ctx.device_generation.to_le_bytes());
        h.update(ctx.runtime_fingerprint.as_bytes());
        h.update([0]);
        h.update([u8::from(ctx.cpu_only)]);
        h.update(ctx.refresh_generation.to_le_bytes());
        h.update((models.len() as u32).to_le_bytes());
        for &kind in models {
            h.update(kind.id().as_bytes());
            h.update([0]);
            if let Some(binding) = catalog.binding(kind) {
                if let Some(record) = &binding.record {
                    let installed = binding.installed_path(models_dir).ok()?;
                    if let Some(path) = installed {
                        let stamp = pm_cache::FileStamp::from_path(&path).ok()?;
                        h.update([1u8]);
                        h.update(stamp.digest());
                        h.update((record.artifact.external_data.len() as u32).to_le_bytes());
                        for ext_name in record.artifact.external_data.keys() {
                            let ext_stamp =
                                pm_cache::FileStamp::from_path(&path.with_file_name(ext_name))
                                    .ok()?;
                            h.update((ext_name.len() as u64).to_le_bytes());
                            h.update(ext_name.as_bytes());
                            h.update(ext_stamp.digest());
                        }
                        h.update(catalog.analysis_binding_digest(kind)?);
                        let policy = kind.cuda_policy();
                        let ep_policy = format!(
                            "{:?}:{}:{}:{}:{}",
                            kind.providers(ctx.cpu_only),
                            policy.conv_algo_label(),
                            policy.conv_max_workspace,
                            policy.tf32_label(),
                            kind.intra_threads("cpu"),
                        );
                        h.update(ep_policy.as_bytes());
                        h.update([0]);
                    } else if binding.entry.required || kind.strict() {
                        return None;
                    } else {
                        h.update([0u8]);
                    }
                } else {
                    // Unpinned / development-only model: never cache across runs.
                    return None;
                }
            } else {
                h.update([0u8]);
            }
        }
        h.update((upstream_digests.len() as u32).to_le_bytes());
        for digest in upstream_digests {
            h.update(digest);
        }
        Some(h.finalize().into())
    }

    pub(crate) fn get(
        &self,
        port: &'static str,
        key: [u8; 32],
        proxy_dims: (u32, u32),
        ctx: &AnalysisNodeCacheContext,
    ) -> Option<NodePayload> {
        if !ctx.allow_read {
            return None;
        }
        if let Some(hit) = self
            .lru
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
        {
            trace::event("analysis_node_cache", || {
                json!({"port": port, "key": trace::hex(key), "hit": true, "source": "ram"})
            });
            return Some(hit);
        }
        if let Some(store) = &ctx.blob_store {
            let blob_key = format!("pmanode1-{}", trace::hex(key));
            if let Some(bytes) = store.read_blob(&blob_key) {
                if let Some(decoded) = decode_node_blob(&bytes, port, proxy_dims) {
                    self.lru.lock().unwrap_or_else(|p| p.into_inner()).insert(
                        key,
                        decoded.clone(),
                        self.max_bytes,
                    );
                    trace::event("analysis_node_cache", || {
                        json!({"port": port, "key": trace::hex(key), "hit": true, "source": "disk"})
                    });
                    return Some(decoded);
                }
            }
        }
        None
    }

    pub(crate) fn put(
        &self,
        port: &'static str,
        key: [u8; 32],
        payload: NodePayload,
        proxy_dims: (u32, u32),
        ctx: &AnalysisNodeCacheContext,
    ) {
        if !ctx.allow_write {
            return;
        }
        if let Some(store) = &ctx.blob_store {
            if let Some(encoded) = encode_node_blob(port, &payload, proxy_dims) {
                let blob_key = format!("pmanode1-{}", trace::hex(key));
                store.write_blob(&blob_key, &encoded);
            }
        }
        self.lru
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key, payload, self.max_bytes);
        trace::event("analysis_node_cache", || {
            json!({"port": port, "key": trace::hex(key), "hit": false, "source": "compute"})
        });
    }
}

// --- Exact IEEE-754 / byte upstream digests ---

fn hash_f32(h: &mut Sha256, v: f32) {
    h.update(v.to_bits().to_le_bytes());
}

fn hash_face(h: &mut Sha256, face: &Face) {
    for v in face.bbox {
        hash_f32(h, v);
    }
    hash_f32(h, face.score);
    for kp in face.kps {
        hash_f32(h, kp[0]);
        hash_f32(h, kp[1]);
    }
    h.update((face.landmarks.len() as u32).to_le_bytes());
    for pt in &face.landmarks {
        hash_f32(h, pt[0]);
        hash_f32(h, pt[1]);
    }
    match &face.landmarks_194 {
        None => h.update([0u8]),
        Some(pts) => {
            h.update([1u8]);
            h.update((pts.len() as u32).to_le_bytes());
            for pt in pts {
                hash_f32(h, pt[0]);
                hash_f32(h, pt[1]);
            }
        }
    }
    h.update([u8::from(face.visibility_142.is_some())]);
    if let Some(scores) = &face.visibility_142 {
        h.update((scores.len() as u32).to_le_bytes());
        for &score in scores {
            hash_f32(h, score);
        }
    }
    match face.pose_euler {
        None => h.update([0u8]),
        Some(e) => {
            h.update([1u8]);
            for v in e {
                hash_f32(h, v);
            }
        }
    }
    for v in face.skin_tone {
        hash_f32(h, v);
    }
    match face.regions {
        None => h.update([0u8]),
        Some(r) => {
            h.update([1u8]);
            for v in r.eye_l {
                hash_f32(h, v);
            }
            for v in r.eye_r {
                hash_f32(h, v);
            }
            for v in r.mouth {
                hash_f32(h, v);
            }
        }
    }
    match face.person_id {
        None => h.update([0u8]),
        Some(id) => h.update([1u8, id]),
    }
}

fn hash_pose(h: &mut Sha256, pose: &PoseInstance) {
    h.update([pose.person_id]);
    for v in pose.bbox {
        hash_f32(h, v);
    }
    hash_f32(h, pose.score);
    for kp in pose.keypoints {
        hash_f32(h, kp[0]);
        hash_f32(h, kp[1]);
        hash_f32(h, kp[2]);
    }
    match pose.face_index {
        None => h.update([0u8]),
        Some(i) => {
            h.update([1u8]);
            h.update((i as u32).to_le_bytes());
        }
    }
    hash_f32(h, pose.reliability);
}

pub(crate) fn digest_faces(faces: &[Face]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"port:faces\0");
    h.update((faces.len() as u32).to_le_bytes());
    for face in faces {
        hash_face(&mut h, face);
    }
    h.finalize().into()
}

pub(crate) fn digest_people(faces: &[Face], poses: &[PoseInstance]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"port:people\0");
    h.update((faces.len() as u32).to_le_bytes());
    for face in faces {
        hash_face(&mut h, face);
    }
    h.update((poses.len() as u32).to_le_bytes());
    for pose in poses {
        hash_pose(&mut h, pose);
    }
    h.finalize().into()
}

pub(crate) fn digest_bank(pixels: Option<&[u8]>, slots: [i32; 4]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"port:bank\0");
    for s in slots {
        h.update(s.to_le_bytes());
    }
    match pixels {
        None => h.update([0u8]),
        Some(px) => {
            h.update([1u8]);
            h.update((px.len() as u64).to_le_bytes());
            h.update(px);
        }
    }
    h.finalize().into()
}

pub(crate) fn digest_conditions(conditions: &[Option<BodyConditionPrediction>]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"port:conditions\0");
    h.update((conditions.len() as u32).to_le_bytes());
    for c in conditions {
        match c {
            None => h.update([0u8]),
            Some(pred) => h.update([1u8, pred.raw_class()]),
        }
    }
    h.finalize().into()
}

// --- Exact, Zstd+SHA256 verified binary blob codec for persistent node payloads ---

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn read_u8(r: &mut impl Read) -> Option<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).ok()?;
    Some(b[0])
}
fn read_u32(r: &mut impl Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}
fn read_i32(r: &mut impl Read) -> Option<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(i32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}
fn read_f32(r: &mut impl Read) -> Option<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    let v = f32::from_bits(u32::from_le_bytes(b));
    v.is_finite().then_some(v)
}

fn encode_faces(out: &mut Vec<u8>, faces: &[Face]) -> Option<()> {
    write_u32(out, faces.len() as u32);
    for f in faces {
        if !f.valid_visibility_142() {
            return None;
        }
        for v in f.bbox {
            write_f32(out, v);
        }
        write_f32(out, f.score);
        for kp in f.kps {
            write_f32(out, kp[0]);
            write_f32(out, kp[1]);
        }
        write_u32(out, f.landmarks.len() as u32);
        for pt in &f.landmarks {
            write_f32(out, pt[0]);
            write_f32(out, pt[1]);
        }
        match &f.landmarks_194 {
            None => out.push(0),
            Some(pts) => {
                // Legacy tags 0/1 have no visibility payload. Tag 2 appends 142 scores.
                out.push(if f.visibility_142.is_some() { 2 } else { 1 });
                write_u32(out, pts.len() as u32);
                for pt in pts {
                    write_f32(out, pt[0]);
                    write_f32(out, pt[1]);
                }
            }
        }
        if let Some(scores) = &f.visibility_142 {
            for &score in scores {
                write_f32(out, score);
            }
        }
        match f.pose_euler {
            None => out.push(0),
            Some(e) => {
                out.push(1);
                for v in e {
                    write_f32(out, v);
                }
            }
        }
        for v in f.skin_tone {
            write_f32(out, v);
        }
        match f.regions {
            None => out.push(0),
            Some(r) => {
                out.push(1);
                for v in r.eye_l {
                    write_f32(out, v);
                }
                for v in r.eye_r {
                    write_f32(out, v);
                }
                for v in r.mouth {
                    write_f32(out, v);
                }
            }
        }
        match f.person_id {
            None => out.push(0),
            Some(id) => {
                out.push(1);
                out.push(id);
            }
        }
    }
    Some(())
}

fn decode_faces(r: &mut impl Read) -> Option<Vec<Face>> {
    let count = read_u32(r)? as usize;
    if count > MAX_FACES {
        return None;
    }
    let mut faces = Vec::with_capacity(count);
    for _ in 0..count {
        let bbox = [read_f32(r)?, read_f32(r)?, read_f32(r)?, read_f32(r)?];
        let score = read_f32(r)?;
        let mut kps = [[0.0f32; 2]; 5];
        for kp in &mut kps {
            kp[0] = read_f32(r)?;
            kp[1] = read_f32(r)?;
        }
        let lm_len = read_u32(r)? as usize;
        if lm_len > 512 {
            return None;
        }
        let mut landmarks = Vec::with_capacity(lm_len);
        for _ in 0..lm_len {
            landmarks.push([read_f32(r)?, read_f32(r)?]);
        }
        let cranial_tag = read_u8(r)?;
        let landmarks_194 = match cranial_tag {
            0 => None,
            1 | 2 => {
                let len = read_u32(r)? as usize;
                if len > 512 {
                    return None;
                }
                let mut pts = Vec::with_capacity(len);
                for _ in 0..len {
                    pts.push([read_f32(r)?, read_f32(r)?]);
                }
                Some(pts)
            }
            _ => return None,
        };
        let visibility_142 = if cranial_tag == 2 {
            Some((0..crate::anatomy::lm194::BASE_142)
                .map(|_| read_f32(r))
                .collect::<Option<Vec<_>>>()?)
        } else {
            None
        };
        let pose_euler = match read_u8(r)? {
            0 => None,
            1 => Some([read_f32(r)?, read_f32(r)?, read_f32(r)?]),
            _ => return None,
        };
        let skin_tone = [read_f32(r)?, read_f32(r)?, read_f32(r)?];
        let regions = match read_u8(r)? {
            0 => None,
            1 => Some(FaceRegions {
                eye_l: [read_f32(r)?, read_f32(r)?, read_f32(r)?],
                eye_r: [read_f32(r)?, read_f32(r)?, read_f32(r)?],
                mouth: [read_f32(r)?, read_f32(r)?, read_f32(r)?, read_f32(r)?],
            }),
            _ => return None,
        };
        let person_id = match read_u8(r)? {
            0 => None,
            1 => Some(read_u8(r)?),
            _ => return None,
        };
        let face = Face {
            bbox,
            score,
            kps,
            landmarks,
            landmarks_194,
            visibility_142,
            pose_euler,
            skin_tone,
            regions,
            person_id,
            instance_id: None,
        };
        if !face.valid_visibility_142() {
            return None;
        }
        faces.push(face);
    }
    Some(faces)
}

fn encode_person_boxes(out: &mut Vec<u8>, boxes: &[PersonBox]) {
    write_u32(out, boxes.len() as u32);
    for p in boxes {
        out.push(p.source as u8);
        for v in p.bbox { write_f32(out, v); }
        write_f32(out, p.score);
    }
}

pub(crate) fn digest_person_boxes(boxes: &[PersonBox]) -> [u8; 32] {
    let mut bytes = Vec::new();
    encode_person_boxes(&mut bytes, boxes);
    Sha256::digest(bytes).into()
}

fn decode_person_boxes(r: &mut impl Read, dims: (u32, u32)) -> Option<Vec<PersonBox>> {
    let count = read_u32(r)? as usize;
    if count > MAX_DETECTIONS { return None; }
    let mut boxes = Vec::with_capacity(count);
    for _ in 0..count {
        let source = match read_u8(r)? {
            0 => DetectionSource::Detector,
            1 => DetectionSource::FaceSynthesis,
            2 => DetectionSource::SemanticRescue,
            _ => return None,
        };
        let bbox = [read_f32(r)?, read_f32(r)?, read_f32(r)?, read_f32(r)?];
        let score = read_f32(r)?;
        let [l, t, x, y] = bbox;
        if l < 0.0 || t < 0.0 || x > dims.0 as f32 || y > dims.1 as f32
            || x - l < 2.0 || y - t < 2.0 || !(0.0..=1.0).contains(&score) {
            return None;
        }
        boxes.push(PersonBox { bbox, score, source });
    }
    Some(boxes)
}

fn encode_poses(out: &mut Vec<u8>, poses: &[PoseInstance]) {
    write_u32(out, poses.len() as u32);
    for p in poses {
        out.push(p.person_id);
        for v in p.bbox {
            write_f32(out, v);
        }
        write_f32(out, p.score);
        for kp in p.keypoints {
            write_f32(out, kp[0]);
            write_f32(out, kp[1]);
            write_f32(out, kp[2]);
        }
        match p.face_index {
            None => out.push(0),
            Some(i) => {
                out.push(1);
                write_u32(out, i as u32);
            }
        }
        write_f32(out, p.reliability);
    }
}

fn decode_poses(r: &mut impl Read) -> Option<Vec<PoseInstance>> {
    let count = read_u32(r)? as usize;
    if count > MAX_POSES {
        return None;
    }
    let mut poses = Vec::with_capacity(count);
    for _ in 0..count {
        let person_id = read_u8(r)?;
        let bbox = [read_f32(r)?, read_f32(r)?, read_f32(r)?, read_f32(r)?];
        let score = read_f32(r)?;
        let mut keypoints = [[0.0f32; 3]; 17];
        for kp in &mut keypoints {
            kp[0] = read_f32(r)?;
            kp[1] = read_f32(r)?;
            kp[2] = read_f32(r)?;
        }
        let face_index = match read_u8(r)? {
            0 => None,
            1 => Some(read_u32(r)? as usize),
            _ => return None,
        };
        let reliability = read_f32(r)?;
        poses.push(PoseInstance {
            person_id,
            instance_id: None,
            bbox,
            score,
            keypoints,
            face_index,
            reliability,
        });
    }
    Some(poses)
}

fn encode_node_blob(port: &'static str, payload: &NodePayload, proxy_dims: (u32, u32)) -> Option<Vec<u8>> {
    let mut raw = Vec::new();
    match payload {
        NodePayload::Subjects(v) => {
            raw.push(6);
            raw.push(u8::from(v.group));
            encode_faces(&mut raw, &v.faces)?;
            encode_person_boxes(&mut raw, &v.bodies);
            encode_person_boxes(&mut raw, &v.garments);
        }
        NodePayload::People(f, p) => {
            raw.push(7);
            encode_faces(&mut raw, f)?;
            encode_poses(&mut raw, p);
        }
        NodePayload::Faces(faces) => {
            raw.push(1u8);
            encode_faces(&mut raw, faces)?;
        }
        NodePayload::PersonBoxes(boxes) => {
            raw.push(5u8);
            encode_person_boxes(&mut raw, boxes);
        }
        NodePayload::Poses(poses) => {
            raw.push(2u8);
            encode_poses(&mut raw, poses);
        }
        NodePayload::Bank {
            pixels,
            hat_mask,
            fine_masks,
            slots,
        } => {
            raw.push(9u8); // bank v9 includes fine ROI masks
            for s in slots {
                write_i32(&mut raw, *s);
            }
            match pixels {
                None => raw.push(0),
                Some(px) => {
                    raw.push(1);
                    write_u64(&mut raw, px.len() as u64);
                    raw.extend_from_slice(px);
                }
            }
            match hat_mask {
                None => raw.push(0),
                Some(hm) => {
                    raw.push(1);
                    write_u64(&mut raw, hm.len() as u64);
                    raw.extend_from_slice(hm);
                }
            }
            crate::analysis_cache::write_fine_masks(&mut raw, fine_masks, proxy_dims).ok()?;
        }
        NodePayload::Conditions(conds) => {
            raw.push(4u8);
            write_u32(&mut raw, conds.len() as u32);
            for c in conds {
                match c {
                    None => raw.push(0),
                    Some(pred) => {
                        raw.push(1);
                        raw.push(pred.raw_class());
                    }
                }
            }
        }
        // Flows and Materials are cached losslessly in process-wide RAM LRU.
        NodePayload::Flows(_) | NodePayload::Materials(_) => return None,
    }
    if raw.len() > MAX_NODE_BLOB_BYTES {
        return None;
    }
    let compressed = zstd::bulk::compress(&raw, 1).ok()?;
    let sha: [u8; 32] = Sha256::digest(&raw).into();
    let mut out = Vec::with_capacity(8 + 2 + port.len() + 8 + 8 + 32 + compressed.len());
    out.write_all(NODE_BLOB_MAGIC).ok()?;
    out.write_all(&(port.len() as u16).to_le_bytes()).ok()?;
    out.write_all(port.as_bytes()).ok()?;
    out.write_all(&(raw.len() as u64).to_le_bytes()).ok()?;
    out.write_all(&(compressed.len() as u64).to_le_bytes()).ok()?;
    out.write_all(&sha).ok()?;
    out.write_all(&compressed).ok()?;
    Some(out)
}

fn decode_node_blob(
    bytes: &[u8],
    expected_port: &'static str,
    proxy_dims: (u32, u32),
) -> Option<NodePayload> {
    let mut r = Cursor::new(bytes);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).ok()?;
    if magic != NODE_BLOB_MAGIC {
        return None;
    }
    let mut port_len_b = [0u8; 2];
    r.read_exact(&mut port_len_b).ok()?;
    let port_len = u16::from_le_bytes(port_len_b) as usize;
    if port_len != expected_port.len() {
        return None;
    }
    let mut port_buf = vec![0u8; port_len];
    r.read_exact(&mut port_buf).ok()?;
    if port_buf.as_slice() != expected_port.as_bytes() {
        return None;
    }
    let raw_len = read_u64(&mut r)? as usize;
    let comp_len = read_u64(&mut r)? as usize;
    if raw_len == 0 || raw_len > MAX_NODE_BLOB_BYTES || comp_len > MAX_NODE_BLOB_BYTES + 4096 {
        return None;
    }
    let mut expected_sha = [0u8; 32];
    r.read_exact(&mut expected_sha).ok()?;
    let mut comp = Vec::new();
    comp.try_reserve_exact(comp_len).ok()?;
    comp.resize(comp_len, 0);
    r.read_exact(&mut comp).ok()?;
    let mut trailing = [0u8; 1];
    if r.read(&mut trailing).ok()? != 0 {
        return None;
    }
    let raw = zstd::bulk::decompress(&comp, raw_len).ok()?;
    if raw.len() != raw_len {
        return None;
    }
    let actual_sha: [u8; 32] = Sha256::digest(&raw).into();
    if actual_sha != expected_sha {
        return None;
    }
    let mut cur = Cursor::new(&raw);
    let tag = read_u8(&mut cur)?;
    let payload = match tag {
        6 => {
            let group = match read_u8(&mut cur)? { 0 => false, 1 => true, _ => return None };
            let faces = decode_faces(&mut cur)?;
            let bodies = decode_person_boxes(&mut cur, proxy_dims)?;
            let garments = decode_person_boxes(&mut cur, proxy_dims)?;
            if bodies.len() != garments.len() || bodies.len() > crate::pose::MAX_PERSONS { return None; }
            NodePayload::Subjects(super::subjects::Subjects {group, faces, bodies, garments})
        }
        7 => NodePayload::People(decode_faces(&mut cur)?, decode_poses(&mut cur)?),
        1 => NodePayload::Faces(decode_faces(&mut cur)?),
        2 => NodePayload::Poses(decode_poses(&mut cur)?),
        5 => NodePayload::PersonBoxes(decode_person_boxes(&mut cur, proxy_dims)?),
        9 => {
            let slots = [
                read_i32(&mut cur)?,
                read_i32(&mut cur)?,
                read_i32(&mut cur)?,
                read_i32(&mut cur)?,
            ];
            let pixels = match read_u8(&mut cur)? {
                0 => None,
                1 => {
                    let expected = (proxy_dims.0 as usize)
                        .checked_mul(proxy_dims.1 as usize)?
                        .checked_mul(body_parser::LOCAL_TONE_CHANNELS)?;
                    let len = read_u64(&mut cur)? as usize;
                    if len != expected {
                        return None;
                    }
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(len).ok()?;
                    buf.resize(len, 0);
                    cur.read_exact(&mut buf).ok()?;
                    Some(buf)
                }
                _ => return None,
            };
            let hat_mask = match read_u8(&mut cur)? {
                0 => None,
                1 => {
                    let expected = (proxy_dims.0 as usize).checked_mul(proxy_dims.1 as usize)?;
                    let len = read_u64(&mut cur)? as usize;
                    if len != expected {
                        return None;
                    }
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(len).ok()?;
                    buf.resize(len, 0);
                    cur.read_exact(&mut buf).ok()?;
                    Some(buf)
                }
                _ => return None,
            };
            NodePayload::Bank {
                pixels,
                hat_mask,
                fine_masks: crate::analysis_cache::read_fine_masks(&mut cur, proxy_dims)?,
                slots,
            }
        }
        4 => {
            let count = read_u32(&mut cur)? as usize;
            if count > MAX_FACES {
                return None;
            }
            let mut conds = Vec::with_capacity(count);
            for _ in 0..count {
                match read_u8(&mut cur)? {
                    0 => conds.push(None),
                    1 => {
                        let raw_class = read_u8(&mut cur)?;
                        let logits = match raw_class {
                            0 => [1.0f32, 0.0f32],
                            1 => [0.0f32, 1.0f32],
                            _ => return None,
                        };
                        conds.push(Some(
                            BodyConditionPrediction::from_logits(&[1, 2], &logits).ok()?,
                        ));
                    }
                    _ => return None,
                }
            }
            NodePayload::Conditions(conds)
        }
        _ => return None,
    };
    let mut tail = [0u8; 1];
    if cur.read(&mut tail).ok()? != 0 {
        return None;
    }
    Some(payload)
}
