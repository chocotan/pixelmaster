//! The request cache can reuse an entire native crop. The aligned-input
//! cache may reuse only model results: different crops and protection masks
//! can produce the same four input planes after resampling.
use super::{alignment::Alignment, Points194, POU_ZONE_COUNT};
use anyhow::{ensure, Context as _, Result};
use pm_ai::{portrait_trace, wrinkles_323};
use pm_cache::SmallLru;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

const TEMPLATE_SHA: &str = "a3e2cb86380cf5050eac56c0430296f97be033de3f00fbbc8f53d92ee386cd06";
const SHARED_CACHE_CAP: usize = 4;

pub(super) struct Prediction {
    /// Anatomical ownership × neural envelope × organ protection.
    pub zone_masks_q16: [Vec<u16>; POU_ZONE_COUNT],
    /// Native RGB units, interleaved in the aligned 1024 grid.
    pub residual: Vec<f32>,
}

pub(super) struct FaceRun {
    pub prediction: Arc<Prediction>,
    pub roi_src: Arc<Vec<u8>>,
    pub skin_gate: Vec<f32>,
    pub eye_512: Vec<f32>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct FaceKey {
    model: [u8; 32],
    full: (u32, u32),
    rect: [u32; 4],
    transform: [u64; 5],
    landmarks: [u8; 32],
}

#[derive(PartialEq, Eq)]
enum Key {
    Request(FaceKey, u64, usize),
    Model(FaceKey, [u8; 32]),
}

#[derive(Clone)]
enum Entry {
    Request(Arc<FaceRun>),
    Model(Arc<Prediction>),
}

// Keep the original shared limit across both kinds of entries. Heavy drops
// and model inference always happen after releasing the cache lock.
static SHARED_RUNS: LazyLock<Mutex<SmallLru<Key, Entry>>> =
    LazyLock::new(|| Mutex::new(SmallLru::new(SHARED_CACHE_CAP)));

pub(crate) fn clear_shared_cache() {
    let removed = SHARED_RUNS.lock().ok().map(|mut cache| cache.clear());
    drop(removed);
}

fn lookup(key: &Key) -> Option<Entry> {
    SHARED_RUNS.lock().ok()?.get(key).cloned()
}

fn store(key: Key, value: Entry) {
    let removed = SHARED_RUNS
        .lock()
        .ok()
        .and_then(|mut cache| cache.insert(key, value));
    drop(removed);
}

impl FaceKey {
    pub fn new(model: [u8; 32], full: (u32, u32), face: &Alignment) -> Self {
        // An identical least-squares similarity does not guarantee identical
        // anatomical masks. Keep the aligned landmark layout in both keys.
        let mut h = Sha256::new();
        for v in face.points.iter().flatten() {
            h.update(v.to_le_bytes());
        }
        Self {
            model,
            full,
            rect: face.rect,
            transform: face.transform_bits(),
            landmarks: h.finalize().into(),
        }
    }

    pub fn request(
        self,
        signature: Option<u64>,
        slot: usize,
        build: impl FnOnce() -> Result<FaceRun>,
    ) -> Result<Arc<FaceRun>> {
        let key = signature.map(|s| Key::Request(self, s, slot));
        let cached = key.as_ref().and_then(lookup);
        portrait_trace::event(
            "wrinkles_native_cache",
            || serde_json::json!({"slot": slot, "hit": cached.is_some(), "extent": [self.rect[2]-self.rect[0], self.rect[3]-self.rect[1]]}),
        );
        if let Some(Entry::Request(hit)) = cached {
            return Ok(hit);
        }
        let run = Arc::new(build()?);
        if let Some(key) = key {
            store(key, Entry::Request(Arc::clone(&run)));
        }
        Ok(run)
    }

    pub fn prediction(
        self,
        rgb: &[u8],
        support: &[u8],
        infer: impl FnOnce() -> Result<Prediction>,
    ) -> Result<Arc<Prediction>> {
        // RGB and support have fixed sizes. Hash both completely: a small
        // edit can fall between any fixed set of sampled pixels.
        let started = portrait_trace::timer();
        let digest = Sha256::new()
            .chain_update(rgb)
            .chain_update(support)
            .finalize()
            .into();
        let key = Key::Model(self, digest);
        let cached = lookup(&key);
        portrait_trace::event(
            "wrinkles_prediction_cache",
            || serde_json::json!({"hit": cached.is_some(), "lookup_ms": portrait_trace::ms(started)}),
        );
        if let Some(Entry::Model(hit)) = cached {
            return Ok(hit);
        }
        let prediction = Arc::new(infer()?);
        store(key, Entry::Model(Arc::clone(&prediction)));
        Ok(prediction)
    }
}

static TEMPLATE_CACHE: std::sync::OnceLock<
    Mutex<Option<(std::path::PathBuf, pm_cache::FileStamp, Points194)>>,
> = std::sync::OnceLock::new();
fn digest_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn load_template(dir: &Path) -> Result<Points194> {
    let path =
        wrinkles_323::template_path(dir).context("missing WrinklesMain323 LM194 template")?;
    let stamp = pm_cache::FileStamp::from_path(&path)?;
    let cache = TEMPLATE_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(g) = cache.lock() {
        if let Some((cached_path, cached_stamp, pts)) = g.as_ref() {
            if cached_path == &path && *cached_stamp == stamp {
                return Ok(*pts);
            }
        }
    }
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest_hex(&raw) == TEMPLATE_SHA,
        "WrinklesMain323 requires pinned 1536 LM194 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "WrinklesMain323 non-finite template"
    );
    if let Ok(mut g) = cache.lock() {
        *g = Some((path, stamp, pts));
    }
    Ok(pts)
}
