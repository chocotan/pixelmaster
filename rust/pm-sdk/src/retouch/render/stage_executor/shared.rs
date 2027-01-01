//! Borrow live, settled canonical endpoints across workers. The index owns no pixels.
//! A private export may read an exact preview producer, but never writes into the
//! preview's private stage cache or treats a native tile as a preview material.
use super::*;
use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
use std::sync::{OnceLock, Weak};

type Key = [u8; 32];
type Deltas = Vec<features::CachedFeatureDelta512>;

enum Entry {
    Tiled(Weak<Vec<f32>>),
    Roi(Weak<Deltas>),
}

impl Entry {
    fn live(&self) -> bool {
        match self {
            Self::Tiled(v) => v.strong_count() > 0,
            Self::Roi(v) => v.strong_count() > 0,
        }
    }
}

fn index() -> &'static Mutex<HashMap<Key, Entry>> {
    static INDEX: OnceLock<Mutex<HashMap<Key, Entry>>> = OnceLock::new();
    INDEX.get_or_init(Default::default)
}

fn identity(session: &Session, frame: &FrameExchange<'_>, stage: &StageExchange) -> Option<Key> {
    let r = &frame.request;
    if r.interactive
        || !matches!(r.view, View::Preview)
        || !matches!(stage.coverage, StageCoverage::Complete)
        || r.canvas != preview_extent(r.full.0, r.full.1)
    {
        return None;
    }
    let cache = session.retouch.caches[r.view.slot()].as_ref()?;
    let gpu = session.cache_hub.gpu_coordinator();
    let catalog = pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime().ok()?;
    let mut pins = Vec::new();
    for id in registry::model_producers(stage.spec.id, r.strengths)
        .chain(std::iter::once(stage.spec.id))
    {
        let i = id.index();
        if r.strengths[i] != 0.0 {
            pins.push((i, session.retouch.last_model_digests[i]?));
        }
    }
    // cache.key includes the L1 source, analysis digest, masks, geometry, backend,
    // physical device, RAW metadata and DCP. Preserve the exact ordered dependencies.
    crate::structured_hash::fast_digest_32(
        "retouch/canonical-preview",
        1,
        &(
            &cache.key,
            &cache.mask_key,
            frame.geom_key,
            r.canvas,
            r.full,
            stage.index(),
            dependency_bits(&stage.upstream),
            pins,
            catalog.catalog_fingerprint(),
            session.config.backend == crate::Backend::Cpu || pm_ai::session::pm_ai_cpu_enabled(),
            gpu.device_generation(),
            session.config.cache_dir.as_ref()?,
        ),
    )
    .ok()
}

pub(super) fn offer(session: &Session, frame: &FrameExchange<'_>, stage: &StageExchange) {
    #[cfg(feature = "wgpu-backend")]
    if session.retouch.is_private_export() {
        return;
    }
    let rt = &session.retouch;
    let Some(cache) = rt.caches[frame.request.view.slot()].as_ref() else {
        return;
    };
    let Some(material) = &cache.stages[stage.index()] else {
        return;
    };
    if material.local_only || material.shared_offered.load(Ordering::Relaxed) {
        return;
    }
    if material.quality != StageQuality::Exact || material.upstream != stage.upstream {
        return;
    }
    let Some(key) = identity(session, frame, stage) else {
        return;
    };
    let entry = match &material.data {
        StageData::Full(Pixels::Memory(rgb)) => Entry::Tiled(Arc::downgrade(rgb)),
        StageData::Full(_) => return,
        _ => {
            let dk = feature_delta_key_sub(
                frame.geom_key,
                frame.request.strengths,
                frame.sub,
                stage.index(),
                StageQuality::Exact,
            );
            let Some(deltas) = rt.feature_delta_cache.get(&dk) else {
                return;
            };
            Entry::Roi(Arc::downgrade(deltas))
        }
    };
    let mut entries = index().lock().unwrap_or_else(|e| e.into_inner());
    entries.retain(|_, entry| entry.live());
    entries.insert(key, entry);
    material.shared_offered.store(true, Ordering::Relaxed);
}

pub(super) fn tiled(
    session: &Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
) -> Option<Arc<Vec<f32>>> {
    let key = identity(session, frame, stage)?;
    let entries = index().lock().unwrap_or_else(|e| e.into_inner());
    let Entry::Tiled(buf) = entries.get(&key)? else {
        return None;
    };
    buf.upgrade()
}

pub(super) fn roi(
    session: &Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
) -> Option<Arc<Deltas>> {
    let key = identity(session, frame, stage)?;
    let entries = index().lock().unwrap_or_else(|e| e.into_inner());
    let Entry::Roi(buf) = entries.get(&key)? else {
        return None;
    };
    buf.upgrade()
}
