//! One semantic preparation cache per Session hub.
//! Scope determines reuse. Admission owns waits and budget transfer. The worker
//! publishes prepared materials and the foreground takes the matching context.
mod admission;
mod foreground;
mod scope;
mod worker;

use super::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Condvar, Mutex};

pub(super) use scope::geometry_digest_with_optical;
use scope::PrepareScope;
use worker::ScheduleIdentity;

#[cfg(test)]
use crate::cache_hub::SessionCacheHub;
#[cfg(test)]
use crate::retouch::registry::{registered_prepare_stages, PreparePolicy};
#[cfg(test)]
use admission::PrepareFlight;
#[cfg(test)]
use std::sync::atomic::Ordering;

const MAX_OWNED_BYTES: u64 = 64 * 1024 * 1024;
const CHECKPOINT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(20);

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RetouchPreprocessStats {
    pub scheduled_jobs: u64,
    pub replaced_pending_jobs: u64,
    pub coalesced_jobs: u64,
    pub completed_jobs: u64,
    pub cancelled_jobs: u64,
    pub failed_jobs: u64,
    pub budget_skips: u64,
    pub published_masks: u64,
    pub imported_masks: u64,
    pub consumed_masks: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub deduplicated_waits: u64,
    pub resident_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub pending_jobs: usize,
    pub running_jobs: usize,
}

/// Typed dependencies carried by either a background plan or foreground semantic Context.
#[derive(Clone)]
pub(super) struct PrepareAccess {
    cache: Arc<RetouchPreprocessCache>,
    scope: PrepareScope,
    cancel: crate::CancellationToken,
    stamp: crate::OperationStamp,
    epoch: Arc<Mutex<u64>>,
    expected_epoch: u64,
    background_generation: Option<u64>,
}

impl PrepareAccess {
    pub(super) fn checkpoint(&self) -> Result<()> {
        self.cancel.check_stamp(&self.stamp)?;
        anyhow::ensure!(
            *self.epoch.lock().unwrap_or_else(|p| p.into_inner()) == self.expected_epoch,
            "preparation superseded by document change"
        );
        if let Some(generation) = self.background_generation {
            anyhow::ensure!(
                self.cache
                    .state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .generation
                    == generation,
                "preparation superseded by latest pending job"
            );
        }
        Ok(())
    }
}

struct PrepareJob {
    access: PrepareAccess,
    analysis: Arc<PhotoAnalysis>,
    params: AdjustParams,
    optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    foreground: Arc<AtomicUsize>,
}

#[derive(Default)]
struct PrepareState {
    generation: u64,
    worker_active: bool,
    scheduled_identity: Option<ScheduleIdentity>,
    pending: Option<PrepareJob>,
    scope: Option<PrepareScope>,
    prepared: bool,
    context: Option<(Context, u64)>,
    masks: HashMap<RoiMaskKey, Arc<CachedRoiMask>>,
    inflight: HashSet<(PrepareScope, RoiMaskKey)>,
    reserved_bytes: u64,
    stats: RetouchPreprocessStats,
}

impl PrepareState {
    /// Old builders keep their reservations and flight keys until their guards
    /// drop. Reset only published owners and the next queued request.
    fn reset_scope(&mut self, scope: Option<PrepareScope>) {
        self.generation = self.generation.wrapping_add(1);
        self.scheduled_identity = None;
        self.pending = None;
        self.scope = scope;
        self.prepared = false;
        self.context = None;
        self.masks.clear();
        self.stats.resident_bytes = 0;
    }
}

/// One latest-pending queue per Session hub and one admitted background CPU job process-wide.
/// The cap covers owned masks, reserved builder scratch and derived Context buffers. Borrowed
/// immutable analysis and Arcs handed to the normal foreground cache retain their own owners.
pub(crate) struct RetouchPreprocessCache {
    state: Mutex<PrepareState>,
    changed: Condvar,
    budget_bytes: u64,
    consumed: Arc<AtomicU64>,
}

impl RetouchPreprocessCache {
    pub(crate) fn new(semantic_ram_budget: u64) -> Self {
        Self {
            state: Mutex::new(PrepareState::default()),
            changed: Condvar::new(),
            budget_bytes: semantic_ram_budget.min(MAX_OWNED_BYTES),
            consumed: Arc::new(AtomicU64::new(0)),
        }
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> RetouchPreprocessStats {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        RetouchPreprocessStats {
            consumed_masks: self.consumed.load(Ordering::Relaxed),
            pending_jobs: usize::from(state.pending.is_some()),
            running_jobs: usize::from(state.worker_active),
            ..state.stats
        }
    }

    pub(crate) fn invalidate(&self) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.reset_scope(None);
        self.changed.notify_all();
    }

    fn activate_locked(state: &mut PrepareState, scope: &PrepareScope) {
        if state.scope.as_ref() != Some(scope) {
            state.reset_scope(Some(scope.clone()));
        }
    }
}

impl Session {
    pub fn cancel_retouch_preprocess(&self) {
        self.cache_hub.retouch_preprocess().invalidate();
    }

    #[cfg(test)]
    pub(crate) fn retouch_preprocess_stats(&self) -> RetouchPreprocessStats {
        self.cache_hub.retouch_preprocess().stats()
    }
}

#[cfg(test)]
impl PrepareScope {
    fn new(
        hub: &SessionCacheHub,
        source: [u8; 32],
        analysis: &Arc<PhotoAnalysis>,
        params: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Self> {
        Self::new_with_optical(hub, source, analysis, params, None, canvas)
    }
}
#[cfg(test)]
pub(super) fn geometry_digest(analysis: &PhotoAnalysis, params: &AdjustParams) -> Result<[u8; 32]> {
    geometry_digest_with_optical(analysis, params, None)
}

#[cfg(test)]
mod tests {
    #[test]
    fn foreground_takes_the_prepared_context_and_releases_its_budget() -> Result<()> {
        let mut session = Session::new(crate::SdkConfig {
            backend: crate::Backend::Cpu, ..crate::SdkConfig::default()
        })?;
        session.doc.path = Some("prepared-context-fixture.jpg".into());
        session.doc.source_sha256 = Some([17; 32]);
        session.doc.analysis = Some(hair_analysis());
        let params = AdjustParams { makeup_protect: 1.0, ..AdjustParams::default() };
        assert!(session.schedule_retouch_preprocess(&params, (48, 64))?);
        let cache = session.cache_hub.retouch_preprocess();
        wait_idle(cache);
        let (pointer, bytes, resident) = {
            let state = cache.state.lock().unwrap();
            let (context, bytes) = state.context.as_ref().context("missing prepared Context")?;
            assert!(context.hair_halos.get().is_some());
            assert!(!context.makeup_proxy.is_empty());
            (context.makeup_proxy.as_ptr(), *bytes, state.stats.resident_bytes)
        };
        let operation = session.cancel.enter(None)?;
        session.cancel.cancel();
        session.cancel.reset();
        assert!(session.retouch_feature_context(&params, (48, 64)).is_err());
        assert_eq!(cache.stats().resident_bytes, resident, "cancelled take must retain ownership");
        drop(operation);
        session.doc.source_sha256 = Some([18; 32]);
        let other_source = session.retouch_feature_context(&params, (48, 64))?;
        assert_ne!(other_source.makeup_proxy.as_ptr(), pointer, "different source must not consume prepared owner");
        assert_eq!(cache.stats().resident_bytes, resident);
        session.doc.source_sha256 = Some([17; 32]);
        let context = session.retouch_feature_context(&params, (48, 64))?;
        assert_eq!(context.makeup_proxy.as_ptr(), pointer);
        assert!(context.hair_halos.get().is_some(), "must transfer already-built ROI owners");
        let state = cache.state.lock().unwrap();
        assert!(state.context.is_none());
        assert_eq!(state.stats.resident_bytes, resident - bytes);
        assert!(state.stats.peak_reserved_bytes <= MAX_OWNED_BYTES);
        drop(state);
        let mut changed = params;
        changed.active_face = 2.0;
        let changed = session.retouch_feature_context(&changed, (48, 64))?;
        assert!(changed.rois(StageId::HairFlyaway.index()).is_empty());
        cache.invalidate();
        assert_eq!(cache.stats().resident_bytes, 0);
        assert_eq!(cache.state.lock().unwrap().reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn geometry_key_tracks_lens_leg_and_restores_zero() -> Result<()> {
        let a = analysis(96,128);
        let zero = AdjustParams::default();
        let original = geometry_digest(&a, &zero)?;
        for changed in [
            AdjustParams { distortion: 50.0, ..zero },
            AdjustParams { keystone_h: 50.0, ..zero },
            AdjustParams { keystone_v: 50.0, ..zero },
            AdjustParams { long_legs: 50.0, ..zero },
            AdjustParams { distortion: 50.0, long_legs: 50.0, ..zero },
        ] {
            assert_ne!(geometry_digest(&a, &changed)?, original);
            assert_eq!(geometry_digest(&a, &AdjustParams::default())?, original);
        }
        Ok(())
    }
    use super::super::mask_cache::{build_roi_mask_with_gate, roi_mask_cached_with_gate};
    use super::super::tests::{analysis, synthetic_cache};
    use super::*;
    use std::time::{Duration, Instant};

    fn hair_analysis() -> Arc<PhotoAnalysis> {
        let mut a = (*analysis(48, 64)).clone();
        let bank = a.local_tone_bank.as_mut().unwrap();
        for y in 3..32 {
            for x in 8..40 {
                if !(14..34).contains(&x) || y < 12 {
                    bank[(y * 48 + x) * 68 + 5] = 230;
                }
            }
        }
        Arc::new(a)
    }

    fn access(
        cache: &Arc<RetouchPreprocessCache>,
        a: &Arc<PhotoAnalysis>,
        p: &AdjustParams,
        canvas: (u32, u32),
        source: u8,
    ) -> Result<PrepareAccess> {
        let hub = SessionCacheHub::new(None);
        let scope = PrepareScope::new(&hub, [source; 32], a, p, canvas)?;
        let cancel = crate::CancellationToken::default();
        Ok(PrepareAccess {
            cache: Arc::clone(cache),
            scope,
            stamp: cancel.capture(),
            cancel,
            epoch: Arc::new(Mutex::new(0)),
            expected_epoch: 0,
            background_generation: None,
        })
    }

    fn activate(access: &PrepareAccess) {
        RetouchPreprocessCache::activate_locked(
            &mut access.cache.state.lock().unwrap(),
            &access.scope,
        );
    }

    fn wait_for(cache: &RetouchPreprocessCache, predicate: impl Fn(&PrepareState) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut state = cache.state.lock().unwrap();
        while !predicate(&state) {
            assert!(
                Instant::now() < deadline,
                "prepare worker timed out: {:?}",
                state.stats
            );
            state = cache
                .changed
                .wait_timeout(state, Duration::from_millis(20))
                .unwrap()
                .0;
        }
    }

    fn wait_idle(cache: &RetouchPreprocessCache) {
        wait_for(cache, |s| !s.worker_active && s.pending.is_none());
    }

    #[test]
    fn background_hair_masks_are_bit_exact_and_consumed_by_the_foreground_entry() -> Result<()> {
        let a = hair_analysis();
        let p = AdjustParams::default();
        let cache = Arc::new(RetouchPreprocessCache::new(MAX_OWNED_BYTES));
        let prepared = access(&cache, &a, &p, (96, 128), 1)?;
        let started = Instant::now();
        cache.schedule(PrepareJob {
            access: prepared.clone(),
            analysis: Arc::clone(&a),
            params: p,
            optical: None,
            foreground: Arc::new(AtomicUsize::new(0)),
        })?;
        wait_idle(&cache);
        let warm_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(cache.stats().failed_jobs, 0);
        assert!(cache.stats().published_masks >= 2);
        let mut context = Context::new(Arc::clone(&a), &p, (96, 128))?;
        context.prepare_access = Some(prepared.clone());
        let mut foreground = synthetic_cache(96, 128, context, [128, 128, 128, 255]);
        let misses_before = cache.stats().cache_misses;
        let started = Instant::now();
        let mut checked = 0;
        let mut hit_ms = 0.0;
        for stage in registered_prepare_stages() {
            let PreparePolicy::RoiMask { edge } = stage.prepare() else {
                unreachable!()
            };
            let rois = foreground
                .features
                .as_ref()
                .unwrap()
                .rois(stage.id.index())
                .to_vec();
            for roi in rois {
                let hit_started = Instant::now();
                let actual = roi_mask_cached_with_gate(&mut foreground, roi, roi.rect, edge, true)?;
                hit_ms += hit_started.elapsed().as_secs_f64() * 1000.0;
                let expected = build_roi_mask_with_gate(
                    foreground.features.as_ref().unwrap(),
                    roi,
                    roi.rect,
                    edge,
                    true,
                    &|| Ok(()),
                )?;
                assert_eq!(
                    actual
                        .mask_512
                        .pixels()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .mask_512
                        .pixels()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(actual.gate_roi, expected.gate_roi);
                assert_eq!(actual.any_nonzero, expected.any_nonzero);
                assert_eq!(
                    actual.preserved_512.is_some(),
                    expected.preserved_512.is_some()
                );
                let key = RoiMaskKey {
                    rect: roi.rect,
                    edge,
                    slot: roi.slot,
                    semantic: roi.semantic,
                    iris: roi.iris,
                    mode: roi.mode,
                };
                assert!(Arc::ptr_eq(
                    &actual,
                    cache.state.lock().unwrap().masks.get(&key).unwrap()
                ));
                checked += 1;
            }
        }
        let stats = cache.stats();
        assert_eq!(
            stats.cache_misses, misses_before,
            "foreground must never rebuild prepared masks"
        );
        assert!(stats.imported_masks >= checked);
        assert!(stats.consumed_masks >= checked);
        assert!(stats.resident_bytes <= MAX_OWNED_BYTES);
        assert!(stats.peak_reserved_bytes <= MAX_OWNED_BYTES);
        eprintln!(
            "stage_prepare_evidence {}",
            serde_json::json!({
                "bit_exact_masks": checked, "background_ms": warm_ms, "foreground_hits_ms": hit_ms,
                "parity_check_ms": started.elapsed().as_secs_f64() * 1000.0,
                "cache_misses_after_warm": stats.cache_misses - misses_before,
                "consumed_masks": stats.consumed_masks, "resident_bytes": stats.resident_bytes,
                "peak_reserved_bytes": stats.peak_reserved_bytes, "budget_bytes": MAX_OWNED_BYTES,
                "background_cpu_threads": 1, "inference_calls": 0, "background_rgba_frames": 0,
            })
        );
        Ok(())
    }

    #[test]
    fn color_changes_hit_but_source_analysis_geometry_canvas_and_person_changes_miss() -> Result<()>
    {
        let a = hair_analysis();
        let p = AdjustParams::default();
        let cache = Arc::new(RetouchPreprocessCache::new(MAX_OWNED_BYTES));
        let base = access(&cache, &a, &p, (96, 128), 1)?;
        activate(&base);
        let context = Context::new(Arc::clone(&a), &p, (96, 128))?;
        let roi = context.rois(StageId::HairFlyaway.index())[0];
        let mask = base
            .get_or_prepare(&context, roi, roi.rect, 512, true)?
            .unwrap();
        let mut color = p;
        color.exposure = 1.5;
        color.temperature = 20.0;
        color.retouch_hair_flyaway = 87.0;
        color.profile_amount = 25.0;
        color.ai_denoise_amount = 55.0;
        color.crop.aspect = pm_engine::crop::CropAspect::Original;
        color.rotate = 5.0;
        let color_access = access(&cache, &a, &color, (96, 128), 1)?;
        assert_eq!(base.scope, color_access.scope);
        let hit = color_access
            .get_or_prepare(&context, roi, roi.rect, 512, true)?
            .unwrap();
        assert!(Arc::ptr_eq(&mask, &hit));
        for changed in [
            AdjustParams {
                active_face: 2.0,
                ..p
            },
            AdjustParams {
                makeup_protect: if p.makeup_protect > 0.5 { 0.0 } else { 1.0 },
                ..p
            },
            AdjustParams {
                hair_volume: 25.0,
                ..p
            },
            AdjustParams {
                long_legs: 30.0,
                ..p
            },
            AdjustParams {
                crop: crate::CropSettings {
                    quarter_turns: 1,
                    ..p.crop
                },
                ..p
            },
            AdjustParams {
                crop: crate::CropSettings {
                    flip_h: true,
                    ..p.crop
                },
                ..p
            },
        ] {
            let changed = access(&cache, &a, &changed, (96, 128), 1)?;
            assert_ne!(base.scope, changed.scope);
            assert!(changed
                .get_or_prepare(&context, roi, roi.rect, 512, true)?
                .is_none());
        }
        assert_ne!(base.scope, access(&cache, &a, &p, (97, 128), 1)?.scope);
        assert_ne!(base.scope, access(&cache, &a, &p, (96, 128), 2)?.scope);
        let mut changed = (*a).clone();
        changed.local_tone_bank.as_mut().unwrap()[5] = 255;
        assert_ne!(
            base.scope,
            access(&cache, &Arc::new(changed), &p, (96, 128), 1)?.scope
        );
        Ok(())
    }

    #[test]
    fn foreground_miss_populates_the_same_cache_and_concurrent_requests_single_flight() -> Result<()>
    {
        let a = hair_analysis();
        let p = AdjustParams::default();
        let cache = Arc::new(RetouchPreprocessCache::new(MAX_OWNED_BYTES));
        let request = access(&cache, &a, &p, (96, 128), 1)?;
        activate(&request);
        let context = Context::new(a, &p, (96, 128))?;
        let roi = context.rois(StageId::HairFlyaway.index())[0];
        let barrier = std::sync::Barrier::new(2);
        let (a, b) = std::thread::scope(|s| {
            let first = s.spawn(|| {
                barrier.wait();
                request.get_or_prepare(&context, roi, roi.rect, 512, true)
            });
            let second = s.spawn(|| {
                barrier.wait();
                request.get_or_prepare(&context, roi, roi.rect, 512, true)
            });
            (first.join().unwrap(), second.join().unwrap())
        });
        assert!(Arc::ptr_eq(&a?.unwrap(), &b?.unwrap()));
        let stats = cache.stats();
        assert_eq!(stats.cache_misses, 1);
        assert_eq!(stats.cache_hits, 1);
        assert_eq!(stats.published_masks, 1);
        assert_eq!(cache.state.lock().unwrap().reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn latest_pending_replaces_old_jobs_and_cancelled_or_old_epochs_cannot_publish() -> Result<()> {
        let a = hair_analysis();
        let p = AdjustParams::default();
        let cache = Arc::new(RetouchPreprocessCache::new(MAX_OWNED_BYTES));
        let foreground = Arc::new(AtomicUsize::new(1));
        let old = access(&cache, &a, &p, (96, 128), 1)?;
        cache.schedule(PrepareJob {
            access: old.clone(),
            analysis: Arc::clone(&a),
            params: p,
            optical: None,
            foreground: Arc::clone(&foreground),
        })?;
        wait_for(&cache, |s| s.pending.is_none());
        let stale_generation = cache.state.lock().unwrap().generation;
        let mut stale = old.clone();
        stale.background_generation = Some(stale_generation);
        for source in [2, 3] {
            cache.schedule(PrepareJob {
                access: access(&cache, &a, &p, (96, 128), source)?,
                analysis: Arc::clone(&a),
                params: p,
                optical: None,
                foreground: Arc::clone(&foreground),
            })?;
            assert_eq!(cache.stats().pending_jobs, 1);
        }
        let newest = access(&cache, &a, &p, (96, 128), 4)?;
        cache.schedule(PrepareJob {
            access: newest.clone(),
            analysis: Arc::clone(&a),
            params: p,
            optical: None,
            foreground: Arc::clone(&foreground),
        })?;
        newest.cancel.cancel();
        foreground.store(0, Ordering::Release);
        wait_idle(&cache);
        assert_eq!(cache.stats().published_masks, 0);
        assert!(cache.stats().cancelled_jobs >= 2);
        assert!(cache.stats().replaced_pending_jobs >= 1);
        let context = Context::new(Arc::clone(&a), &p, (96, 128))?;
        let roi = context.rois(StageId::HairFlyaway.index())[0];
        assert!(stale
            .get_or_prepare(&context, roi, roi.rect, 512, true)
            .is_err());
        let epoch = access(&cache, &a, &p, (96, 128), 4)?;
        *epoch.epoch.lock().unwrap() += 1;
        assert!(epoch
            .get_or_prepare(&context, roi, roi.rect, 512, true)
            .is_err());
        assert_eq!(cache.state.lock().unwrap().reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn budget_denial_keeps_foreground_correct_and_never_publishes() -> Result<()> {
        let a = hair_analysis();
        let p = AdjustParams::default();
        let cache = Arc::new(RetouchPreprocessCache::new(1));
        let request = access(&cache, &a, &p, (96, 128), 1)?;
        cache.schedule(PrepareJob {
            access: request.clone(),
            analysis: Arc::clone(&a),
            params: p,
            optical: None,
            foreground: Arc::new(AtomicUsize::new(0)),
        })?;
        wait_idle(&cache);
        assert!(cache.stats().budget_skips > 0);
        let mut context = Context::new(a, &p, (96, 128))?;
        let roi = context.rois(StageId::HairFlyaway.index())[0];
        context.prepare_access = Some(request);
        let mut foreground = synthetic_cache(96, 128, context, [0, 0, 0, 255]);
        let mask = roi_mask_cached_with_gate(&mut foreground, roi, roi.rect, 512, true)?;
        assert!(mask.any_nonzero);
        assert_eq!(cache.stats().resident_bytes, 0);
        assert_eq!(cache.stats().published_masks, 0);
        assert!(cache.stats().peak_reserved_bytes <= 1);
        Ok(())
    }

    #[test]
    fn recipe_api_coalesces_and_prepared_material_is_consumed_after_equivalent_analysis_install(
    ) -> Result<()> {
        let mut session = Session::new(crate::SdkConfig {
            backend: crate::Backend::Cpu,
            ..crate::SdkConfig::default()
        })?;
        let a = hair_analysis();
        session.doc.path = Some("prepare-fixture.jpg".into());
        session.doc.source_sha256 = Some([1; 32]);
        session.doc.analysis = Some(Arc::clone(&a));
        let mut recipe = Recipe::default();
        let foreground = session.warmup.enter();
        assert!(session.schedule_retouch_preprocess_for_current_recipe(&recipe)?);
        recipe.params.exposure = 1.0;
        recipe.params.retouch_hair_flyaway = 72.0;
        assert!(session.schedule_retouch_preprocess_for_current_recipe(&recipe)?);
        assert_eq!(session.retouch_preprocess_stats().scheduled_jobs, 1);
        assert_eq!(session.retouch_preprocess_stats().coalesced_jobs, 1);
        assert_eq!(session.retouch_preprocess_stats().running_jobs, 1);
        assert!(session.retouch_preprocess_stats().pending_jobs <= 1);
        drop(foreground);
        wait_idle(session.cache_hub.retouch_preprocess());
        assert!(session.schedule_retouch_preprocess_for_current_recipe(&recipe)?);
        assert_eq!(session.retouch_preprocess_stats().scheduled_jobs, 1);
        assert_eq!(session.retouch_preprocess_stats().coalesced_jobs, 2);
        assert_eq!(session.retouch_preprocess_stats().running_jobs, 0);
        let misses = session.retouch_preprocess_stats().cache_misses;
        let context = Context::new(Arc::clone(&a), &recipe.params, (48, 64))?;
        session.retouch.caches[0] = Some(synthetic_cache(48, 64, context, [0, 0, 0, 255]));
        session.bind_retouch_preprocess(View::Preview, &recipe.params, (48, 64))?;
        let cache = session.retouch.caches[0].as_mut().unwrap();
        let roi = cache.features.as_ref().unwrap().rois(StageId::HairFlyaway.index())[0];
        let mask = roi_mask_cached_with_gate(cache, roi, roi.rect, 512, true)?;
        assert!(mask.any_nonzero);
        assert_eq!(session.retouch_preprocess_stats().cache_misses, misses);
        assert!(session.retouch_preprocess_stats().consumed_masks > 0);
        session.doc.analysis = Some(Arc::new((*a).clone()));
        session.bind_retouch_preprocess(View::Preview, &recipe.params, (48, 64))?;
        assert!(Arc::ptr_eq(
            &session.retouch.caches[0]
                .as_ref()
                .unwrap()
                .features
                .as_ref()
                .unwrap()
                .analysis,
            session.doc.analysis.as_ref().unwrap()
        ));
        assert!(!session.retouch.caches[0]
            .as_ref()
            .unwrap()
            .roi_masks
            .is_empty());

        let operation = session.cancel.enter(None)?;
        session.cancel.cancel();
        session.cancel.reset();
        assert!(session
            .bind_retouch_preprocess(View::Preview, &recipe.params, (48, 64))
            .is_err());
        drop(operation);
        session.bind_retouch_preprocess(View::Preview, &recipe.params, (48, 64))?;

        let context = Context::new(Arc::clone(&a), &recipe.params, (24, 32))?;
        session.retouch.caches[0] = Some(synthetic_cache(24, 32, context, [0, 0, 0, 255]));
        session.bind_retouch_preprocess(View::Preview, &recipe.params, (24, 32))?;
        assert!(session.retouch.caches[0]
            .as_ref()
            .unwrap()
            .features
            .as_ref()
            .unwrap()
            .prepare_access
            .is_none());
        assert_eq!(
            session
                .cache_hub
                .retouch_preprocess()
                .state
                .lock()
                .unwrap()
                .scope
                .as_ref()
                .unwrap()
                .canvas,
            (48, 64)
        );
        assert!(!session.schedule_retouch_preprocess(&recipe.params, (24, 32))?);

        let mut large = (*a).clone();
        large.source_width = 8000;
        large.source_height = 12000;
        session.doc.analysis = Some(Arc::new(large));
        recipe.params.crop.rect = pm_engine::crop::CropRect {
            x: 0.25,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        };
        recipe.params.crop.quarter_turns = 1;
        let foreground = session.warmup.enter();
        assert!(session.schedule_retouch_preprocess_for_current_recipe(&recipe)?);
        assert_eq!(
            session
                .cache_hub
                .retouch_preprocess()
                .state
                .lock()
                .unwrap()
                .scope
                .as_ref()
                .unwrap()
                .canvas,
            (2048, 1365)
        );
        assert!(
            session.engine.is_none(),
            "scheduling must not create a renderer"
        );
        session.cancel_retouch_preprocess();
        drop(foreground);
        wait_idle(session.cache_hub.retouch_preprocess());
        assert_eq!(session.retouch_preprocess_stats().resident_bytes, 0);
        Ok(())
    }

    #[test]
    fn cancelled_waiter_does_not_cancel_producer_and_failed_prepare_releases_reservations(
    ) -> Result<()> {
        let a = hair_analysis();
        let p = AdjustParams::default();
        let cache = Arc::new(RetouchPreprocessCache::new(MAX_OWNED_BYTES));
        let producer = access(&cache, &a, &p, (96, 128), 1)?;
        activate(&producer);
        let context = Context::new(a, &p, (96, 128))?;
        let roi = context.rois(StageId::HairFlyaway.index())[0];
        let key = (
            producer.scope.clone(),
            RoiMaskKey {
                rect: roi.rect,
                edge: 512,
                slot: roi.slot,
                semantic: roi.semantic,
                iris: roi.iris,
                mode: roi.mode,
            },
        );
        {
            let mut state = cache.state.lock().unwrap();
            assert!(cache.reserve_locked(&mut state, 1024));
            state.inflight.insert(key.clone());
        }
        let flight = PrepareFlight {
            cache: &cache,
            key: key.clone(),
            reserved: 1024,
        };
        let mut waiter = producer.clone();
        waiter.cancel = crate::CancellationToken::default();
        waiter.stamp = waiter.cancel.capture();
        std::thread::scope(|s| {
            let waiting = s.spawn(|| waiter.get_or_prepare(&context, roi, roi.rect, 512, true));
            wait_for(&cache, |state| state.stats.deduplicated_waits > 0);
            waiter.cancel.cancel();
            waiter.cancel.reset();
            assert!(waiting
                .join()
                .unwrap()
                .err()
                .unwrap()
                .is::<crate::SdkCancellation>());
        });
        assert!(cache.state.lock().unwrap().inflight.contains(&key));
        assert!(producer
            .get_or_prepare(&context, roi, roi.rect, 0, true)
            .is_err());
        assert_eq!(cache.state.lock().unwrap().reserved_bytes, 1024);
        assert_eq!(cache.state.lock().unwrap().inflight.len(), 1);
        drop(flight);
        let mask = producer
            .get_or_prepare(&context, roi, roi.rect, 512, true)?
            .unwrap();
        assert!(mask.any_nonzero);
        assert_eq!(cache.state.lock().unwrap().reserved_bytes, 0);
        assert!(cache.state.lock().unwrap().inflight.is_empty());
        assert_eq!(cache.stats().published_masks, 1);
        Ok(())
    }

    #[test]
    fn binding_refreshes_cancel_stamps_rebuilds_geometry_and_excludes_regions() -> Result<()> {
        let mut session = Session::new(crate::SdkConfig {
            backend: crate::Backend::Cpu,
            ..crate::SdkConfig::default()
        })?;
        let mut analysis = (*hair_analysis()).clone();
        analysis.source_width = 96;
        analysis.source_height = 128;
        let a = Arc::new(analysis);
        let p = AdjustParams::default();
        session.doc.path = Some("prepare-fixture.jpg".into());
        session.doc.source_sha256 = Some([1; 32]);
        session.doc.analysis = Some(Arc::clone(&a));
        let context = Context::new(Arc::clone(&a), &p, (96, 128))?;
        session.retouch.caches[0] = Some(synthetic_cache(96, 128, context, [0, 0, 0, 255]));
        session.bind_retouch_preprocess(View::Preview, &p, (96, 128))?;
        session.cancel.cancel();
        session.cancel.reset();
        session.bind_retouch_preprocess(View::Preview, &p, (96, 128))?;
        session.retouch.caches[0]
            .as_ref()
            .unwrap()
            .features
            .as_ref()
            .unwrap()
            .prepare_access
            .as_ref()
            .unwrap()
            .checkpoint()?;
        let stale = session.retouch.caches[0]
            .as_ref()
            .unwrap()
            .features
            .as_ref()
            .unwrap()
            .prepare_access
            .as_ref()
            .unwrap()
            .clone();
        session.warmup.invalidate();
        assert!(stale.checkpoint().is_err());
        session.bind_retouch_preprocess(View::Preview, &p, (96, 128))?;
        session.retouch.caches[0]
            .as_ref()
            .unwrap()
            .features
            .as_ref()
            .unwrap()
            .prepare_access
            .as_ref()
            .unwrap()
            .checkpoint()?;
        let changed = AdjustParams {
            hair_volume: 15.0,
            ..p
        };
        session.bind_retouch_preprocess(View::Preview, &changed, (96, 128))?;
        assert!(session.retouch.caches[0]
            .as_ref()
            .unwrap()
            .features
            .as_ref()
            .unwrap()
            .prepare_access
            .is_some());
        assert_eq!(
            session.retouch.caches[0]
                .as_ref()
                .unwrap()
                .features
                .as_ref()
                .unwrap()
                .prepare_geometry,
            geometry_digest(&a, &changed)?
        );
        let context = Context::new(a, &p, (96, 128))?;
        session
            .retouch
            .region_caches
            .push(synthetic_cache(96, 128, context, [0, 0, 0, 255]));
        session.bind_retouch_preprocess(
            View::Region {
                x: 0,
                y: 0,
                width: 96,
                height: 128,
            },
            &p,
            (96, 128),
        )?;
        assert!(session.retouch.region_caches[0]
            .features
            .as_ref()
            .unwrap()
            .prepare_access
            .is_none());
        assert!(!session.schedule_retouch_preprocess(&p, (2049, 128))?);
        Ok(())
    }
}
