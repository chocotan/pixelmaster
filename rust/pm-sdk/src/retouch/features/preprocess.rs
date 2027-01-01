//! The shared prepare filter: dependencies -> cache -> semantic builder -> cache -> context.
//! Background preparation calls the same entry as foreground ROI requests, without source RGB.
use super::*;
use crate::cache_hub::SessionCacheHub;
use crate::retouch::registry::{registered_prepare_stages, PreparePolicy};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

const MAX_OWNED_BYTES: u64 = 64 * 1024 * 1024;
// Conservative live morphology arrays plus separable-filter scratch for a 512px mask.
const MASK_WORKSPACE_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PrepareScope {
    source: [u8; 32],
    analysis: [u8; 32],
    geometry: [u8; 32],
    canvas: (u32, u32),
}

impl PrepareScope {
    #[cfg(test)]
    fn new(
        hub: &SessionCacheHub,
        source: [u8; 32],
        analysis: &Arc<PhotoAnalysis>,
        params: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Self> {
        Self::new_with_optical(hub, source, analysis, params, None, canvas)
    }

    fn new_with_optical(
        hub: &SessionCacheHub,
        source: [u8; 32],
        analysis: &Arc<PhotoAnalysis>,
        params: &AdjustParams,
        optical: Option<&pm_render_contract::OpticalCorrectionLut>,
        canvas: (u32, u32),
    ) -> Result<Self> {
        anyhow::ensure!(
            canvas.0 > 0 && canvas.1 > 0 && canvas.0 <= PREVIEW_EDGE && canvas.1 <= PREVIEW_EDGE,
            "preparation requires the internal <=2048px preview canvas"
        );
        let geometry = geometry_digest_with_optical(analysis, params, optical)?;
        Ok(Self {
            source,
            analysis: hub.analysis_component_digest_cached(analysis),
            geometry,
            canvas,
        })
    }
}

fn internal_preview_canvas(analysis: &PhotoAnalysis, params: &AdjustParams) -> Result<(u32, u32)> {
    let (width, height) = params
        .crop
        .frame(SourceSize {
            width: analysis.source_width,
            height: analysis.source_height,
        })
        .map_err(anyhow::Error::msg)?
        .native_size();
    Ok(preview_extent(width, height))
}

#[cfg(test)]
pub(super) fn geometry_digest(analysis: &PhotoAnalysis, params: &AdjustParams) -> Result<[u8; 32]> {
    geometry_digest_with_optical(analysis, params, None)
}

pub(super) fn geometry_digest_with_optical(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    optical: Option<&pm_render_contract::OpticalCorrectionLut>,
) -> Result<[u8; 32]> {
    let crop = params
        .crop
        .frame(SourceSize {
            width: analysis.source_width,
            height: analysis.source_height,
        })
        .map_err(anyhow::Error::msg)?;
    let warp = crate::masks::liquify_params_from_adjust(params).as_sig_vec();
    let lens = [params.distortion, params.keystone_v, params.keystone_h];
    anyhow::ensure!(
        warp.iter().chain(&lens).all(|v| v.is_finite()),
        "non-finite semantic warp parameter"
    );
    let active_face = (params.active_face >= 0.0).then_some(params.active_face as i32);
    let optical_hash = optical
        .filter(|lut| lut.has_geometry_warp())
        .map(pm_render_contract::OpticalCorrectionLut::content_hash);
    Ok(crate::structured_hash::fast_digest_32(
        "semantic-roi-prepare-v3-s1-geometry",
        3,
        &(
            crop.affine.map(f64::to_bits),
            lens.map(f32::to_bits),
            warp.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            shape_warp_active(params) || optical_hash.is_some(),
            crate::masks::effective_leg_k_for_analysis(analysis, params).to_bits(),
            active_face,
            params.makeup_protect > 0.5,
            optical_hash,
        ),
    )?)
}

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

    /// Cache short-circuit and miss computation are identical for foreground and background.
    /// A denied speculative allocation returns None; foreground uses its normal uncached builder.
    pub(super) fn get_or_prepare(
        &self,
        context: &Context,
        roi: Roi,
        rect: [u32; 4],
        edge: usize,
        need_gate: bool,
    ) -> Result<Option<Arc<CachedRoiMask>>> {
        self.checkpoint()?;
        let key = RoiMaskKey {
            rect,
            edge,
            slot: roi.slot,
            semantic: roi.semantic,
            iris: roi.iris,
            mode: roi.mode,
        };
        let flight_key = (self.scope.clone(), key);
        let roi_bytes =
            rect[2].saturating_sub(rect[0]) as u64 * rect[3].saturating_sub(rect[1]) as u64;
        let candidate_bytes = edge as u64 * edge as u64 * 4 * if roi.iris { 2 } else { 1 }
            + if need_gate { roi_bytes } else { 0 }
            + 256;
        let reserved = MASK_WORKSPACE_BYTES + candidate_bytes;
        let mut waited = false;
        let mut flight = loop {
            self.checkpoint()?;
            let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.scope.as_ref() != Some(&self.scope) {
                return Ok(None);
            }
            if let Some(mask) = state
                .masks
                .get(&key)
                .filter(|m| !need_gate || !m.any_nonzero || m.gate_roi.len() as u64 == roi_bytes)
                .cloned()
            {
                state.stats.cache_hits += 1;
                if self.background_generation.is_none() {
                    state.stats.imported_masks += 1;
                    mask.record_preprocess_consumption();
                }
                return Ok(Some(mask));
            }
            if state.inflight.contains(&flight_key) {
                if !waited {
                    state.stats.deduplicated_waits += 1;
                    waited = true;
                }
                let (guard, _) = self
                    .cache
                    .changed
                    .wait_timeout(state, std::time::Duration::from_millis(20))
                    .unwrap_or_else(|p| p.into_inner());
                drop(guard);
                continue;
            }
            if !self.cache.reserve_locked(&mut state, reserved) {
                return Ok(None);
            }
            state.inflight.insert(flight_key.clone());
            state.stats.cache_misses += 1;
            break PrepareFlight {
                cache: &self.cache,
                key: flight_key,
                reserved,
            };
        };
        let mut mask = super::mask_cache::build_roi_mask_with_gate(
            context,
            roi,
            rect,
            edge,
            need_gate,
            &|| self.checkpoint(),
        )?;
        Arc::get_mut(&mut mask)
            .expect("fresh prepare mask")
            .preprocess_hits = Some(Arc::clone(&self.cache.consumed));
        self.cancel.with_current_operation_commit(&self.stamp, || {
            let epoch = self.epoch.lock().unwrap_or_else(|p| p.into_inner());
            let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
            anyhow::ensure!(
                *epoch == self.expected_epoch,
                "document changed before preparation publication"
            );
            if let Some(generation) = self.background_generation {
                anyhow::ensure!(
                    state.generation == generation,
                    "stale preparation cannot publish"
                );
            }
            // Builder scratch has been freed; transfer its reservation to resident mask ownership.
            state.reserved_bytes -= flight.reserved;
            flight.reserved = 0;
            if state.scope.as_ref() == Some(&self.scope) {
                let previous = state.masks.get(&key).map_or(0, |m| m.owned_bytes());
                let total = state.stats.resident_bytes - previous + mask.owned_bytes();
                anyhow::ensure!(
                    total + state.reserved_bytes <= self.cache.budget_bytes,
                    "prepared masks exceed RAM budget"
                );
                state.stats.resident_bytes = total;
                state.stats.published_masks += 1;
                state.masks.insert(key, Arc::clone(&mask));
            }
            Ok(())
        })?;
        Ok(Some(mask))
    }
}

struct PrepareFlight<'a> {
    cache: &'a RetouchPreprocessCache,
    key: (PrepareScope, RoiMaskKey),
    reserved: u64,
}
impl Drop for PrepareFlight<'_> {
    fn drop(&mut self) {
        let mut state = self.cache.state.lock().unwrap_or_else(|p| p.into_inner());
        state.reserved_bytes -= self.reserved;
        state.inflight.remove(&self.key);
        self.cache.changed.notify_all();
    }
}

struct ContextReservation<'a> {
    cache: &'a RetouchPreprocessCache,
    bytes: u64,
}
impl Drop for ContextReservation<'_> {
    fn drop(&mut self) {
        self.cache
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .reserved_bytes -= self.bytes;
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
    scheduled_identity: Option<(u64, u64, u64)>,
    pending: Option<PrepareJob>,
    scope: Option<PrepareScope>,
    prepared: bool,
    context: Option<(Context, u64)>,
    masks: HashMap<RoiMaskKey, Arc<CachedRoiMask>>,
    inflight: HashSet<(PrepareScope, RoiMaskKey)>,
    reserved_bytes: u64,
    stats: RetouchPreprocessStats,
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
        state.generation = state.generation.wrapping_add(1);
        state.scheduled_identity = None;
        state.pending = None;
        state.scope = None;
        state.prepared = false;
        state.context = None;
        state.masks.clear();
        state.stats.resident_bytes = 0;
        self.changed.notify_all();
    }

    fn activate_locked(state: &mut PrepareState, scope: &PrepareScope) {
        if state.scope.as_ref() != Some(scope) {
            state.generation = state.generation.wrapping_add(1);
            state.scheduled_identity = None;
            state.pending = None;
            state.scope = Some(scope.clone());
            state.prepared = false;
            state.context = None;
            state.masks.clear();
            state.stats.resident_bytes = 0;
        }
    }

    fn schedule(self: &Arc<Self>, mut job: PrepareJob) -> Result<()> {
        job.access.checkpoint()?;
        let start_worker = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let identity = (
                state.generation,
                job.access.stamp.cancellation_generation(),
                job.access.expected_epoch,
            );
            if state.scope.as_ref() == Some(&job.access.scope)
                && (state.prepared
                    || (state.worker_active && state.scheduled_identity == Some(identity)))
            {
                state.stats.coalesced_jobs += 1;
                return Ok(());
            }
            let replaces_pending = state.pending.is_some();
            Self::activate_locked(&mut state, &job.access.scope);
            state.generation = state.generation.wrapping_add(1);
            state.scheduled_identity = Some((state.generation, identity.1, identity.2));
            job.access.background_generation = Some(state.generation);
            state.stats.scheduled_jobs += 1;
            state.pending = Some(job);
            if replaces_pending {
                state.stats.replaced_pending_jobs += 1;
            }
            let start = !state.worker_active;
            state.worker_active = true;
            start
        };
        if start_worker {
            let cache = Arc::clone(self);
            if let Err(error) = std::thread::Builder::new()
                .name("pm-retouch-prepare".into())
                .spawn(move || cache.worker())
            {
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                state.worker_active = false;
                state.pending = None;
                state.stats.failed_jobs += 1;
                return Err(error.into());
            }
        }
        Ok(())
    }

    fn reserve_locked(&self, state: &mut PrepareState, bytes: u64) -> bool {
        let total = state
            .stats
            .resident_bytes
            .saturating_add(state.reserved_bytes)
            .saturating_add(bytes);
        if total > self.budget_bytes {
            state.stats.budget_skips += 1;
            return false;
        }
        state.reserved_bytes += bytes;
        state.stats.peak_reserved_bytes = state.stats.peak_reserved_bytes.max(total);
        true
    }

    fn wait_for_idle(job: &PrepareJob) -> Result<()> {
        job.access.checkpoint()?;
        while job.foreground.load(Ordering::Acquire) > 0 {
            std::thread::sleep(std::time::Duration::from_millis(20));
            job.access.checkpoint()?;
        }
        Ok(())
    }

    fn prepare(&self, job: &PrepareJob) -> Result<()> {
        Self::wait_for_idle(job)?;
        let context_bytes = 64 * 1024
            + if job.params.makeup_protect > 0.5 {
                job.analysis.proxy_width as u64 * job.analysis.proxy_height as u64 * 8
            } else {
                0
            }
            + if shape_warp_active(&job.params) {
                16 * 1024 * 1024
            } else {
                0
            }
            + job.access.scope.canvas.0 as u64 * job.access.scope.canvas.1 as u64 * 4 * 2;
        let mut reservation = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.stats.resident_bytes
                + state.reserved_bytes
                + context_bytes
                + MASK_WORKSPACE_BYTES
                > self.budget_bytes
            {
                state.stats.budget_skips += 1;
                return Ok(());
            }
            if !self.reserve_locked(&mut state, context_bytes) {
                return Ok(());
            }
            ContextReservation {
                cache: self,
                bytes: context_bytes,
            }
        };
        let context_started = std::time::Instant::now();
        let context = Context::new_with_optical(
            Arc::clone(&job.analysis),
            &job.params,
            job.access.scope.canvas,
            job.optical.clone(),
            None,
        )?;
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!("[retouch_prepare] phase=context background=true wall_ms={:.6}",
                context_started.elapsed().as_secs_f64() * 1000.0);
        }
        job.access.checkpoint()?;
        let (canvas_w, canvas_h) = job.access.scope.canvas;
        let skin_started = std::time::Instant::now();
        context.prebuild_skin_masks(canvas_w, canvas_h, job.params.active_face)?;
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!("[retouch_prepare] phase=skin_masks background=true wall_ms={:.6}",
                skin_started.elapsed().as_secs_f64() * 1000.0);
        }
        job.access.checkpoint()?;
        let guard_started = std::time::Instant::now();
        // Preview warp lattice edge is fixed at 768 (see masks::upload_geometry_anchors).
        pm_ai::warp::prewarm_semantic_guard(&job.analysis, (job.params.active_face >= 0.0).then_some(job.params.active_face as usize), 768);
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!("[retouch_prepare] phase=warp_semantic_guard background=true wall_ms={:.6}",
                guard_started.elapsed().as_secs_f64() * 1000.0);
        }
        job.access.checkpoint()?;
        let mut completed = true;
        'stages: for spec in registered_prepare_stages() {
            let PreparePolicy::RoiMask { edge } = spec.prepare() else {
                continue;
            };
            for &roi in context.rois(spec.id.index()) {
                Self::wait_for_idle(job)?;
                if job
                    .access
                    .get_or_prepare(&context, roi, roi.rect, edge, true)?
                    .is_none()
                {
                    completed = false;
                    break 'stages;
                }
            }
        }
        job.access
            .cancel
            .with_current_operation_commit(&job.access.stamp, || {
                let epoch = job.access.epoch.lock().unwrap_or_else(|p| p.into_inner());
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                anyhow::ensure!(
                    *epoch == job.access.expected_epoch
                        && Some(state.generation) == job.access.background_generation
                        && state.scope.as_ref() == Some(&job.access.scope),
                    "stale preparation cannot complete its plan"
                );
                // Transfer the existing CPU owner; the foreground must not scan the bank again.
                let previous = state.context.as_ref().map_or(0, |(_, bytes)| *bytes);
                state.stats.resident_bytes = state.stats.resident_bytes - previous + context_bytes;
                state.reserved_bytes -= reservation.bytes;
                reservation.bytes = 0;
                state.context = Some((context, context_bytes));
                state.prepared = completed;
                Ok(())
            })
    }

    fn worker(self: Arc<Self>) {
        // Nested joins/par_iters stay on one CPU thread, separate from foreground's Rayon pool.
        static CPU_POOL: OnceLock<std::result::Result<rayon::ThreadPool, String>> = OnceLock::new();
        static CPU_ADMISSION: Mutex<()> = Mutex::new(());
        let pool = CPU_POOL.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .stack_size(8 << 20)
                .thread_name(|_| "pm-semantic-prepare-cpu".into())
                .build()
                .map_err(|e| e.to_string())
        });
        loop {
            let job = {
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let Some(job) = state.pending.take() else {
                    state.worker_active = false;
                    state.scheduled_identity = None;
                    return;
                };
                job
            };
            let result = (|| -> Result<()> {
                let pool = pool
                    .as_ref()
                    .map_err(|e| anyhow!("prepare CPU pool: {e}"))?;
                let _cpu = loop {
                    Self::wait_for_idle(&job)?;
                    match CPU_ADMISSION.try_lock() {
                        Ok(lease) => break lease,
                        Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                        Err(std::sync::TryLockError::WouldBlock) => {
                            std::thread::sleep(std::time::Duration::from_millis(20));
                        }
                    }
                };
                pool.install(|| self.prepare(&job))
            })();
            let cancelled = job.access.checkpoint().is_err();
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if cancelled {
                state.stats.cancelled_jobs += 1;
            } else if let Err(error) = result {
                state.stats.failed_jobs += 1;
                eprintln!("[retouch_prepare] failed: {error:#}");
            } else {
                state.stats.completed_jobs += 1;
            }
            self.changed.notify_all();
        }
    }
}

impl CachedRoiMask {
    fn owned_bytes(&self) -> u64 {
        (self.mask_512.pixels().len() + self.preserved_512.as_ref().map_or(0, |m| m.pixels().len()))
            as u64
            * 4
            + self.gate_roi.capacity() as u64
            + 256
    }

    pub(super) fn record_preprocess_consumption(&self) {
        if let Some(hits) = &self.preprocess_hits {
            hits.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Session {
    fn retouch_prepare_access(
        &self,
        params: &AdjustParams,
        optical: Option<&pm_render_contract::OpticalCorrectionLut>,
        canvas: (u32, u32),
    ) -> Result<Option<PrepareAccess>> {
        let Some(analysis) = self.doc.analysis.as_ref() else {
            return Ok(None);
        };
        let Some(path) = self.doc.path.as_ref() else {
            return Ok(None);
        };
        if canvas.0 == 0
            || canvas.1 == 0
            || canvas.0 > PREVIEW_EDGE
            || canvas.1 > PREVIEW_EDGE
            || canvas != internal_preview_canvas(analysis, params)?
        {
            return Ok(None);
        }
        let cancel = self.cancel.clone();
        let stamp = cancel.operation_stamp();
        cancel.check_stamp(&stamp)?;
        let source = match self.doc.source_sha256 {
            Some(source) => source,
            None => self.cache_hub.source_sha256(path)?,
        };
        let scope = PrepareScope::new_with_optical(
            &self.cache_hub,
            source,
            analysis,
            params,
            optical,
            canvas,
        )?;
        let (epoch, expected_epoch) = self.warmup.preprocess_epoch();
        Ok(Some(PrepareAccess {
            cache: Arc::clone(self.cache_hub.retouch_preprocess()),
            scope,
            cancel,
            stamp,
            epoch,
            expected_epoch,
            background_generation: None,
        }))
    }

    /// Accept the authoritative recipe explicitly; Session does not own a complete recipe.
    /// Crop metadata and the existing preview_extent rule determine the same internal canvas,
    /// without creating a renderer, decoding pixels or executing a model.
    pub fn schedule_retouch_preprocess_for_current_recipe(&self, recipe: &Recipe) -> Result<bool> {
        recipe.validate()?;
        let Some(analysis) = self.doc.analysis.as_ref() else {
            return Ok(false);
        };
        let optical = self.resolve_optical_lut_for_recipe_params(
            &recipe.params,
            recipe.lens_profile_override.as_deref(),
        );
        self.schedule_retouch_preprocess_with_optical(
            &recipe.params,
            internal_preview_canvas(analysis, &recipe.params)?,
            optical,
        )
    }

    /// Schedule after analysis/first paint with the actual internal preview canvas (<=2048).
    /// Captures immutable dependencies; background work never takes the foreground Session lock.
    pub fn schedule_retouch_preprocess(
        &self,
        params: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<bool> {
        let optical = self.resolve_optical_lut_for_params(params);
        self.schedule_retouch_preprocess_with_optical(params, canvas, optical)
    }

    fn schedule_retouch_preprocess_with_optical(
        &self,
        params: &AdjustParams,
        canvas: (u32, u32),
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    ) -> Result<bool> {
        let Some(access) = self.retouch_prepare_access(params, optical.as_deref(), canvas)? else {
            return Ok(false);
        };
        let analysis = Arc::clone(
            self.doc
                .analysis
                .as_ref()
                .expect("prepare access has analysis"),
        );
        self.cache_hub.retouch_preprocess().schedule(PrepareJob {
            access,
            analysis,
            params: *params,
            optical,
            foreground: Arc::clone(&self.warmup.foreground),
        })?;
        Ok(true)
    }

    /// Consume the exact background Context, including its lazily prepared ROI families.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::retouch) fn retouch_feature_context(
        &self,
        params: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<Context> {
        let optical = self.resolve_optical_lut_for_params(params);
        self.retouch_feature_context_with_optical(params, canvas, optical)
    }

    pub(in crate::retouch) fn retouch_feature_context_with_optical(
        &self,
        params: &AdjustParams,
        canvas: (u32, u32),
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    ) -> Result<Context> {
        let started = std::time::Instant::now();
        let analysis = self.doc.analysis.as_ref().context("局部精修模型需要人像蒙版分析")?;
        if let Some(access) = self.retouch_prepare_access(params, optical.as_deref(), canvas)? {
            access.checkpoint()?;
            let context = access.cancel.with_current_operation_commit(&access.stamp, || {
                let epoch = access.epoch.lock().unwrap_or_else(|p| p.into_inner());
                anyhow::ensure!(*epoch == access.expected_epoch, "stale prepared Context");
                let mut state = access.cache.state.lock().unwrap_or_else(|p| p.into_inner());
                if state.scope.as_ref() != Some(&access.scope) { return Ok(None); }
                Ok(state.context.take().map(|(mut context, bytes)| {
                    state.stats.resident_bytes -= bytes;
                    context.analysis = Arc::clone(analysis);
                    context
                }))
            })?;
            if let Some(mut context) = context {
                // Background preparation has no decoded image. Bind the same
                // source-dependent protection field as a cold foreground render.
                if context.makeup_protect && self.doc.decoded.is_some() {
                    context.makeup_proxy = makeup_field(analysis, params.active_face, self.doc.decoded.as_deref());
                }
                if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
                    eprintln!("[retouch_prepare] phase=context foreground_hit=true wall_ms={:.6}",
                        started.elapsed().as_secs_f64() * 1000.0);
                }
                return Ok(context);
            }
        }
        let context = Context::new_with_optical(
            Arc::clone(analysis), params, canvas, optical, self.doc.decoded.as_deref(),
        )?;
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!("[retouch_prepare] phase=context foreground_hit=false wall_ms={:.6}",
                started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(context)
    }

    /// Refresh once per render after lazy Context creation, before feature execution. Region and
    /// different canvas sizes retain their existing path, including regions at origin (0, 0).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::retouch) fn bind_retouch_preprocess(
        &mut self,
        view: View,
        params: &AdjustParams,
        canvas: (u32, u32),
    ) -> Result<()> {
        let optical = self.resolve_optical_lut_for_params(params);
        self.bind_retouch_preprocess_with_optical(view, params, canvas, optical)
    }

    pub(in crate::retouch) fn bind_retouch_preprocess_with_optical(
        &mut self,
        view: View,
        params: &AdjustParams,
        canvas: (u32, u32),
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    ) -> Result<()> {
        let access = if matches!(view, View::Preview | View::Comparison) {
            self.retouch_prepare_access(params, optical.as_deref(), canvas)?
        } else {
            None
        };
        let Some(cache) = self.retouch.cache_mut(view) else {
            return Ok(());
        };
        let Some(context) = cache.features.as_mut() else {
            return Ok(());
        };
        if cache.origin != [0, 0]
            || context.origin != [0, 0]
            || (cache.base.width, cache.base.height) != canvas
            || context.canvas != canvas
        {
            context.prepare_access = None;
            return Ok(());
        }
        if let Some(access) = &access {
            let same_analysis = access.scope.analysis
                == self
                    .cache_hub
                    .analysis_component_digest_cached(&context.analysis);
            if context.prepare_geometry != access.scope.geometry || !same_analysis {
                *context = Context::new_with_optical(
                    Arc::clone(
                        self.doc
                            .analysis
                            .as_ref()
                            .context("missing preparation analysis")?,
                    ),
                    params,
                    canvas,
                    optical,
                    self.doc.decoded.as_deref(),
                )?;
                cache.roi_masks.clear();
                cache.skin_masks = [None, None];
            }
            context.analysis = Arc::clone(
                self.doc
                    .analysis
                    .as_ref()
                    .context("missing preparation analysis")?,
            );
            RetouchPreprocessCache::activate_locked(
                &mut access.cache.state.lock().unwrap_or_else(|p| p.into_inner()),
                &access.scope,
            );
        }
        context.prepare_access = access;
        Ok(())
    }

    pub fn cancel_retouch_preprocess(&self) {
        self.cache_hub.retouch_preprocess().invalidate();
    }

    #[cfg(test)]
    pub(crate) fn retouch_preprocess_stats(&self) -> RetouchPreprocessStats {
        self.cache_hub.retouch_preprocess().stats()
    }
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
