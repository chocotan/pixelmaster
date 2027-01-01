//! Latest-pending scheduling, one admitted CPU job process-wide, and background
//! context materialization. No source pixels or foreground Session lock are retained.
use super::{
    scope::internal_preview_canvas, PrepareJob, RetouchPreprocessCache, CHECKPOINT_INTERVAL,
};
use crate::retouch::{
    features::Context,
    registry::{registered_prepare_stages, PreparePolicy},
};
use crate::{Recipe, Session};
use anyhow::{anyhow, Result};
use pm_engine::AdjustParams;
use std::sync::{atomic::Ordering, Arc, Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ScheduleIdentity {
    generation: u64,
    cancellation_generation: u64,
    document_epoch: u64,
}

impl Session {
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
}

impl RetouchPreprocessCache {
    pub(super) fn schedule(self: &Arc<Self>, mut job: PrepareJob) -> Result<()> {
        job.access.checkpoint()?;
        let start_worker = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());

            let identity = ScheduleIdentity {
                generation: state.generation,
                cancellation_generation: job.access.stamp.cancellation_generation(),
                document_epoch: job.access.expected_epoch,
            };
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
            state.scheduled_identity = Some(ScheduleIdentity {
                generation: state.generation,
                ..identity
            });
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

    fn wait_for_idle(job: &PrepareJob) -> Result<()> {
        job.access.checkpoint()?;
        while job.foreground.load(Ordering::Acquire) > 0 {
            std::thread::sleep(CHECKPOINT_INTERVAL);
            job.access.checkpoint()?;
        }
        Ok(())
    }

    fn prepare(&self, job: &PrepareJob) -> Result<()> {
        Self::wait_for_idle(job)?;

        let Some(mut reservation) = self.reserve_context(job) else {
            return Ok(());
        };
        // Context builds OutputToSourceMapper through the foreground dense cache.
        // Its role-aware request already prepares the exact warp guard views.
        let context_started = std::time::Instant::now();
        let context = Context::new_with_optical(
            Arc::clone(&job.analysis),
            &job.params,
            job.access.scope.canvas,
            job.optical.clone(),
            None,
        )?;
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!(
                "[retouch_prepare] phase=context background=true wall_ms={:.6}",
                context_started.elapsed().as_secs_f64() * 1000.0
            );
        }
        job.access.checkpoint()?;
        let (canvas_w, canvas_h) = job.access.scope.canvas;
        let skin_started = std::time::Instant::now();
        context.prebuild_skin_masks(canvas_w, canvas_h, job.params.active_face)?;
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!(
                "[retouch_prepare] phase=skin_masks background=true wall_ms={:.6}",
                skin_started.elapsed().as_secs_f64() * 1000.0
            );
        }
        job.access.checkpoint()?;
        let completed = Self::prepare_masks(job, &context)?;
        // A budget stop can still leave a useful context. Keep its incomplete
        // status so a future request may prepare the missing masks.
        reservation.publish(job, context, completed)
    }

    fn prepare_masks(job: &PrepareJob, context: &Context) -> Result<bool> {
        for spec in registered_prepare_stages() {
            let PreparePolicy::RoiMask { edge } = spec.prepare() else {
                continue;
            };
            for &roi in context.rois(spec.id.index()) {
                Self::wait_for_idle(job)?;
                if job
                    .access
                    .get_or_prepare(context, roi, roi.rect, edge, true)?
                    .is_none()
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn worker(self: Arc<Self>) {
        // Nested joins/par_iters stay on one CPU thread, separate from foreground's Rayon pool.
        static CPU_POOL: OnceLock<std::result::Result<rayon::ThreadPool, String>> = OnceLock::new();
        static CPU_ADMISSION: Mutex<()> = Mutex::new(());
        const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;
        let pool = CPU_POOL.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .stack_size(WORKER_STACK_BYTES)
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
                            std::thread::sleep(CHECKPOINT_INTERVAL);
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
