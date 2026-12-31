//! Ordered retouch lifecycle. Exchanges borrow request data; StageCache owns no pixels.
use super::*;
use crate::retouch::registry::{PostPolicy, PreparePolicy, StageCacheBoundary, StageSpec};
use pm_render_contract::{StageCoverage, StageExecutionRecord, ViewportRect};

mod cache;
mod input;
mod model;
mod process;
mod reuse;
mod shared;
#[cfg(test)]
mod tests;

use cache::StageCache;
use input::RunningInput;
use model::ModelRuntime;

/// The existing immutable request/geometry contract, shared by foreground and prebake callers.
/// Material slots remain in RetouchRuntime: Cache, ROI masks/inputs, endpoints and shared deltas.
#[derive(Clone)]
pub(super) struct FrameExchange<'a> {
    pub request: request_cache::PersistentStageCtx<'a>,
    pub(super) exact_activation: [bool; COUNT],
    pub geom_key: &'a str,
    pub cross_geom_key: Option<String>,
    pub rect: ViewportRect,
    pub halo: u32,
    pub sub: SparseSubParams,
    pub filter: Option<&'a [bool; COUNT]>,
    pub completeness: Option<sync_prebake::ClosureCompleteness>,
    schedule: crate::execution::RetouchSchedule,
}

impl<'a> FrameExchange<'a> {
    pub(super) fn new(
        request: request_cache::PersistentStageCtx<'a>,
        geom_key: &'a str,
        rect: ViewportRect,
        sub: SparseSubParams,
        filter: Option<&'a [bool; COUNT]>,
        completeness: Option<sync_prebake::ClosureCompleteness>,
    ) -> Self {
        let active = std::array::from_fn(|i| request.strengths[i] != 0.0);
        let schedule = crate::execution::RetouchSchedule::plan(&active, filter)
            .expect("built-in retouch stage dependency graph must be acyclic");
        let halo = HALO
            * (0..COUNT)
                .filter(|&i| active[i] && is_tiled_stage(i))
                .count() as u32;
        Self {
            request,
            exact_activation: [false; COUNT],
            geom_key,
            rect,
            sub,
            filter,
            completeness,
            halo,
            schedule,
            cross_geom_key: geom_key
                .rsplit_once(':')
                .map(|(head, _)| format!("{head}:cross_scale")),
        }
    }

    fn stage(&self, exec_pos: usize, id: StageId) -> StageExchange {
        let spec = id.spec();
        debug_assert_eq!(
            spec.prepare_cache_boundary(),
            StageCacheBoundary::GeometryAndSemantics
        );
        debug_assert_eq!(
            spec.process_cache_boundary(),
            StageCacheBoundary::OrderedUpstreamPixels
        );
        StageExchange {
            spec,
            access: std::cell::Cell::new(None),
            exec_pos,
            wave: self.schedule.wave_of_stage[id.index()],
            upstream: feature_upstream_for_view_mode_sub(
                self.request.strengths,
                self.sub,
                id.index(),
                self.request.view,
                true,
            ),
            coverage: match self.request.view {
                View::Region { .. }
                    if self.completeness != Some(sync_prebake::ClosureCompleteness::Complete) =>
                {
                    StageCoverage::Partial {
                        covered_rect: self.rect,
                    }
                }
                _ => StageCoverage::Complete,
            },
        }
    }
}

/// Per-stage dependencies and publication contract; no copies of image/mask arrays.
struct StageExchange {
    spec: &'static StageSpec,
    access: std::cell::Cell<Option<crate::execution::CacheAccess>>,
    exec_pos: usize,
    wave: usize,
    upstream: Vec<f32>,
    coverage: StageCoverage,
}

impl StageExchange {
    fn index(&self) -> usize {
        self.spec.id.index()
    }

    fn record(
        &self,
        provider: &str,
        outcome: &str,
        reason: &str,
        coverage: Option<StageCoverage>,
        fallback: bool,
    ) -> StageExecutionRecord {
        StageExecutionRecord {
            stage_id: self.spec.id.component_id().into(),
            execution_provider: provider.into(),
            cache_outcome: outcome.into(),
            hit_miss_reason: format!("{reason}_wave_{}", self.wave),
            coverage,
            gpu_fallback: fallback,
        }
    }
}

/// Already postprocessed in forward order by the registered ROI/tiled adapter.
/// Endpoint reuse never bypasses the current strength's downstream compose.
struct ProcessedStage {
    data: StageData,
    feature_deltas: Option<Vec<features::CachedFeatureDelta512>>,
    provider: String,
    fallback: bool,
    raw_hit: bool,
    _model: Option<model::AcquiredModel>,
}

pub(super) fn execute(session: &mut Session, frame: &FrameExchange<'_>) -> Result<()> {
    let mut input = RunningInput::default();
    let runtime = ModelRuntime::new(session, frame);
    execute_with(session, frame, |session, frame, stage| {
        process::process_stage(session, frame, stage, &mut input, &runtime)
    })
}

/// The provider seam replaces only computation in tests; lookup, cascade and commit stay real.
fn execute_with(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    mut compute: impl FnMut(&mut Session, &FrameExchange<'_>, &StageExchange) -> Result<ProcessedStage>,
) -> Result<()> {
    let mut fallback_count = 0;
    let mut primary_provider = None;
    let registry = session.materials.registry.clone();
    let active = std::array::from_fn(|i| frame.request.strengths[i] != 0.0);
    let schedule = registry
        .plan_retouch(&active, frame.filter)
        .map_err(anyhow::Error::from)?;
    pm_ai::portrait_trace::event("retouch_plan", || {
        serde_json::json!({
            "waves": schedule.waves.len(),
            "active_stages": schedule.waves.iter().map(Vec::len).sum::<usize>(),
            "total_stages": COUNT,
            "max_depth": schedule.remaining_depth.iter().copied().max().unwrap_or(0),
        })
    });
    let exact = frame.exact_activation.contains(&true).then(|| FrameExchange {
        request: request_cache::PersistentStageCtx { interactive: false, ..frame.request },
        ..frame.clone()
    });
    for ((exec_pos, &i), registered) in EXEC_ORDER.iter().enumerate().zip(registry.retouch_stages()) {
        let spec = &STAGE_SPECS[i];
        debug_assert_eq!(registered.id, spec.id.component_id());
        let filtered_out = frame.filter.is_some_and(|filter| !filter[i]);
        let needs_proven_noop = filtered_out
            && matches!(frame.request.view, View::Region { .. })
            && frame.request.strengths[i] != 0.0
            && !spec.id.is_tiled();
        // Pruned inactive stages bypass StageExchange/upstream allocation and CacheObservation locks,
        // while keeping canonical EXEC_ORDER diagnostics intact.
        if !schedule.included[i] && !needs_proven_noop && session.cancel.check().is_ok() {
            let (outcome, reason, identity) = if filtered_out {
                (
                    "not_required",
                    "outside_stage_closure",
                    crate::execution::IdentityReason::NotRequired,
                )
            } else {
                (
                    "identity",
                    "zero_strength",
                    crate::execution::IdentityReason::ZeroStrength,
                )
            };
            session.diagnostics.stages.push(StageExecutionRecord {
                stage_id: registered.id.into(),
                execution_provider: "Identity".into(),
                cache_outcome: outcome.into(),
                hit_miss_reason: format!("{reason}_wave_{}", schedule.wave_of_stage[i]),
                coverage: None,
                gpu_fallback: false,
            });
            crate::execution::record_request_stage(
                session,
                crate::execution::StageTrace {
                    stage_id: registered.id,
                    elapsed: std::time::Duration::ZERO,
                    cache_lookups: Vec::new(),
                    state: crate::execution::StageState::Identity(identity),
                    contract: spec.materials(),
                    materials: Default::default(),
                },
            );
            continue;
        }
        let frame = exact.as_ref().filter(|_| frame.exact_activation[i]).unwrap_or(frame);
        let stage = frame.stage(exec_pos, spec.id);
        let started = Instant::now();
        let record_start = session.diagnostics.stages.len();
        let observation = crate::execution::request_observation(session);
        let inherited = observation.take();
        let inherited_materials = observation.take_materials();
        let mut result: Result<()> = (|| {
            session.cancel.check()?;
            if StageCache::new(session).enter(frame, &stage)? {
                return Ok(());
            }
            StageCache::new(session).trace_inputs(frame, &stage);
            if StageCache::new(session).lookup(frame, &stage)? {
                shared::offer(session, frame, &stage);
                return Ok(());
            }
            let output = compute(session, frame, &stage)?;
            if output.provider == "Cpu"
                && session.config.backend != crate::config::Backend::Cpu
                && !pm_ai::session::pm_ai_cpu_enabled()
            {
                fallback_count += 1;
            } else if output.provider != "Cpu" && output.provider != "Cached" {
                primary_provider.get_or_insert_with(|| output.provider.clone());
            }
            let reusable = !output.fallback;
            StageCache::new(session).commit(frame, &stage, output)?;
            session.cancel.check()?;
            if reusable {
                shared::offer(session, frame, &stage);
            }
            Ok(())
        })();
        use crate::execution::{IdentityReason, MaterialError, StageState, StageTrace};
        let state_result: Result<StageState> = (|| {
            Ok(if let Err(error) = &result {
                StageState::Failed(if error.is::<crate::SdkCancellation>() { MaterialError::Cancelled }
                    else { MaterialError::ProducerFailed(format!("{error:#}")) })
            } else {
                let record = session.diagnostics.stages.get(record_start).context("retouch stage returned no execution record")?;
                pm_ai::portrait_trace::event("retouch_stage", || serde_json::json!({
                    "preset": spec.preset.key(), "provider": record.execution_provider,
                    "outcome": record.cache_outcome, "reason": record.hit_miss_reason,
                }));
                if pm_ai::perf_trace::enabled() {
                    let infer_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let status = if record.execution_provider == "Identity" || record.execution_provider == "NoOp" {
                        "skipped"
                    } else if record.execution_provider == "Cached" {
                        "cached"
                    } else {
                        "ran"
                    };
                    let (tiles, active_px, max_delta_u8) = if status == "ran" || status == "cached" {
                        let cache_ref = match frame.request.view {
                            View::Region { .. } => session.retouch.region_caches.last(),
                            v => session.retouch.caches[v.slot()].as_ref(),
                        };
                        cache_ref
                            .and_then(|c| c.stages[i].as_ref().map(|st| trace_stage_data_stats(&st.data, c, i)))
                            .unwrap_or((0, 0, 0))
                    } else {
                        (0, 0, 0)
                    };
                    pm_ai::perf_trace::emit(
                        "retouch_stage",
                        &format!(
                            "stage={} status={status} provider={} reason={} degree={:.1} tiles={tiles} infer_ms={infer_ms:.2} active_px={active_px} max_delta_u8={max_delta_u8}",
                            spec.id.component_id(),
                            record.execution_provider,
                            record.hit_miss_reason,
                            frame.request.strengths[i],
                        ),
                    );
                }
                if record.execution_provider == "Identity" {
                    StageState::Identity(if record.cache_outcome == "identity" { IdentityReason::ZeroStrength }
                        else { IdentityReason::NotRequired })
                } else {
                    let material = StageCache::new(session).output(frame, &stage)
                        .context("FalseHit: retouch reported ready without binding stage material")?;
                    crate::execution::request_observation(session).output_identity(material.clone());
                    StageState::Ready { access: stage.access.get().context("retouch binding has no access result")?,
                        artifact: material.id().context("retouch output has no allocation identity")?, producer: stage.spec.id.component_id() }
                }
            })
        })();
        let state = state_result.unwrap_or_else(|error| {
            let state = StageState::Failed(MaterialError::ProducerFailed(format!("{error:#}")));
            result = Err(error);
            state
        });
        let observation = crate::execution::request_observation(session);
        let lookups = observation.take();
        let materials = observation.take_materials();
        observation.restore(inherited_materials);
        for access in inherited { observation.record(access); }
        crate::execution::record_request_stage(session, StageTrace {
            stage_id: registered.id, elapsed: started.elapsed(), cache_lookups: lookups, state,
            contract: stage.spec.materials(), materials,
        });
        if let Err(error) = result {
            let cancelled = error.is::<crate::SdkCancellation>();
            if pm_ai::perf_trace::enabled() {
                pm_ai::perf_trace::emit(
                    "retouch_stage",
                    &format!(
                        "stage={} status={} infer_ms={:.2} error={:?}",
                        spec.id.component_id(),
                        if cancelled { "cancelled" } else { "failed" },
                        started.elapsed().as_secs_f64() * 1000.0,
                        format!("{error:#}"),
                    ),
                );
            }
            session.diagnostics.stages.push(stage.record(
                "None",
                if cancelled { "cancelled" } else { "failed" },
                if cancelled {
                    "request_cancelled"
                } else {
                    "stage_error"
                },
                None,
                false,
            ));
            finish_records(session, primary_provider, fallback_count);
            return Err(error);
        }
    }
    finish_records(session, primary_provider, fallback_count);
    Ok(())
}

fn finish_records(session: &mut Session, primary: Option<String>, fallbacks: u32) {
    if let Some(provider) = primary {
        session.diagnostics.timings.provider = Some(provider);
    } else if fallbacks > 0 {
        session.diagnostics.timings.provider = Some("Cpu".into());
    } else if session.diagnostics.timings.provider.is_none() {
        if session.config.backend == crate::config::Backend::Cpu {
            session.diagnostics.timings.provider = Some("Cpu".into());
        } else if session
            .diagnostics.stages
            .iter()
            .any(|r| !matches!(r.execution_provider.as_str(), "Identity" | "None"))
        {
            session.diagnostics.timings.provider = Some("Cuda".into());
        }
    }
    session
        .diagnostics.contract
        .transient_cpu_stage_fallbacks = fallbacks;
    session.diagnostics.contract.stage_providers = session.diagnostics.stages.clone();
}

fn trace_stage_data_stats(data: &StageData, cache: &Cache, stage_idx: usize) -> (usize, usize, u8) {
    match data {
        StageData::Sparse(patches) => {
            let mut active = 0usize;
            let mut max_u8 = 0u8;
            for p in patches {
                for px in p.delta.chunks_exact(3) {
                    let m = px[0].abs().max(px[1].abs()).max(px[2].abs()) * 255.0;
                    if m >= 1.0 {
                        active += 1;
                    }
                    let q = m.round().clamp(0.0, 255.0) as u8;
                    if q > max_u8 {
                        max_u8 = q;
                    }
                }
            }
            (patches.len(), active, max_u8)
        }
        StageData::Gpu512(batch) => {
            let mut active = 0usize;
            let mut max_u8 = 0u8;
            for d in &batch.deltas {
                for (px, &m) in d.delta_512.chunks_exact(3).zip(d.mask_512.iter()) {
                    if m <= 0.0 {
                        continue;
                    }
                    let mag = px[0].abs().max(px[1].abs()).max(px[2].abs()) * 255.0;
                    if mag >= 1.0 {
                        active += 1;
                    }
                    let q = mag.round().clamp(0.0, 255.0) as u8;
                    if q > max_u8 {
                        max_u8 = q;
                    }
                }
            }
            (batch.deltas.len(), active, max_u8)
        }
        StageData::QygV21(d) => d.trace_stats(),
        StageData::EyelidV2(d) => d.trace_stats(),
        StageData::SkinDbFlat(d) | StageData::SkinDbStereo(d) => d.trace_stats(),
        StageData::SxbV2Fold(d) | StageData::SxbV2Shadow(d) => d.trace_stats(),
        StageData::JwV6(d) => d.trace_stats(),
        StageData::Wrinkles323(d) => d.trace_stats(),
        StageData::CwV6(d) => d.trace_stats(),
        StageData::Full(Pixels::Memory(ep)) => {
            let mask_slot = StageId::from_index(stage_idx).and_then(|id| match id.spec().exec {
                ExecKind::TiledFullFrame { mask_slot } => Some(mask_slot.index()),
                _ => None,
            });
            let mask = mask_slot.and_then(|s| match cache.skin_masks[s].as_ref() {
                Some(Pixels::Memory(m)) => Some(m.as_slice()),
                _ => None,
            });
            let mut active = 0usize;
            let mut max_u8 = 0u8;
            let base = &cache.base.rgba;
            let n = (ep.len() / 3).min(base.len() / 4);
            for p in 0..n {
                let m = mask.map_or(1.0, |ms| ms[p]);
                if m <= 0.0 {
                    continue;
                }
                let ep_k = p * 3;
                let b_k = p * 4;
                let d = ((ep[ep_k] * 255.0 - f32::from(base[b_k])).abs())
                    .max((ep[ep_k + 1] * 255.0 - f32::from(base[b_k + 1])).abs())
                    .max((ep[ep_k + 2] * 255.0 - f32::from(base[b_k + 2])).abs())
                    * m;
                if d >= 1.0 {
                    active += 1;
                }
                let q = d.round().clamp(0.0, 255.0) as u8;
                if q > max_u8 {
                    max_u8 = q;
                }
            }
            (1, active, max_u8)
        }
        StageData::Full(Pixels::Disk { .. }) => (1, 0, 0),
        StageData::Glasses(d) => d.trace_stats(),
        StageData::Textured(d) => d.trace_stats(),
        StageData::Hyq(_)
        | StageData::Qyd(_)
        | StageData::ClothesWrinkle(_)
        | StageData::HairSmooth(_)
        | StageData::Teeth(_)
        | StageData::Jawline(_) => (1, 0, 0),
    }
}
