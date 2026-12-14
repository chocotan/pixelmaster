//! RAW-only, synchronous request observations. Background threads have no active request.
//! All durations are host wall time. Children are contained in their named parent, never additive to it.
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, rc::Rc, time::Instant};

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelTiming {
    pub attempts: u64,
    pub completed: u64,
    pub wall_ms: f64,
}
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunStats {
    pub attempts: u64,
    pub completed: u64,
    pub wall_ms: f64,
    pub input_copy_ms: f64,
    pub run_ms: f64,
    pub output_copy_ms: f64,
    pub run_attempts: u64,
    pub run_completed: u64,
}
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RawCalibrationTiming {
    pub measurement: ModelTiming,
    /// Warmup runs only; not production image predictions.
    pub runs: RunStats,
}
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RawWindowTiming {
    pub prepare_ms: f64,
    pub input_readback_ms: f64,
    pub output_upload_ms: f64,
    pub develop_ms: f64,
    pub spool_write_ms: f64,
}
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RawReplayTiming {
    pub operation: ModelTiming,
    pub source_read_ms: f64,
    pub dcp_prepare_ms: f64,
    pub dcp_encode_ms: f64,
    /// Blend, optional DCP application and readback; DCP is not inferred from this interval.
    pub blend_readback_ms: f64,
    pub spool_write_ms: f64,
}
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RawProviderTiming {
    pub model: String,
    pub weights_sha256: String,
    pub load_session_id: u64,
    pub graph_providers: Vec<String>,
    pub selected_cuda_device_id: Option<i32>,
    pub gpu_uuid: Option<String>,
}
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RawProfileCounters {
    pub wall_ms: f64,
    /// The entire RAW prepare returned successfully, including final guard/publication.
    pub success: bool,
    pub model_load: ModelTiming,
    pub calibration: RawCalibrationTiming,
    pub inference: RunStats,
    pub windows: RawWindowTiming,
    pub replay: RawReplayTiming,
    /// F32 reader reconstruction; contained in replay.operation for accepted-source rebuilds.
    pub source_build: ModelTiming,
    /// Final guarded source acceptance; does not include source construction or replay.
    pub publication: ModelTiming,
    pub provider: Option<RawProviderTiming>,
}
impl RawProfileCounters {
    pub fn ort_run_ms(&self) -> f64 {
        self.calibration.runs.run_ms + self.inference.run_ms
    }
}

#[derive(Clone)]
struct Active {
    profile: Rc<RefCell<RawProfileCounters>>,
    calibration: Rc<RefCell<usize>>,
}
thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}
/// Owned by one synchronous RAW prepare call, never a cumulative/global counter delta.
/// Rc intentionally prevents moving a scope/timer to an unrelated worker thread.
pub struct RawRequestScope {
    active: Active,
    previous: Option<Active>,
    started: Instant,
}
impl RawRequestScope {
    pub fn start() -> Self {
        let active = Active {
            profile: Rc::new(RefCell::new(RawProfileCounters::default())),
            calibration: Rc::new(RefCell::new(0)),
        };
        let previous = ACTIVE.with(|slot| slot.replace(Some(active.clone())));
        Self { active, previous, started: Instant::now() }
    }
    pub fn finish(self, success: bool) -> RawProfileCounters {
        let mut profile = self.active.profile.borrow_mut();
        profile.wall_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        profile.success = success;
        profile.clone()
    }
}
impl Drop for RawRequestScope {
    fn drop(&mut self) {
        ACTIVE.with(|slot| { slot.replace(self.previous.take()); });
    }
}
#[derive(Clone, Copy)]
pub enum RawPhase {
    ModelLoad,
    Calibration,
    Execution,
    InputCopy,
    OrtRun,
    OutputCopy,
    WindowPrepare,
    InputReadback,
    OutputUpload,
    Develop,
    SpoolWrite,
    ReplaySpoolWrite,
    Replay,
    SourceRead,
    DcpPrepare,
    DcpEncode,
    BlendReadback,
    SourceBuild,
    Publication,
}
pub struct RawTimer {
    active: Option<Active>,
    started: Instant,
    phase: RawPhase,
    calibration: bool,
    success: bool,
}
impl RawTimer {
    pub fn start(phase: RawPhase) -> Self {
        let active = ACTIVE.with(|slot| slot.borrow().clone());
        let calibration = active.as_ref().is_some_and(|active| *active.calibration.borrow() > 0);
        if matches!(phase, RawPhase::Calibration) {
            if let Some(active) = &active { *active.calibration.borrow_mut() += 1; }
        }
        Self { active, started: Instant::now(), phase, calibration, success: false }
    }
    pub fn finish(mut self, success: bool) { self.success = success; }
}
impl Drop for RawTimer {
    fn drop(&mut self) {
        let Some(active) = &self.active else { return; };
        let ms = self.started.elapsed().as_secs_f64() * 1000.0;
        let mut profile = active.profile.borrow_mut();
        let runs = if self.calibration { &mut profile.calibration.runs } else { &mut profile.inference };
        match self.phase {
            RawPhase::Execution => record(&mut runs.attempts, &mut runs.completed, &mut runs.wall_ms, ms, self.success),
            RawPhase::InputCopy => runs.input_copy_ms += ms,
            RawPhase::OrtRun => record(&mut runs.run_attempts, &mut runs.run_completed, &mut runs.run_ms, ms, self.success),
            RawPhase::OutputCopy => runs.output_copy_ms += ms,
            RawPhase::ModelLoad | RawPhase::Calibration | RawPhase::Replay | RawPhase::SourceBuild | RawPhase::Publication => {
                let timing = match self.phase {
                    RawPhase::ModelLoad => &mut profile.model_load,
                    RawPhase::Calibration => {
                        *active.calibration.borrow_mut() -= 1;
                        &mut profile.calibration.measurement
                    }
                    RawPhase::SourceBuild => &mut profile.source_build,
                    RawPhase::Publication => &mut profile.publication,
                    _ => &mut profile.replay.operation,
                };
                record(&mut timing.attempts, &mut timing.completed, &mut timing.wall_ms, ms, self.success);
            }
            RawPhase::WindowPrepare => profile.windows.prepare_ms += ms,
            RawPhase::InputReadback => profile.windows.input_readback_ms += ms,
            RawPhase::OutputUpload => profile.windows.output_upload_ms += ms,
            RawPhase::Develop => profile.windows.develop_ms += ms,
            RawPhase::SpoolWrite => profile.windows.spool_write_ms += ms,
            RawPhase::ReplaySpoolWrite => profile.replay.spool_write_ms += ms,
            RawPhase::SourceRead => profile.replay.source_read_ms += ms,
            RawPhase::DcpPrepare => profile.replay.dcp_prepare_ms += ms,
            RawPhase::DcpEncode => profile.replay.dcp_encode_ms += ms,
            RawPhase::BlendReadback => profile.replay.blend_readback_ms += ms,
        }
    }
}
fn record(attempts: &mut u64, completed: &mut u64, wall: &mut f64, ms: f64, success: bool) {
    *attempts += 1;
    *completed += u64::from(success);
    *wall += ms;
}
pub fn measure<T, E>(phase: RawPhase, operation: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    let timer = RawTimer::start(phase);
    let result = operation();
    timer.finish(result.is_ok());
    result
}
pub fn observe_provider(provider: RawProviderTiming) {
    ACTIVE.with(|slot| {
        if let Some(active) = slot.borrow().as_ref() {
            active.profile.borrow_mut().provider = Some(provider);
        }
    });
}

#[cfg(test)]
#[path = "raw_timing_tests.rs"]
mod tests;
