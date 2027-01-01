//! Direct display can decline a request without completing a render. Keep its
//! telemetry separate from RenderInvocation and from the window's presentation.
use crate::{perf_trace, SdkCancellation};
use anyhow::Result;
use std::time::Instant;

#[derive(Debug)]
pub(crate) enum Route {
    Grade,
    Portrait,
    BeautyL3,
    ZoomNative,
    ZoomProjector,
}

#[derive(Debug)]
pub(crate) enum Reason {
    UnsupportedMode,
    BackendUnavailable,
    AnalysisNotReady,
    SourceNotReady,
    CanvasMismatch,
    InvalidRegion,
    UnsupportedTarget,
    Busy,
    RoiNotResident,
    NoActiveStages,
    MaterialNotReady,
    MaterialMismatch,
    InexactStage,
    IncompleteCoverage,
    ZoomRequiresViewport,
    ProjectorNotReady,
    DeviceMismatch,
}

pub(crate) enum Attempt {
    Submitted(Route),
    Declined(Reason),
}

impl Attempt {
    /// Only the backend's non-resident ROI requests a transparent fallback.
    /// Delay cache invalidation or a second GPU pass until the first pass succeeds.
    pub(crate) fn from_render(
        result: Result<()>,
        on_ready: impl FnOnce() -> Route,
    ) -> Result<Self> {
        match result {
            Ok(()) => Ok(Self::Submitted(on_ready())),
            Err(err) if err.is::<pm_engine::DisplayRoiNotResident>() => {
                Ok(Self::Declined(Reason::RoiNotResident))
            }
            Err(err) => Err(err),
        }
    }
}

/// Report once per public attempt, including early exits. A submission only
/// identifies the encoded pass, which can be an intermediate pre-warp texture.
pub(crate) fn observe(
    trace_id: u64,
    entry: &'static str,
    target: &wgpu::Texture,
    interactive: bool,
    submit: impl FnOnce() -> Result<Attempt>,
) -> Result<bool> {
    let _scope = perf_trace::enter(trace_id);
    let started = perf_trace::enabled().then(Instant::now);
    let result = submit();
    if let Some(start) = started {
        let attempt_ms = start.elapsed().as_secs_f64() * 1000.0;
        let status = match &result {
            Ok(Attempt::Submitted(route)) => format!("submitted route={route:?}"),
            Ok(Attempt::Declined(reason)) => format!("declined reason={reason:?}"),
            Err(err) if err.is::<SdkCancellation>() => "cancelled".into(),
            Err(_) => "error".into(),
        };
        perf_trace::emit(
            "sdk_display",
            &format!(
                "entry={entry} status={status} width={} height={} interactive={interactive} attempt_ms={attempt_ms:.2}",
                target.width(),
                target.height(),
            ),
        );
    }
    result.map(|attempt| matches!(attempt, Attempt::Submitted(_)))
}
