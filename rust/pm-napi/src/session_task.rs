//! Queue stamps are captured synchronously by the exported method, before libuv queues work.
use super::*;
use napi::{
    bindgen_prelude::{ToNapiValue, TypeName},
    Task,
};

pub struct SessionTask<T> {
    state: Arc<Mutex<Session>>,
    analysis: Arc<RwLock<Option<PhotoAnalysisHandle>>>,
    stamp: pm_sdk::OperationStamp,
    cancel: CancellationToken,
    op: Option<Box<dyn FnOnce(&mut Session) -> anyhow::Result<T> + Send>>,
}
impl<T> SessionTask<T> {
    pub(super) fn new(
        state: Arc<Mutex<Session>>,
        analysis: Arc<RwLock<Option<PhotoAnalysisHandle>>>,
        stamp: pm_sdk::OperationStamp,
        cancel: CancellationToken,
        op: impl FnOnce(&mut Session) -> anyhow::Result<T> + Send + 'static,
    ) -> Self {
        Self {
            state,
            analysis,
            stamp,
            cancel,
            op: Some(Box::new(op)),
        }
    }
}
impl<T: Send + ToNapiValue + TypeName + 'static> Task for SessionTask<T> {
    type Output = T;
    type JsValue = T;
    fn compute(&mut self) -> Result<T> {
        let op = self
            .op
            .take()
            .ok_or_else(|| napi_err("SDK task already consumed"))?;
        self.cancel.check_stamp(&self.stamp).map_err(dto::sdk_err)?;
        let lock_started = std::time::Instant::now();
        let mut session = self
            .state
            .lock()
            .map_err(|_| napi_err("SDK session lock poisoned"))?;
        session.set_lock_wait_ms(lock_started.elapsed().as_secs_f64() * 1000.0);
        let result = session.with_operation(self.stamp.clone(), op);
        update_analysis_snapshot(&session, &self.analysis);
        result.map_err(dto::sdk_err)
    }
    fn resolve(&mut self, _env: Env, output: T) -> Result<T> {
        Ok(output)
    }
}

/// Only snapshot/publication hold Session; model/cache I/O and persistence do not.
pub(super) fn run_analysis_session(
    state: &Mutex<Session>,
    snapshot: &RwLock<Option<PhotoAnalysisHandle>>,
    stamp: pm_sdk::OperationStamp,
    prepare: impl FnOnce(&mut Session) -> anyhow::Result<Option<pm_sdk::PreparedAnalysisJob>>,
) -> anyhow::Result<Option<pm_sdk::AnalysisSummary>> {
    let job = {
        let mut session = state.lock().map_err(|_| anyhow!("SDK session lock poisoned"))?;
        session.with_operation(stamp.clone(), prepare)?
    };
    let Some(job) = job else { return Ok(None); };
    let outcome = Session::run_prepared_analysis(job)?;
    let summary = {
        let mut session = state.lock().map_err(|_| anyhow!("SDK session lock poisoned"))?;
        let summary = session.with_operation(stamp, |s| s.commit_prepared_analysis(outcome.clone()))?;
        update_analysis_snapshot(&session, snapshot);
        summary
    };
    tokio::task::spawn_blocking(move || outcome.persist());
    Ok(Some(summary))
}

pub(super) fn update_analysis_snapshot(
    session: &Session,
    snapshot: &RwLock<Option<PhotoAnalysisHandle>>,
) {
    let latest = session.analysis_snapshot();
    if let Ok(mut guard) = snapshot.write() {
        let same = match (guard.as_ref(), latest.as_ref()) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            *guard = latest;
        }
    }
}
