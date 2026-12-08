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
    op: Option<Box<dyn FnOnce(&mut Session) -> anyhow::Result<T> + Send>>,
}
impl<T> SessionTask<T> {
    pub(super) fn new(
        state: Arc<Mutex<Session>>,
        analysis: Arc<RwLock<Option<PhotoAnalysisHandle>>>,
        stamp: pm_sdk::OperationStamp,
        op: impl FnOnce(&mut Session) -> anyhow::Result<T> + Send + 'static,
    ) -> Self {
        Self {
            state,
            analysis,
            stamp,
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
        let mut session = self
            .state
            .lock()
            .map_err(|_| napi_err("SDK session lock poisoned"))?;
        let result = session.with_operation(self.stamp.clone(), op);
        update_analysis_snapshot(&session, &self.analysis);
        result.map_err(dto::sdk_err)
    }
    fn resolve(&mut self, _env: Env, output: T) -> Result<T> {
        Ok(output)
    }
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
