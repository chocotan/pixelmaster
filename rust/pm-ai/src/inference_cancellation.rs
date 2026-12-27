//! Per-operation ORT termination, shared with the SDK without owning a Session lock.
use ort::session::RunOptions;
use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

#[derive(Clone, Default)]
pub struct InferenceCancellation(Arc<Inner>);
#[derive(Default)]
struct Inner {
    cancelled: AtomicBool,
    active: Mutex<Option<Arc<RunOptions>>>,
}
thread_local! { static CURRENT: RefCell<Option<InferenceCancellation>> = const { RefCell::new(None) }; }
impl InferenceCancellation {
    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::Release);
        if let Some(options) = self
            .0
            .active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            let _ = options.terminate();
        }
    }
    pub fn enter(&self) -> InferenceScope {
        InferenceScope(CURRENT.with(|current| current.replace(Some(self.clone()))))
    }
}
/// Restores the calling thread's previous inference scope on every exit path.
pub struct InferenceScope(Option<InferenceCancellation>);
impl Drop for InferenceScope {
    fn drop(&mut self) {
        CURRENT.with(|current| {
            current.replace(self.0.take());
        });
    }
}
/// Holds RunOptions alive until ORT exits, including racing cancellation.
pub struct InferenceRun {
    pub options: Arc<RunOptions>,
    owner: Option<InferenceCancellation>,
}
impl InferenceRun {
    pub fn new() -> ort::Result<Self> {
        Self::new_with_cuda(None)
    }

    pub fn new_with_cuda(cuda_device_id: Option<i32>) -> ort::Result<Self> {
        let mut options = RunOptions::new()?;
        if std::env::var_os("PM_DISABLE_CUDA_SHRINK").is_none() {
            if let Some(dev) = cuda_device_id {
                let _ = options.set("memory.enable_memory_arena_shrinkage", &format!("gpu:{dev}"));
            }
        }
        let options = Arc::new(options);
        let owner = CURRENT.with(|current| current.borrow().clone());
        if let Some(token) = &owner {
            let mut active = token.0.active.lock().unwrap_or_else(|p| p.into_inner());
            *active = Some(options.clone());
            if token.0.cancelled.load(Ordering::Acquire) {
                options.terminate()?;
            }
        }
        Ok(Self { options, owner })
    }
}
impl Drop for InferenceRun {
    fn drop(&mut self) {
        if let Some(owner) = &self.owner {
            let mut active = owner.0.active.lock().unwrap_or_else(|p| p.into_inner());
            if active
                .as_ref()
                .is_some_and(|options| Arc::ptr_eq(options, &self.options))
            {
                *active = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires verified retouch models, ORT_DYLIB_PATH and a selected CUDA device"]
    fn actual_ort_termination_recovers_and_persists_optimized_graph() -> anyhow::Result<()> {
        use crate::retouch_endpoint::{
            RetouchEndpointModel, RetouchExecutionProvider, RetouchPreset, SourceRgb,
        };
        let directory = std::env::var("PM_RETOUCH_MODELS")?;
        let cache = std::path::PathBuf::from(std::env::var("PM_RETOUCH_TEST_CACHE")?);
        let mut model = RetouchEndpointModel::new_accelerated(
            RetouchPreset::FaceSkinUnify,
            crate::model_paths::resolve_retouch_paths(
                std::path::Path::new(&directory),
                "face_skin_unify",
            ),
        )?;
        model.set_cache_dir(Some(cache.clone()));
        model.prewarm()?;
        anyhow::ensure!(
            model.execution_provider() == Some(RetouchExecutionProvider::Cuda),
            "CUDA provider required for this selected-device test: {:?}",
            model.cuda_fallback_reason()
        );
        let token = InferenceCancellation::default();
        let operation = token.clone();
        let worker = std::thread::spawn(move || {
            let scope = operation.enter();
            let input = SourceRgb::new(1024, 1024, vec![0.3; 1024 * 1024 * 3]).unwrap();
            let result = model.prepare(&input);
            drop(scope);
            (model, result.map(|_| ()))
        });
        let started = std::time::Instant::now();
        while token.0.active.lock().unwrap().is_none() {
            anyhow::ensure!(
                started.elapsed() < std::time::Duration::from_secs(20),
                "ORT run did not start"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        token.cancel();
        let (mut model, result) = worker
            .join()
            .map_err(|_| anyhow::anyhow!("ORT worker panicked"))?;
        let error = result
            .err()
            .ok_or_else(|| anyhow::anyhow!("ORT run completed before termination"))?;
        anyhow::ensure!(
            format!("{error:#}")
                .to_ascii_lowercase()
                .contains("terminate"),
            "unexpected ORT error: {error:#}"
        );
        let input=SourceRgb::new(32,32,vec![0.3;32*32*3])?;
        let expected=model.prepare(&input)?.endpoint().pixels().to_vec();
        let graph=std::fs::read_dir(cache.join("optimized-retouch"))?.filter_map(|entry|entry.ok())
            .map(|entry|entry.path()).find(|path|path.extension().is_some_and(|value|value=="ort"))
            .ok_or_else(||anyhow::anyhow!("optimized ORT graph was not persisted"))?;
        let modified=std::fs::metadata(&graph)?.modified()?;
        drop(model);
        let mut cached=RetouchEndpointModel::new_accelerated(RetouchPreset::FaceSkinUnify,
            crate::model_paths::resolve_retouch_paths(std::path::Path::new(&directory),"face_skin_unify"))?;
        cached.set_cache_dir(Some(cache));
        assert_eq!(cached.prepare(&input)?.endpoint().pixels(),expected);
        assert_eq!(std::fs::metadata(graph)?.modified()?,modified,"a valid optimized graph must be loaded, not recompiled");
        Ok(())
    }

    #[test]
    fn scopes_restore_the_outer_operation() {
        let a = InferenceCancellation::default();
        let b = InferenceCancellation::default();
        let outer = a.enter();
        {
            let _inner = b.enter();
            assert!(CURRENT.with(|v| Arc::ptr_eq(&v.borrow().as_ref().unwrap().0, &b.0)));
        }
        assert!(CURRENT.with(|v| Arc::ptr_eq(&v.borrow().as_ref().unwrap().0, &a.0)));
        drop(outer);
        assert!(CURRENT.with(|v| v.borrow().is_none()));
    }
}
