//! Strict FP32 file-based native sessions. Each graph validates its own port contract.
use super::{
    accelerated_providers_for_device, active_cuda_device_id,
    apply_shared_session_options_for_device, configured_conv_algo_search, ensure_ort_dylib,
    record_session_cuda_shrink_device, standalone_cpu_forced, CudaExecutionPolicy,
};
use anyhow::Result;
use ort::session::{builder::GraphOptimizationLevel, Session};
use std::path::Path;

/// ORT represents a dynamic dimension by a negative extent.
pub(crate) fn dim_matches(actual: i64, expected: i64) -> bool {
    actual == expected || actual < 0
}

pub(crate) fn load_native(
    path: &Path,
    tag: &str,
    validate: impl Fn(&Session) -> Result<()>,
) -> Result<(Session, &'static str, ())> {
    ensure_ort_dylib()?;
    if !standalone_cpu_forced() {
        let policy = CudaExecutionPolicy {
            conv_algo_search: configured_conv_algo_search(),
            conv_max_workspace: false,
            strict_fp32: true,
        };
        for (kind, cuda_dev, ep) in
            accelerated_providers_for_device(policy, active_cuda_device_id(), None)
        {
            let attempt = Session::builder()
                .map_err(|e| anyhow::anyhow!("{tag} builder: {e:?}"))
                .and_then(|b| apply_shared_session_options_for_device(b, cuda_dev))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow::anyhow!("{tag} opt: {e:?}"))
                })
                .and_then(|b| {
                    b.with_intra_threads(1)
                        .map_err(|e| anyhow::anyhow!("{tag} intra: {e:?}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ep])
                        .map_err(|e| anyhow::anyhow!("{tag} EP {}: {e:?}", kind.label()))
                })
                .and_then(|mut b| {
                    b.commit_from_file(path)
                        .map_err(|e| anyhow::anyhow!("{tag} load {}: {e:?}", path.display()))
                });
            if let Ok(session) = attempt {
                if validate(&session).is_ok() {
                    record_session_cuda_shrink_device(&session, cuda_dev);
                    return Ok((session, kind.label(), ()));
                }
            }
        }
    }
    let cpu_ep = ort::ep::CPU::default().build().error_on_failure();
    let mut builder = apply_shared_session_options_for_device(
        Session::builder().map_err(|e| anyhow::anyhow!("{tag} CPU builder: {e:?}"))?,
        None,
    )?
    .with_optimization_level(GraphOptimizationLevel::Level3)
    .map_err(|e| anyhow::anyhow!("{tag} CPU opt: {e:?}"))?
    .with_intra_threads(6)
    .map_err(|e| anyhow::anyhow!("{tag} intra threads: {e:?}"))?
    .with_inter_threads(1)
    .map_err(|e| anyhow::anyhow!("{tag} inter threads: {e:?}"))?
    .with_execution_providers([cpu_ep])
    .map_err(|e| anyhow::anyhow!("{tag} CPU EP: {e:?}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("{tag} CPU load {}: {e:?}", path.display()))?;
    validate(&session)?;
    record_session_cuda_shrink_device(&session, None);
    Ok((session, "CPU", ()))
}
