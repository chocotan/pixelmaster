//! LightCraft's pinned RawNIND Bayer weights, executed by PixelMaster's ONNX
//! runtime. All Bayer normalization, gain and image composition belong to AOT.
use crate::tensor_boundary::PreparedModelExecutor;
use anyhow::Result;
use ort::session::Session;
#[cfg(test)]
use pm_engine::PreparedAiInput;
#[cfg(test)]
use pm_render_contract::{SealedTensorBundle, TensorModel};

pub mod xtrans;
pub use xtrans::GreycardXTransDenoise;

pub struct RawNindDenoise {
    session: Session,
    identity: Option<RawNindIdentity>,
    stats: RawNindExecutionStats,
    #[cfg(feature = "wgpu-backend")]
    runtime_estimate: Option<RawNindRuntimeEstimate>,
    #[cfg(all(feature = "wgpu-backend", target_os = "linux"))]
    load_memory: calibration::LoadMemory,
}
impl RawNindDenoise {
    pub fn new(model_path: &str) -> Result<Self> {
        Self::load(model_path, false)
    }
    pub fn new_cpu(model_path: &str) -> Result<Self> {
        Self::load(model_path, true)
    }
    fn load(model_path: &str, cpu: bool) -> Result<Self> {
        let timing = pm_render_contract::raw_timing::RawTimer::start(
            pm_render_contract::raw_timing::RawPhase::ModelLoad);
        let model = Self::load_inner(model_path, cpu)?;
        observation::provider(&model);
        timing.finish(true);
        Ok(model)
    }
    fn load_inner(model_path: &str, cpu: bool) -> Result<Self> {
        #[cfg(all(feature = "wgpu-backend", target_os = "linux"))]
        let memory = calibration::LoadMeasurement::start(cpu)?;
        let path = std::path::Path::new(model_path);
        if let Some(filename) = path.file_name().and_then(|s| s.to_str()) {
            crate::model_manifest::ensure_not_retired(filename)?;
        }
        crate::model_manifest::verify_regular_nonempty_file(path)?;
        let stamp = pm_cache::FileStamp::from_path(path)?;
        let weights_sha256: String = stamp.digest().iter().map(|b| format!("{b:02x}")).collect();
        let (session, selection) =
            crate::session::pm_session_with_ep_assignments(model_path, cpu)?;
        let digest = crate::model_manifest::artifact_dependency_digest(
            &["rawnind_bayer.onnx"],
            "rawnind-bayer-gain-preserved-v1",
            "rawnind-f32-1x4x512x512-v1",
        )?;
        let identity =
            RawNindIdentity::loaded(&session, selection, weights_sha256, digest)?;
        Ok(Self {
            session,
            identity: Some(identity),
            stats: RawNindExecutionStats::default(),
            #[cfg(feature = "wgpu-backend")]
            runtime_estimate: None,
            #[cfg(all(feature = "wgpu-backend", target_os = "linux"))]
            load_memory: memory.finish()?,
        })
    }
    /// Evidence for this exact loaded object; no public constructor/deserializer exists.
    pub fn identity(&self) -> &RawNindIdentity {
        self.identity
            .as_ref()
            .expect("production RawNIND constructors always attest their session")
    }
    pub fn execution_stats(&self) -> RawNindExecutionStats {
        self.stats
    }
    pub fn allocator_observations(&self) -> Vec<RawNindAllocatorObservation> {
        let cuda = self.identity().registered_accelerator() == Some("CUDA")
            || self
                .identity()
                .graph_assignments()
                .iter()
                .any(|g| g.provider() == "CUDAExecutionProvider");
        observation::allocators(&self.session, cuda, self.identity().selected_cuda_device_id())
    }
    /// Hard-cap-only contract; existing sessions cannot enforce a total allocation cap.
    /// Callers that accept empirical accounting explicitly use calibrate_runtime_estimate instead.
    #[cfg(feature = "wgpu-backend")]
    pub fn owned_runtime_memory(
        &self,
    ) -> std::result::Result<
        pm_gpu_engine::aux::raw_denoise::job::ModelRuntimeMemory,
        RawNindRuntimeBudgetError,
    > {
        Err(RawNindRuntimeBudgetError::UnboundedSessionAllocations)
    }
    pub fn run_bayer_job(
        &mut self,
        engine: &dyn pm_engine::backend::RawDenoiseBackend,
        source_id: u64,
        source_revision: u64,
        raw: &pm_engine::raw::BayerRaw,
        crop: [u32; 4],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        use std::sync::atomic::Ordering;
        self.run_bayer_job_with_cancel(engine, source_id, source_revision, raw, crop, || {
            cancelled.load(Ordering::Acquire)
        })
    }
    pub fn run_bayer_job_with_cancel(
        &mut self,
        engine: &dyn pm_engine::backend::RawDenoiseBackend,
        source_id: u64,
        source_revision: u64,
        raw: &pm_engine::raw::BayerRaw,
        crop: [u32; 4],
        cancelled: impl Fn() -> bool,
    ) -> Result<()> {
        anyhow::ensure!(!cancelled(), "Bayer job cancelled");
        let metadata = engine.load_bayer(source_id, source_revision, raw, crop)?;
        let (analysis, tensor, revision) = engine.next_ai_revisions()?;
        for (i, [x, y]) in metadata
            .tiles(raw.width, raw.height)
            .into_iter()
            .enumerate()
        {
            let prepared = engine.prepare_bayer_tile(
                source_id,
                source_revision,
                analysis,
                tensor,
                revision,
                pm_render_contract::AiTransform {
                    identity: i as u64 + 1,
                    source_from_output: [1.0, 0.0, (x * 2) as f32, 0.0, 1.0, (y * 2) as f32],
                    output_width: raw.width,
                    output_height: raw.height,
                },
            )?;
            let transaction = prepared.transaction.clone();
            let result = (|| -> Result<()> {
                anyhow::ensure!(!cancelled(), "Bayer job cancelled");
                let output = self.execute_prepared(prepared)?;
                anyhow::ensure!(!cancelled(), "Bayer job cancelled");
                engine.postprocess_ai_output(transaction.clone(), output)?;
                Ok(())
            })();
            if let Err(error) = result {
                let _ = engine.cancel_ai_transaction(
                    transaction,
                    pm_render_contract::AiDiscardReason::Cancelled,
                );
                return Err(error);
            }
        }
        Ok(())
    }
}
#[cfg(feature = "wgpu-backend")]
mod calibration;
mod executor;
#[cfg(all(feature = "wgpu-backend", target_os = "linux"))]
mod native_memory;
mod observation;
#[cfg(feature = "wgpu-backend")]
pub use calibration::{RawNindCalibrationRun, RawNindRuntimeEstimate};
mod runtime;
pub(crate) use runtime::graph_assignments;
pub use observation::RawNindAllocatorObservation;
pub use runtime::{
    RawNindExecutionStats, RawNindGraphAssignment, RawNindIdentity, RawNindInputDevice,
    RawNindRuntimeBudgetError,
};
#[cfg(all(test, feature = "wgpu-backend"))]
mod runtime_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use pm_render_contract::{
        AiTransaction, AiTransform, ElementType, ReadOnlyTensorBundle, TensorBundleDescriptor,
        TensorDirection, TensorSlotDescriptor,
    };

    #[test]
    #[ignore = "requires the installed manifest-verified RawNIND model and ORT_DYLIB_PATH"]
    fn actual_rawnind_model_accepts_four_bayer_planes_and_seals_finite_camera_rgb() {
        let path = std::env::var("PM_RAWNIND_MODEL")
            .expect("PM_RAWNIND_MODEL must name installed weights");
        let mut model = RawNindDenoise::new(&path).unwrap();
        let transaction = AiTransaction {
            model: TensorModel::RawNindBayer,
            request_id: 11,
            source_id: 7,
            source_revision: 3,
            source_analysis_revision: 5,
            tensor_revision: 9,
            ai_revision: 10,
            auxiliary_revision: 12,
            transform: AiTransform {
                identity: 14,
                output_width: 1024,
                output_height: 1024,
                source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            },
        };
        let descriptor = TensorBundleDescriptor {
            byte_len: 4 * 512 * 512 * 4,
            source_id: 7,
            source_revision: 3,
            revision: 9,
            slots: vec![TensorSlotDescriptor {
                model: TensorModel::RawNindBayer,
                direction: TensorDirection::Input,
                request_id: 11,
                slot: 0,
                element_type: ElementType::F32,
                rank: 4,
                shape: vec![1, 4, 512, 512],
                offset: 0,
                length: 4 * 512 * 512 * 4,
                source_id: 7,
                source_revision: 3,
                revision: 9,
            }],
        };
        let input = 0.25f32.to_le_bytes().repeat(4 * 512 * 512);
        let mut previous = None;
        for _ in 0..2 {
            let sealed =
                SealedTensorBundle::create("pm-rawnind-contract-input", descriptor.clone(), &input)
                    .unwrap();
            let prepared = PreparedAiInput {
                transaction: transaction.clone(),
                bundle: ReadOnlyTensorBundle::from_received(sealed.into_fd(), descriptor.clone())
                    .unwrap(),
            };
            let output = model.execute_prepared(prepared).unwrap();
            transaction
                .validate_bundle(output.descriptor(), TensorDirection::Output)
                .unwrap();
            let output_descriptor = output.descriptor().clone();
            let mapping =
                ReadOnlyTensorBundle::from_received(output.into_fd(), output_descriptor).unwrap();
            let bundle = crate::tensor_boundary::ModelTensorBundle::from_mapping(mapping);
            let tensor = bundle
                .nchw_f32(TensorModel::RawNindBayer, TensorDirection::Output, 11, 0)
                .unwrap();
            assert!(
                tensor.iter().all(|v| v.is_finite()),
                "actual model must return finite camera RGB"
            );
            let mean = tensor.iter().map(|v| f64::from(*v)).sum::<f64>() / tensor.len() as f64;
            assert!(
                mean > 100_000.0 && mean < 400_000.0,
                "model retains declared millionfold nominal gain; got {mean}"
            );
            let values = tensor.iter().copied().collect::<Vec<_>>();
            if let Some(old) = previous {
                assert_eq!(values, old, "fixed input inference must be repeatable");
            }
            previous = Some(values);
        }
    }
}
