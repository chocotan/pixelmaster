use super::RawNindDenoise;
use anyhow::Result;
use pm_render_contract::{SealedTensorBundle, TensorModel};
use pm_render_contract::raw_timing::{RawPhase, RawTimer};
impl crate::tensor_boundary::PreparedModelExecutor for RawNindDenoise {
    fn model(&self) -> TensorModel {
        TensorModel::RawNindBayer
    }
    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<SealedTensorBundle> {
        let timing = RawTimer::start(RawPhase::Execution);
        super::observation::provider(self);
        let input = &prepared.bundle.descriptor().slots;
        anyhow::ensure!(
            input.len() == 1
                && input[0].shape == [1, 4, 512, 512]
                && input[0].element_type == pm_render_contract::ElementType::F32,
            "RawNIND input must be AOT-prepared RGGB f32 [1,4,512,512]"
        );
        self.stats.begin()?;
        let output = crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            TensorModel::RawNindBayer,
            prepared,
        )?;
        let slots = &output.descriptor().slots;
        anyhow::ensure!(
            slots.len() == 1
                && slots[0].shape == [1, 3, 1024, 1024]
                && slots[0].element_type == pm_render_contract::ElementType::F32,
            "RawNIND output must be camera RGB f32 [1,3,1024,1024]"
        );
        self.stats.complete();
        timing.finish(true);
        Ok(output)
    }
}
#[cfg(feature = "wgpu-backend")]
impl crate::owned_executor::OwnedModelExecutor for RawNindDenoise {
    fn model(&self) -> TensorModel {
        TensorModel::RawNindBayer
    }
    fn execute_owned(
        &mut self,
        prepared: crate::owned_executor::OwnedPreparedAiInput,
    ) -> Result<crate::owned_executor::OwnedTensorBundle> {
        let timing = RawTimer::start(RawPhase::Execution);
        super::observation::provider(self);
        prepared.validate()?;
        anyhow::ensure!(
            prepared.transaction.model == TensorModel::RawNindBayer,
            "RawNIND owned model mismatch"
        );
        let (shape, _) = prepared.bundle.nchw(0)?;
        anyhow::ensure!(
            shape == [1, 4, 512, 512],
            "RawNIND owned input must be f32 [1,4,512,512]"
        );
        self.stats.begin()?;
        let output = crate::owned_executor::execute_session(
            &mut self.session,
            TensorModel::RawNindBayer,
            prepared,
        )?;
        self.stats.complete();
        timing.finish(true);
        Ok(output)
    }
}
#[cfg(all(test, feature = "wgpu-backend"))]
#[test]
#[ignore = "real ORT toy fixture; run ml/tools/verify_owned_executor.sh"]
fn owned_executor_toy() -> Result<()> {
    crate::owned_executor::testing::compare(TensorModel::RawNindBayer, |session| RawNindDenoise {
        session,
        identity: None,
        stats: super::RawNindExecutionStats::default(),
        runtime_estimate: None,
        #[cfg(target_os = "linux")]
        load_memory: super::calibration::LoadMemory::default(),
    })
}
