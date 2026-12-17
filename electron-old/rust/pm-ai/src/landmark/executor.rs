use super::Landmark106;
use anyhow::Result;
use pm_render_contract::{SealedTensorBundle, TensorModel};
impl crate::tensor_boundary::PreparedModelExecutor for Landmark106 {
    fn model(&self) -> TensorModel {
        TensorModel::Landmark
    }
    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<SealedTensorBundle> {
        crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            TensorModel::Landmark,
            prepared,
        )
    }
}
#[cfg(feature = "wgpu-backend")]
impl crate::owned_executor::OwnedModelExecutor for Landmark106 {
    fn model(&self) -> TensorModel {
        TensorModel::Landmark
    }
    fn execute_owned(
        &mut self,
        prepared: crate::owned_executor::OwnedPreparedAiInput,
    ) -> Result<crate::owned_executor::OwnedTensorBundle> {
        crate::owned_executor::execute_session(&mut self.session, TensorModel::Landmark, prepared)
    }
}
#[cfg(all(test, feature = "wgpu-backend"))]
#[test]
#[ignore = "real ORT toy fixture; run ml/tools/verify_owned_executor.sh"]
fn owned_executor_toy() -> Result<()> {
    crate::owned_executor::testing::compare(TensorModel::Landmark, |session| Landmark106 {
        session,
    })
}
