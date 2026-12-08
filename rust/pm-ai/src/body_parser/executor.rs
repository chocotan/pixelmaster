use super::BodyParser;
use anyhow::Result;
use pm_render_contract::{SealedTensorBundle, TensorModel};
impl crate::tensor_boundary::PreparedModelExecutor for BodyParser {
    fn model(&self) -> TensorModel {
        TensorModel::BodyParser
    }
    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<SealedTensorBundle> {
        prepared.transaction.validate()?;
        prepared.transaction.validate_bundle(
            prepared.bundle.descriptor(),
            pm_render_contract::TensorDirection::Input,
        )?;
        let slots = &prepared.bundle.descriptor().slots;
        anyhow::ensure!(
            slots.len() == 1
                && slots[0].slot == 0
                && slots[0].shape == [1, 3, 1024, 768]
                && slots[0].element_type == pm_render_contract::ElementType::F32,
            "BodyParser prepared input differs from model NCHW contract [1,3,1024,768]"
        );
        anyhow::ensure!(
            prepared
                .bundle
                .as_slice()
                .chunks_exact(4)
                .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
            "BodyParser prepared input contains non-finite values"
        );
        crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            TensorModel::BodyParser,
            prepared,
        )
    }
}
#[cfg(feature = "wgpu-backend")]
impl crate::owned_executor::OwnedModelExecutor for BodyParser {
    fn model(&self) -> TensorModel {
        TensorModel::BodyParser
    }
    fn execute_owned(
        &mut self,
        prepared: crate::owned_executor::OwnedPreparedAiInput,
    ) -> Result<crate::owned_executor::OwnedTensorBundle> {
        crate::owned_executor::execute_session(&mut self.session, TensorModel::BodyParser, prepared)
    }
}
#[cfg(all(test, feature = "wgpu-backend"))]
#[path = "native_tests.rs"]
mod native_tests;

#[cfg(all(test, feature = "wgpu-backend"))]
#[test]
#[ignore = "real ORT toy fixture; run ml/tools/verify_owned_executor.sh"]
fn owned_executor_toy() -> Result<()> {
    crate::owned_executor::testing::compare(TensorModel::BodyParser, |session| BodyParser {
        session,
        cached_frame: None,
    })
}
