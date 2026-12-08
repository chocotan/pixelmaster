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
        let output = crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            TensorModel::BodyParser,
            prepared,
        )?;
        validate_outputs(output.descriptor())?;
        let mapping = pm_render_contract::ReadOnlyTensorBundle::from_received(
            output.as_fd().try_clone_to_owned()?,
            output.descriptor().clone(),
        )?;
        anyhow::ensure!(
            mapping
                .as_slice()
                .chunks_exact(4)
                .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
            "body v5 output contains non-finite values"
        );
        Ok(output)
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
        anyhow::ensure!(
            prepared.bundle.values().iter().all(|v| v.is_finite()),
            "body v5 input contains non-finite values"
        );
        let output = crate::owned_executor::execute_session(
            &mut self.session,
            TensorModel::BodyParser,
            prepared,
        )?;
        validate_outputs(output.descriptor())?;
        anyhow::ensure!(
            output.values().iter().all(|v| v.is_finite()),
            "body v5 output contains non-finite values"
        );
        Ok(output)
    }
}
fn validate_outputs(descriptor: &pm_render_contract::TensorBundleDescriptor) -> Result<()> {
    anyhow::ensure!(
        descriptor.slots.len() == 2,
        "body v5 requires semantic_logits and task_logits"
    );
    for (slot, channels) in [(0, 29), (1, 4)] {
        anyhow::ensure!(
            descriptor.slots.iter().any(|s| s.slot == slot
                && s.shape == [1, channels, 512, 384]
                && s.element_type == pm_render_contract::ElementType::F32),
            "body v5 output slot {slot} violates fixed F32 ABI"
        );
    }
    Ok(())
}

#[cfg(all(test, feature = "wgpu-backend"))]
#[path = "native_tests.rs"]
mod native_tests;

#[cfg(all(test, feature = "wgpu-backend"))]
#[test]
#[ignore = "existing ORT toy fixture is missing mandatory v5 metadata"]
fn owned_executor_toy() -> Result<()> {
    let session = crate::owned_executor::testing::session("BodyParser")?;
    anyhow::ensure!(
        BodyParser::from_session(session).is_err(),
        "legacy toy model must not masquerade as body v5"
    );
    Ok(())
}
