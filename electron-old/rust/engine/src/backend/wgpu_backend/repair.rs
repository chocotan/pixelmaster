//! Source/repair transaction guard spans submission, error checks and publication.
use super::*;
use pm_render_contract::RemoveDiagnostic;
impl WgpuBackend {
    pub(super) fn repair_call<T>(
        &self,
        call: impl FnOnce(&WgpuRenderEngine) -> Result<T>,
    ) -> Result<T> {
        let state = self.state()?;
        state
            .source
            .context("repair requires an active wgpu source")?;
        call(&self.engine)
    }
    pub(super) fn repair_replace(&self, patches: &[([u32; 4], Vec<u8>, bool)]) -> Result<()> {
        self.repair_call(|engine| {
            let (source_id, source_revision, inpaint_revision) = engine.repair_state()?;
            engine.replace_inpaint_patches(
                pm_gpu_engine::aux::repair::RepairEpoch {
                    source_id,
                    source_revision,
                    inpaint_revision,
                },
                patches,
            )?;
            Ok(())
        })
    }
    pub(super) fn repair_diagnostic(
        &self,
        width: u32,
        height: u32,
        sensitivity: u8,
        input: Option<&[u8]>,
    ) -> Result<Vec<u8>> {
        self.repair_call(|engine| {
            let (source_id, source_revision, inpaint_revision) = engine.repair_state()?;
            engine.remove_diagnostics(
                &RemoveDiagnostic {
                    source_id,
                    source_revision,
                    inpaint_revision,
                    width,
                    height,
                    sensitivity,
                    visualize: input.is_some(),
                },
                input,
            )
        })
    }
}
