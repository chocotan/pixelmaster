use super::{
    transactions::Transactions, AiRegionPass, AiTicket, OwnedAiArtifact, OwnedTensorBundle,
    PostprocessPlan, PreparePlan, SourceEpoch,
};
use anyhow::{ensure, Result};
use pm_render_contract::{
    AiDiscardReason, AiTransaction, MappingDescriptor, TensorDirection, TensorModel,
};
use std::sync::Mutex;

#[derive(Clone, Debug)]
pub struct OwnedPreparedAiInput {
    pub transaction: AiTransaction,
    pub bundle: OwnedTensorBundle,
}
impl OwnedPreparedAiInput {
    pub fn validate(&self) -> Result<()> {
        self.transaction.validate()?;
        self.transaction
            .validate_bundle(self.bundle.descriptor(), TensorDirection::Input)?;
        ensure!(
            self.bundle.values().iter().all(|v| v.is_finite()),
            "prepared input contains non-finite values"
        );
        Ok(())
    }
}
/// Object-safe adaptation point: implement on an already-created caller-owned model session.
/// No model path, loading, registry or network behavior belongs in this trait.
pub trait OwnedModelExecutor {
    fn model(&self) -> TensorModel;
    fn execute_owned(&mut self, prepared: OwnedPreparedAiInput) -> Result<OwnedTensorBundle>;
}
/// Small metadata coordinator. Cancellation/source replacement can run on another thread
/// while the caller performs GPU work or inference; commit checks the exact ticket again.
pub struct HostTensorBridge {
    pub(super) transactions: Mutex<Transactions>,
}
impl HostTensorBridge {
    pub fn new(source: SourceEpoch) -> Result<Self> {
        Ok(Self {
            transactions: Mutex::new(Transactions::new(source)?),
        })
    }
    pub fn replace_source(&self, source: SourceEpoch) -> Result<()> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .replace_source(source)
    }
    pub fn begin(&self, t: AiTransaction) -> Result<AiTicket> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .begin(t)
    }
    pub fn check(&self, ticket: &AiTicket) -> Result<()> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .check(ticket)
    }
    pub fn cancel(&self, ticket: &AiTicket, reason: AiDiscardReason) -> Result<()> {
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .cancel(ticket, reason)
    }
    /// Caller must also check its GPU error scope/device state before `commit`.
    pub fn commit(&self, ticket: &AiTicket, artifact: OwnedAiArtifact) -> Result<OwnedAiArtifact> {
        artifact.validate()?;
        ensure!(
            &artifact.descriptor.transaction == ticket.transaction(),
            "artifact transaction differs from live ticket"
        );
        self.transactions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .finish(ticket)?;
        Ok(artifact)
    }
    pub fn prepare(
        &self,
        pass: &AiRegionPass,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ticket: &AiTicket,
        plan: &PreparePlan,
        source: &wgpu::Buffer,
        mask: Option<(&wgpu::Buffer, MappingDescriptor)>,
        reserved_bytes: u64,
    ) -> Result<OwnedPreparedAiInput> {
        self.check(ticket)?;
        ensure!(
            plan.transaction() == ticket.transaction(),
            "prepare plan differs from live ticket"
        );
        if plan.transaction().model == TensorModel::Lama {
            let (_, d) = mask.ok_or_else(|| anyhow::anyhow!("LaMa mask metadata required"))?;
            super::postprocess::check_image(
                d,
                plan.transaction(),
                [plan.source.width, plan.source.height],
                1,
                plan.transaction().auxiliary_revision,
            )?;
        }
        let gpu = pass.prepare(
            device,
            queue,
            plan,
            source,
            mask.map(|m| m.0),
            reserved_bytes,
        )?;
        let bundle = gpu.readback(
            device,
            queue,
            plan.resource_plan().staging_bytes + plan.resource_plan().host_bytes,
        )?;
        self.check(ticket)?;
        Ok(OwnedPreparedAiInput {
            transaction: ticket.transaction().clone(),
            bundle,
        })
    }
    /// Executes only after an explicit caller action. Errors invalidate the ticket.
    pub fn execute(
        &self,
        ticket: &AiTicket,
        executor: &mut dyn OwnedModelExecutor,
        prepared: OwnedPreparedAiInput,
    ) -> Result<OwnedTensorBundle> {
        self.check(ticket)?;
        ensure!(
            &prepared.transaction == ticket.transaction()
                && executor.model() == prepared.transaction.model,
            "owned executor/prepared transaction mismatch"
        );
        prepared.validate()?;
        let result = executor.execute_owned(prepared);
        match result {
            Ok(output) => {
                if let Err(error) = ticket
                    .transaction()
                    .validate_bundle(output.descriptor(), TensorDirection::Output)
                {
                    let _ = self.cancel(ticket, AiDiscardReason::Cancelled);
                    return Err(error.into());
                }
                self.check(ticket)?;
                Ok(output)
            }
            Err(error) => {
                let _ = self.cancel(ticket, AiDiscardReason::Cancelled);
                Err(error)
            }
        }
    }
    pub fn postprocess(
        &self,
        pass: &AiRegionPass,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ticket: &AiTicket,
        plan: &PostprocessPlan,
        output: &OwnedTensorBundle,
        original: Option<(&wgpu::Buffer, MappingDescriptor)>,
        mask: Option<(&wgpu::Buffer, MappingDescriptor)>,
        reserved_bytes: u64,
    ) -> Result<OwnedAiArtifact> {
        self.check(ticket)?;
        ensure!(
            &plan.transaction == ticket.transaction(),
            "postprocess plan differs from ticket"
        );
        let result =
            pass.postprocess(device, queue, plan, output, original, mask, reserved_bytes)?;
        self.check(ticket)?;
        Ok(result)
    }
}
