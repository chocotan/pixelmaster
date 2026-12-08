//! One bounded RAW ROI, caller-owned ONNX session, candidate only.
//! No model loading, transport, transaction registry or publication lives here.
mod execute;
mod plan;
pub(crate) mod readback;

use super::PreparedRaw;
use crate::aux::ai_region::{AiTicket, HostTensorBridge, OwnedModelExecutor};
use crate::GpuContext;
use anyhow::Result;
pub use plan::{JobReservation, ModelRuntimeMemory, OwnedJobPlan};
use pm_render_contract::{AiTransaction, MappingDescriptor};
use std::sync::Arc;

/// Borrowed immutable original U16 source and developed original ROI.
/// The original's descriptor uses the source revision, not the candidate AI revision.
pub struct RawOwnedInputs<'a> {
    pub raw: &'a [u16],
    pub original_descriptor: MappingDescriptor,
    pub original_region: [u32; 4],
    pub original: &'a [f32],
}

/// Successful computation is NOT acceptance. The parent must atomically recheck
/// every transaction and source/metadata/ROI key under its publication guard.
#[derive(Clone, Debug)]
pub struct OwnedF32Roi {
    descriptor: MappingDescriptor,
    region: [u32; 4],
    transactions: Vec<AiTransaction>,
    values: Arc<[f32]>,
}
impl OwnedF32Roi {
    pub fn descriptor(&self) -> MappingDescriptor {
        self.descriptor
    }
    /// Absolute oriented rectangle, relative to the developed full sensor.
    pub fn region(&self) -> [u32; 4] {
        self.region
    }
    pub fn transactions(&self) -> &[AiTransaction] {
        &self.transactions
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
    pub fn shared_values(&self) -> Arc<[f32]> {
        self.values.clone()
    }
}

/// Tickets must correspond, in order, to PreparedRaw's canonical tile indices.
/// Their model, source/analysis/tensor/AI/aux epochs must agree; request IDs differ.
/// shortcut: adjacent ROIs can repeat shared NN tiles; add bounded prediction
/// replay in the full-image caller before claiming full-sensor orchestration.
pub struct RawOwnedJob {
    prepared: PreparedRaw,
    tickets: Vec<AiTicket>,
    amount: f32,
    plan: OwnedJobPlan,
}
impl RawOwnedJob {
    pub fn new(prepared: PreparedRaw, tickets: Vec<AiTicket>, amount: f32) -> Result<Self> {
        plan::validate_tickets(&prepared, &tickets, amount)?;
        let plan = OwnedJobPlan::new(&prepared)?;
        Ok(Self {
            prepared,
            tickets,
            amount,
            plan,
        })
    }
    pub fn prepared(&self) -> &PreparedRaw {
        &self.prepared
    }
    pub fn resource_plan(&self) -> &OwnedJobPlan {
        &self.plan
    }
    pub fn tickets(&self) -> &[AiTicket] {
        &self.tickets
    }

    /// `reservation` is an already charged share of the caller's ONE global
    /// GPU/host budget (including other residents), not a new independent pool.
    /// `guard` checks current request/tensor/AI/aux/transform and metadata/ROI keys
    /// against each exact transaction. It must be quick and release parent locks
    /// before returning. It runs before/after NN and after GPU error completion.
    /// HostTensorBridge additionally checks cancellation and source/analysis.
    /// Any error discards all this job's live tickets; success leaves them live
    /// for the parent's final atomic publication decision. Never calls commit.
    pub fn run(
        &self,
        ctx: &GpuContext,
        pass: &super::RawDenoisePass,
        bridge: &HostTensorBridge,
        executor: &mut dyn OwnedModelExecutor,
        inputs: RawOwnedInputs<'_>,
        reservation: JobReservation,
        mut guard: impl FnMut(&AiTransaction) -> Result<()>,
    ) -> Result<OwnedF32Roi> {
        let result = self.run_checked(ctx, pass, bridge, executor, inputs, reservation, &mut guard);
        if result.is_err() {
            for ticket in &self.tickets {
                let _ = bridge.cancel(ticket, pm_render_contract::AiDiscardReason::Cancelled);
            }
        }
        result
    }
}
