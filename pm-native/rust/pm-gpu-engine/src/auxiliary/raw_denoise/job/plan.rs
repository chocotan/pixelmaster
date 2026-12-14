use super::{PreparedRaw, RawOwnedInputs};
use crate::aux::ai_region::AiTicket;
use anyhow::{ensure, Context, Result};
use pm_render_contract::{AiTransaction, ElementType, TensorModel};
use std::collections::HashSet;

/// Explicit caller estimate/limit for its existing session and provider. Zero GPU
/// residency is appropriate only for a CPU-only executor. Runtime is not measured
/// or capped by this module; the caller must select a truthful runtime bound.
#[derive(Clone, Copy, Debug)]
pub struct ModelRuntimeMemory {
    pub gpu_bytes: u64,
    pub host_bytes: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct JobReservation {
    pub gpu_bytes: u64,
    pub host_bytes: u64,
    pub runtime: ModelRuntimeMemory,
}
#[derive(Clone, Debug)]
pub struct OwnedJobPlan {
    pub raw_gpu_bytes: u64,
    pub staging_bytes: u64,
    /// Conservative queue-write residency; wgpu/driver allocator overhead excluded.
    pub upload_bytes: u64,
    /// Includes borrowed original source/ROI, gather scratch, owned/ORT copies
    /// and candidate Vec->Arc peak. Runtime is added explicitly at reservation.
    pub host_bytes: u64,
}
impl OwnedJobPlan {
    pub(super) fn new(p: &PreparedRaw) -> Result<Self> {
        let r = p.resource_plan();
        let host_bytes = sum(&[
            p.descriptor().byte_len,
            r.base_bytes,
            r.raw_bytes,
            8192,                   // exact integer gather and x/y coordinate vectors
            2 * r.input_bytes,      // owned input and ORT ndarray
            3 * r.prediction_bytes, // retained output plus two host-copy payloads
            2 * r.blended_bytes,    // readback Vec and final Arc
        ])?;
        Ok(Self {
            raw_gpu_bytes: r.total_bytes,
            staging_bytes: r.readback_bytes,
            upload_bytes: (r.raw_bytes + r.prediction_bytes).max(r.base_bytes) + 1024,
            host_bytes,
        })
    }
    pub fn required_gpu_bytes(&self, runtime: ModelRuntimeMemory) -> Result<u64> {
        sum(&[
            self.raw_gpu_bytes,
            self.staging_bytes,
            self.upload_bytes,
            runtime.gpu_bytes,
        ])
    }
    pub fn required_host_bytes(&self, runtime: ModelRuntimeMemory) -> Result<u64> {
        ensure!(
            runtime.host_bytes > 0,
            "explicit nonzero model runtime host accounting required"
        );
        sum(&[self.host_bytes, runtime.host_bytes])
    }
    pub fn validate_reservation(&self, r: JobReservation) -> Result<()> {
        ensure!(
            r.gpu_bytes >= self.required_gpu_bytes(r.runtime)?,
            "RAW owned GPU reservation insufficient"
        );
        ensure!(
            r.host_bytes >= self.required_host_bytes(r.runtime)?,
            "RAW owned host reservation insufficient"
        );
        Ok(())
    }
}
fn sum(values: &[u64]) -> Result<u64> {
    values.iter().try_fold(0u64, |a, b| {
        a.checked_add(*b)
            .context("RAW owned memory accounting overflow")
    })
}

pub(super) fn same_epoch(a: &AiTransaction, b: &AiTransaction) -> bool {
    (
        a.model,
        a.source_id,
        a.source_revision,
        a.source_analysis_revision,
        a.tensor_revision,
        a.ai_revision,
        a.auxiliary_revision,
    ) == (
        b.model,
        b.source_id,
        b.source_revision,
        b.source_analysis_revision,
        b.tensor_revision,
        b.ai_revision,
        b.auxiliary_revision,
    )
}
pub(super) fn validate_tickets(p: &PreparedRaw, tickets: &[AiTicket], amount: f32) -> Result<()> {
    ensure!(
        amount.is_finite() && (0.0..=1.0).contains(&amount),
        "RAW amount must be in [0,1]"
    );
    ensure!(
        tickets.len() == p.tile_indices().len(),
        "RAW canonical tile ticket count mismatch"
    );
    let first = tickets
        .first()
        .context("RAW tile tickets missing")?
        .transaction();
    let d = p.descriptor();
    let mut requests = HashSet::new();
    for (ticket, index) in tickets.iter().zip(p.tile_indices()) {
        ticket
            .check()
            .map_err(|r| anyhow::anyhow!("discarded RAW ticket: {r:?}"))?;
        let t = ticket.transaction();
        t.validate()?;
        let [x, y] = p.tile_origin(*index)?;
        ensure!(
            t.model == TensorModel::RawNindBayer
                && same_epoch(first, t)
                && t.source_id == d.source_id
                && t.source_revision == d.revision,
            "RAW model/source/analysis/tensor/AI/auxiliary epoch mismatch"
        );
        ensure!(requests.insert(t.request_id), "RAW duplicate request ID");
        ensure!(
            t.transform.identity == *index as u64 + 1
                && t.transform.output_width == d.width
                && t.transform.output_height == d.height
                && t.transform.source_from_output
                    == [1.0, 0.0, (x * 2) as f32, 0.0, 1.0, (y * 2) as f32],
            "RAW transform differs from canonical tile/source extent"
        );
    }
    Ok(())
}
pub(super) fn validate_inputs(p: &PreparedRaw, inputs: &RawOwnedInputs<'_>) -> Result<()> {
    let d = p.descriptor();
    let o = inputs.original_descriptor;
    o.validate()?;
    let region = p.output_region();
    ensure!(
        inputs.original_region == region
            && o.source_id == d.source_id
            && o.revision == d.revision
            && o.element_type == ElementType::F32
            && o.channels == 4
            && o.width == region[2]
            && o.height == region[3]
            && o.row_stride_bytes == u64::from(o.width) * 16,
        "RAW original source/revision/ROI/f32 layout mismatch"
    );
    ensure!(
        inputs.raw.len() as u64 * 2 == d.byte_len,
        "RAW U16 source length mismatch"
    );
    ensure!(
        inputs.original.len() as u64 * 4 == o.byte_len
            && inputs.original.iter().all(|v| v.is_finite()),
        "RAW original length/nonfinite mismatch"
    );
    Ok(())
}
