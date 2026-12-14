use super::{plan, readback::Readback, JobReservation, OwnedF32Roi, RawOwnedInputs, RawOwnedJob};
use crate::{
    aux::{
        ai_region::{
            HostTensorBridge, OwnedModelExecutor, OwnedPreparedAiInput, OwnedTensorBundle,
            TensorValues,
        },
        raw_denoise::{RawDenoisePass, RawJobKey, RawResources},
    },
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::{
    AiTransaction, ElementType, MappingDescriptor, MappingRole, TensorDirection, TensorModel,
};

impl RawOwnedJob {
    fn guard(
        &self,
        ctx: &GpuContext,
        bridge: &HostTensorBridge,
        guard: &mut impl FnMut(&AiTransaction) -> Result<()>,
    ) -> Result<()> {
        ctx.check()?;
        for ticket in &self.tickets {
            bridge.check(ticket)?;
            guard(ticket.transaction())?;
            // A guard may observe/cause concurrent cancellation or replacement.
            bridge.check(ticket)?;
        }
        Ok(())
    }
    pub(super) fn run_checked(
        &self,
        ctx: &GpuContext,
        pass: &RawDenoisePass,
        bridge: &HostTensorBridge,
        executor: &mut dyn OwnedModelExecutor,
        inputs: RawOwnedInputs<'_>,
        reservation: JobReservation,
        guard: &mut impl FnMut(&AiTransaction) -> Result<()>,
    ) -> Result<OwnedF32Roi> {
        self.guard(ctx, bridge, guard)?;
        self.plan.validate_reservation(reservation)?;
        plan::validate_inputs(&self.prepared, &inputs)?;
        ensure!(
            executor.model() == TensorModel::RawNindBayer,
            "RAW owned executor model mismatch"
        );
        // Always unwind both error scopes, including validation/model/guard errors.
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self.compute(ctx, pass, bridge, executor, inputs, guard);
        ctx.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let oom = pollster::block_on(ctx.device.pop_error_scope());
        ensure!(
            validation.is_none() && oom.is_none(),
            "RAW GPU error: {validation:?} {oom:?}"
        );
        let candidate = result?;
        // Candidate construction cannot accept/commit tickets or mutate publication.
        self.guard(ctx, bridge, guard)?;
        Ok(candidate)
    }
    fn compute(
        &self,
        ctx: &GpuContext,
        pass: &RawDenoisePass,
        bridge: &HostTensorBridge,
        executor: &mut dyn OwnedModelExecutor,
        inputs: RawOwnedInputs<'_>,
        guard: &mut impl FnMut(&AiTransaction) -> Result<()>,
    ) -> Result<OwnedF32Roi> {
        let first = self.tickets[0].transaction();
        let key = RawJobKey {
            source_id: first.source_id,
            source_revision: first.source_revision,
            ai_revision: first.ai_revision,
        };
        let mut resources =
            RawResources::new(&ctx.device, self.prepared.clone(), self.plan.raw_gpu_bytes)?;
        let readback = Readback::new(ctx, self.plan.staging_bytes)?;
        resources.begin(&ctx.device, &ctx.queue, key)?;
        for (ticket, index) in self.tickets.iter().zip(self.prepared.tile_indices()) {
            self.guard(ctx, bridge, guard)?;
            pass.prepare(
                &ctx.device,
                &ctx.queue,
                &mut resources,
                key,
                *index,
                inputs.raw,
            )?;
            let input = resources.model_input(key)?;
            let values = readback.read(ctx, input.buffer, input.byte_len)?;
            let t = ticket.transaction();
            let bundle = OwnedTensorBundle::pack(
                t,
                TensorDirection::Input,
                vec![TensorValues {
                    slot: 0,
                    shape: input.shape.to_vec(),
                    values,
                }],
            )?;
            self.guard(ctx, bridge, guard)?;
            let prediction = bridge.execute(
                ticket,
                executor,
                OwnedPreparedAiInput {
                    transaction: t.clone(),
                    bundle,
                },
            )?;
            self.guard(ctx, bridge, guard)?;
            ensure!(
                prediction.descriptor().slots.len() == 1,
                "RAW requires exactly one prediction"
            );
            let (shape, values) = prediction.nchw(0)?;
            ensure!(shape == [1, 3, 1024, 1024], "RAW prediction shape mismatch");
            // finish rejects nonfinite values and retains the millionfold Raw gain.
            pass.finish(&ctx.device, &ctx.queue, &mut resources, key, *index, values)?;
        }
        // Bound queue-write overlap: release the last prediction upload before
        // blend uploads the original ROI (the plan reserves max, not their sum).
        ctx.device.poll(wgpu::Maintain::Wait);
        self.guard(ctx, bridge, guard)?;
        pass.develop(&ctx.device, &ctx.queue, &mut resources, key)?;
        let output = pass.blend(
            &ctx.device,
            &ctx.queue,
            &mut resources,
            key,
            inputs.original,
            self.amount,
        )?;
        let values = readback.read(ctx, output, self.prepared.resource_plan().blended_bytes)?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "RAW GPU candidate contains nonfinite values"
        );
        let region = self.prepared.output_region();
        Ok(OwnedF32Roi {
            descriptor: MappingDescriptor::tight(
                MappingRole::Sidecar,
                ElementType::F32,
                region[2],
                region[3],
                4,
                first.source_id,
                first.ai_revision,
            )?,
            region,
            transactions: self
                .tickets
                .iter()
                .map(|t| t.transaction().clone())
                .collect(),
            values: values.into(),
        })
    }
}
