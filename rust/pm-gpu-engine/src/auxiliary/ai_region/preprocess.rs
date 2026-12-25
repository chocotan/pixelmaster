use super::{
    pipeline::{check_buffer, groups, upload_uniform},
    resources::storage,
    uniform::Uniform,
    AiRegionPass, GpuPreparedTensor, ResourcePlan,
};
use anyhow::{ensure, Result};
use pm_render_contract::{
    AiTransaction, ElementType, MappingDescriptor, TensorBundleDescriptor, TensorDirection,
    TensorModel, TensorSlotDescriptor,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// Native ai_prepare_host: input is already rendered/cropped RGBA8; affine is NOT applied here.
    Letterbox,
    /// Native AiPrepareAffine: packed RGB bilinear, black border for Landmark; edge otherwise.
    Affine,
}
#[derive(Clone, Debug)]
pub struct PreparePlan {
    pub(super) transaction: AiTransaction,
    pub(super) source: MappingDescriptor,
    pub(super) uniform: Uniform,
    pub(super) descriptor: TensorBundleDescriptor,
    pub(super) plan: ResourcePlan,
    pub(super) native_aot: bool,
}
impl PreparePlan {
    pub fn new(
        transaction: AiTransaction,
        source: MappingDescriptor,
        sampling: Sampling,
    ) -> Result<Self> {
        Self::build(transaction, source, sampling, false)
    }

    /// Replay the development-only AOT math. Body512 remains ineligible for owned inference.
    pub fn native_aot(
        transaction: AiTransaction,
        source: MappingDescriptor,
        sampling: Sampling,
    ) -> Result<Self> {
        Self::build(transaction, source, sampling, true)
    }

    fn build(
        transaction: AiTransaction,
        source: MappingDescriptor,
        sampling: Sampling,
        native_aot: bool,
    ) -> Result<Self> {
        transaction.validate()?;
        source.validate()?;
        ensure!(
            source.element_type == ElementType::U8
                && source.channels == 4
                && source.row_stride_bytes == u64::from(source.width) * 4,
            "AI preparation source must be tight packed RGBA8"
        );
        ensure!(
            source.source_id == transaction.source_id
                && source.revision == transaction.source_revision,
            "AI preparation source revision differs from transaction"
        );
        ensure!(
            transaction.model != TensorModel::RawNindBayer,
            "RawNIND requires the independent raw_denoise plugin"
        );
        ensure!(
            sampling != Sampling::Affine
                || (transaction.model != TensorModel::BodyParser
                    && transaction.model != TensorModel::Lama),
            "native affine normalization is not defined for BodyParser or LaMa"
        );
        let body_triangle = transaction.model == TensorModel::BodyParser && !native_aot;
        let (w, h) = if native_aot {
            transaction.model.aot_input_extent()
        } else {
            transaction.model.input_extent()
        };
        if sampling == Sampling::Affine {
            ensure!(
                [
                    transaction.transform.output_width,
                    transaction.transform.output_height
                ] == [w, h],
                "direct affine output must retain model extent"
            );
            validate_affine_range(&transaction.transform.source_from_output, w, h)?;
        }
        let scale = (w as f32 / source.width as f32).min(h as f32 / source.height as f32);
        let sw = (source.width as f32 * scale + 0.5).floor().max(1.0) as u32;
        let sh = (source.height as f32 * scale + 0.5).floor().max(1.0) as u32;
        let image_bytes = u64::from(w) * u64::from(h) * 12;
        let mut slots = vec![slot(&transaction, 0, 3, w, h, 0)];
        let mut bytes = image_bytes;
        if transaction.model == TensorModel::Lama {
            slots.push(slot(&transaction, 1, 1, w, h, image_bytes));
            bytes += u64::from(w) * u64::from(h) * 4;
        }
        let descriptor = TensorBundleDescriptor {
            byte_len: bytes,
            source_id: transaction.source_id,
            source_revision: transaction.source_revision,
            revision: transaction.tensor_revision,
            slots,
        };
        transaction.validate_bundle(&descriptor, TensorDirection::Input)?;
        let a = transaction.transform.source_from_output;
        let uniform = Uniform {
            source: [source.width, source.height, 0, 0],
            output: [w, h, 3, 1],
            params: [
                model_index(transaction.model),
                u32::from(sampling == Sampling::Affine),
                u32::from(body_triangle),
                0,
            ],
            row0: [a[0], a[1], a[2], 0.0],
            row1: [a[3], a[4], a[5], 0.0],
            letterbox: [scale, ((w - sw) / 2) as f32, ((h - sh) / 2) as f32, 0.0],
        };
        let intermediate = if body_triangle {
            u64::from(source.width) * u64::from(h) * 12
        } else {
            0
        };
        let plan = ResourcePlan::new(bytes + intermediate, bytes, bytes * 2)?;
        Ok(Self {
            transaction,
            source,
            uniform,
            descriptor,
            plan,
            native_aot,
        })
    }
    pub fn transaction(&self) -> &AiTransaction {
        &self.transaction
    }
    pub fn resource_plan(&self) -> &ResourcePlan {
        &self.plan
    }
    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }
}
impl AiRegionPass {
    /// `mask` stores one u32 per U8 sample; selected Body crop is already gamma RGBA8.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &PreparePlan,
        source: &wgpu::Buffer,
        mask: Option<&wgpu::Buffer>,
        reserved_bytes: u64,
    ) -> Result<GpuPreparedTensor> {
        check_buffer(source, plan.source.byte_len)?;
        if plan.transaction.model == TensorModel::Lama {
            check_buffer(
                mask.ok_or_else(|| anyhow::anyhow!("LaMa mask buffer required"))?,
                u64::from(plan.source.width) * u64::from(plan.source.height) * 4,
            )?;
        }
        let size = plan.descriptor.byte_len;
        let intermediate = if plan.uniform.params[2] == 1 {
            u64::from(plan.source.width) * u64::from(plan.uniform.output[1]) * 12
        } else {
            0
        };
        let mut sizes = vec![plan.source.byte_len, size];
        if intermediate != 0 {
            sizes.push(intermediate);
        }
        plan.plan.check(device, reserved_bytes, &sizes)?;
        let output = storage(device, size, "AI NCHW model input");
        let uniform = upload_uniform(device, &plan.uniform);
        // Source is a valid dummy storage binding when this model does not read a mask.
        let mask = mask.unwrap_or(source);
        let mut encoder = device.create_command_encoder(&Default::default());
        if intermediate != 0 {
            let vertical = storage(device, intermediate, "Body Triangle vertical f32");
            self.body_vertical.encode(
                device,
                &mut encoder,
                &[(0, &uniform), (1, source), (2, &vertical)],
                groups(plan.source.width, plan.uniform.output[1]),
            );
            self.body_horizontal.encode(
                device,
                &mut encoder,
                &[(0, &uniform), (2, &vertical), (3, &output)],
                groups(plan.uniform.output[0], plan.uniform.output[1]),
            );
        } else {
            self.prepare.encode(
                device,
                &mut encoder,
                &[(0, &uniform), (1, source), (2, mask), (3, &output)],
                groups(plan.uniform.output[0], plan.uniform.output[1]),
            );
        }
        queue.submit([encoder.finish()]);
        Ok(GpuPreparedTensor {
            native_aot: plan.native_aot,
            transaction: plan.transaction.clone(),
            descriptor: plan.descriptor.clone(),
            buffer: output,
        })
    }
}
fn slot(
    t: &AiTransaction,
    index: u16,
    c: u32,
    w: u32,
    h: u32,
    offset: u64,
) -> TensorSlotDescriptor {
    TensorSlotDescriptor {
        model: t.model,
        direction: TensorDirection::Input,
        request_id: t.request_id,
        slot: index,
        element_type: ElementType::F32,
        rank: 4,
        shape: vec![1, c, h, w],
        offset,
        length: u64::from(w) * u64::from(h) * u64::from(c) * 4,
        source_id: t.source_id,
        source_revision: t.source_revision,
        revision: t.tensor_revision,
    }
}
pub(super) fn model_index(model: TensorModel) -> u32 {
    match model {
        TensorModel::Scrfd => 0,
        TensorModel::Landmark => 1,
        TensorModel::Pose => 2,
        TensorModel::FaceParser => 3,
        TensorModel::BodyParser => 4,
        TensorModel::Lama => 5,
        TensorModel::RawNindBayer => 6,
    }
}
pub(super) fn validate_affine_range(a: &[f32; 6], w: u32, h: u32) -> Result<()> {
    // Domain validation checks finiteness; guard f32-to-i32 sampling before GPU conversion too.
    for x in [0.5, w as f32 - 0.5] {
        for y in [0.5, h as f32 - 0.5] {
            for row in [0, 3] {
                let v = a[row] * x + a[row + 1] * y + a[row + 2];
                ensure!(
                    v.is_finite() && v.abs() < 1_000_000_000.0,
                    "affine sample exceeds safe integer coordinate range"
                );
            }
        }
    }
    Ok(())
}
