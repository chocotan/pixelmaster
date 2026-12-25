use super::{uniform::Uniform, ResourcePlan};
use anyhow::{ensure, Result};
use pm_render_contract::{AiTransform, ElementType, MappingDescriptor, MappingRole};

/// Borrowed source storage is not included in this operation's resource plan.
#[derive(Clone, Debug)]
pub struct CropPlan {
    pub(super) source: MappingDescriptor,
    pub(super) output: MappingDescriptor,
    pub(super) uniform: Uniform,
    pub(super) plan: ResourcePlan,
}
impl CropPlan {
    /// Exact SourcePreviewAffine contract: linear f32 RGBA -> quantized gamma RGBA8.
    /// The affine acts on output pixel centers without an extra -0.5 adjustment.
    pub fn new(source: MappingDescriptor, transform: &AiTransform) -> Result<Self> {
        source.validate()?;
        transform.validate()?;
        ensure!(
            source.element_type == ElementType::F32
                && source.channels == 4
                && source.row_stride_bytes == u64::from(source.width) * 16,
            "AI region crop requires tight linear f32 RGBA"
        );
        let w = transform.output_width;
        let h = transform.output_height;
        ensure!(
            w <= 4096 && h <= 8192 && u64::from(w) * u64::from(h) <= 25_165_824,
            "AI crop exceeds native source-preview bounds"
        );
        super::preprocess::validate_affine_range(&transform.source_from_output, w, h)?;
        let output = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::U8,
            w,
            h,
            4,
            source.source_id,
            source.revision,
        )?;
        let a = transform.source_from_output;
        let uniform = Uniform {
            source: [source.width, source.height, 0, 0],
            output: [w, h, 0, 0],
            row0: [a[0], a[1], a[2], 0.0],
            row1: [a[3], a[4], a[5], 0.0],
            ..Uniform::default()
        };
        let plan = ResourcePlan::new(output.byte_len, output.byte_len, output.byte_len * 2)?;
        Ok(Self {
            source,
            output,
            uniform,
            plan,
        })
    }
    pub fn resource_plan(&self) -> &ResourcePlan {
        &self.plan
    }
    pub fn output_descriptor(&self) -> MappingDescriptor {
        self.output
    }
}
pub struct GpuImage {
    pub(super) descriptor: MappingDescriptor,
    pub(super) buffer: wgpu::Buffer,
}
impl GpuImage {
    pub fn descriptor(&self) -> MappingDescriptor {
        self.descriptor
    }
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    pub fn readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        reserved_bytes: u64,
    ) -> Result<Vec<u8>> {
        ensure!(
            reserved_bytes >= self.descriptor.byte_len * 3,
            "AI image readback reservation insufficient"
        );
        let words = super::resources::read_u32(device, queue, &self.buffer)?;
        Ok(words.into_iter().flat_map(u32::to_le_bytes).collect())
    }
}
