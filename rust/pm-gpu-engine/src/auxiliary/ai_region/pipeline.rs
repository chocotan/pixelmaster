use super::{
    resources::{read_u32, storage},
    uniform::Uniform,
    CropPlan, GpuImage,
};
use crate::passes::compute;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

pub const SHADER_COMPONENTS: &[&str] = &[
    "aux_ai_region_crop.wgsl",
    "aux_ai_region_prepare.wgsl",
    "aux_ai_region_scores.wgsl",
    "aux_ai_region_lama.wgsl",
    "aux_ai_region_body_prepare.wgsl",
    "aux_ai_region_body_native.wgsl",
];
/// Complete standalone production bundles, never fragments or test substitutions.
pub fn shader_sources() -> [&'static str; SHADER_COMPONENTS.len()] {
    [
        include_str!("../../shaders/aux_ai_region_crop.wgsl"),
        include_str!("../../shaders/aux_ai_region_prepare.wgsl"),
        include_str!("../../shaders/aux_ai_region_scores.wgsl"),
        include_str!("../../shaders/aux_ai_region_lama.wgsl"),
        include_str!("../../shaders/aux_ai_region_body_prepare.wgsl"),
        include_str!("../../shaders/aux_ai_region_body_native.wgsl"),
    ]
}
pub(super) struct Kernel(wgpu::ComputePipeline);
impl Kernel {
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) {
        let entries: Vec<_> = buffers
            .iter()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = compute::bind_group(
            device,
            &self.0,
            Some("AI caller-budgeted bindings"),
            &entries,
        );
        compute::dispatch(encoder, &self.0, &group, Some("AI region"), groups);
    }
}
/// Pipeline-only state: no source cache, sessions, or hidden image allocations.
pub struct AiRegionPass {
    crop: Kernel,
    pub(super) prepare: Kernel,
    pub(super) body_vertical: Kernel,
    pub(super) body_horizontal: Kernel,
    pub(super) finite: Kernel,
    pub(super) argmax: Kernel,
    pub(super) semantic: Kernel,
    pub(super) lama: Kernel,
    pub(super) body_chroma: Kernel,
    pub(super) body_semantic: Kernel,
    pub(super) body_finish: Kernel,
}
impl AiRegionPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }

    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let [crop, prepare, scores, lama, body_prepare, body_native] =
            shader_sources().map(|source| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("independent AI region"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            });
        let kernel = |module: &wgpu::ShaderModule, entry: &str| {
            let pipeline = compute::entry_pipeline(device, module, entry, cache);
            Kernel(pipeline)
        };
        Self {
            crop: kernel(&crop, "main"),
            prepare: kernel(&prepare, "main"),
            body_vertical: kernel(&body_prepare, "vertical_sample"),
            body_horizontal: kernel(&body_prepare, "horizontal_sample"),
            finite: kernel(&scores, "finite_copy"),
            argmax: kernel(&scores, "argmax"),
            semantic: kernel(&scores, "semantic"),
            lama: kernel(&lama, "main"),
            body_chroma: kernel(&body_native, "body_chroma"),
            body_semantic: kernel(&body_native, "body_semantic"),
            body_finish: kernel(&body_native, "body_finish"),
        }
    }
    pub fn crop(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &CropPlan,
        source: &wgpu::Buffer,
        reserved_bytes: u64,
    ) -> Result<GpuImage> {
        check_buffer(source, plan.source.byte_len)?;
        plan.plan.check(
            device,
            reserved_bytes,
            &[plan.source.byte_len, plan.output.byte_len],
        )?;
        let output = storage(device, plan.output.byte_len, "AI quantized affine region");
        let uniform = upload_uniform(device, &plan.uniform);
        let mut encoder = device.create_command_encoder(&Default::default());
        self.crop.encode(
            device,
            &mut encoder,
            &[(0, &uniform), (1, source), (2, &output)],
            groups(plan.output.width, plan.output.height),
        );
        queue.submit([encoder.finish()]);
        Ok(GpuImage {
            descriptor: plan.output,
            buffer: output,
        })
    }
    pub(super) fn read_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        channels: u16,
    ) -> Result<Vec<u8>> {
        let words = read_u32(device, queue, buffer)?;
        Ok(if channels == 1 {
            words.into_iter().map(|v| v as u8).collect()
        } else {
            words.into_iter().flat_map(u32::to_le_bytes).collect()
        })
    }
}
pub(super) fn check_buffer(buffer: &wgpu::Buffer, bytes: u64) -> Result<()> {
    ensure!(
        buffer.size() == bytes && buffer.usage().contains(wgpu::BufferUsages::STORAGE),
        "AI borrowed buffer size/usage differs from checked metadata"
    );
    Ok(())
}
pub(super) fn groups(w: u32, h: u32) -> [u32; 3] {
    compute::groups_8x8([w, h])
}
pub(super) fn upload_uniform(device: &wgpu::Device, u: &Uniform) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("AI 96-byte parameters"),
        contents: bytemuck::bytes_of(u),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}
