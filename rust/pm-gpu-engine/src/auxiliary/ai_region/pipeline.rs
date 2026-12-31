use super::{
    resources::{read_u32, storage},
    uniform::Uniform,
    CropPlan, GpuImage,
};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

pub const SHADER_COMPONENTS: &[&str] = &[
    "aux_ai_region_crop.wgsl",
    "aux_ai_region_prepare.wgsl",
    "aux_ai_region_scores.wgsl",
    "aux_ai_region_body.wgsl",
    "aux_ai_region_lama.wgsl",
    "aux_ai_region_body_prepare.wgsl",
    "aux_ai_region_body_native.wgsl",
];
/// Complete standalone production bundles, never fragments or test substitutions.
pub fn shader_sources() -> [&'static str; 7] {
    [
        include_str!("../../shaders/aux_ai_region_crop.wgsl"),
        include_str!("../../shaders/aux_ai_region_prepare.wgsl"),
        include_str!("../../shaders/aux_ai_region_scores.wgsl"),
        include_str!("../../shaders/aux_ai_region_body.wgsl"),
        include_str!("../../shaders/aux_ai_region_lama.wgsl"),
        include_str!("../../shaders/aux_ai_region_body_prepare.wgsl"),
        include_str!("../../shaders/aux_ai_region_body_native.wgsl"),
    ]
}
pub(super) struct Kernel(wgpu::ComputePipeline);
impl Kernel {
    fn new(device: &wgpu::Device, source: &'static str, entry: &str, cache: Option<&wgpu::PipelineCache>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("independent AI region"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        Self(
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            }),
        )
    }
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
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("AI caller-budgeted bindings"),
            layout: &self.0.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("AI region"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.0);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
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
    pub(super) chroma: Kernel,
    pub(super) morphology: Kernel,
    pub(super) resample: Kernel,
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
        let s = shader_sources();
        Self {
            crop: Kernel::new(device, s[0], "main", cache),
            prepare: Kernel::new(device, s[1], "main", cache),
            body_vertical: Kernel::new(device, s[5], "vertical_sample", cache),
            body_horizontal: Kernel::new(device, s[5], "horizontal_sample", cache),
            finite: Kernel::new(device, s[2], "finite_copy", cache),
            argmax: Kernel::new(device, s[2], "argmax", cache),
            semantic: Kernel::new(device, s[2], "semantic", cache),
            chroma: Kernel::new(device, s[3], "chroma_reference", cache),
            morphology: Kernel::new(device, s[3], "morphology", cache),
            resample: Kernel::new(device, s[3], "resample", cache),
            lama: Kernel::new(device, s[4], "main", cache),
            body_chroma: Kernel::new(device, s[6], "body_chroma", cache),
            body_semantic: Kernel::new(device, s[6], "body_semantic", cache),
            body_finish: Kernel::new(device, s[6], "body_finish", cache),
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
    [w.div_ceil(8), h.div_ceil(8), 1]
}
pub(super) fn upload_uniform(device: &wgpu::Device, u: &Uniform) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("AI 96-byte parameters"),
        contents: bytemuck::bytes_of(u),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}
