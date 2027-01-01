//! Independent Bayer/RawNIND algorithm plugin; no cache publication or model execution.
//! Reserve `ResourcePlan::total_bytes` in the caller's shared 384 MiB budget before
//! allocation. Each method submits immediately: the fixed tile scratch is reused
//! only in queue order. Readbacks/model runtime allocations need separate reservations.
//! A source/revision/AI key guards every step; publish only after the caller's GPU
//! error check and revision check. Discard/trim drops these resources and retains
//! the caller's original integer Bayer data and metadata for reconstruction.
mod blend;
pub mod image;
pub mod job;
mod prepare;
mod resources;
pub mod xtrans;
use crate::passes::compute;
use crate::uniforms::raw_denoise::RawDenoiseUniform as Uniform;
use anyhow::{ensure, Result};
pub use resources::{
    GpuTensor, PreparedRaw, RawJobKey, RawResources, ResourcePlan, MAX_REGION_EDGE,
};

pub const SHADER_COMPONENTS: &[&str] = &[
    "aux_raw_prepare.wgsl",
    "aux_raw_gain.wgsl",
    "aux_raw_finish.wgsl",
    "aux_raw_accumulate.wgsl",
    "aux_raw_develop.wgsl",
    "aux_raw_blend.wgsl",
];
/// Every component is a complete standalone shader, also covered by directory Naga tests.
pub fn shader_sources() -> [&'static str; 6] {
    [
        include_str!("../../shaders/aux_raw_prepare.wgsl"),
        include_str!("../../shaders/aux_raw_gain.wgsl"),
        include_str!("../../shaders/aux_raw_finish.wgsl"),
        include_str!("../../shaders/aux_raw_accumulate.wgsl"),
        include_str!("../../shaders/aux_raw_develop.wgsl"),
        include_str!("../../shaders/aux_raw_blend.wgsl"),
    ]
}
struct Kernel {
    pipeline: wgpu::ComputePipeline,
}
impl Kernel {
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &[&wgpu::Buffer],
        groups: [u32; 3],
    ) {
        self.encode_at(device, encoder, buffers, groups, 0);
    }
    fn encode_at(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &[&wgpu::Buffer],
        groups: [u32; 3],
        first_binding: u32,
    ) {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: first_binding + i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = compute::bind_group(
            device, &self.pipeline, Some("RAW denoise budgeted bindings"), &entries,
        );
        compute::dispatch(encoder, &self.pipeline, &group, Some("RAW denoise"), groups);
    }
}
/// Pipelines allocate no image data; `RawResources` owns the caller-budgeted scratch.
pub struct RawDenoisePass {
    prepare: Kernel,
    gain_partial: Kernel,
    gain_final: Kernel,
    finish: Kernel,
    accumulate: Kernel,
    develop: Kernel,
    blend: Kernel,
}
impl RawDenoisePass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }

    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let [prepare, gain, finish, accumulate, develop, blend] = shader_sources().map(|source| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("RAW denoise"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        });
        let kernel = |module: &wgpu::ShaderModule, entry: &str| {
            let pipeline = compute::entry_pipeline(device, module, entry, cache);
            Kernel { pipeline }
        };
        Self {
            prepare: kernel(&prepare, "main"),
            gain_partial: kernel(&gain, "partial"),
            gain_final: kernel(&gain, "finish_gain"),
            finish: kernel(&finish, "main"),
            accumulate: kernel(&accumulate, "main"),
            develop: kernel(&develop, "main"),
            blend: kernel(&blend, "main"),
        }
    }
}
fn finite(values: &[f32], expected: usize, label: &str) -> Result<()> {
    ensure!(
        values.len() == expected,
        "{label} has incorrect float layout/length"
    );
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "{label} contains NaN or infinity"
    );
    Ok(())
}
