//! GPU X-Trans Greycard pipeline (`[1, 1, 672, 672]` Anscombe VST -> `[1, 3, 672, 672]` -> 64px smoothstep feather & 3x3 clip blend).

use bytemuck::{Pod, Zeroable};

pub const XTRANS_TILE_EDGE: u32 = 672;
pub const XTRANS_OVERLAP: u32 = 96;
pub const XTRANS_CORE_EDGE: u32 = 480;

pub const PREPARE_WGSL: &str = include_str!("../../shaders/aux_raw_xtrans_prepare.wgsl");
pub const FINISH_WGSL: &str = include_str!("../../shaders/aux_raw_xtrans_finish.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct XTransPassUniform {
    pub dims: [u32; 4],
    pub levels: [f32; 4],
    pub shot: [f32; 4],
    pub shift_amt: [f32; 4],
    pub wb: [f32; 4],
    pub camera: [[f32; 4]; 3],
}

pub struct XTransDenoisePass {
    pub prepare: wgpu::ComputePipeline,
    pub finish: wgpu::ComputePipeline,
}

impl XTransDenoisePass {
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let mk = |label: &str, src: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache,
            })
        };
        Self {
            prepare: mk("aux_raw_xtrans_prepare", PREPARE_WGSL),
            finish: mk("aux_raw_xtrans_finish", FINISH_WGSL),
        }
    }
}
