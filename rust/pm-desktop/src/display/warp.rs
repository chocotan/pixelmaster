use egui_wgpu::RenderState;
use pm_sdk::liquify::LiquifyState;
use wgpu::{Device, Texture};

const HEADER_BYTES: usize = 32; // size: vec2u (8) + _pad: vec2u (8) + region_uv: vec4f (16)

pub(crate) struct Warp {
    pipeline: wgpu::ComputePipeline,
    input: Texture,
    field: Option<((u64, u64, [u32; 4]), wgpu::Buffer, usize)>,
    staging: Vec<u8>,
}

impl Warp {
    pub fn new(device: &Device, output: &Texture) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("warp.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Interactive manual warp"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            input: super::texture_for_size(device, output.width(), output.height()),
            field: None,
            staging: Vec::new(),
        }
    }

    pub fn input(&mut self, device: &Device, output: &Texture) -> &Texture {
        if self.input.size() != output.size() {
            self.input = super::texture_for_size(device, output.width(), output.height());
        }
        &self.input
    }

    pub fn submit(
        &mut self,
        gpu: &RenderState,
        source: u64,
        field: &LiquifyState,
        output: &Texture,
    ) {
        let src_view = self.input.create_view(&Default::default());
        self.submit_views(gpu, source, [0.0, 0.0, 1.0, 1.0], field, &src_view, output);
    }

    pub fn submit_region(
        &mut self,
        gpu: &RenderState,
        source: u64,
        region_uv: [f32; 4],
        field: &LiquifyState,
        src: &Texture,
        output: &Texture,
    ) {
        let src_view = src.create_view(&Default::default());
        self.submit_views(gpu, source, region_uv, field, &src_view, output);
    }

    fn submit_views(
        &mut self,
        gpu: &RenderState,
        source: u64,
        region_uv: [f32; 4],
        field: &LiquifyState,
        src: &wgpu::TextureView,
        output: &Texture,
    ) {
        let (width, height) = field.field_dimensions();
        let (dx, dy) = field.displacement_planes();
        let region_bits = region_uv.map(f32::to_bits);
        let key = (source, field.revision(), region_bits);
        let needed_bytes = if width > 0 && height > 0 && dx.len() == width as usize * height as usize {
            HEADER_BYTES + dx.len() * 8
        } else {
            // Identity 1x1 fallback field so empty/reset LiquifyState cleanly copies `src` -> `output`.
            HEADER_BYTES + 8
        };
        let needs_upload = self
            .field
            .as_ref()
            .is_none_or(|(old, _, cap)| *old != key || *cap < needed_bytes);
        if needs_upload {
            self.staging.clear();
            self.staging.reserve(needed_bytes);
            if width > 0 && height > 0 && dx.len() == width as usize * height as usize {
                self.staging.extend_from_slice(&width.to_le_bytes());
                self.staging.extend_from_slice(&height.to_le_bytes());
                self.staging.extend_from_slice(&[0u8; 8]);
                for v in region_uv {
                    self.staging.extend_from_slice(&v.to_le_bytes());
                }
                let start = self.staging.len();
                self.staging.resize(start + dx.len() * 8, 0);
                for (dst, (&x, &y)) in self.staging[start..].chunks_exact_mut(8).zip(dx.iter().zip(dy)) {
                    dst[..4].copy_from_slice(&x.to_le_bytes());
                    dst[4..].copy_from_slice(&y.to_le_bytes());
                }
            } else {
                self.staging.extend_from_slice(&1u32.to_le_bytes());
                self.staging.extend_from_slice(&1u32.to_le_bytes());
                self.staging.extend_from_slice(&[0u8; 8]);
                for v in region_uv {
                    self.staging.extend_from_slice(&v.to_le_bytes());
                }
                self.staging.extend_from_slice(&[0u8; 8]);
            }
            let reuse_buf = self
                .field
                .as_ref()
                .is_some_and(|(_, _, cap)| *cap >= self.staging.len());
            if reuse_buf {
                let (old_key, buffer, _) = self.field.as_mut().unwrap();
                gpu.queue.write_buffer(buffer, 0, &self.staging);
                *old_key = key;
            } else {
                let cap = self.staging.len().next_power_of_two().max(HEADER_BYTES + 8);
                let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Manual displacement"),
                    size: cap as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.queue.write_buffer(&buffer, 0, &self.staging);
                self.field = Some((key, buffer, cap));
            }
        }
        let dst = output.create_view(&Default::default());
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.field.as_ref().unwrap().1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&dst),
                },
            ],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(output.width().div_ceil(16), output.height().div_ceil(16), 1);
        }
        gpu.queue.submit([encoder.finish()]);
    }
}
