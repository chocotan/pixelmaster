use egui_wgpu::RenderState;
use pm_sdk::liquify::LiquifyState;
use wgpu::{util::DeviceExt, Device, Texture};

pub(crate) struct Warp {
    pipeline: wgpu::ComputePipeline,
    input: Texture,
    field: Option<((u64, u64), wgpu::Buffer)>,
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
        let key = (source, field.revision());
        if self.field.as_ref().is_none_or(|(old, _)| *old != key) {
            let (width, height) = field.field_dimensions();
            let (dx, dy) = field.displacement_planes();
            debug_assert_eq!(dx.len(), width as usize * height as usize);
            debug_assert_eq!(dx.len(), dy.len());
            let mut bytes = Vec::with_capacity(8 + dx.len() * 8);
            bytes.extend_from_slice(&width.to_le_bytes());
            bytes.extend_from_slice(&height.to_le_bytes());
            for (x, y) in dx.iter().zip(dy) {
                bytes.extend_from_slice(&x.to_le_bytes());
                bytes.extend_from_slice(&y.to_le_bytes());
            }
            let buffer = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Manual displacement"),
                    contents: &bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            self.field = Some((key, buffer));
        }
        let src = self.input.create_view(&Default::default());
        let dst = output.create_view(&Default::default());
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src),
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
