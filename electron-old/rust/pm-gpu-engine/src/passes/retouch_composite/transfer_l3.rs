use super::{format_shader, RetouchColorSpace};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct TransferParams {
    extent: [u32; 4],
    l1_extent: [u32; 4],
    thresholds: [f32; 4],
}
unsafe impl bytemuck::Zeroable for TransferParams {}
unsafe impl bytemuck::Pod for TransferParams {}

#[derive(Clone, Copy)]
pub struct RetouchL3TransferStage<'a> {
    pub l1_base: &'a wgpu::Texture,
    pub l2_retouched: &'a wgpu::Texture,
    pub l2_offset: [u32; 2],
    pub clean_neighborhood: bool,
    pub revision_fingerprint: u64,
}

#[derive(Clone, Copy)]
pub struct TransferL3Inputs<'a> {
    pub l1_base: &'a wgpu::Texture,
    pub l2_retouched: &'a wgpu::Texture,
    pub l3_live: &'a wgpu::Texture,
    pub l2_offset: [u32; 2],
    pub clean_neighborhood: bool,
    pub color_space: RetouchColorSpace,
}

pub struct TransferL3Pass {
    pipeline: wgpu::ComputePipeline,
    format: wgpu::TextureFormat,
}

impl TransferL3Pass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_format_cached(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn with_format_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let src = format_shader(output_format)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TransferL3Pass"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("transfer_l3"),
            layout: None,
            module: &module,
            entry_point: Some("transfer_l3"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("TransferL3Pass validation failed: {err}");
        }
        Ok(Self {
            pipeline,
            format: output_format,
        })
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TransferL3Inputs<'_>,
        output: &wgpu::Texture,
    ) -> Result<()> {
        let [out_w, out_h] = [inputs.l3_live.width(), inputs.l3_live.height()];
        let [base_w, base_h] = [inputs.l1_base.width(), inputs.l1_base.height()];
        ensure!(
            [inputs.l2_retouched.width(), inputs.l2_retouched.height()] == [base_w, base_h],
            "TransferL3Pass L1 and L2 extents must match"
        );
        ensure!(
            inputs.l2_offset[0] + out_w <= base_w && inputs.l2_offset[1] + out_h <= base_h,
            "TransferL3Pass L3 region exceeds L1/L2 extent"
        );
        ensure!(
            (output.width(), output.height(), output.format()) == (out_w, out_h, self.format),
            "TransferL3Pass output extent/format mismatch"
        );
        ensure!(
            output != inputs.l3_live && output != inputs.l1_base && output != inputs.l2_retouched,
            "TransferL3Pass output cannot alias inputs"
        );

        let flags = u32::from(inputs.clean_neighborhood)
            | (u32::from(self.format == wgpu::TextureFormat::Rgba16Float) << 1);
        let params = TransferParams {
            extent: [out_w, out_h, inputs.l2_offset[0], inputs.l2_offset[1]],
            l1_extent: [
                base_w,
                base_h,
                flags,
                u32::from(inputs.color_space == RetouchColorSpace::LinearSrgb),
            ],
            thresholds: [0.004, 0.025, 0.25, 16.0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TransferL3Params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views = [
            inputs.l1_base.create_view(&Default::default()),
            inputs.l2_retouched.create_view(&Default::default()),
            inputs.l3_live.create_view(&Default::default()),
            output.create_view(&Default::default()),
        ];
        let entries = [
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(&views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: uniform.as_entire_binding(),
            },
        ];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TransferL3Pass::bind"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("TransferL3Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
        Ok(())
    }
}
