use super::{format_shader, RetouchColorSpace};
use anyhow::{ensure, Result};
use pm_render_contract::gpu_abi::{retouch_constants, TransferL3Flags};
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
    pipeline_u8: wgpu::ComputePipeline,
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
        let pipeline_u8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("transfer_l3_u8"),
            layout: None,
            module: &module,
            entry_point: Some("transfer_l3_u8"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("TransferL3Pass validation failed: {err}");
        }
        Ok(Self {
            pipeline,
            pipeline_u8,
            format: output_format,
        })
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Fused `u8_to_work(l3) + transfer_l3 + work_to_u8` pass: reads `Rgba8Unorm` `inputs.l3_live`
    /// directly and writes quantized `Rgba8Unorm` `output_u8`, eliminating two full-frame float
    /// textures (`l3_work` + `l3_out`) and two GPU compute barriers with 0-LSB difference.
    /// Restricted to `Rgba32Float` working format so FP16 storage-rounding contracts are preserved.
    pub fn encode_u8(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TransferL3Inputs<'_>,
        output_u8: &wgpu::Texture,
    ) -> Result<()> {
        ensure!(
            self.format == wgpu::TextureFormat::Rgba32Float,
            "TransferL3Pass encode_u8 requires Rgba32Float working format to preserve 0-LSB parity"
        );
        let [out_w, out_h] = [inputs.l3_live.width(), inputs.l3_live.height()];
        let [base_w, base_h] = [inputs.l1_base.width(), inputs.l1_base.height()];
        ensure!(
            inputs.l3_live.format() == wgpu::TextureFormat::Rgba8Unorm,
            "TransferL3Pass encode_u8 requires Rgba8Unorm l3_live"
        );
        ensure!(
            [inputs.l2_retouched.width(), inputs.l2_retouched.height()] == [base_w, base_h],
            "TransferL3Pass L1 and L2 extents must match"
        );
        ensure!(
            out_w <= base_w
                && out_h <= base_h
                && inputs.l2_offset[0] <= base_w - out_w
                && inputs.l2_offset[1] <= base_h - out_h,
            "TransferL3Pass L3 region exceeds L1/L2 extent"
        );
        ensure!(
            (output_u8.width(), output_u8.height(), output_u8.format())
                == (out_w, out_h, wgpu::TextureFormat::Rgba8Unorm),
            "TransferL3Pass encode_u8 output extent/format mismatch"
        );
        ensure!(
            output_u8 != inputs.l3_live && output_u8 != inputs.l1_base && output_u8 != inputs.l2_retouched,
            "TransferL3Pass output cannot alias inputs"
        );

        let mut flags = TransferL3Flags::L3_IS_U8;
        flags.set(TransferL3Flags::CLEAN_NEIGHBORHOOD, inputs.clean_neighborhood);
        let params = TransferParams {
            extent: [out_w, out_h, inputs.l2_offset[0], inputs.l2_offset[1]],
            l1_extent: [
                base_w,
                base_h,
                flags.bits(),
                u32::from(inputs.color_space == RetouchColorSpace::LinearSrgb),
            ],
            thresholds: retouch_constants::TRANSFER_L3_THRESHOLDS,
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TransferL3Params::u8"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views = [
            inputs.l1_base.create_view(&Default::default()),
            inputs.l2_retouched.create_view(&Default::default()),
            inputs.l3_live.create_view(&Default::default()),
            output_u8.create_view(&Default::default()),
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
                binding: 13,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 18,
                resource: wgpu::BindingResource::TextureView(&views[3]),
            },
        ];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TransferL3Pass::u8::bind"),
            layout: &self.pipeline_u8.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("TransferL3Pass::u8"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline_u8);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
        Ok(())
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
            out_w <= base_w
                && out_h <= base_h
                && inputs.l2_offset[0] <= base_w - out_w
                && inputs.l2_offset[1] <= base_h - out_h,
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

        let mut flags = TransferL3Flags::EMPTY;
        flags.set(TransferL3Flags::CLEAN_NEIGHBORHOOD, inputs.clean_neighborhood);
        flags.set(
            TransferL3Flags::QUANTIZE_F16,
            self.format == wgpu::TextureFormat::Rgba16Float,
        );
        let params = TransferParams {
            extent: [out_w, out_h, inputs.l2_offset[0], inputs.l2_offset[1]],
            l1_extent: [
                base_w,
                base_h,
                flags.bits(),
                u32::from(inputs.color_space == RetouchColorSpace::LinearSrgb),
            ],
            thresholds: retouch_constants::TRANSFER_L3_THRESHOLDS,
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
