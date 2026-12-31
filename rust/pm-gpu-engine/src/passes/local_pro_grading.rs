//! Standalone GPU compute pass for Advanced Local Grading:
//! - Local Point Color (up to 4 targeted Oklab LCh swatches per mask)
//! - Local 3D LUT (tetrahedral `.cube` interpolation with strength)
//! - Local Detail (masked bilateral luma/chroma denoise, chroma-frequency de-moire,
//!   and edge-masked halo-clamped multi-scale unsharp mask sharpness)
//!
//! Ready to execute between S5/S6 and S7 on `Rgba16Float` linear sRGB frames (or standalone
//! in display sRGB mode with `linear_io = false`). Zero cost when `records.is_empty()`.

use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

pub const SHADER_SOURCE: &str = include_str!("../shaders/local_pro_grading.wgsl");

/// Feature bitmask stored in `ProGradingRecordGpu::header[2]`.
pub const FLAG_POINT_COLOR: u32 = 1 << 0;
pub const FLAG_LUT_3D: u32 = 1 << 1;
pub const FLAG_DETAIL: u32 = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProGradingUniform {
    pub ai: [u32; 4],
    pub custom: [u32; 4],
    /// `[record_count, linear_io, has_coordinates, 0]`
    pub config: [u32; 4],
    pub pad: [u32; 4],
}
unsafe impl bytemuck::Zeroable for ProGradingUniform {}
unsafe impl bytemuck::Pod for ProGradingUniform {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalPointColorGpu {
    pub sample: [f32; 4],
    pub adjustment: [f32; 4],
    pub widths: [f32; 4],
}
unsafe impl bytemuck::Zeroable for LocalPointColorGpu {}
unsafe impl bytemuck::Pod for LocalPointColorGpu {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProGradingRecordGpu {
    /// `[mask, semantic, feature_flags, point_count]`
    pub header: [u32; 4],
    /// `[sharpness, sharpness_radius, sharpness_masking, denoise_luma]`
    pub detail0: [f32; 4],
    /// `[denoise_chroma, moire, lut_strength, 0]`
    pub detail1: [f32; 4],
    /// `[lut_offset, lut_size, 0, 0]`
    pub lut_meta: [u32; 4],
    pub lut_domain_min: [f32; 4],
    pub lut_domain_max: [f32; 4],
    pub points: [LocalPointColorGpu; 4],
}
unsafe impl bytemuck::Zeroable for ProGradingRecordGpu {}
unsafe impl bytemuck::Pod for ProGradingRecordGpu {}

/// Non-owning dispatch payload for `LocalProGradingPass::encode`.
pub struct LocalProGradingInputs<'a> {
    pub records: &'a [ProGradingRecordGpu],
    /// Concatenated 3D LUT RGBA32F tables referenced by `record.lut_meta`.
    pub lut_data: &'a [[f32; 4]],
    pub ai_masks: &'a wgpu::Buffer,
    pub custom_masks: &'a wgpu::Buffer,
    pub ai_metadata: [u32; 4],
    pub custom_metadata: [u32; 4],
    /// `true` for scene/linear sRGB `Rgba16Float` frames (pipeline between S5/S6 and S7),
    /// `false` for display-encoded sRGB `Rgba16Float` frames.
    pub linear_io: bool,
}

pub struct LocalProGradingPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
}

impl LocalProGradingPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_for_format(device, wgpu::TextureFormat::Rgba16Float)
    }

    pub fn new_for_format(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self::new_for_format_cached(device, format, None)
    }

    pub fn new_for_format_cached(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let source = if format == wgpu::TextureFormat::Rgba32Float {
            SHADER_SOURCE.replace("rgba16float", "rgba32float")
        } else {
            SHADER_SOURCE.to_string()
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("local_pro_grading.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("LocalProGrading bind group layout"),
            entries: &[
                tex_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                tex_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_ro(4),
                storage_ro(5),
                storage_ro(6),
                storage_ro(7),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("LocalProGrading pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("LocalProGrading compute pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });
        Self {
            pipeline,
            layout,
            format,
        }
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        output: &wgpu::Texture,
        coordinates: Option<&wgpu::Texture>,
        inputs: &LocalProGradingInputs<'_>,
    ) -> Result<()> {
        ensure!(
            source.width() == output.width() && source.height() == output.height(),
            "LocalProGrading source/output extent mismatch"
        );
        ensure!(
            !std::ptr::eq(source, output),
            "LocalProGrading cannot sample its own output texture"
        );
        ensure!(
            source.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "LocalProGrading source must support TEXTURE_BINDING"
        );
        ensure!(
            output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING)
                && output.format() == self.format,
            "LocalProGrading output format mismatch (expected {:?}, got {:?})",
            self.format,
            output.format()
        );
        if let Some(coords) = coordinates {
            ensure!(
                coords.width() == output.width()
                    && coords.height() == output.height()
                    && coords.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                    && !std::ptr::eq(coords, output),
                "LocalProGrading coordinates texture mismatch"
            );
        }

        let uniform = ProGradingUniform {
            ai: inputs.ai_metadata,
            custom: inputs.custom_metadata,
            config: [
                inputs.records.len() as u32,
                u32::from(inputs.linear_io),
                u32::from(coordinates.is_some()),
                0,
            ],
            pad: [0; 4],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("LocalProGrading uniform"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let dummy_rec = [ProGradingRecordGpu::default()];
        let rec_slice = if inputs.records.is_empty() {
            &dummy_rec[..]
        } else {
            inputs.records
        };
        let records_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("LocalProGrading records"),
            contents: bytemuck::cast_slice(rec_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let dummy_lut = [[0.0_f32, 0.0, 0.0, 1.0]];
        let lut_slice = if inputs.lut_data.is_empty() {
            &dummy_lut[..]
        } else {
            inputs.lut_data
        };
        let lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("LocalProGrading 3D LUT data"),
            contents: bytemuck::cast_slice(lut_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let src_view = source.create_view(&Default::default());
        let out_view = output.create_view(&Default::default());
        let coord_view = coordinates.unwrap_or(source).create_view(&Default::default());

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("LocalProGrading bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&coord_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: records_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: inputs.ai_masks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: inputs.custom_masks.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("LocalProGrading"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        Ok(())
    }
}
