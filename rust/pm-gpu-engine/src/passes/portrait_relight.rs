//! Stage 0 3D Portrait Relighting GPU Pass (`S4.5` Scene-Linear `Rgba16Float` / `Rgba32Float`).

use crate::uniforms::relight::RelightParams;
use anyhow::{ensure, Result};
use std::num::NonZeroU64;
use std::sync::Mutex;
use wgpu::util::DeviceExt;

pub const SHADER_SOURCE: &str = include_str!("../shaders/s45_portrait_relight.wgsl");

/// Active GPU texture set bound to `PortraitRelightPass`.
pub struct RelightTextures<'a> {
    pub depth_r32f: &'a wgpu::Texture,
    pub lm194_normal: &'a wgpu::Texture,
    pub material_mask: &'a wgpu::Texture,
}

pub struct PortraitRelightPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    fallback_depth: wgpu::Texture,
    fallback_normal: wgpu::Texture,
    fallback_material: wgpu::Texture,
    uniform_buf: wgpu::Buffer,
    bind_cache: Mutex<Vec<([wgpu::Texture; 6], wgpu::BindGroup)>>,
}

impl PortraitRelightPass {
    /// Byte size of built-in 1x1 fallback textures (4B R32F + 4B Rgba8 + 4B Rgba8).
    pub const IMMUTABLE_ASSET_BYTES: u64 = 12;

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::new_for_format_cached(device, queue, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn new_for_format_cached(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let source = if format == wgpu::TextureFormat::Rgba32Float {
            SHADER_SOURCE.replace(
                "texture_storage_2d<rgba16float, write>",
                "texture_storage_2d<rgba32float, write>",
            )
        } else {
            SHADER_SOURCE.to_string()
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("s45_portrait_relight.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let tex_unfilterable = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("PortraitRelight bind group layout"),
            entries: &[
                tex_unfilterable(0),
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
                tex_unfilterable(2),
                tex_unfilterable(3),
                tex_unfilterable(4),
                tex_unfilterable(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<RelightParams>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("PortraitRelight pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("PortraitRelight compute pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });

        let fallback_depth = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("PortraitRelight fallback depth 1x1"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &0.5_f32.to_le_bytes(),
        );
        let fallback_normal = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("PortraitRelight fallback normal 1x1"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[128, 128, 255, 0],
        );
        let fallback_material = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("PortraitRelight fallback material 1x1"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[0, 0, 0, 0],
        );

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("PortraitRelight uniforms"),
            size: std::mem::size_of::<RelightParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            layout,
            format,
            fallback_depth,
            fallback_normal,
            fallback_material,
            uniform_buf,
            bind_cache: Mutex::new(Vec::new()),
        }
    }

    pub fn clear_cache(&self) {
        self.bind_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        output: &wgpu::Texture,
        s1_fields: &wgpu::Texture,
        sidecar: Option<RelightTextures<'_>>,
        params: &RelightParams,
    ) -> Result<()> {
        params.validate()?;
        ensure!(
            source.width() == output.width() && source.height() == output.height(),
            "PortraitRelight source/output extent mismatch"
        );
        ensure!(
            !std::ptr::eq(source, output),
            "PortraitRelight cannot sample its own output texture"
        );
        ensure!(
            source.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "PortraitRelight source must support TEXTURE_BINDING"
        );
        ensure!(
            output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING)
                && output.format() == self.format,
            "PortraitRelight output format mismatch (expected {:?}, got {:?})",
            self.format,
            output.format()
        );
        ensure!(
            s1_fields.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "PortraitRelight s1_fields must support TEXTURE_BINDING"
        );

        let depth_tex = sidecar.as_ref().map_or(&self.fallback_depth, |s| s.depth_r32f);
        let normal_tex = sidecar.as_ref().map_or(&self.fallback_normal, |s| s.lm194_normal);
        let mat_tex = sidecar.as_ref().map_or(&self.fallback_material, |s| s.material_mask);

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(params));

        let bind_group = {
            let mut cache = self.bind_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = cache.iter().position(|(keys, _)| {
                &keys[0] == source
                    && &keys[1] == output
                    && &keys[2] == depth_tex
                    && &keys[3] == normal_tex
                    && &keys[4] == mat_tex
                    && &keys[5] == s1_fields
            }) {
                let entry = cache.remove(pos);
                let bg = entry.1.clone();
                cache.push(entry);
                bg
            } else {
                let src_view = source.create_view(&Default::default());
                let dst_view = output.create_view(&Default::default());
                let depth_view = depth_tex.create_view(&Default::default());
                let normal_view = normal_tex.create_view(&Default::default());
                let mat_view = mat_tex.create_view(&Default::default());
                let fields_view = s1_fields.create_view(&Default::default());

                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("PortraitRelight bind group"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&src_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&dst_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&normal_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&mat_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&fields_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                    ],
                });
                if cache.len() >= 4 {
                    cache.remove(0);
                }
                cache.push((
                    [
                        source.clone(),
                        output.clone(),
                        depth_tex.clone(),
                        normal_tex.clone(),
                        mat_tex.clone(),
                        s1_fields.clone(),
                    ],
                    bg.clone(),
                ));
                bg
            }
        };

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("S4.5 PortraitRelight"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        Ok(())
    }
}
