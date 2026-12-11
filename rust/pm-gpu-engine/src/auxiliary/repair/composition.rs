use super::{uniforms::CompositionParams as ComposeParams, AcceptedRepairs, RepairEpoch};
use anyhow::{ensure, Context, Result};
use wgpu::util::DeviceExt;
/// Live scene/geometry/output/coverage images + atlas/metadata/uniform. Readback
/// is separate because production passes the linear output directly into S2.
#[derive(Clone, Copy, Debug)]
pub struct CompositionPlan {
    pub atlas_bytes: u64,
    pub metadata_bytes: u64,
    pub image_bytes: u64,
    pub total_bytes: u64,
}
pub struct PreparedComposition {
    epoch: RepairEpoch,
    extent: [u32; 2],
    params: ComposeParams,
    metadata: Vec<[u32; 8]>,
    plan: CompositionPlan,
    coverage_format: wgpu::TextureFormat,
}
impl PreparedComposition {
    pub fn new(
        accepted: &AcceptedRepairs<'_>,
        output_extent: [u32; 2],
        blemish: f32,
    ) -> Result<Self> {
        Self::with_coverage(
            accepted,
            output_extent,
            blemish,
            wgpu::TextureFormat::R32Float,
        )
    }
    pub fn with_rgba_coverage(
        accepted: &AcceptedRepairs<'_>,
        output_extent: [u32; 2],
        blemish: f32,
    ) -> Result<Self> {
        Self::with_coverage(
            accepted,
            output_extent,
            blemish,
            wgpu::TextureFormat::Rgba32Float,
        )
    }
    fn with_coverage(
        accepted: &AcceptedRepairs<'_>,
        output_extent: [u32; 2],
        blemish: f32,
        coverage_format: wgpu::TextureFormat,
    ) -> Result<Self> {
        let [w, h] = output_extent;
        ensure!(
            w > 0
                && h > 0
                && w <= 16384
                && h <= 16384
                && blemish.is_finite()
                && (0.0..=100.0).contains(&blemish),
            "invalid repair composition output/blemish control"
        );
        let mut metadata: Vec<_> = accepted
            .header
            .patches
            .iter()
            .map(|p| {
                [
                    p.source_rect[0],
                    p.source_rect[1],
                    p.source_rect[2],
                    p.source_rect[3],
                    p.atlas_rect[0],
                    p.atlas_rect[1],
                    p.atlas_rect[2],
                    p.atlas_rect[3],
                ]
            })
            .collect();
        if metadata.is_empty() {
            metadata.push([0; 8]);
        }
        let image_bytes = u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|pixels| {
                pixels.checked_mul(if coverage_format == wgpu::TextureFormat::R32Float {
                    52
                } else {
                    64
                })
            })
            .context("repair composition image byte overflow")?;
        let atlas_bytes = accepted.bytes.len() as u64;
        let metadata_bytes = (metadata.len() as u64)
            .checked_mul(32)
            .context("repair composition metadata byte overflow")?;
        let plan = CompositionPlan {
            atlas_bytes,
            metadata_bytes,
            image_bytes,
            total_bytes: image_bytes
                .checked_add(atlas_bytes)
                .and_then(|bytes| bytes.checked_add(metadata_bytes))
                .and_then(|bytes| bytes.checked_add(48))
                .context("repair composition total byte overflow")?,
        };
        let params = ComposeParams {
            source_atlas: [
                accepted.header.source_width,
                accepted.header.source_height,
                accepted.width,
                accepted.header.patches.len() as u32,
            ],
            flags: [u32::from(accepted.header.manual_flags), 0, 0, 0],
            controls: [blemish / 100.0, 0.0, 0.0, 0.0],
        };
        Ok(Self {
            epoch: accepted.epoch,
            extent: output_extent,
            params,
            metadata,
            plan,
            coverage_format,
        })
    }
    pub fn atlas_metadata(&self) -> &[[u32; 8]] {
        &self.metadata
    }
    pub fn resource_plan(&self) -> CompositionPlan {
        self.plan
    }
    pub fn epoch(&self) -> RepairEpoch {
        self.epoch
    }
}
/// S1 source-domain coordinates, normalized pixel centers, exactly the existing
/// RGBA32Float source_fields.xy contract. Geometry must never be fp16-quantized.
pub struct SourceGeometry<'a> {
    pub epoch: RepairEpoch,
    pub texture: &'a wgpu::Texture,
}
pub struct CompositionResources<'a> {
    /// Linear S1 source_sampled AFTER geometry/lens effects, BEFORE repair and S2.
    pub scene: &'a wgpu::Texture,
    pub geometry: SourceGeometry<'a>,
    pub atlas: &'a wgpu::Buffer,
    pub metadata: &'a wgpu::Buffer,
    pub output: &'a wgpu::Texture,
    /// Source-domain repair coverage for downstream portrait protection.
    pub coverage: &'a wgpu::Texture,
}
fn image(
    texture: &wgpu::Texture,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> Result<()> {
    ensure!(
        [texture.width(), texture.height()] == extent
            && texture.format() == format
            && texture.usage().contains(usage)
            && texture.dimension() == wgpu::TextureDimension::D2
            && texture.depth_or_array_layers() == 1
            && texture.mip_level_count() == 1
            && texture.sample_count() == 1,
        "invalid repair composition image"
    );
    Ok(())
}
fn buffers(p: &PreparedComposition, r: &CompositionResources<'_>, allowance: u64) -> Result<()> {
    ensure!(
        p.plan.total_bytes <= allowance,
        "repair composition caller budget exceeded"
    );
    for (b, size) in [
        (r.atlas, p.plan.atlas_bytes),
        (r.metadata, p.plan.metadata_bytes),
    ] {
        ensure!(
            b.size() == size && b.usage().contains(wgpu::BufferUsages::STORAGE),
            "invalid caller repair atlas/metadata buffer"
        );
    }
    ensure!(r.atlas != r.metadata, "repair composition buffers alias");
    Ok(())
}
pub fn upload_composition(
    queue: &wgpu::Queue,
    p: &PreparedComposition,
    accepted: &AcceptedRepairs<'_>,
    r: &CompositionResources<'_>,
    allowance: u64,
) -> Result<()> {
    buffers(p, r, allowance)?;
    ensure!(
        accepted.epoch == p.epoch && accepted.bytes.len() as u64 == p.plan.atlas_bytes,
        "stale repair composition atlas"
    );
    ensure!(
        r.atlas.usage().contains(wgpu::BufferUsages::COPY_DST)
            && r.metadata.usage().contains(wgpu::BufferUsages::COPY_DST),
        "composition uploads need COPY_DST"
    );
    queue.write_buffer(r.atlas, 0, accepted.bytes);
    queue.write_buffer(r.metadata, 0, bytemuck::cast_slice(&p.metadata));
    Ok(())
}
pub struct RepairCompositionPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    coverage_format: wgpu::TextureFormat,
}
impl RepairCompositionPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::for_coverage(device, wgpu::TextureFormat::R32Float, None)
    }
    pub fn with_rgba_coverage(device: &wgpu::Device) -> Self {
        Self::for_coverage(device, wgpu::TextureFormat::Rgba32Float, None)
    }
    pub fn with_rgba_coverage_cached(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        Self::for_coverage(device, wgpu::TextureFormat::Rgba32Float, cache)
    }
    fn for_coverage(
        device: &wgpu::Device,
        coverage_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage = |binding, format| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let buffer = |binding, uniform| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if uniform {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: true }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("repair S1 composition"),
            entries: &[
                texture(0),
                texture(1),
                buffer(2, false),
                buffer(3, false),
                storage(4, wgpu::TextureFormat::Rgba32Float),
                storage(5, coverage_format),
                buffer(6, true),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native S1 repair composition"),
            source: wgpu::ShaderSource::Wgsl(
                shader_source()
                    .replace(
                        "texture_storage_2d<r32float,write>",
                        if coverage_format == wgpu::TextureFormat::R32Float {
                            "texture_storage_2d<r32float,write>"
                        } else {
                            "texture_storage_2d<rgba32float,write>"
                        },
                    )
                    .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("S1 repaired source before S2"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("compose"),
            compilation_options: Default::default(),
            cache,
        });
        Self {
            layout,
            pipeline,
            coverage_format,
        }
    }
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        p: &PreparedComposition,
        current_epoch: RepairEpoch,
        r: &CompositionResources<'_>,
        allowance: u64,
    ) -> Result<()> {
        buffers(p, r, allowance)?;
        ensure!(
            self.coverage_format == p.coverage_format,
            "repair coverage factory mismatch"
        );
        ensure!(
            current_epoch == p.epoch && r.geometry.epoch == p.epoch,
            "stale repair composition source/geometry"
        );
        for (texture, format, usage) in [
            (
                r.scene,
                wgpu::TextureFormat::Rgba32Float,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            (
                r.geometry.texture,
                wgpu::TextureFormat::Rgba32Float,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            (
                r.output,
                wgpu::TextureFormat::Rgba32Float,
                wgpu::TextureUsages::STORAGE_BINDING,
            ),
            (
                r.coverage,
                p.coverage_format,
                wgpu::TextureUsages::STORAGE_BINDING,
            ),
        ] {
            image(texture, p.extent, format, usage)?;
        }
        ensure!(
            r.scene != r.output && r.geometry.texture != r.output && r.scene != r.geometry.texture,
            "repair composition image alias"
        );
        let limits = device.limits();
        ensure!(
            p.extent.iter().all(|&size| {
                size <= limits.max_texture_dimension_2d
                    && size.div_ceil(8) <= limits.max_compute_workgroups_per_dimension
            }),
            "repair composition exceeds adapter texture/dispatch limits"
        );
        ensure!(
            [p.plan.atlas_bytes, p.plan.metadata_bytes]
                .into_iter()
                .all(|bytes| {
                    bytes <= u64::from(limits.max_storage_buffer_binding_size)
                        && bytes <= limits.max_buffer_size
                }),
            "repair atlas/metadata exceeds adapter buffer limits"
        );
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("repair composition controls"),
            usage: wgpu::BufferUsages::UNIFORM,
            contents: bytemuck::bytes_of(&p.params),
        });
        let views = [r.scene, r.geometry.texture, r.output, r.coverage]
            .map(|t| t.create_view(&Default::default()));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: r.atlas.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: r.metadata.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&views[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&views[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("source-space repair composition"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(p.extent[0].div_ceil(8), p.extent[1].div_ceil(8), 1);
        Ok(())
    }
}
pub fn shader_source() -> &'static str {
    include_str!("../../shaders/aux_repair_composition.wgsl")
}
