//! Full-source HeadNarrow inverse field. Only validated GPU results leave this pass.
use crate::{
    staging_ring::{bytes_for_extent_for_format, StagingRing},
    texture_pool::{ExternalReservation, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use pm_render_contract::geometry::{FaceSurgeryMesh, FaceSurgeryPlan};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

// PoolTexture lacks RENDER_ATTACHMENT. Keep each attachment charged until it drops.
pub(crate) struct Field {
    pub texture: wgpu::Texture,
    _charge: ExternalReservation,
}

impl Field {
    fn new(ctx: &GpuContext, pool: &mut TexturePool, [width, height]: [u32; 2]) -> Result<Self> {
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT;
        ensure!(
            FORMAT
                .guaranteed_format_features(ctx.device.features())
                .allowed_usages
                .contains(usage),
            "RGBA32F face surgery attachments unavailable"
        );
        let charge = pool.reserve_external(u64::from(width) * u64::from(height) * 16)?;
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("222 inverse field"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage,
            view_formats: &[],
        });
        Ok(Self {
            texture,
            _charge: charge,
        })
    }

    fn upload(&self, ctx: &GpuContext, xy: &[f32]) {
        let rgba: Vec<[f32; 4]> = xy.chunks_exact(2).map(|v| [v[0], v[1], 0., 0.]).collect();
        ctx.queue.write_texture(
            self.texture.as_image_copy(),
            bytemuck::cast_slice(&rgba),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.texture.width() * 16),
                rows_per_image: None,
            },
            self.texture.size(),
        );
    }

    fn read(
        &self,
        ctx: &GpuContext,
        encoder: wgpu::CommandEncoder,
        plan: &FaceSurgeryPlan,
        final_stage: bool,
    ) -> Result<Option<Arc<[f32]>>> {
        let bytes = StagingRing::default().read_texture(
            &ctx.device,
            &ctx.queue,
            encoder,
            &self.texture,
            self.texture.width(),
            self.texture.height(),
        )?;
        let rgba: &[f32] = bytemuck::try_cast_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("unaligned face surgery readback"))?;
        plan.validate_field(rgba).map_err(anyhow::Error::msg)?;
        ctx.check_cancellation()?;
        if !final_stage {
            return Ok(None);
        }
        let [w, h] = plan.source_size.map(|n| n as f32);
        let xy: Arc<[f32]> = rgba
            .chunks_exact(4)
            .flat_map(|p| [p[0] * w, p[1] * h])
            .collect();
        ensure!(
            xy.iter().all(|v| v.is_finite()),
            "face surgery source pixel displacement overflow"
        );
        Ok(Some(xy))
    }
}

struct Pipelines {
    layout: wgpu::BindGroupLayout,
    mesh: wgpu::RenderPipeline,
    after: wgpu::RenderPipeline,
}

impl Pipelines {
    fn new(ctx: &GpuContext) -> Self {
        let device = &ctx.device;
        let shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/face_surgery.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("222 unfiltered fields"),
            entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |vs, fs, buffers: &[wgpu::VertexBufferLayout<'_>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers,
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: ctx.pipeline_cache(),
            })
        };
        let mesh = pipeline(
            "vs_mesh",
            "fs_compose",
            &[wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0=>Float32x2,1=>Float32x2],
            }],
        );
        let after = pipeline("vs_full", "fs_after", &[]);
        Self {
            layout,
            mesh,
            after,
        }
    }

    fn draw(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        old: &Field,
        next: &Field,
        mesh: Option<&FaceSurgeryMesh>,
        after: Option<&Field>,
    ) {
        // A partial mesh must leave the entire uncovered region unchanged.
        if mesh.is_some() {
            encoder.copy_texture_to_texture(
                old.texture.as_image_copy(),
                next.texture.as_image_copy(),
                old.texture.size(),
            );
        }
        let previous = old.texture.create_view(&Default::default());
        let layer = after
            .unwrap_or(old)
            .texture
            .create_view(&Default::default());
        let output = next.texture.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&previous),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&layer),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("222 compose"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if mesh.is_some() {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_bind_group(0, &group, &[]);
        if let Some(m) = mesh {
            let vertices: Vec<_> = m
                .destination
                .iter()
                .zip(&m.source)
                .map(|(d, p)| [*d, *p])
                .collect();
            let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("222 D/P"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("222 triangles"),
                contents: bytemuck::cast_slice(&m.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            pass.set_pipeline(&self.mesh);
            pass.set_vertex_buffer(0, vertex.slice(..));
            pass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..m.indices.len() as u32, 0, 0..1);
        } else {
            pass.set_pipeline(&self.after);
            pass.draw(0..3, 0..1);
        }
    }
}

pub(crate) fn encode_face_surgery(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    plan: &FaceSurgeryPlan,
) -> Result<(Field, Arc<[f32]>)> {
    ctx.check()?;
    ctx.check_cancellation()?;
    plan.validate().map_err(anyhow::Error::msg)?;
    let size = plan.field_size();
    let [w, h] = size;
    let limits = ctx.device.limits();
    ensure!(
        w.max(h) <= limits.max_texture_dimension_2d,
        "face surgery field {w}x{h} exceeds texture limit"
    );
    let padded = bytes_for_extent_for_format(w, h, FORMAT)?;
    ensure!(
        padded <= limits.max_buffer_size,
        "face surgery readback exceeds buffer limit"
    );
    // Each synchronous read drops its staging buffer before the next batch.
    let _readback = pool.reserve_external(padded)?;
    let _upload = if plan.before.is_some() || plan.after.is_some() {
        Some(pool.reserve_transfer(padded)?)
    } else {
        None
    };
    ctx.with_validation_and_oom_scope("face surgery 222", |device, _| {
        let mut old = Field::new(ctx, pool, size)?;
        let initial_only = plan.meshes.is_empty() && plan.after.is_none();
        // A fresh WGPU texture is zero-initialized on first read.
        if let Some(xy) = &plan.before {
            old.upload(ctx, xy);
        }
        if plan.before.is_some() || initial_only {
            if let Some(xy) = old
                .read(
                    ctx,
                    device.create_command_encoder(&Default::default()),
                    plan,
                    initial_only,
                )
                .context("face surgery initial field")?
            {
                return Ok((old, xy));
            }
        }
        let mut next = Field::new(ctx, pool, size)?;
        let pipelines = Pipelines::new(ctx);
        for (i, m) in plan.meshes.iter().enumerate() {
            ctx.check_cancellation()?;
            let vertices = (m.source.len() as u64)
                .checked_mul(16)
                .context("face surgery vertex size overflow")?;
            let count = u32::try_from(m.indices.len())?;
            let indices = u64::from(count).div_ceil(2) * 4;
            ensure!(
                vertices.max(indices) <= limits.max_buffer_size,
                "face surgery mesh exceeds buffer limit"
            );
            let _mesh = pool.reserve_external(
                vertices
                    .checked_add(indices)
                    .context("face surgery buffer budget overflow")?,
            )?;
            let mut encoder = device.create_command_encoder(&Default::default());
            pipelines.draw(device, &mut encoder, &old, &next, Some(m), None);
            let last = i + 1 == plan.meshes.len() && plan.after.is_none();
            if let Some(xy) = next
                .read(ctx, encoder, plan, last)
                .with_context(|| format!("face surgery batch {i}, face {}", m.face_index))?
            {
                return Ok((next, xy));
            }
            std::mem::swap(&mut old, &mut next);
        }
        let after = plan
            .after
            .as_deref()
            .context("missing final face surgery batch")?;
        let layer = Field::new(ctx, pool, size)?;
        layer.upload(ctx, after);
        let mut encoder = device.create_command_encoder(&Default::default());
        pipelines.draw(device, &mut encoder, &old, &next, None, Some(&layer));
        let xy = next
            .read(ctx, encoder, plan, true)
            .context("face surgery after field")?
            .context("missing final face surgery readback")?;
        Ok((next, xy))
    })
    .with_context(|| format!("face surgery revision {}", plan.revision))
}
