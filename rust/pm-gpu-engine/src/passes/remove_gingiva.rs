//! RemoveGingiva 1009: all oral cutouts, a common mesh draw, then one backfill.
use crate::{
    texture_pool::{PoolTexture, TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::geometry::GingivaPlan;
use wgpu::util::DeviceExt;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
type MeshVertex = [[f32; 2]; 3];
const VERTEX_BYTES: u64 = std::mem::size_of::<MeshVertex>() as u64;

fn mesh_vertices(face: &pm_render_contract::geometry::GingivaFace) -> [MeshVertex; 90] {
    // Signed heights above the line through the subnasale (66) parallel to
    // the mouth corners (26, 42). The common UV area scale cancels in ratios.
    let [nx, ny] = face.source[66];
    let [lx, ly] = face.source[26];
    let [rx, ry] = face.source[42];
    let height = |[x, y]: [f32; 2]| (rx - lx) * (y - ny) - (ry - ly) * (x - nx);
    // The entire upper arc must remain mobile, including high smile corners.
    let clearance = |points: &[[f32; 2]; 90]| {
        (0..13).chain(26..43).map(|i| height(points[i])).fold(f32::INFINITY, f32::min)
    };
    let gap = clearance(&face.source);
    let base = 0.5 * gap.min(clearance(&face.destination));
    std::array::from_fn(|i| {
        let dst = face.destination[i];
        let src = face.source[i];
        let ramp = if base > 0.0 && gap.is_finite() {
            [src, dst].map(|p| (height(p) - base) / (gap - base))
        } else {
            [1.0; 2]
        };
        [dst, src, ramp]
    })
}

struct Pipelines {
    upper_lip: Option<wgpu::RenderPipeline>,
    cutout: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,
    reshape: wgpu::RenderPipeline,
    backfill: wgpu::RenderPipeline,
}

impl Pipelines {
    fn new(ctx: &GpuContext, with_lip: bool) -> Self {
        let device = &ctx.device;
        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/remove_gingiva.wgsl"));
        let bindings = [0, 1, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: if binding == 2 {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            } else {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            },
            count: None,
        });
        let layout = |count| {
            let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &bindings[..count],
            });
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&group],
                push_constant_ranges: &[],
            })
        };
        let pipeline = |layout: &wgpu::PipelineLayout, vs, fs, buffers: &[wgpu::VertexBufferLayout<'_>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers,
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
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
        let mesh_layout = layout(1);
        Self {
            upper_lip: with_lip.then(|| pipeline(&layout(2), "vs_full", "fs_upper_lip", &[])),
            cutout: if with_lip {
                pipeline(&layout(4), "vs_full", "fs_cutout_lip", &[])
            } else {
                pipeline(&layout(3), "vs_full", "fs_cutout", &[])
            },
            copy: pipeline(&mesh_layout, "vs_full", "fs_copy", &[]),
            reshape: pipeline(&mesh_layout, "vs_mesh", "fs_reshape", &[wgpu::VertexBufferLayout {
                array_stride: VERTEX_BYTES,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32x2],
            }]),
            backfill: pipeline(&layout(2), "vs_full", "fs_backfill", &[]),
        }
    }
}

fn begin<'a>(
    device: &wgpu::Device,
    encoder: &'a mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    inputs: &[wgpu::BindingResource<'_>],
    target: &wgpu::TextureView,
) -> wgpu::RenderPass<'a> {
    let entries: Vec<_> = inputs.iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: resource.clone(),
    }).collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass
}

pub(crate) fn encode(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    encoder: &mut wgpu::CommandEncoder,
    base: &wgpu::Texture,
    plan: &GingivaPlan,
) -> Result<PoolTexture> {
    use wgpu::BindingResource::TextureView;
    let device = &ctx.device;
    let [width, height] = plan.source_size;
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    ensure!(base.size() == size && base.format() == FORMAT && base.sample_count() == 1
        && base.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
        "RemoveGingiva requires a full-frame sampleable RGBA32Float input");
    // Pooled textures cannot be render attachments. Reuse the cutout target for 95.
    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC;
    ensure!(FORMAT.guaranteed_format_features(device.features()).allowed_usages.contains(usage),
        "RemoveGingiva requires RGBA32Float render attachments");
    let limits = device.limits();
    let mut bytes = u64::from(width) * u64::from(height) * 32;
    let mut upload = 0;
    if let Some(field) = &plan.upper_lip {
        let [w, h] = field.size;
        ensure!(w.max(h) <= limits.max_texture_dimension_2d, "upper lip field exceeds texture limit");
        bytes += field.xy.len() as u64 * 4;
        upload += u64::from((w * 8).next_multiple_of(256)) * u64::from(h);
    }
    for face in &plan.faces {
        let indices = u64::from(u32::try_from(face.indices.len())?).div_ceil(2) * 4;
        ensure!(indices <= limits.max_buffer_size, "RemoveGingiva index buffer too large");
        bytes += 90 * VERTEX_BYTES + indices;
        if let Some(mask) = &face.oral {
            let [w, h] = mask.size;
            ensure!(w.max(h) <= limits.max_texture_dimension_2d, "oral mask exceeds texture limit");
            bytes += mask.rgba.len() as u64 + 32;
            upload += u64::from((w * 4).next_multiple_of(256)) * u64::from(h);
        }
    }
    let _scratch = pool.reserve_external(bytes)?;
    let _upload = if upload > 0 { Some(pool.reserve_transfer(upload)?) } else { None };
    let output = pool.acquire(device, TextureKey { width, height, format: FORMAT })?;
    let pipelines = Pipelines::new(ctx, plan.upper_lip.is_some());
    let work = ["gingiva ping", "gingiva pong"].map(|label| device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage,
        view_formats: &[],
    }));
    let views = work.each_ref().map(|tex| tex.create_view(&Default::default()));
    let mut original = base.create_view(&Default::default());
    let mut lip_view = None;
    if let Some(field) = &plan.upper_lip {
        let [width, height] = field.size;
        let lip = device.create_texture_with_data(&ctx.queue, &wgpu::TextureDescriptor {
            label: Some("gingiva 215 displacement"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }, wgpu::util::TextureDataOrder::LayerMajor, bytemuck::cast_slice(&field.xy));
        let view = lip.create_view(&Default::default());
        begin(device, encoder, pipelines.upper_lip.as_ref().unwrap(),
            &[TextureView(&original), TextureView(&view)], &views[0]).draw(0..3, 0..1);
        // Keep G0 intact through mask accumulation and backfill. The final copy
        // can reuse this texture after the last G1 read, without a third scratch.
        encoder.copy_texture_to_texture(work[0].as_image_copy(), output.texture.as_image_copy(), size);
        if plan.faces.is_empty() {
            return Ok(output);
        }
        original = output.texture.create_view(&Default::default());
        lip_view = Some(view);
    }
    let mut source = &original;
    let mut next = 0;
    for mask in plan.faces.iter().filter_map(|face| face.oral.as_ref()) {
        // Queue uploads precede submission, so each cutout needs its own mask and rows.
        let [width, height] = mask.size;
        let oral = device.create_texture_with_data(&ctx.queue, &wgpu::TextureDescriptor {
            label: Some("gingiva oral G"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }, wgpu::util::TextureDataOrder::LayerMajor, &mask.rgba);
        let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gingiva ROI rows"),
            contents: bytemuck::bytes_of(&mask.uv_rows),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let roi = oral.create_view(&Default::default());
        let mut inputs = vec![TextureView(source), TextureView(&roi), rows.as_entire_binding()];
        if let Some(view) = &lip_view {
            inputs.push(TextureView(view));
        }
        begin(device, encoder, &pipelines.cutout, &inputs, &views[next]).draw(0..3, 0..1);
        source = &views[next];
        next ^= 1;
    }

    {
        // Seed uncovered pixels without requiring COPY_SRC on the caller's base.
        let mut pass = begin(device, encoder, &pipelines.copy, &[TextureView(source)], &views[next]);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&pipelines.reshape);
        for face in &plan.faces {
            let vertices = mesh_vertices(face);
            let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gingiva destination/source"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gingiva triangles"),
                contents: bytemuck::cast_slice(&face.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            pass.set_vertex_buffer(0, vertex.slice(..));
            pass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..face.indices.len() as u32, 0, 0..1);
        }
    }
    let result = next ^ 1;
    begin(device, encoder, &pipelines.backfill,
        &[TextureView(&views[next]), TextureView(&original)], &views[result]).draw(0..3, 0..1);
    encoder.copy_texture_to_texture(work[result].as_image_copy(), output.texture.as_image_copy(), size);
    Ok(output)
}
