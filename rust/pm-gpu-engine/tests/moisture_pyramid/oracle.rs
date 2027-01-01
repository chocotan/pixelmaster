use super::engine::{
    export::{moisture_pyramid::PyramidStage, SourceWindow},
    GpuContext,
};
use pm_render_contract::RenderExtent;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use wgpu::util::DeviceExt;

pub fn read_tile(path: &Path, full: RenderExtent, w: SourceWindow) -> Vec<u8> {
    let mut file = File::open(path).unwrap();
    let mut bytes = vec![0; w.extent.pixels() as usize * 8];
    for (dy, row) in bytes
        .chunks_exact_mut(w.extent.width as usize * 8)
        .enumerate()
    {
        file.seek(SeekFrom::Start(
            ((u64::from(w.origin[1]) + dy as u64) * u64::from(full.width) + u64::from(w.origin[0]))
                * 8,
        ))
        .unwrap();
        file.read_exact(row).unwrap();
    }
    bytes
}
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct U {
    size: [u32; 4],
    ab: [u32; 4],
    cd: [u32; 4],
    canvas: [u32; 4],
    controls: [f32; 4],
}
unsafe impl bytemuck::Zeroable for U {}
unsafe impl bytemuck::Pod for U {}
/// Comparison-only whole-GPU production source. Runtime under test never calls this.
pub fn whole(ctx: &GpuContext, dir: &Path, w: u32, h: u32, stages: &[PyramidStage; 5]) {
    let source = super::engine::passes::portrait_beauty::moisture::byte_shader_sources()[0].clone();
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unchanged whole-GPU oracle"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipelines = ["build", "down"].map(|name| {
        ctx.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
    });
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("whole oracle working bytes"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Uint,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    ctx.queue.write_texture(
        texture.as_image_copy(),
        &fs::read(dir.join("working.rgba8")).unwrap(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        texture.size(),
    );
    let view = texture.create_view(&Default::default());
    let mut previous: Option<wgpu::Buffer> = None;
    for (lv, s) in stages.iter().enumerate() {
        let bytes = s.extent.pixels() * 8;
        let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oracle packed level"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oracle packed read"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let input = if lv == 0 {
            RenderExtent {
                width: 1,
                height: 1,
            }
        } else {
            stages[lv - 1].extent
        };
        let u = U {
            size: [s.extent.width, s.extent.height, lv as u32, 0],
            ab: [input.width, input.height, 1, 1],
            cd: [1; 4],
            canvas: [w, h, stages[0].extent.width, stages[0].extent.height],
            controls: [0.; 4],
        };
        let uniform = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: uniform.as_entire_binding(),
            },
        ];
        if let Some(p) = &previous {
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: p.as_entire_binding(),
            });
        } else {
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&view),
            });
        }
        let pipeline = &pipelines[usize::from(lv > 0)];
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(s.extent.width.div_ceil(8), s.extent.height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
        ctx.queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let mapped = read.slice(..).get_mapped_range();
        fs::write(
            dir.join(format!("stage-{lv}.whole-gpu.native2word")),
            &mapped,
        )
        .unwrap();
        drop(mapped);
        read.unmap();
        previous = Some(out);
    }
    ctx.check().unwrap();
}

/// QA artifacts are copied from the bounded reader, never a private backing path.
pub fn write_spool_tile(
    file: &mut File,
    extent: RenderExtent,
    window: SourceWindow,
    bpp: usize,
    bytes: &[u8],
) {
    use std::io::Write;
    assert_eq!(bytes.len(), window.extent.pixels() as usize * bpp);
    for (dy, row) in bytes
        .chunks_exact(window.extent.width as usize * bpp)
        .enumerate()
    {
        file.seek(SeekFrom::Start(
            ((u64::from(window.origin[1]) + dy as u64) * u64::from(extent.width)
                + u64::from(window.origin[0]))
                * bpp as u64,
        ))
        .unwrap();
        file.write_all(row).unwrap();
    }
}
