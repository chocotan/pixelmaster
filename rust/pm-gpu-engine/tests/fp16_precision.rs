//! Verify the storage conversion rounding mode separately from pipeline math.
#[path = "../src/passes/precision.rs"]
mod precision;

use pm_gpu_engine::GpuContext;
use wgpu::util::DeviceExt;

#[test]
#[ignore = "requires explicitly selected GPU"]
fn nearest_even_fp16_storage_matches_cpu_rounding() {
    let ctx = GpuContext::new().unwrap();
    let mut values: Vec<[f32; 4]> = (0..1024)
        .map(|i| {
            [
                i as f32 / 1023.,
                (i as f32 + 0.49) * 0.00001,
                -(i as f32 + 0.5) * 0.000001,
                1.,
            ]
        })
        .collect();
    values[..4].copy_from_slice(&[
        [
            1. + 1. / 2048.,
            1. + 3. / 2048.,
            -1. - 1. / 2048.,
            -1. - 3. / 2048.,
        ],
        [
            2f32.powi(-25),
            3. * 2f32.powi(-25),
            -2f32.powi(-25),
            -3. * 2f32.powi(-25),
        ],
        [0., -0., 65504., -65504.],
        [
            2f32.powi(-14) - 2f32.powi(-25),
            2f32.powi(-14),
            2f32.powi(-24),
            -2f32.powi(-24),
        ],
    ]);
    let source = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rounding samples"),
            contents: bytemuck::cast_slice(&values),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rounding output"),
        size: wgpu::Extent3d {
            width: 1024,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rounding diagnostic"), source: wgpu::ShaderSource::Wgsl(precision::nearest_even_fp16(r#"
@group(0) @binding(0) var<storage,read> values: array<vec4f>;
@group(0) @binding(1) var output: texture_storage_2d<rgba16float,write>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let v=values[id.x];
    textureStore(output,vec2i(i32(id.x),0),v);
    textureStore(output,vec2i(i32(id.x),1),vec4f(unpack2x16float(pack2x16float(v.xy)),unpack2x16float(pack2x16float(v.zw))));
}
"#, "output").into()),
    });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let view = texture.create_view(&Default::default());
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: source.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    });
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1024 * 2 * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(16, 1, 1);
    }
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8192),
                rows_per_image: Some(2),
            },
        },
        texture.size(),
    );
    ctx.queue.submit([encoder.finish()]);
    let slice = read.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let expected: Vec<u8> = values
        .iter()
        .flatten()
        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
        .collect();
    for row in 0..2 {
        let mismatches = mapped[row * 8192..(row + 1) * 8192]
            .chunks_exact(2)
            .zip(expected.chunks_exact(2))
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("row {row}: {mismatches} RNE mismatches");
        assert_eq!(
            mismatches, 0,
            "composed storage writes must implement nearest-even rounding"
        );
    }
}
