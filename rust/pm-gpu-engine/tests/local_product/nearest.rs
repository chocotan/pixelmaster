use pm_gpu_engine::{
    passes::s5_tone_local::{ToneAux, TonePass},
    uniforms::tone::ToneParams,
    GpuContext,
};

fn texture(ctx: &GpuContext, w: u32, h: u32, layers: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("local nearest boundary fixture"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, texture: &wgpu::Texture, bytes: &[u8], bpp: u32) {
    ctx.queue.write_texture(
        texture.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width() * bpp),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}
fn render(
    ctx: &GpuContext,
    pass: &TonePass,
    input: &wgpu::Texture,
    output: &wgpu::Texture,
    detail: &wgpu::Texture,
    support: &wgpu::Texture,
    local: &wgpu::Texture,
    coordinates: Option<&wgpu::Texture>,
) -> Vec<u8> {
    let mut params = ToneParams::default();
    params.statistics = [-10.0, -3.0, 0.0, 1.0];
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode_with_aux(
        &ctx.device,
        &mut encoder,
        input,
        output,
        &params,
        ToneAux {
            detail: Some(detail),
            support: Some(support),
            local_controls: Some(local),
            local_coordinates: coordinates,
        },
    )
    .unwrap();
    let row = output.width() * 8;
    let stride = row.div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nearest Tone readback"),
        size: u64::from(stride),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(1),
            },
        },
        output.size(),
    );
    ctx.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let bytes = mapped[..row as usize].to_vec();
    drop(mapped);
    buffer.unmap();
    ctx.check().unwrap();
    bytes
}

#[test]
#[ignore = "selected GPU; local consumer must use native nearest at exact half-cell boundaries"]
fn tone_source_controls_use_nearest_at_half_cells_and_repeat_edges() {
    let ctx = GpuContext::new().unwrap();
    let pass = TonePass::new(&ctx.device);
    let mut uv: Vec<[f32; 2]> = vec![
        [-0.25, 0.25],
        [0.0, 0.25],
        [0.25, 0.25],
        [0.4999, 0.25],
        [0.5, 0.25],
        [0.5001, 0.25],
        [0.75, 0.25],
        [1.25, 0.25],
    ];
    for y in [0.4999, 0.5, 0.5001] {
        for x in [0.4999, 0.5, 0.5001] {
            uv.push([x, y]);
        }
    }
    uv.extend([[0.25, -0.25], [0.25, 1.25], [1.25, 1.25]]);
    let width = uv.len() as u32;
    let cells: [[f32; 12]; 4] = [
        [0.5, 15., -10., 20., -20., 10., -10., 12., 8., 99., 13., -15.],
        [-0.2, -20., 10., -15., 15., -5., 5., -12., -8., -99., -10., 20.],
        [0.8, 25., 20., 25., 30., 15., 0., 20., -15., 37., -15., -25.],
        [-0.4, -10., -15., -25., -30., -15., 10., -20., 15., -37., 20., 30.],
    ];
    let indices: Vec<usize> = uv
        .iter()
        .map(|p| {
            let x = ((p[0] * 2.0 - 0.5 + 0.5).floor() as i32).clamp(0, 1) as usize;
            let y = ((p[1] * 2.0 - 0.5 + 0.5).floor() as i32).clamp(0, 1) as usize;
            y * 2 + x
        })
        .collect();
    assert_eq!(&indices[..8], &[0, 0, 0, 0, 1, 1, 1, 1]);
    let f16 = wgpu::TextureFormat::Rgba16Float;
    let f32 = wgpu::TextureFormat::Rgba32Float;
    let input = texture(&ctx, width, 1, 1, f16);
    let output = texture(&ctx, width, 1, 1, f16);
    let detail = texture(&ctx, width, 1, 1, f32);
    let support = texture(&ctx, width, 1, 1, f32);
    let coordinates = texture(&ctx, width, 1, 1, f32);
    let grid = texture(&ctx, 2, 2, 3, f32);
    let expanded = texture(&ctx, width, 1, 3, f32);
    let pixels: Vec<u8> = (0..width)
        .flat_map(|_| {
            [0.18, 0.14, 0.09, 0.75]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    upload(&ctx, &input, &pixels, 8);
    upload(
        &ctx,
        &detail,
        bytemuck::cast_slice(&vec![[0.15f32, 0.14, 0.15, 0.13]; width as usize]),
        16,
    );
    upload(
        &ctx,
        &support,
        bytemuck::cast_slice(&vec![[0.03f32, 0., 0., 0.]; width as usize]),
        16,
    );
    let coords: Vec<[f32; 4]> = uv.iter().map(|p| [p[0], p[1], 0., 1.]).collect();
    upload(&ctx, &coordinates, bytemuck::cast_slice(&coords), 16);
    let packed: Vec<[f32; 4]> = (0..3)
        .flat_map(|layer| {
            cells
                .iter()
                .map(move |cell| std::array::from_fn(|c| cell[layer * 4 + c]))
        })
        .collect();
    let expected: Vec<[f32; 4]> = (0..3)
        .flat_map(|layer| {
            indices
                .iter()
                .map(move |&index| std::array::from_fn(move |c| cells[index][layer * 4 + c]))
        })
        .collect();
    upload(&ctx, &grid, bytemuck::cast_slice(&packed), 16);
    upload(&ctx, &expanded, bytemuck::cast_slice(&expected), 16);
    let actual = render(
        &ctx,
        &pass,
        &input,
        &output,
        &detail,
        &support,
        &grid,
        Some(&coordinates),
    );
    let nearest = render(&ctx, &pass, &input, &output, &detail, &support, &expanded, None);
    assert_ne!(
        &nearest[3 * 8..4 * 8],
        &nearest[4 * 8..5 * 8],
        "fixture must visibly cross the exact half-cell boundary"
    );
    assert_eq!(
        actual, nearest,
        "source-grid consumers must select native nearest controls without blending cells"
    );
}
