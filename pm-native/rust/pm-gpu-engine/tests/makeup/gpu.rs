use crate::*;
use fixtures::*;
use pm_gpu_engine::{
    aux::local_controls::{upload_mask, MaskMetadata},
    lut_registry::LutRegistry,
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
pub struct Rendered {
    pub pixels: Vec<[f32; 4]>,
    pub before: Option<Vec<[f32; 4]>>,
    pub red: Option<Vec<[f32; 4]>>,
}
pub fn upload(ctx: &GpuContext, t: &wgpu::Texture, bytes: &[u8], pixel: u32) {
    ctx.queue.write_texture(
        t.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width() * pixel),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
pub fn download(ctx: &GpuContext, t: &wgpu::Texture) -> Vec<[f32; 4]> {
    let pixel = if t.format() == wgpu::TextureFormat::Rgba32Float {
        16
    } else {
        8
    };
    let stride = (t.width() * pixel).div_ceil(256) * 256;
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * t.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = ctx.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &b,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(t.height()),
            },
        },
        t.size(),
    );
    ctx.queue.submit(Some(e.finish()));
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    b.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let map = b.slice(..).get_mapped_range();
    let mut out = Vec::new();
    for row in map.chunks_exact(stride as usize) {
        for px in row[..t.width() as usize * pixel as usize].chunks_exact(pixel as usize) {
            out.push(std::array::from_fn(|c| {
                if pixel == 16 {
                    f32::from_le_bytes(px[4 * c..4 * c + 4].try_into().unwrap())
                } else {
                    half::f16::from_bits(u16::from_le_bytes(
                        px[2 * c..2 * c + 2].try_into().unwrap(),
                    ))
                    .to_f32()
                }
            }));
        }
    }
    drop(map);
    b.unmap();
    out
}
pub fn render(
    ctx: &GpuContext,
    pass: &MakeupPass,
    pool: &mut TexturePool,
    registry: &mut LutRegistry,
    c: &Case,
) -> Rendered {
    render_boundary(
        ctx,
        pass,
        pool,
        registry,
        c,
        MakeupBoundary::LegacyLinearF16,
    )
}
pub fn render_boundary(
    ctx: &GpuContext,
    pass: &MakeupPass,
    pool: &mut TexturePool,
    registry: &mut LutRegistry,
    c: &Case,
    boundary: MakeupBoundary,
) -> Rendered {
    assert_eq!(pass.domain(), boundary.domain());
    let input = pool
        .acquire(
            &ctx.device,
            TextureKey {
                width: W,
                height: H,
                format: boundary.input_format(),
            },
        )
        .unwrap();
    let output = pool
        .acquire(&ctx.device, boundary.output_key([W, H]).unwrap())
        .unwrap();
    let geometry = pool
        .acquire(
            &ctx.device,
            TextureKey {
                width: W,
                height: H,
                format: wgpu::TextureFormat::Rgba32Float,
            },
        )
        .unwrap();
    let before = pool.acquire(&ctx.device, geometry.key).unwrap();
    let red = pool.acquire(&ctx.device, geometry.key).unwrap();
    let halves: Vec<u16> = c
        .pixels
        .iter()
        .flatten()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect();
    if boundary.input_format() == wgpu::TextureFormat::Rgba16Float {
        upload(ctx, &input.texture, bytemuck::cast_slice(&halves), 8);
    } else {
        upload(ctx, &input.texture, bytemuck::cast_slice(&c.pixels), 16);
    }
    upload(
        ctx,
        &geometry.texture,
        bytemuck::cast_slice(&c.coordinates),
        16,
    );
    let face = upload_mask(
        &ctx.device,
        MaskMetadata {
            width: FW,
            height: FH,
            channels: 4,
        },
        &c.face,
        u64::MAX,
    )
    .unwrap();
    let semantics = upload_mask(
        &ctx.device,
        MaskMetadata {
            width: SW,
            height: SH,
            channels: 68,
        },
        &c.semantics,
        u64::MAX,
    )
    .unwrap();
    pool.reserve_sidecars(face.allocated_bytes() + semantics.allocated_bytes())
        .unwrap();
    let plan = MakeupResourcePlan::for_boundary(W, H, &c.params, c.covered, boundary).unwrap();
    let mut leases = Vec::new();
    for (i, key) in plan.keys.into_iter().enumerate() {
        leases.push(
            pool.acquire_array(&ctx.device, key, plan.layers[i])
                .unwrap(),
        );
    }
    let resources = MakeupResources {
        curves: &leases[0].texture,
        contour: &leases[1].texture,
        catchlight_raw: &leases[2].texture,
        catchlight_horizontal: &leases[3].texture,
    };
    resources.upload_assets(&ctx.queue).unwrap();
    let inputs = MakeupInputs {
        masks: Some(MakeupMasks {
            face: face.as_mask(),
            semantics: Some(semantics.as_mask()),
            active_face: c.params.active_face,
            has_coverage: c.covered,
        }),
        geometry: Some(&geometry.texture),
        poses: c.poses,
        revision_hash: 43,
        ..Default::default()
    };
    let node = pass
        .prepare(ctx, pool, registry, &c.params, inputs, Some(resources))
        .unwrap();
    assert_eq!(node.sidecar_hash(), 43);
    assert_eq!(node.cache_key(boundary, [W, H]).unwrap().boundary, boundary);
    let identity = node.is_identity();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    node.encode(&ctx.device, &mut encoder, &input.texture, &output.texture)
        .unwrap();
    if !identity {
        node.encode_checkpoint(
            &ctx.device,
            &mut encoder,
            &input.texture,
            &before.texture,
            MakeupCheckpoint::BeforeEyeRed,
        )
        .unwrap();
        node.encode_checkpoint(
            &ctx.device,
            &mut encoder,
            &input.texture,
            &red.texture,
            MakeupCheckpoint::AfterEyeRed,
        )
        .unwrap();
    }
    ctx.queue.submit(Some(encoder.finish()));
    drop(node);
    let result = Rendered {
        pixels: if identity {
            c.pixels.clone()
        } else {
            download(ctx, &output.texture)
        },
        before: (!identity).then(|| download(ctx, &before.texture)),
        red: (!identity).then(|| download(ctx, &red.texture)),
    };
    ctx.check().unwrap();
    if c.name == "all-active" {
        assert_eq!(registry.rgb_bank().unwrap().size(), 10 * 512 * 512 * 3);
        assert!(registry.resident_bytes() <= 8 * 1024 * 1024);
    }
    for t in leases {
        pool.discard(t);
    }
    for t in [input, output, geometry, before, red] {
        pool.discard(t);
    }
    pool.reserve_sidecars(0).unwrap();
    result
}
pub fn byte(v: f32) -> u8 {
    let v = v.clamp(0., 1.);
    let s = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    };
    (s.clamp(0., 1.) * 255.).round() as u8
}
