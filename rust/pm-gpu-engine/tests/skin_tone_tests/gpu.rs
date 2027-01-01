use super::super::*;
use super::fixtures::{self, Fixture};
use aux::local_controls::{upload_mask, MaskMetadata};

pub(super) fn texture(
    context: &GpuContext,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
    output: bool,
) -> wgpu::Texture {
    context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S4 contract fixture"),
        size: wgpu::Extent3d {
            width: extent[0],
            height: extent[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | if output {
                wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::empty()
            },
        view_formats: &[],
    })
}
pub(super) fn upload(
    context: &GpuContext,
    texture: &wgpu::Texture,
    bytes: &[u8],
    pixel_bytes: u32,
) {
    context.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width() * pixel_bytes),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}
pub(super) fn download(context: &GpuContext, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
    let stride = (texture.width() * 8).div_ceil(256) * 256;
    let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(texture.height()),
            },
        },
        texture.size(),
    );
    context.queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    context.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let mut pixels = Vec::new();
    for y in 0..texture.height() as usize {
        for pixel in mapped[y * stride as usize..y * stride as usize + texture.width() as usize * 8]
            .chunks_exact(8)
        {
            pixels.push(std::array::from_fn(|c| {
                half::f16::from_bits(u16::from_le_bytes(
                    pixel[c * 2..c * 2 + 2].try_into().unwrap(),
                ))
                .to_f32()
            }));
        }
    }
    drop(mapped);
    buffer.unmap();
    pixels
}
fn render(
    context: &GpuContext,
    pass: &SkinTonePass,
    pool: &mut texture_pool::TexturePool,
    registry: &mut lut_registry::LutRegistry,
    case: &Fixture,
) -> Vec<[f32; 4]> {
    let extent = [case.width, case.height];
    let input = texture(context, extent, wgpu::TextureFormat::Rgba16Float, false);
    let output = texture(context, extent, wgpu::TextureFormat::Rgba16Float, true);
    let geometry = texture(context, extent, wgpu::TextureFormat::Rgba32Float, false);
    let half: Vec<u16> = case
        .pixels
        .iter()
        .flatten()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect();
    upload(context, &input, bytemuck::cast_slice(&half), 8);
    upload(
        context,
        &geometry,
        bytemuck::cast_slice(&case.coordinates),
        16,
    );
    let face = upload_mask(
        &context.device,
        MaskMetadata {
            width: case.face_extent[0],
            height: case.face_extent[1],
            channels: 4,
        },
        &case.face,
        u64::MAX,
    )
    .unwrap();
    let local = upload_mask(
        &context.device,
        MaskMetadata {
            width: case.local_extent[0],
            height: case.local_extent[1],
            channels: 68,
        },
        &case.local,
        u64::MAX,
    )
    .unwrap();
    pool.reserve_sidecars(face.allocated_bytes() + local.allocated_bytes())
        .unwrap();
    let before = registry.resident_bytes();
    let inputs = SkinToneInputs {
        masks: Some(SkinMasks {
            face: face.as_mask(),
            semantics: Some(local.as_mask()),
            active_face: case.params.active_face,
            has_skin: case.has_skin,
        }),
        geometry: Some(&geometry),
        statistics: Some(SkinToneStats::new(case.mean).unwrap()),
        revision_hash: 17,
    };
    let node = pass
        .prepare(context, pool, registry, &case.params, inputs)
        .unwrap();
    assert_eq!(node.id(), graph::node::NodeId::SkinToneLut);
    assert_eq!(node.sidecar_hash(), 17);
    assert_eq!(node.parameters().len(), 224);
    let identity = node.is_identity();
    let mut encoder = context.device.create_command_encoder(&Default::default());
    node.encode(&context.device, &mut encoder, &input, &output)
        .unwrap();
    // Submit BEFORE releasing the immutable LUT set, so later cases may evict safely.
    context.queue.submit(Some(encoder.finish()));
    drop(node);
    if case.name == "all-active" {
        let diagnostic =
            super::precision::render(context, pass, pool, registry, &case.params, inputs, &input);
        super::precision::save(context, &diagnostic);
    }
    if case.name == "translucency-only-no-lut" {
        assert_eq!(before, 0);
        assert_eq!(registry.resident_bytes(), CURVE_ASSET_BYTES);
        assert_eq!(registry.resident_count(), 0);
        assert_eq!(
            registry.skin_curve_atlas().unwrap().size(),
            CURVE_ASSET_BYTES
        );
        assert!(registry.sampler().is_none());
    }
    let result = if identity {
        case.pixels.clone()
    } else {
        download(context, &output)
    };
    pool.reserve_sidecars(0).unwrap();
    context.check().unwrap();
    result
}

#[test]
#[ignore = "requires GPU; PM_GPU_INDEX=0 --ignored --test-threads=1"]
fn gpu_skin_tone_chain_checks_node_and_lut_residency() {
    let directory = root().join("ml/qa/wgpu-phase2/skin-tone");
    std::fs::create_dir_all(&directory).unwrap();
    let cases = fixtures::cases();
    let context = GpuContext::new().unwrap();
    let pass = SkinTonePass::new(&context).unwrap();
    let mut registry = lut_registry::LutRegistry::default();
    let mut pool = texture_pool::TexturePool::new(texture_pool::DEFAULT_TEXTURE_BUDGET);
    for (index, case) in cases.iter().enumerate() {
        let actual = render(&context, &pass, &mut pool, &mut registry, case);
        let flat: Vec<f32> = actual.iter().flatten().copied().collect();
        std::fs::write(
            directory.join(format!("case-{index}.wgpu.f32")),
            bytemuck::cast_slice(&flat),
        )
        .unwrap();
    }
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
}

#[test]
#[ignore = "requires GPU; single threaded with PM_GPU_INDEX=0"]
fn missing_inputs_identity_and_complete_lut_set_budget_fail_safely() {
    let context = GpuContext::new().unwrap();
    let pass = SkinTonePass::new(&context).unwrap();
    let mut registry = lut_registry::LutRegistry::default();
    let mut pool = texture_pool::TexturePool::new(8 * 1024 * 1024);
    let params = SkinToneParams {
        whiten: 100.,
        translucency: 100.,
        ..Default::default()
    };
    let node = pass
        .prepare(
            &context,
            &mut pool,
            &mut registry,
            &params,
            SkinToneInputs::default(),
        )
        .unwrap();
    assert!(node.is_identity());
    drop(node);
    assert_eq!(registry.resident_bytes(), 0);
    let fm = upload_mask(
        &context.device,
        MaskMetadata {
            width: 2,
            height: 2,
            channels: 4,
        },
        &[255; 16],
        16,
    )
    .unwrap();
    let masks = SkinMasks {
        face: fm.as_mask(),
        semantics: None,
        active_face: ActiveFace::All,
        has_skin: true,
    };
    assert!(pass
        .prepare(
            &context,
            &mut pool,
            &mut registry,
            &params,
            SkinToneInputs {
                masks: Some(masks),
                ..Default::default()
            }
        )
        .is_err());
    let geometry = texture(&context, [2, 2], wgpu::TextureFormat::Rgba32Float, false);
    let inputs = SkinToneInputs {
        masks: Some(masks),
        geometry: Some(&geometry),
        ..Default::default()
    };
    assert!(pass
        .prepare(&context, &mut pool, &mut registry, &params, inputs)
        .is_err());
    let mismatch = SkinToneParams {
        whiten: 100.,
        active_face: ActiveFace::Index(1),
        ..Default::default()
    };
    assert!(pass
        .prepare(&context, &mut pool, &mut registry, &mismatch, inputs)
        .is_err());
    let all = SkinToneParams {
        whiten: 100.,
        ruddy: 100.,
        temperature: 100.,
        tint: 100.,
        face_bright: 100.,
        preset: SkinPreset::Preset8,
        preset_amount: 100.,
        ..Default::default()
    };
    let mut small_pool = texture_pool::TexturePool::new(3 * 1024 * 1024);
    assert!(pass
        .prepare(&context, &mut small_pool, &mut registry, &all, inputs)
        .is_err());
    context.check().unwrap();
    registry.clear(&mut small_pool).unwrap();
    let node = pass
        .prepare(&context, &mut pool, &mut registry, &all, inputs)
        .unwrap();
    assert!(!node.is_identity());
    drop(node);
    assert_eq!(
        registry.resident_bytes(),
        5 * 64 * 64 * 64 * 4 + CURVE_ASSET_BYTES
    );
    assert_eq!(pool.allocated_bytes(), registry.resident_bytes());
    assert_eq!(
        registry.skin_curve_atlas().unwrap().usage(),
        wgpu::BufferUsages::STORAGE
    );
    let before = registry.resident_bytes();
    assert!(registry
        .load_skin_curve_atlas(&context, &mut pool, &[0.0; 4])
        .is_err());
    assert!(registry
        .load_skin_curve_atlas(&context, &mut pool, &vec![0.0; 514 + 19 * 256])
        .is_err());
    assert_eq!(registry.resident_bytes(), before);
    assert_eq!(pool.allocated_bytes(), before);
    registry.trim(&mut pool, before - 1).unwrap();
    assert!(registry.skin_curve_atlas().is_none());
    assert_eq!(registry.resident_bytes(), before - CURVE_ASSET_BYTES);
    assert_eq!(pool.allocated_bytes(), registry.resident_bytes());
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    context.check().unwrap();
}
