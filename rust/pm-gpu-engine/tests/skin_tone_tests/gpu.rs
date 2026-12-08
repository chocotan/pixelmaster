#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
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
fn byte(v: f32) -> u8 {
    let v = v.clamp(0., 1.);
    let srgb = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    };
    (srgb.clamp(0., 1.) * 255.).round() as u8
}

#[test]
#[ignore = "native CPU Halide JIT + GPU; PM_GPU_INDEX=0 cargo test -p pm-gpu-engine --test skin_tone -- --ignored --test-threads=1"]
fn native_production_halide_operator_and_chain_parity() {
    let directory = root().join("ml/qa/wgpu-phase2/skin-tone");
    std::fs::create_dir_all(&directory).unwrap();
    let report = directory.join("report.json");
    if report.exists() {
        std::fs::remove_file(&report).unwrap();
    }
    let cases = fixtures::cases();
    for (index, case) in cases.iter().enumerate() {
        case.write(&directory, index);
    }
    let status = Command::new("python3")
        .arg(root().join(&reference_fixture::name("local-provider/verify_wgpu_skin_reference")))
        .arg(&directory)
        .arg(cases.len().to_string())
        .arg("--gpu-test-binary")
        .arg(std::env::current_exe().unwrap())
        .status()
        .unwrap();
    assert!(status.success(), "native production Halide reference failed");
    let bins_checked = super::bins::verify(&directory);
    let context = GpuContext::new().unwrap();
    let pass = SkinTonePass::new(&context).unwrap();
    let mut registry = lut_registry::LutRegistry::default();
    let mut pool = texture_pool::TexturePool::new(texture_pool::DEFAULT_TEXTURE_BUDGET);
    let mut reports = Vec::new();
    let mut failed = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let expected = std::fs::read(directory.join(format!("case-{index}.halide.f32"))).unwrap();
        let expected: Vec<[f32; 4]> = expected
            .chunks_exact(16)
            .map(|pixel| {
                std::array::from_fn(|c| {
                    f32::from_le_bytes(pixel[c * 4..c * 4 + 4].try_into().unwrap())
                })
            })
            .collect();
        let actual = render(&context, &pass, &mut pool, &mut registry, case);
        assert_eq!(actual.len(), expected.len());
        let mut max_delta = 0u8;
        let mut squares = 0.0f64;
        let mut max_linear = 0.0f32;
        let mut hdr_max_linear = 0.0f32;
        let mut linear_squares = 0.0f64;
        let mut native_bytes = Vec::new();
        let mut gpu_bytes = Vec::new();
        for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a[3], b[3], "{} alpha", case.name);
            for c in 0..3 {
                assert!(a[c].is_finite() && b[c].is_finite());
                let aa = byte(a[c]);
                let bb = byte(b[c]);
                let delta = aa.abs_diff(bb);
                max_delta = max_delta.max(delta);
                squares += f64::from(delta).powi(2);
                let linear_error = (a[c] - b[c]).abs();
                max_linear = max_linear.max(linear_error);
                linear_squares += f64::from(linear_error).powi(2);
                if case.pixels[index][..3].iter().any(|v| *v > 1.0) {
                    hdr_max_linear = hdr_max_linear.max(linear_error);
                }
                native_bytes.push(bb);
                gpu_bytes.push(aa);
            }
        }
        let mse = squares / (actual.len() * 3) as f64;
        let psnr = if mse == 0. {
            None
        } else {
            Some(10.0 * (255.0f64.powi(2) / mse).log10())
        };
        let linear_mse = linear_squares / (actual.len() * 3) as f64;
        let linear_psnr = (linear_mse > 0.0).then(|| -10.0 * linear_mse.log10());
        // Fixture scene range is <=1.75; reject errors beyond two f16 ULPs there,
        // even when an HDR channel clips to the same display byte in both outputs.
        let passed = max_delta <= 1 && psnr.is_none_or(|p| p >= 52.) && max_linear <= 2.0 / 1024.0;
        if !passed {
            failed.push(case.name.clone());
        }
        println!(
            "{}: max_delta={max_delta} PSNR={psnr:?} max_linear={max_linear}",
            case.name
        );
        let flat: Vec<f32> = actual.iter().flatten().copied().collect();
        std::fs::write(
            directory.join(format!("case-{index}.wgpu.f32")),
            bytemuck::cast_slice(&flat),
        )
        .unwrap();
        // PPM strips: source | real CPU Halide | wgpu | 6x absolute RGB difference.
        let mut sheet = format!("P6\n{} {}\n255\n", case.width * 4, case.height).into_bytes();
        let row = case.width as usize * 3;
        for y in 0..case.height as usize {
            for x in 0..case.width as usize {
                sheet.extend(
                    case.pixels[y * case.width as usize + x][..3]
                        .iter()
                        .map(|v| byte(*v)),
                );
            }
            sheet.extend_from_slice(&native_bytes[y * row..(y + 1) * row]);
            sheet.extend_from_slice(&gpu_bytes[y * row..(y + 1) * row]);
            sheet.extend(
                native_bytes[y * row..(y + 1) * row]
                    .iter()
                    .zip(&gpu_bytes[y * row..(y + 1) * row])
                    .map(|(a, b)| a.abs_diff(*b).saturating_mul(6)),
            );
        }
        std::fs::write(directory.join(format!("case-{index}.ppm")), sheet).unwrap();
        reports.push(format!(
            "{{\"case\":\"{}\",\"max_delta\":{},\"psnr\":{},\"max_linear\":{},\"hdr_max_linear\":{},\"linear_psnr_unit_peak\":{},\"passed\":{}}}",
            case.name,
            max_delta,
            psnr.map_or("null".to_owned(), |v| v.to_string()),
            max_linear,
            hdr_max_linear,
            linear_psnr.map_or("null".to_owned(), |v| v.to_string()),
            passed
        ));
    }
    let warped = std::fs::read(directory.join("case-50.halide.f32")).unwrap();
    let output_uv = std::fs::read(directory.join("case-51.halide.f32")).unwrap();
    let geometric_delta = warped
        .chunks_exact(4)
        .zip(output_uv.chunks_exact(4))
        .map(|(a, b)| {
            (f32::from_le_bytes(a.try_into().unwrap()) - f32::from_le_bytes(b.try_into().unwrap()))
                .abs()
        })
        .fold(0.0f32, f32::max);
    assert!(
        geometric_delta > 0.01,
        "geometry fixture must reject output UV substitution"
    );
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    std::fs::write(report,format!("{{\"adapter\":\"{}\",\"reference\":\"native CPU Halide production block\",\"gate\":\"MaxDelta<=1 AND PSNR>=52 AND unclipped-linear-max<=2/1024\",\"native_bins_checked\":{},\"cases\":[{}]}}\n",
        context.identity.name.replace('"',"'"),bins_checked,reports.join(","))).unwrap();
    assert!(failed.is_empty(), "S4 parity failures: {failed:?}");
    assert!(Command::new("python3")
        .arg(root().join("ml/tools/analyze_skin_tone_parity.py"))
        .status()
        .unwrap()
        .success());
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
        5 * 1024 * 1024 + 33 * 33 * 33 * 4 + CURVE_ASSET_BYTES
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
