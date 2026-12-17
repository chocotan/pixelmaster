use super::*;
use crate::{staging_ring::StagingRing, GpuContext};

#[test]
fn typed_payload_is_storage_and_all_s7_uniforms_fit_512_bytes() {
    assert_eq!(std::mem::size_of::<ColorParams>(), 800);
    for source in [
        include_str!("../../shaders/s7_color_finish.wgsl").to_owned(),
        hdr::native_hdr_shader_source(),
    ] {
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        let mut uniforms = 0;
        let mut storages = 0;
        let mut color_payloads = 0;
        for (_, global) in module.global_variables.iter() {
            if matches!(global.space, naga::AddressSpace::Storage { .. }) {
                storages += 1;
            }
            if global.binding.as_ref().is_some_and(|b| b.binding == 3) {
                color_payloads += 1;
                assert_eq!(
                    global.space,
                    naga::AddressSpace::Storage {
                        access: naga::StorageAccess::LOAD,
                    }
                );
                let naga::TypeInner::Struct { span, .. } = module.types[global.ty].inner else {
                    panic!("typed color parameter struct missing");
                };
                assert_eq!(span, 800);
            }
            if global.space == naga::AddressSpace::Uniform {
                let naga::TypeInner::Struct { span, .. } = module.types[global.ty].inner else {
                    panic!("S7 uniform must be a typed struct");
                };
                assert!(span <= 512, "S7 uniform is {span} bytes");
                uniforms += 1;
            }
        }
        assert_eq!(color_payloads, 1);
        assert_eq!(storages, 6);
        assert!(uniforms > 0);
        assert_eq!(source.matches("@binding(12)").count(), 1);
    }
}

#[test]
#[ignore = "requires explicitly selected GPU"]
fn adapter_storage_limits_are_checked_and_512_byte_uniform_limit_is_supported() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        ..Default::default()
    });
    let index = std::env::var("PM_GPU_INDEX")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()
        .unwrap();
    let adapter = instance
        .enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .nth(index)
        .unwrap();
    for (bindings, bytes, supported) in [
        (5, 1024 * 1024, false),
        (6, 799, false),
        (6, 1024 * 1024, true),
    ] {
        let limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: bindings,
            max_storage_buffer_binding_size: bytes,
            max_uniform_buffer_binding_size: 512,
            ..wgpu::Limits::default().using_resolution(adapter.limits())
        };
        let (device, _) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("S7 bounded storage device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: Default::default(),
            },
            None,
        ))
        .unwrap();
        assert_eq!(ColorPass::new(&device).is_ok(), supported);
        assert_eq!(ColorPass::new_native_hdr(&device).is_ok(), supported);
    }
}

fn texture(
    ctx: &GpuContext,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S7 original-alpha contract"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, texture: &wgpu::Texture, bytes: &[u8], stride: u32) {
    ctx.queue.write_texture(
        texture.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width() * stride),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}

#[test]
#[ignore = "requires explicitly selected GPU"]
fn original_f32_alpha_is_exact_without_changing_rgb_or_standalone_alpha() {
    let ctx = GpuContext::new().unwrap();
    let pass = ColorPass::new(&ctx.device).unwrap();
    // Samples straddle every byte-rounding boundary; half precision loses the side.
    let mut alphas = vec![-1., 0., 0.5, 1., 2.];
    for i in 0..255 {
        let boundary = (i as f32 + 0.5) / 255.;
        alphas.extend([boundary - 0.00001, boundary + 0.00001]);
    }
    let size = [alphas.len() as u32, 1];
    let sampled = texture(
        &ctx,
        size,
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let input = texture(
        &ctx,
        size,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let output = texture(
        &ctx,
        size,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::STORAGE_BINDING,
    );
    let scene: Vec<[f32; 4]> = alphas.iter().map(|a| [9., -7., 4., *a]).collect();
    let half: Vec<[u16; 4]> = alphas
        .iter()
        .map(|a| [0.17, 0.43, 0.71, *a].map(|v| half::f16::from_f32(v).to_bits()))
        .collect();
    upload(&ctx, &sampled, bytemuck::cast_slice(&scene), 16);
    upload(&ctx, &input, bytemuck::cast_slice(&half), 8);
    let params = ColorParams {
        controls: [23., -17., 12., 0.],
        canvas: [size[0] as f32, 1., 0., 0.],
        ..Default::default()
    };
    let curves = ColorSidecars::default();
    use crate::core_nodes::{node_key, ColorNode};
    use crate::graph::node::{NodeId, NodeKey, NodeRoi};
    let dependency = NodeKey {
        node: NodeId::GeomWarp,
        upstream: 11,
        parameters: 23,
        sidecars: 37,
        roi: NodeRoi::default(),
    };
    let key = |alpha| {
        node_key(
            &ColorNode {
                pass: &pass,
                params: &params,
                sidecars: &curves,
                guide: &input,
                coordinates: None,
                s1_alpha: alpha,
                local: None,
                native: None,
            },
            dependency,
            dependency.roi,
        )
    };
    let original_key = key(Some((&sampled, dependency)));
    assert_ne!(original_key, key(None));
    for changed in [
        NodeKey {
            upstream: dependency.upstream + 1,
            ..dependency
        },
        NodeKey {
            parameters: dependency.parameters + 1,
            ..dependency
        },
        NodeKey {
            sidecars: dependency.sidecars + 1,
            ..dependency
        },
        NodeKey {
            roi: NodeRoi {
                origin_x: 1,
                ..dependency.roi
            },
            ..dependency
        },
    ] {
        assert_ne!(
            original_key,
            key(Some((&sampled, changed))),
            "alpha source epoch/geometry/repair/ROI must invalidate S7"
        );
    }
    assert_eq!(original_key, key(Some((&sampled, dependency))));
    let mut staging = StagingRing::default();
    let mut render = |alpha| {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode_with_alpha_source(
            &ctx.device,
            &mut encoder,
            &input,
            &input,
            None,
            &output,
            &params,
            &curves,
            None,
            alpha,
        )
        .unwrap();
        staging
            .read_rgba(&ctx.device, &ctx.queue, encoder, &output, size[0], 1)
            .unwrap()
    };
    let standalone = render(None);
    let exact = render(Some(&sampled));
    let quantize = |a: f32| (a.clamp(0., 1.) * 255. + 0.5).floor() as u8;
    let mut differences = 0;
    for (i, (legacy, original)) in standalone
        .chunks_exact(4)
        .zip(exact.chunks_exact(4))
        .enumerate()
    {
        assert_eq!(
            &legacy[..3],
            &original[..3],
            "alpha source changed RGB at {i}"
        );
        assert_eq!(
            legacy[3],
            quantize(half::f16::from_bits(half[i][3]).to_f32())
        );
        assert_eq!(
            original[3],
            quantize(alphas[i]),
            "original alpha mismatch at {i}"
        );
        differences += usize::from(legacy[3] != original[3]);
    }
    assert!(differences > 100, "fixture must expose half-rounded alpha");
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    for invalid in [
        input.clone(),
        texture(
            &ctx,
            [size[0] - 1, 1],
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::TEXTURE_BINDING,
        ),
        texture(
            &ctx,
            size,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING,
        ),
    ] {
        assert!(pass
            .encode_with_alpha_source(
                &ctx.device,
                &mut encoder,
                &input,
                &input,
                None,
                &output,
                &params,
                &curves,
                None,
                Some(&invalid)
            )
            .is_err());
    }
    ctx.check().unwrap();
}
