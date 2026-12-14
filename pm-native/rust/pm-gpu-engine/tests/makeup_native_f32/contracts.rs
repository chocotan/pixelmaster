use crate::*;
use pm_gpu_engine::{
    aux::local_controls::{upload_mask, MaskMetadata},
    lut_registry::{LutId, LutRegistry},
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
#[test]
#[ignore = "requires Vulkan"]
fn native_identity_empty_and_cache_contracts() {
    let ctx = GpuContext::new().unwrap();
    let native = MakeupPass::new_native_display_srgb_f32(&ctx).unwrap();
    let legacy = MakeupPass::new(&ctx).unwrap();
    let mut pool = TexturePool::new(0);
    let mut registry = LutRegistry::default();
    let p = MakeupParams::default();
    let inputs = MakeupInputs {
        revision_hash: 91,
        ..Default::default()
    };
    let node = native
        .prepare(&ctx, &mut pool, &mut registry, &p, inputs, None)
        .unwrap();
    assert!(node.is_identity());
    let key = node
        .cache_key(MakeupBoundary::NativeDisplaySrgbF32, [48, 32])
        .unwrap();
    assert_eq!(key.revision_hash, 91);
    assert!(node
        .cache_key(MakeupBoundary::LegacyLinearF32, [48, 32])
        .is_err());
    let native_parameters = node.parameters().to_vec();
    drop(node);
    let node = legacy
        .prepare(&ctx, &mut pool, &mut registry, &p, inputs, None)
        .unwrap();
    assert_ne!(node.parameters(), native_parameters);
    let f16 = node
        .cache_key(MakeupBoundary::LegacyLinearF16, [48, 32])
        .unwrap();
    let f32 = node
        .cache_key(MakeupBoundary::LegacyLinearF32, [48, 32])
        .unwrap();
    assert_ne!(f16, f32);
    assert_ne!(key, f32);
    assert!(node
        .cache_key(MakeupBoundary::NativeDisplaySrgbF32, [48, 32])
        .is_err());
    drop(node);
    assert_eq!(pool.allocated_bytes(), 0);
    assert_eq!(registry.resident_bytes(), 0);
    let p = MakeupParams {
        eye_red: 100.,
        ..Default::default()
    };
    assert!(native
        .prepare(&ctx, &mut pool, &mut registry, &p, inputs, None)
        .is_err());
    assert_eq!(pool.allocated_bytes(), 0);
    let face = upload_mask(
        &ctx.device,
        MaskMetadata {
            width: 1,
            height: 1,
            channels: 4,
        },
        &[0; 4],
        4,
    )
    .unwrap();
    let empty = MakeupInputs {
        masks: Some(MakeupMasks {
            face: face.as_mask(),
            semantics: None,
            active_face: ActiveFace::All,
            has_coverage: false,
        }),
        ..inputs
    };
    let node = native
        .prepare(&ctx, &mut pool, &mut registry, &p, empty, None)
        .unwrap();
    assert!(node.is_identity());
    drop(node);
    assert_eq!(pool.allocated_bytes(), 0);
}
#[test]
#[ignore = "requires Vulkan"]
fn native_missing_semantic_pose_alias_shape_and_formats() {
    let ctx = GpuContext::new().unwrap();
    let pass = MakeupPass::new_native_display_srgb_f32(&ctx).unwrap();
    let mut pool = TexturePool::new(16 * 1024 * 1024);
    let mut registry = LutRegistry::default();
    let p = MakeupParams {
        teeth_white: 100.,
        teeth_desaturation: 100.,
        ..Default::default()
    };
    let face = upload_mask(
        &ctx.device,
        MaskMetadata {
            width: 1,
            height: 1,
            channels: 4,
        },
        &[255; 4],
        4,
    )
    .unwrap();
    let sem = upload_mask(
        &ctx.device,
        MaskMetadata {
            width: 1,
            height: 1,
            channels: 68,
        },
        &[255; 68],
        68,
    )
    .unwrap();
    let geometry = pool
        .acquire(
            &ctx.device,
            TextureKey {
                width: 2,
                height: 2,
                format: wgpu::TextureFormat::Rgba32Float,
            },
        )
        .unwrap();
    let inputs = MakeupInputs {
        masks: Some(MakeupMasks {
            face: face.as_mask(),
            semantics: None,
            active_face: ActiveFace::All,
            has_coverage: true,
        }),
        geometry: Some(&geometry.texture),
        ..Default::default()
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &p, inputs, None)
        .err()
        .unwrap()
        .to_string()
        .contains("semantic"));
    let inputs = MakeupInputs {
        masks: Some(MakeupMasks {
            semantics: Some(sem.as_mask()),
            ..inputs.masks.unwrap()
        }),
        ..inputs
    };
    let mut bad_face = face.as_mask();
    bad_face.byte_len += 1;
    let malformed = MakeupInputs {
        masks: Some(MakeupMasks {
            face: bad_face,
            ..inputs.masks.unwrap()
        }),
        ..inputs
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &p, malformed, None)
        .is_err());
    let stereo = MakeupParams {
        stereo_highlight: 90.,
        ..Default::default()
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &stereo, inputs, None)
        .err()
        .unwrap()
        .to_string()
        .contains("pose"));
    let invalid_pose = MakeupInputs {
        poses: Some(
            [FacePose {
                source_to_template: [[f32::NAN, 0., 0.], [0., 1., 0.]],
                valid: true,
            }; 4],
        ),
        ..inputs
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &stereo, invalid_pose, None)
        .is_err());
    let mismatch = MakeupParams {
        active_face: ActiveFace::Index(3),
        ..p
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &mismatch, inputs, None)
        .is_err());
    let plan =
        MakeupResourcePlan::for_boundary(2, 2, &p, true, MakeupBoundary::NativeDisplaySrgbF32)
            .unwrap();
    let leases: Vec<_> = plan
        .keys
        .iter()
        .zip(plan.layers)
        .map(|(key, l)| pool.acquire_array(&ctx.device, *key, l).unwrap())
        .collect();
    let resources = MakeupResources {
        curves: &leases[0].texture,
        contour: &leases[1].texture,
        catchlight_raw: &leases[2].texture,
        catchlight_horizontal: &leases[3].texture,
    };
    resources.upload_assets(&ctx.queue).unwrap();
    let aliased = MakeupResources {
        catchlight_horizontal: resources.catchlight_raw,
        ..resources
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &p, inputs, Some(aliased))
        .is_err());
    let input = pool.acquire(&ctx.device, geometry.key).unwrap();
    let output = pool.acquire(&ctx.device, geometry.key).unwrap();
    let half = pool
        .acquire(
            &ctx.device,
            TextureKey {
                format: wgpu::TextureFormat::Rgba16Float,
                ..geometry.key
            },
        )
        .unwrap();
    let wrong_shape = pool
        .acquire(
            &ctx.device,
            TextureKey {
                width: 1,
                ..geometry.key
            },
        )
        .unwrap();
    let node = pass
        .prepare(&ctx, &mut pool, &mut registry, &p, inputs, Some(resources))
        .unwrap();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    for (a, b) in [
        (&input.texture, &input.texture),
        (&input.texture, &geometry.texture),
        (&geometry.texture, &output.texture),
        (&half.texture, &output.texture),
        (&input.texture, &half.texture),
        (&wrong_shape.texture, &output.texture),
    ] {
        assert!(node.encode(&ctx.device, &mut encoder, a, b).is_err());
    }
    node.encode(&ctx.device, &mut encoder, &input.texture, &output.texture)
        .unwrap();
    ctx.queue.submit([encoder.finish()]);
    let other = GpuContext::new().unwrap();
    let mut foreign_encoder = other.device.create_command_encoder(&Default::default());
    assert!(node
        .encode(
            &other.device,
            &mut foreign_encoder,
            &input.texture,
            &output.texture
        )
        .is_err());
    drop(foreign_encoder);
    other.check().unwrap();
    drop(node);
    let before = pool.allocated_bytes();
    assert!(pass
        .prepare(
            &other,
            &mut pool,
            &mut registry,
            &p,
            inputs,
            Some(resources)
        )
        .is_err());
    assert_eq!(pool.allocated_bytes(), before);
    // Mutation after encode -> submit -> drop may evict the bank; no node clones exist.
    registry.load(&ctx, &mut pool, LutId::SkinWhiten).unwrap();
    assert!(registry.contains(LutId::SkinWhiten));
    registry.clear(&mut pool).unwrap();
    for lease in leases
        .into_iter()
        .chain([input, output, half, wrong_shape, geometry])
    {
        pool.discard(lease);
    }
    assert_eq!(pool.allocated_bytes(), 0);
    ctx.check().unwrap();
}
#[test]
#[ignore = "requires Vulkan"]
fn actual_f32_output_budget_and_legacy_f16_f32_inputs() {
    let ctx = GpuContext::new().unwrap();
    let native = MakeupPass::new_native_display_srgb_f32(&ctx).unwrap();
    let legacy = MakeupPass::new(&ctx).unwrap();
    let p = MakeupParams {
        eye_bright: 100.,
        ..Default::default()
    };
    let plan =
        MakeupResourcePlan::for_boundary(48, 32, &p, true, MakeupBoundary::NativeDisplaySrgbF32)
            .unwrap();
    let total = plan.required_texture_bytes().unwrap();
    let mut exact = TexturePool::new(total);
    let mut leases: Vec<_> = plan
        .keys
        .iter()
        .zip(plan.layers)
        .map(|(k, l)| exact.acquire_array(&ctx.device, *k, l).unwrap())
        .collect();
    leases.push(exact.acquire(&ctx.device, plan.output).unwrap());
    assert_eq!(exact.allocated_bytes(), total);
    for lease in leases {
        exact.discard(lease);
    }
    let mut short = TexturePool::new(total - 1);
    let leases: Vec<_> = plan
        .keys
        .iter()
        .zip(plan.layers)
        .map(|(k, l)| short.acquire_array(&ctx.device, *k, l).unwrap())
        .collect();
    assert!(short.acquire(&ctx.device, plan.output).is_err());
    for lease in leases {
        short.discard(lease);
    }
    assert_eq!(short.allocated_bytes(), 0);
    let mut pool = TexturePool::new(32 * 1024 * 1024);
    let mut registry = LutRegistry::default();
    for index in [1, 4, 8, 11, 25, 31] {
        let c = fixtures::cases()[index].clone();
        let f16 = gpu::render_boundary(
            &ctx,
            &legacy,
            &mut pool,
            &mut registry,
            &c,
            MakeupBoundary::LegacyLinearF16,
        );
        let f32 = gpu::render_boundary(
            &ctx,
            &legacy,
            &mut pool,
            &mut registry,
            &c,
            MakeupBoundary::LegacyLinearF32,
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&f16.pixels),
            bytemuck::cast_slice::<_, u8>(&f32.pixels),
            "legacy source precision {}",
            c.name
        );
    }
    let mut c = cases::cases()[1].clone();
    c.face.fill(0);
    c.semantics.fill(0);
    for (i, px) in c.pixels.iter_mut().enumerate() {
        px[0] = 0.1234567 + (i % 13) as f32 * 0.0012345;
    }
    let result = gpu::render_boundary(
        &ctx,
        &native,
        &mut pool,
        &mut registry,
        &c,
        MakeupBoundary::NativeDisplaySrgbF32,
    );
    assert_eq!(
        result.pixels, c.pixels,
        "uncovered F32 values must not incur an F16 or gamma round trip"
    );
    assert!(result
        .pixels
        .iter()
        .any(|px| half::f16::from_f32(px[0]).to_f32() != px[0]));
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
}
