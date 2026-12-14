use crate::*;
use pm_gpu_engine::{
    aux::local_controls::{upload_mask, MaskMetadata},
    lut_registry::LutRegistry,
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
#[test]
#[ignore = "requires GPU"]
fn diagnostic_checkpoint_rejects_geometry_feedback_before_encoding() {
    let ctx = GpuContext::new().unwrap();
    let pass = MakeupPass::new(&ctx).unwrap();
    let mut pool = TexturePool::new(16 * 1024 * 1024);
    let mut registry = LutRegistry::default();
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
    pool.reserve_sidecars(face.allocated_bytes() + sem.allocated_bytes())
        .unwrap();
    let input = pool
        .acquire(
            &ctx.device,
            TextureKey {
                width: 1,
                height: 1,
                format: wgpu::TextureFormat::Rgba16Float,
            },
        )
        .unwrap();
    let geometry = pool
        .acquire(
            &ctx.device,
            TextureKey {
                width: 1,
                height: 1,
                format: wgpu::TextureFormat::Rgba32Float,
            },
        )
        .unwrap();
    let params = MakeupParams {
        brow_enhance: 60.,
        ..Default::default()
    };
    let plan = MakeupResourcePlan::new(1, 1, &params, true).unwrap();
    let mut images = Vec::new();
    for (i, key) in plan.keys.into_iter().enumerate() {
        images.push(
            pool.acquire_array(&ctx.device, key, plan.layers[i])
                .unwrap(),
        );
    }
    let resources = MakeupResources {
        curves: &images[0].texture,
        contour: &images[1].texture,
        catchlight_raw: &images[2].texture,
        catchlight_horizontal: &images[3].texture,
    };
    resources.upload_assets(&ctx.queue).unwrap();
    let inputs = MakeupInputs {
        masks: Some(MakeupMasks {
            face: face.as_mask(),
            semantics: Some(sem.as_mask()),
            active_face: ActiveFace::All,
            has_coverage: true,
        }),
        geometry: Some(&geometry.texture),
        ..Default::default()
    };
    let node = pass
        .prepare(
            &ctx,
            &mut pool,
            &mut registry,
            &params,
            inputs,
            Some(resources),
        )
        .unwrap();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    assert!(node
        .encode_checkpoint(
            &ctx.device,
            &mut encoder,
            &input.texture,
            &geometry.texture,
            MakeupCheckpoint::BeforeEyeRed
        )
        .is_err());
    ctx.queue.submit(Some(encoder.finish()));
    drop(node);
    ctx.check().unwrap();
    registry.clear(&mut pool).unwrap();
    pool.discard(input);
    pool.discard(geometry);
    for image in images {
        pool.discard(image);
    }
    pool.reserve_sidecars(0).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
}
