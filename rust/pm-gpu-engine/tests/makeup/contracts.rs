use crate::*;
use pm_gpu_engine::{
    aux::local_controls::{upload_mask, MaskMetadata},
    lut_registry::{LutId, LutRegistry},
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
#[test]
#[ignore = "requires GPU"]
fn exact_bank_lru_budget_pressure_and_upload_errors() {
    let ctx = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(8 * 1024 * 1024);
    let mut registry = LutRegistry::default();
    let s4 = registry.load(&ctx, &mut pool, LutId::SkinWhiten).unwrap();
    assert_eq!(s4.bytes(), 1024 * 1024);
    // This is the required scheduler boundary: submit S4 before its borrow ends.
    ctx.queue.submit([]);
    let ids = [
        LutId::TeethWhiten,
        LutId::TeethBright,
        LutId::EyePupilSat,
        LutId::EyebrowLut,
        LutId::EyeshadowLut,
        LutId::EyeSatNeg,
        LutId::EyeLumaPos,
        LutId::LipSatPos,
        LutId::LipSatNeg,
        LutId::LipLumaPos,
    ];
    {
        let bank = registry.load_rgb_bank(&ctx, &mut pool, &ids).unwrap();
        assert_eq!(bank.size(), 7_864_320);
        ctx.queue.submit([]);
    }
    assert!(!registry.contains(LutId::SkinWhiten));
    assert_eq!(registry.resident_bytes(), 7_864_320);
    assert_eq!(pool.allocated_bytes(), 7_864_320);
    assert!(registry
        .load_rgb_bank(&ctx, &mut pool, &[ids[0], ids[0]])
        .is_err());
    assert!(registry.load_rgb_bank(&ctx, &mut pool, &[]).is_err());
    assert!(registry
        .load_rgb_bank(&ctx, &mut pool, &[LutId::SkinTonePreset1])
        .is_err());
    assert_eq!(registry.resident_bytes(), 7_864_320);
    // S4 may evict the packed S6 bank only after S6 submission/drop, never via clones.
    registry.load(&ctx, &mut pool, LutId::SkinWarm).unwrap();
    assert!(registry.rgb_bank().is_none());
    assert_eq!(pool.allocated_bytes(), 1024 * 1024);
    let image = pool
        .acquire(
            &ctx.device,
            TextureKey {
                width: 1024,
                height: 768,
                format: wgpu::TextureFormat::Rgba16Float,
            },
        )
        .unwrap();
    assert!(registry.load_rgb_bank(&ctx, &mut pool, &ids).is_err());
    assert!(pool.allocated_bytes() <= 8 * 1024 * 1024);
    pool.discard(image);
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    let mut small = LutRegistry::new(1024 * 1024).unwrap();
    assert!(small.load_rgb_bank(&ctx, &mut pool, &ids).is_err());
    assert_eq!(pool.allocated_bytes(), 0);
}
#[test]
#[ignore = "requires GPU"]
fn active_source_pose_and_semantic_contracts_fail_explicitly() {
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
        &[255, 255, 0, 0],
        4,
    )
    .unwrap();
    let m = MakeupMasks {
        face: face.as_mask(),
        semantics: None,
        active_face: ActiveFace::All,
        has_coverage: true,
    };
    let p = MakeupParams {
        eye_red: 100.,
        ..Default::default()
    };
    let missing = MakeupInputs {
        masks: Some(m),
        ..Default::default()
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &p, missing, None)
        .err()
        .unwrap()
        .to_string()
        .contains("semantic"));
    let semantics = upload_mask(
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
                width: 1,
                height: 1,
                format: wgpu::TextureFormat::Rgba32Float,
            },
        )
        .unwrap();
    let posed = MakeupInputs {
        masks: Some(MakeupMasks {
            semantics: Some(semantics.as_mask()),
            ..m
        }),
        geometry: Some(&geometry.texture),
        ..Default::default()
    };
    let contour = MakeupParams {
        stereo_highlight: 50.,
        ..Default::default()
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &contour, posed, None)
        .err()
        .unwrap()
        .to_string()
        .contains("pose"));
    pool.discard(geometry);
    let empty = MakeupInputs {
        masks: Some(MakeupMasks {
            has_coverage: false,
            ..m
        }),
        ..Default::default()
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &p, empty, None)
        .unwrap()
        .is_identity());
    let mismatch = MakeupParams {
        active_face: ActiveFace::Index(2),
        ..p
    };
    assert!(pass
        .prepare(&ctx, &mut pool, &mut registry, &mismatch, empty, None)
        .is_err());
    assert_eq!(pool.allocated_bytes(), 0);
}
