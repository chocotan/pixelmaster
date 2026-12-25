use super::*;
pub(super) fn rejections(
    ctx: &GpuContext,
    pass: &UnificationPass,
    input: &wgpu::Texture,
    output: &wgpu::Texture,
    p: &UnificationParams,
    inputs: &UnificationInputs<'_>,
    plan: &UnificationPlan,
    r: &UnificationResources<'_>,
) {
    let fail = |i: UnificationInputs<'_>, resources: Option<&UnificationResources<'_>>| {
        let mut e = ctx.device.create_command_encoder(&Default::default());
        assert!(pass
            .encode(&ctx.device, &mut e, input, output, p, &i, resources)
            .is_err());
    };
    fail(
        UnificationInputs {
            statistics: None,
            ..*inputs
        },
        Some(r),
    );
    fail(
        UnificationInputs {
            semantic_packed_mask: None,
            ..*inputs
        },
        Some(r),
    );
    fail(*inputs, None);
    let key = inputs.expected_key;
    for bad in [
        StatisticsKey {
            source_id: key.source_id + 1,
            ..key
        },
        StatisticsKey {
            source_revision: 2,
            ..key
        },
        StatisticsKey {
            source_analysis_revision: 2,
            ..key
        },
        StatisticsKey {
            mask_revision: 2,
            ..key
        },
        StatisticsKey {
            semantic_revision: 2,
            ..key
        },
        StatisticsKey { active_face: 0, ..key },
        StatisticsKey {
            denoise_bits: 0.4f32.to_bits(),
            ..key
        },
    ] {
        fail(
            UnificationInputs {
                expected_key: bad,
                ..*inputs
            },
            Some(r),
        );
    }
    let bank = inputs.semantic_packed_mask.unwrap();
    fail(
        UnificationInputs {
            semantic_packed_mask: Some(SemanticPackedMask {
                key: StatisticsKey {
                    source_revision: 2,
                    ..key
                },
                ..bank
            }),
            ..*inputs
        },
        Some(r),
    );
    for extent in [[16384, 16384], [u32::MAX, u32::MAX], [0, 32]] {
        fail(
            UnificationInputs {
                semantic_packed_mask: Some(SemanticPackedMask { extent, ..bank }),
                ..*inputs
            },
            Some(r),
        );
    }
    fail(
        UnificationInputs {
            source_precision: if inputs.source_precision == SourcePrecision::LinearRgba16 {
                SourcePrecision::LinearRgba32
            } else {
                SourcePrecision::LinearRgba16
            },
            ..*inputs
        },
        Some(r),
    );
    for beauty in [
        BeautyInputs {
            face_mask: None,
            ..inputs.beauty
        },
        BeautyInputs {
            source_fields: None,
            ..inputs.beauty
        },
        BeautyInputs {
            tile_origin: [1, 0],
            ..inputs.beauty
        },
        BeautyInputs {
            mask_revision: 2,
            ..inputs.beauty
        },
    ] {
        fail(UnificationInputs { beauty, ..*inputs }, Some(r));
    }
    let mut e = ctx.device.create_command_encoder(&Default::default());
    let empty = UnificationInputs {
        beauty: BeautyInputs {
            coverage: MaskCoverage::Empty,
            face_mask: None,
            source_fields: None,
            ..inputs.beauty
        },
        statistics: None,
        semantic_packed_mask: None,
        ..*inputs
    };
    assert_eq!(
        pass.encode(&ctx.device, &mut e, input, output, p, &empty, None)
            .unwrap(),
        BeautyDispatch::Bypassed
    );
    let state = r.byte_state(plan, inputs);
    pass.encode_dominant(&ctx.device, &mut e, &state, r.images[6], p, &empty)
        .unwrap();
    assert_eq!(
        pass.encode_byte(&ctx.device, &mut e, &state, r.images[8], p, &empty)
            .unwrap(),
        BeautyDispatch::Bypassed
    );
    let mut bad = state;
    bad.geometry_revision += 1;
    assert!(pass
        .encode_byte(&ctx.device, &mut e, &bad, r.images[8], p, inputs)
        .is_err());
    bad = state;
    bad.key.source_revision += 1;
    assert!(pass
        .encode_byte(&ctx.device, &mut e, &bad, r.images[8], p, inputs)
        .is_err());
    assert!(pass
        .encode_byte(&ctx.device, &mut e, &state, state.water_rgb, p, inputs)
        .is_err());
    let aliased = UnificationResources {
        images: r.images.iter().map(|_| r.images[0]).collect(),
    };
    fail(*inputs, Some(&aliased));
    let mut tiny = TexturePool::new(plan.temporary_bytes() - 1);
    assert!(plan.allocate(&ctx.device, &mut tiny).is_err());
    assert_eq!(tiny.allocated_bytes(), 0);
    let mut shared = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    shared
        .reserve_sidecars(DEFAULT_TEXTURE_BUDGET - plan.temporary_bytes() + 1)
        .unwrap();
    let before = shared.allocated_bytes();
    assert!(plan.allocate(&ctx.device, &mut shared).is_err());
    assert_eq!(shared.allocated_bytes(), before);
}
