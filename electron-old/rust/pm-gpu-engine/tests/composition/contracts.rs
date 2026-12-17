use super::support::*;
use pm_gpu_engine::{
    passes::portrait_beauty::{composition::*, correction::*, resource_plan::MaskCoverage},
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    uniforms::beauty::BeautyParams,
    GpuContext,
};
pub fn rejections(
    ctx: &GpuContext,
    pass: &CompositionPass,
    input: &wgpu::Texture,
    output: &wgpu::Texture,
    plan: &CompositionPlan,
    inputs: &CompositionInputs<'_>,
    allocation: &CompositionAllocation,
) {
    let check = |i: &CompositionInputs<'_>| {
        pass.validate(&ctx.device, input, output, plan, i, Some(allocation))
    };
    assert!(check(inputs).is_ok());
    assert!(check(&CompositionInputs {
        inpaint: None,
        ..*inputs
    })
    .is_err());
    assert!(check(&CompositionInputs {
        statistics: None,
        ..*inputs
    })
    .is_err());
    assert!(check(&CompositionInputs {
        semantics: None,
        ..*inputs
    })
    .is_err());
    let mut stale = *inputs;
    stale.key.repair_revision += 1;
    assert!(check(&stale).is_err());
    stale = *inputs;
    stale.key.source_id += 1;
    assert!(check(&stale).is_err());
    stale = *inputs;
    stale.beauty.geometry_revision += 1;
    assert!(check(&stale).is_err());
    stale = *inputs;
    stale.beauty.mask_revision += 1;
    assert!(check(&stale).is_err());
    stale = *inputs;
    stale.statistics_key.source_analysis_revision += 1;
    assert!(check(&stale).is_err());
    stale = *inputs;
    stale.beauty.tile_origin = [1, 0];
    assert!(check(&stale).is_err());
    assert!(pass
        .validate(&ctx.device, input, input, plan, inputs, Some(allocation))
        .is_err());
    assert!(pass
        .validate(&ctx.device, input, output, plan, inputs, None)
        .is_err());
    let caller = CallerReservation::for_inputs(input, output, inputs, 0).unwrap();
    let required = plan.reserved_bytes() + caller.external_bytes;
    let mut short = TexturePool::new(required - 1);
    assert!(plan
        .allocate(&ctx.device, &mut short, inputs.key, caller)
        .is_err());
    assert_eq!(short.allocated_bytes(), 0);
    assert_eq!(short.allocation_count(), 0);
    let mut shared = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    shared.reserve_assets(DEFAULT_TEXTURE_BUDGET - 1).unwrap();
    assert!(plan
        .allocate(&ctx.device, &mut shared, inputs.key, caller)
        .is_err());
    assert_eq!(shared.allocated_bytes(), DEFAULT_TEXTURE_BUDGET - 1);
    let neutral = CompositionPlan::new(
        input.width(),
        input.height(),
        &BeautyParams::default(),
        MaskCoverage::Present,
    )
    .unwrap();
    let mut empty_pool = TexturePool::new(0);
    let empty = neutral
        .allocate(&ctx.device, &mut empty_pool, inputs.key, caller)
        .unwrap();
    assert_eq!(empty_pool.allocated_bytes(), 0);
    assert_eq!(empty.reserved_bytes(), 0);
    empty.release(&mut empty_pool).unwrap();
    let lookup = texture(&ctx.device, 1, 1, wgpu::TextureFormat::Rgba8Uint);
    upload(ctx, &lookup, &[0; 4]);
    let key = CorrectionKey {
        repair_revision: 0,
        ..inputs.key
    };
    key.validate().unwrap();
    let empty_inputs = CompositionInputs {
        key,
        inpaint: Some(InpaintProtection {
            occupancy: &lookup,
            key,
        }),
        ..*inputs
    };
    let caller = CallerReservation::for_inputs(input, output, &empty_inputs, 0).unwrap();
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let a = plan.allocate(&ctx.device, &mut pool, key, caller).unwrap();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode(
        &ctx.device,
        &mut encoder,
        input,
        output,
        plan,
        &empty_inputs,
        Some(&a),
    )
    .unwrap();
    ctx.queue.submit(Some(encoder.finish()));
    ctx.device.poll(wgpu::Maintain::Wait);
    a.release(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
}
