//! Diagnostic public-plan render with physical aliasing disabled, never a CPU renderer.
use super::support::*;
use pm_gpu_engine::{
    passes::portrait_beauty::composition::*,
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use std::{fs, path::Path};
pub fn snapshots(
    ctx: &GpuContext,
    pass: &CompositionPass,
    input: &wgpu::Texture,
    output: &wgpu::Texture,
    plan: &CompositionPlan,
    inputs: &CompositionInputs<'_>,
    dir: &Path,
) {
    let mut diagnostic = plan.clone();
    diagnostic.allocation_keys.clear();
    for image in &mut diagnostic.images {
        image.physical_slot = diagnostic.allocation_keys.len();
        diagnostic.allocation_keys.push(image.key);
    }
    let caller = CallerReservation::for_inputs(
        input,
        output,
        inputs,
        u64::from((input.width() * 16).div_ceil(256) * 256) * u64::from(input.height()),
    )
    .unwrap();
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let a = diagnostic
        .allocate(&ctx.device, &mut pool, inputs.key, caller)
        .unwrap();
    let mut e = ctx.device.create_command_encoder(&Default::default());
    pass.encode(
        &ctx.device,
        &mut e,
        input,
        output,
        &diagnostic,
        inputs,
        Some(&a),
    )
    .unwrap();
    ctx.queue.submit(Some(e.finish()));
    ctx.device.poll(wgpu::Maintain::Wait);
    for (id, image) in diagnostic.images.iter().enumerate() {
        if image.first_dispatch != usize::MAX {
            let data = read(
                ctx,
                ctx.device.create_command_encoder(&Default::default()),
                a.image(&diagnostic, id),
            );
            fs::write(
                dir.join(format!(
                    "{}.checkpoint.gpu.rgba8",
                    image.name.replace(' ', "-")
                )),
                data,
            )
            .unwrap();
        }
    }
    if std::env::var("PM_S3_FLOAT_CASES").is_ok_and(|s|s.split(',').any(|n|Some(n)==dir.file_name().and_then(|v|v.to_str()))) {floats::capture(ctx,&diagnostic,inputs,&a,dir);}
    a.release(&mut pool).unwrap();
}
#[path="float.rs"]
mod floats;
