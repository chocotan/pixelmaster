use pm_gpu_engine::GpuContext;

/// Isolated regression reproducer for NVIDIA's descending unsigned-loop crash.
/// Run with PM_GPU_INDEX=0 cargo test -p pm-gpu-engine --test color_driver -- --ignored.
#[test]
#[ignore = "requires explicitly selected GPU"]
fn complete_s7_shader_compiles_on_hardware() {
    let ctx = GpuContext::new().unwrap();
    pm_gpu_engine::passes::s7_color_finish::ColorPass::new(&ctx.device).unwrap();
    ctx.check().unwrap();
}
