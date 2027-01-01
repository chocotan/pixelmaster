use pm_gpu_engine::{graph::node::RenderPassNode, passes::beauty_makeup::*};
use std::{path::PathBuf, process::Command};
mod makeup {
    pub mod checkpoints;
    pub mod contracts;
    pub mod fixtures;
    pub mod gpu;
    pub mod parity;
    pub mod variations;
}
use makeup::fixtures;
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
#[test]
fn typed_controls_resource_plan_and_full_shader() {
    let module = naga::front::wgsl::parse_str(shader_source())
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(shader_source())));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert!(MakeupParams::default().is_identity());
    assert_eq!(
        std::mem::size_of::<pm_gpu_engine::uniforms::makeup::MakeupUniform>(),
        3792
    );
    assert!(MakeupParams {
        eye_red: f32::NAN,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(MakeupParams {
        eye_red: -1.,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(MakeupParams {
        lip_saturation: -100.,
        ..Default::default()
    }
    .validate()
    .is_ok());
    let params = MakeupParams {
        eye_bright: 100.,
        ..Default::default()
    };
    let plan = MakeupResourcePlan::new(1024, 768, &params, true).unwrap();
    // The eye correction and cosmetics share the fused S6 pass.
    assert_eq!(plan.dispatches, 1);
    assert!(plan.temporary_bytes() < 7 * 1024 * 1024);
    assert_eq!(
        MakeupResourcePlan::new(1024, 768, &params, false)
            .unwrap()
            .dispatches,
        0
    );
    assert_eq!(fixtures::cases().len(), 56);
}
#[test]
#[ignore = "requires GPU"]
fn active_missing_inputs_rejected_and_identity_has_zero_allocation() {
    let ctx = pm_gpu_engine::GpuContext::new().unwrap();
    let pass = MakeupPass::new(&ctx).unwrap();
    let mut pool = pm_gpu_engine::texture_pool::TexturePool::new(1024 * 1024);
    let mut registry = pm_gpu_engine::lut_registry::LutRegistry::default();
    let p = MakeupParams::default();
    let node = pass
        .prepare(
            &ctx,
            &mut pool,
            &mut registry,
            &p,
            MakeupInputs::default(),
            None,
        )
        .unwrap();
    assert!(node.is_identity());
    drop(node);
    assert_eq!(pool.allocated_bytes(), 0);
    let p = MakeupParams {
        teeth_white: 100.,
        teeth_desaturation: 100.,
        ..Default::default()
    };
    assert!(pass
        .prepare(
            &ctx,
            &mut pool,
            &mut registry,
            &p,
            MakeupInputs::default(),
            None
        )
        .is_err());
    assert_eq!(pool.allocated_bytes(), 0);
}
