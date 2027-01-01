use pm_gpu_engine::{
    passes::{
        portrait_beauty::{resource_plan::MaskCoverage, surface_plan::SurfacePlan},
        precision,
    },
    uniforms::beauty::{self, surface::SurfaceParams},
};

#[test]
fn surface_shader_and_resource_reuse_are_valid() {
    let source =
        precision::nearest_even_fp16(include_str!("../src/shaders/s3_surface.wgsl"), "linear_out");
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 6);
    let mut p = SurfaceParams::default();
    assert!(SurfacePlan::new(127, 67, &p, MaskCoverage::Present)
        .unwrap()
        .is_identity());
    p.effects[0] = 81.;
    for (w, h, count) in [(127, 67, 8), (4096, 4096, 12)] {
        let plan = SurfacePlan::new(w, h, &p, MaskCoverage::Present).unwrap();
        assert_eq!(plan.stages.len(), count);
        assert_eq!(plan.allocation_keys().len(), 6);
        assert_eq!(plan.temporary_bytes(), u64::from(w) * u64::from(h) * 24);
        for (i, a) in plan.images.iter().enumerate() {
            for b in &plan.images[i + 1..] {
                if plan.allocation_slot(a.id) == plan.allocation_slot(b.id) {
                    assert!(
                        a.last_dispatch < b.first_dispatch || b.last_dispatch < a.first_dispatch
                    );
                }
            }
        }
    }
    let mut full = beauty::BeautyParams::default();
    full.smooth[0] = 37.;
    assert!(SurfaceParams::try_from(&full).is_ok());
    full.repair[1] = 10.;
    assert!(SurfaceParams::try_from(&full).is_err());
}
