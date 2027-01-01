use pm_gpu_engine::{
    passes::portrait_beauty::{
        resource_plan::MaskCoverage,
        unification::{shader_source, UnificationParams, UnificationPlan},
    },
    uniforms::beauty::BeautyParams,
};

#[test]
fn production_controls_and_full_wgsl_validate() {
    let mut root = BeautyParams::default();
    root.unify = [73., 100., 0., 0.];
    root.repair[2] = 50.;
    let p = UnificationParams::try_from(&root).unwrap();
    assert_eq!((p.face, p.body, p.deoil), (73., 100., 50.));
    root.smooth[3] = 1.;
    assert!(UnificationParams::try_from(&root).is_err());
    let p = UnificationParams::default();
    assert!(p.is_identity());
    assert!(UnificationPlan::new(64, 32, &p, MaskCoverage::Present)
        .unwrap()
        .is_identity());
    let active = UnificationParams {
        body: 100.,
        ..Default::default()
    };
    let plan = UnificationPlan::new(64, 32, &active, MaskCoverage::Present).unwrap();
    assert_eq!(plan.allocation_keys.len(), 9);
    assert_eq!(plan.temporary_bytes(), 64 * 32 * 28 + 416);
    assert!(plan.requires_global_reduction());
    assert!(UnificationPlan::new(64, 32, &active, MaskCoverage::Empty)
        .unwrap()
        .is_identity());
    for bad in [f32::NAN, f32::INFINITY, -101., 101.] {
        assert!(UnificationParams {
            face: bad,
            ..Default::default()
        }
        .validate()
        .is_err());
    }
    for format in [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float] {
        let source = shader_source(format).unwrap();
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
        assert_eq!(module.entry_points.len(), 5);
    }
    assert!(shader_source(wgpu::TextureFormat::Rgba8Unorm).is_err());
}
