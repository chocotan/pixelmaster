use pm_gpu_engine::passes::{
    portrait_beauty::{
        resource_plan::MaskCoverage,
        texture::{TextureParams, TexturePlan},
    },
    precision,
};

#[test]
fn texture_naga_and_plan_are_valid() {
    let source =
        precision::nearest_even_fp16(include_str!("../src/shaders/s3_texture.wgsl"), "linear_out");
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let mut p = TextureParams::default();
    assert!(TexturePlan::new(127, 67, &p, MaskCoverage::Present)
        .unwrap()
        .keys
        .is_empty());
    for amount in [-73., 73.] {
        p.amount = amount;
        let plan = TexturePlan::new(127, 67, &p, MaskCoverage::Present).unwrap();
        assert_eq!(plan.keys.len(), 3);
        assert_eq!(plan.temporary_bytes(), 127 * 67 * 12);
        assert!(plan.halo <= 10);
    }
    p.amount = f32::NAN;
    assert!(p.validate().is_err());
}
