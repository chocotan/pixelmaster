use pm_gpu_engine::passes::{
    portrait_beauty::{
        clarity::{ClarityParams, ClarityPlan},
        resource_plan::MaskCoverage,
    },
    precision,
};

#[test]
fn clarity_layout_naga_halo_and_identity_are_valid() {
    let source =
        precision::nearest_even_fp16(include_str!("../src/shaders/s3_clarity.wgsl"), "linear_out");
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let mut p = ClarityParams::default();
    assert!(ClarityPlan::new(127, 67, &p, MaskCoverage::Present)
        .unwrap()
        .keys
        .is_empty());
    p.amount = 73.;
    let plan = ClarityPlan::new(127, 67, &p, MaskCoverage::Present).unwrap();
    assert_eq!(plan.keys.len(), 2);
    assert_eq!(plan.temporary_bytes(), 127 * 67 * 8);
    assert_eq!(plan.halo, 2);
    assert!(ClarityPlan::new(127, 67, &p, MaskCoverage::Empty)
        .unwrap()
        .keys
        .is_empty());
    p.amount = f32::NAN;
    assert!(p.validate().is_err());
}
