use pm_gpu_engine::passes::{
    portrait_beauty::{
        moisture::{MoistureParams, MoisturePlan},
        resource_plan::MaskCoverage,
    },
    precision,
};

#[test]
fn fixed_point_modules_and_live_buffer_plan_validate() {
    for raw in [
        include_str!("../src/shaders/s3_moisture_pyramid.wgsl"),
        include_str!("../src/shaders/s3_moisture_masks.wgsl"),
        include_str!("../src/shaders/s3_moisture_filter.wgsl"),
        include_str!("../src/shaders/s3_moisture_up.wgsl"),
    ] {
        let source = if raw.contains("textureStore(linear_out,") {
            precision::nearest_even_fp16(raw, "linear_out")
        } else {
            raw.to_owned()
        };
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
    let p = MoistureParams {
        face_amount: 73.,
        body_amount: 37.,
        ..Default::default()
    };
    for (w, h, padded) in [
        (127, 67, [128, 128]),
        (37, 19, [64, 64]),
        (2560, 1707, [2560, 1728]),
    ] {
        let plan = MoisturePlan::new(w, h, &p, MaskCoverage::Present).unwrap();
        assert_eq!(plan.padded, padded);
        assert_eq!(plan.local_filter_radius(), 191);
        assert!(plan.requires_full_canvas());
        assert!(matches!(plan.dependency(),pm_gpu_engine::passes::portrait_beauty::moisture::MoistureDependency::FullCanvasOriginalPyramidGuide {local_filter_radius:191,pyramid_phase:64}));
        assert!(plan.dispatches() >= 25);
        assert!(plan.temporary_bytes() < 384 * 1024 * 1024);
        let unshared: u64 = plan.images.iter().map(|image| image.bytes()).sum();
        assert!(plan.temporary_bytes() < unshared);
        for (i, a) in plan.images.iter().enumerate() {
            for b in &plan.images[i + 1..] {
                if a.slot == b.slot {
                    assert!(a.last < b.first || b.last < a.first);
                }
            }
        }
    }
    assert!(MoisturePlan::new(u32::MAX, 1, &p, MaskCoverage::Present).is_err());
    assert!(MoisturePlan::new(0, 67, &p, MaskCoverage::Present).is_err());
    assert!(MoisturePlan::new(16384, 16384, &p, MaskCoverage::Present).is_err());
    assert!(MoisturePlan::new(127, 67, &p, MaskCoverage::Empty)
        .unwrap()
        .is_identity());
    assert!(
        MoisturePlan::new(127, 67, &MoistureParams::default(), MaskCoverage::Present)
            .unwrap()
            .is_identity()
    );
}
