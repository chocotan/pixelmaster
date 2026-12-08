use crate::{
    checkpoint::*,
    passes::portrait_beauty::{correction::CorrectionKey, resource_plan::MaskCoverage},
};
use pm_render_contract::RenderExtent;
pub(super) fn epoch(w: u32, h: u32) -> CheckpointEpoch {
    CheckpointEpoch {
        key: CorrectionKey {
            source_id: 13,
            source_revision: 7,
            mask_revision: 9,
            geometry_revision: 3,
            repair_revision: 0,
            canvas: [w, h],
        },
        analysis_revision: 8,
        prepared_revision: 11,
        mip_level: 0,
        mip_revision: 4,
        mip_extent: RenderExtent {
            width: w,
            height: h,
        },
    }
}
#[test]
fn actual_window_source_is_covered_and_leaf_math_is_preserved() {
    let base = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/shaders/s3_surface.wgsl"
    ))
    .unwrap();
    let source = actual_shader_source().unwrap();
    assert_eq!(source, shader_from_components(&base).unwrap());
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 3);
    assert!(source.contains("return edge(q)-vec2i(p.window.xy)"));
    assert!(source.contains("min(p.size.x,p.size.y)"));
    assert!(!source.contains("textureDimensions"));
    assert!(shader_from_components(
        &base.replace("textureLoad(masks,q,0)", "textureLoad(masks,edge(q),0)")
    )
    .is_err());
}
#[test]
fn hundred_mp_is_only_a_bounded_plan() {
    let p = CheckpointPlan::new(epoch(10000, 10000), 256, MaskCoverage::Present).unwrap();
    let m = p.memory_plan().unwrap();
    assert_eq!(p.stages().len(), 10);
    assert!(m.texture_bytes + m.buffer_bytes < 16 << 20);
    assert!(m.host_bytes < 8 << 20);
    assert_eq!(m.spool_bytes, 2_400_000_000);
    assert_eq!(p.windows().count(), 1600);
    for stage in p.stages() {
        for core in p.windows() {
            let w = p.input_window(stage, core).unwrap();
            w.validate(p.epoch().descriptor(false).extent).unwrap();
            assert!(w.extent.width <= 448 && w.extent.height <= 448);
        }
    }
}
#[test]
fn keys_and_limits_are_immutable() {
    let e = epoch(31, 19);
    let mut changed = e.clone();
    changed.analysis_revision += 1;
    assert!(e.require(&changed).is_err());
    changed = e.clone();
    changed.mip_level += 1;
    assert!(e.require(&changed).is_err());
    changed = e.clone();
    changed.key.geometry_revision += 1;
    assert!(e.require(&changed).is_err());
    assert!(CheckpointPlan::new(e.clone(), 0, MaskCoverage::Present).is_err());
    assert!(CheckpointPlan::new(e, 1025, MaskCoverage::Present).is_err());
    assert!(CheckpointPlan::new(epoch(16384, 16384), 256, MaskCoverage::Present).is_err());
}
