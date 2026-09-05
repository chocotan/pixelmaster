use pm_engine::SourceEncoding;
use pm_render_contract::{
    ElementType, MappingDescriptor, MappingRole, SourceMetadata, MAX_SOURCE_DIMENSION,
};

#[test]
fn engine_reexports_the_render_contract_source_encoding() {
    fn accepts_contract(_: pm_render_contract::SourceEncoding) {}
    accepts_contract(SourceEncoding::LinearSrgb);
    assert_ne!(SourceEncoding::LinearSrgb, SourceEncoding::GammaSrgb);
}

#[test]
fn source_metadata_is_transport_only_and_bounded() {
    assert!(SourceMetadata {
        as_shot_kelvin: Some(6500.0),
        as_shot_tint: Some(0.0),
        ..SourceMetadata::default()
    }
    .validate()
    .is_ok());
    assert!(SourceMetadata {
        as_shot_kelvin: Some(f32::INFINITY),
        as_shot_tint: Some(0.0),
        ..SourceMetadata::default()
    }
    .validate()
    .is_err());
}

#[test]
fn packed_source_mapping_checks_extreme_and_non_square_bounds() {
    let thin = MappingDescriptor::tight(
        MappingRole::Source,
        ElementType::F16,
        MAX_SOURCE_DIMENSION,
        1,
        4,
        1,
        1,
    )
    .unwrap();
    assert_eq!(thin.row_stride_bytes, u64::from(MAX_SOURCE_DIMENSION) * 8);
    assert!(MappingDescriptor::tight(
        MappingRole::Source,
        ElementType::F16,
        MAX_SOURCE_DIMENSION + 1,
        1,
        4,
        1,
        1,
    )
    .is_err());
}
