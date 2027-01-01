use pm_engine::SourceEncoding;
use pm_render_contract::{SourceMetadata, MAX_SOURCE_DIMENSION};

use pm_render_contract::{
    ElementType, MappingDescriptor, MappingRole, RenderExtent, RenderRegion,
    SidecarDescriptorError, SidecarKind, MAX_COLOR_EDITOR_SELECTIONS, MAX_CURVE_SAMPLES,
    MAX_RENDER_HALO, MAX_WARP_ANCHORS,
};

fn sidecar(
    kind: SidecarKind,
    element_type: ElementType,
    width: u32,
    height: u32,
    channels: u16,
    revision: u64,
) -> (SidecarKind, MappingDescriptor) {
    (
        kind,
        MappingDescriptor::tight(
            MappingRole::Sidecar,
            element_type,
            width,
            height,
            channels,
            7,
            revision,
        )
        .unwrap(),
    )
}

#[test]
fn sidecar_layouts_and_capacities_are_kind_specific() {
    let geometry = sidecar(
        SidecarKind::Geometry,
        ElementType::F32,
        MAX_WARP_ANCHORS,
        1,
        4,
        3,
    );
    geometry.0.validate_descriptor(geometry.1).unwrap();
    let too_many_anchors = sidecar(
        SidecarKind::Geometry,
        ElementType::F32,
        MAX_WARP_ANCHORS + 1,
        1,
        4,
        4,
    );
    assert!(matches!(
        too_many_anchors.0.validate_capacity(too_many_anchors.1),
        Err(SidecarDescriptorError::Capacity(_))
    ));

    let curve = sidecar(
        SidecarKind::Curve,
        ElementType::F32,
        MAX_CURVE_SAMPLES,
        1,
        4,
        5,
    );
    curve.0.validate_descriptor(curve.1).unwrap();
    let wrong_curve = sidecar(SidecarKind::Curve, ElementType::F32, 256, 1, 1, 6);
    assert!(matches!(
        wrong_curve.0.validate_descriptor(wrong_curve.1),
        Err(SidecarDescriptorError::BadDescriptor(_))
    ));

    let editor = sidecar(
        SidecarKind::ColorEditor,
        ElementType::F32,
        MAX_COLOR_EDITOR_SELECTIONS,
        1,
        12,
        7,
    );
    editor.0.validate_descriptor(editor.1).unwrap();

    for kind in [SidecarKind::SubjectMask, SidecarKind::LocalTone] {
        let mask = sidecar(kind, ElementType::U8, 64, 32, 1, 8);
        kind.validate_descriptor(mask.1).unwrap();
    }
    for kind in [SidecarKind::FaceMask, SidecarKind::BodyMask] {
        let mask = sidecar(kind, ElementType::U8, 64, 32, 4, 9);
        kind.validate_descriptor(mask.1).unwrap();
    }
    let inpaint = sidecar(SidecarKind::Inpaint, ElementType::U8, 256, 1, 4, 10);
    inpaint.0.validate_descriptor(inpaint.1).unwrap();
    let legacy_f16 = sidecar(SidecarKind::Inpaint, ElementType::F16, 2048, 2048, 4, 11);
    assert!(matches!(
        legacy_f16.0.validate_descriptor(legacy_f16.1),
        Err(SidecarDescriptorError::BadDescriptor(_))
    ));
}

#[test]
fn render_regions_bind_tiles_to_global_coordinates_and_halo() {
    let preview = RenderRegion::preview(RenderExtent::preview(512, 768).unwrap());
    preview.validate().unwrap();
    assert_eq!(preview.origin_x, 0);
    assert_eq!(preview.origin_y, 0);
    assert_eq!(preview.canvas_width, 512);
    assert_eq!(preview.canvas_height, 768);

    let left = RenderRegion::export_tile(
        RenderExtent::preview(256, 512).unwrap(),
        0,
        0,
        512,
        512,
        MAX_RENDER_HALO,
    )
    .unwrap();
    let right = RenderRegion::export_tile(
        RenderExtent::preview(256, 512).unwrap(),
        256,
        0,
        512,
        512,
        MAX_RENDER_HALO,
    )
    .unwrap();
    assert_eq!(left.global_x(255), 255);
    assert_eq!(right.global_x(0), 256);
    assert!(RenderRegion::export_tile(
        RenderExtent::preview(257, 512).unwrap(),
        256,
        0,
        512,
        512,
        MAX_RENDER_HALO,
    )
    .is_err());
    assert!(RenderRegion::export_tile(
        RenderExtent::preview(1, 1).unwrap(),
        0,
        0,
        1,
        1,
        MAX_RENDER_HALO + 1,
    )
    .is_err());
}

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
