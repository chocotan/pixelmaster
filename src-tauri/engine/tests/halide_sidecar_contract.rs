use pm_engine::{AdjustParams, HalideParameterSnapshot, HALIDE_PARAMETER_SCHEMA_REVISION};
use pm_render_contract::{
    ElementType, MappingDescriptor, MappingRole, RenderExtent, RenderRegion,
    SidecarDescriptorError, SidecarKind, SidecarRevisions, MAX_COLOR_EDITOR_SELECTIONS,
    MAX_CURVE_SAMPLES, MAX_RENDER_HALO, MAX_WARP_ANCHORS,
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
fn typed_parameter_snapshot_is_fixed_capacity_and_revisioned() {
    let mappings = [
        sidecar(SidecarKind::Geometry, ElementType::F32, 3, 1, 4, 3),
        sidecar(SidecarKind::Curve, ElementType::F32, 256, 1, 4, 5),
        sidecar(SidecarKind::ColorEditor, ElementType::F32, 4, 1, 12, 7),
    ];
    let snapshot = HalideParameterSnapshot::new(11, AdjustParams::default(), mappings).unwrap();
    assert_eq!(snapshot.schema_revision, HALIDE_PARAMETER_SCHEMA_REVISION);
    assert_eq!(snapshot.params_revision, 11);
    assert_eq!(snapshot.sidecar_count(), 3);
    assert_eq!(
        snapshot.sidecar_revisions(),
        SidecarRevisions {
            geometry: 3,
            curve: 5,
            color_editor: 7,
            ..SidecarRevisions::default()
        }
    );
    assert!(
        HalideParameterSnapshot::new(12, AdjustParams::default(), [mappings[0], mappings[0]],)
            .is_err()
    );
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
