use pm_render_contract::{
    build_inpaint_bundle, validate_inpaint_bundle, ElementType, InpaintBundlePatch,
    MappingDescriptor, MappingRole, Message, SidecarKind, AOT_PIPELINE_REVISION,
    RENDER_SCHEMA_REVISION,
};

const COMPOSITION_GRAPH: &str =
    include_str!("../../pm-halide-worker/halide/generator/graph/composition.h");
const TONE_GENERATOR: &str = include_str!("../../pm-halide-worker/halide/generator/tone_color.cpp");
const SOURCE_CACHE: &str = include_str!("../../pm-halide-worker/halide/generator/source_cache.cpp");
const SOURCE_BRIDGE: &str = include_str!("../../pm-halide-worker/halide/runtime/source_bridge.cpp");
const SERVICE: &str = concat!(
    include_str!("../../pm-halide-worker/src/service/mod.rs"),
    include_str!("../../pm-halide-worker/src/service/dispatch.rs"),
    include_str!("../../pm-halide-worker/src/service/ai.rs"),
);
const RESOURCE_BUDGET: &str = include_str!("../../pm-halide-worker/halide/resource-budget.toml");

#[test]
fn inpaint_bundle_is_rgba8_source_relative_and_fail_closed() {
    let first = vec![255u8; 3 * 2 * 4];
    let later = vec![127u8; 2 * 1 * 4];
    let bundle = build_inpaint_bundle(
        64,
        32,
        3,
        &[
            InpaintBundlePatch {
                source_rect: [4, 5, 3, 2],
                rgba: &first,
            },
            InpaintBundlePatch {
                source_rect: [5, 5, 2, 1],
                rgba: &later,
            },
        ],
    )
    .unwrap();
    let descriptor = bundle.mapping_descriptor(91, 7).unwrap();
    assert_eq!(descriptor.element_type, ElementType::U8);
    assert_eq!(descriptor.channels, 4);
    assert_eq!(
        validate_inpaint_bundle(descriptor, &bundle.bytes).unwrap(),
        bundle.header
    );
    assert_eq!(bundle.header.source_revision, 3);
    assert_eq!(bundle.header.patches[0].source_rect, [4, 5, 3, 2]);
    assert_eq!(bundle.header.patches[1].source_rect, [5, 5, 2, 1]);

    let legacy_f16 = MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::F16,
        bundle.width,
        bundle.height,
        4,
        91,
        7,
    )
    .unwrap();
    assert!(SidecarKind::Inpaint
        .validate_descriptor(legacy_f16)
        .is_err());
    let mut corrupted = bundle.bytes.clone();
    corrupted[24..28].copy_from_slice(&17u32.to_le_bytes());
    assert!(validate_inpaint_bundle(descriptor, &corrupted).is_err());
}

#[test]
fn sidecar_load_binds_the_exact_active_source_revision() {
    let descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 256, 1, 4, 44, 9).unwrap();
    assert!(Message::LoadSidecar {
        kind: SidecarKind::Inpaint,
        source_revision: 0,
        descriptor,
    }
    .validate()
    .is_err());
    assert!(Message::LoadSidecar {
        kind: SidecarKind::Inpaint,
        source_revision: 3,
        descriptor,
    }
    .validate()
    .is_ok());
    assert!(SERVICE.contains("source.revision == source_revision"));
    assert!(SERVICE.contains("sidecar source identity does not match the active source revision"));
}

#[test]
fn inpaint_lookup_is_revision_built_and_composition_remains_one_fused_launch() {
    for forbidden in [
        "HALIDE_REGISTER_GENERATOR",
        "Generator<",
        "Input<",
        "Output<",
        "compute_root",
        "gpu_tile",
        "autoscheduler",
        "RunGen",
    ] {
        assert!(
            !COMPOSITION_GRAPH.contains(forbidden),
            "composition graph contains forbidden ownership token {forbidden}"
        );
    }
    assert!(COMPOSITION_GRAPH.contains("sample_inpaint_patch"));
    assert!(COMPOSITION_GRAPH.contains("srgb_to_linear"));
    assert!(TONE_GENERATOR.contains("Input<Buffer<uint8_t, 3>> inpaint_atlas"));
    assert!(TONE_GENERATOR.contains("Input<Buffer<uint8_t, 2>> inpaint_lookup"));
    assert!(TONE_GENERATOR.contains("Input<Buffer<uint32_t, 2>> inpaint_metadata"));
    assert!(TONE_GENERATOR.contains("u6_source_sampled"));
    assert!(TONE_GENERATOR.contains("u6_inpaint_patch"));
    assert!(TONE_GENERATOR.contains("1.0f - repair_coverage(x, y)"));
    assert_eq!(
        TONE_GENERATOR.matches("HALIDE_REGISTER_GENERATOR").count(),
        1
    );
    assert_eq!(TONE_GENERATOR.matches("frame.gpu_tile").count(), 1);

    assert!(SOURCE_CACHE.contains("class InpaintLookup"));
    assert!(SOURCE_CACHE.contains("HALIDE_REGISTER_GENERATOR(InpaintLookup, pm_u6_inpaint_lookup)"));
    assert!(SOURCE_BRIDGE.contains("pm_u6_inpaint_lookup"));
    assert!(SOURCE_BRIDGE.contains("bundle_source_revision != source_revision"));
    assert!(SOURCE_BRIDGE.contains("cache->inpaint = std::move(replacement)"));
    assert!(SOURCE_BRIDGE.contains("U6 inpaint atlas rectangles overlap"));
    assert!(RESOURCE_BUDGET.contains("inpaint_lookup_max_pixels = 100000000"));
    assert!(RESOURCE_BUDGET.contains("inpaint_atlas_element_bytes = 1"));
}

#[test]
fn inpaint_pipeline_revision_advances_without_parameter_growth() {
    assert_eq!(pm_engine::HALIDE_PARAMETER_SCHEMA_REVISION, 18);
    assert_eq!(RENDER_SCHEMA_REVISION, 19);
    assert_eq!(AOT_PIPELINE_REVISION, 34);
    assert_eq!(pm_render_contract::RENDER_PARAMETER_FLOATS, 1920);
}
