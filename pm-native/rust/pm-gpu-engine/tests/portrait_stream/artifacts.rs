use super::support::*;
use crate::portrait_stream::*;
use std::{fs, io::Write};
#[test]
fn actual_public_shader_artifacts_and_pipeline_readout() {
    use pm_gpu_engine::passes::portrait_beauty::{composition, unification, NativeArithmetic};
    use pm_gpu_engine::export::portrait_dominant;
    let directory = qa().join("compiled-shaders");
    fs::create_dir_all(&directory).unwrap();
    let shader_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    let raw_unification = fs::read_to_string(shader_dir.join("s3_unification.wgsl")).unwrap();
    let raw_glow = fs::read_to_string(shader_dir.join("s3_glow.wgsl")).unwrap();
    for arithmetic in [NativeArithmetic::HostFma, NativeArithmetic::CanonicalSse41] {
        let source = unification::shader_source_with_arithmetic(wgpu::TextureFormat::Rgba32Float, arithmetic).unwrap();
        assert_eq!(source, unification::shader_source_from_components_with_arithmetic(wgpu::TextureFormat::Rgba32Float, &raw_unification, arithmetic).unwrap());
        let dominant = portrait_dominant::actual_shader_sources_with_arithmetic(arithmetic).unwrap();
        assert_eq!(dominant,
            portrait_dominant::shader_sources_from_components_with_arithmetic(&raw_glow, arithmetic).unwrap());
        for (name, source) in std::iter::once((format!("unification-{arithmetic:?}"), source))
            .chain(dominant.into_iter().enumerate().map(|(i,source)|(format!("dominant-{arithmetic:?}-{i}"),source))) {
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
            fs::write(directory.join(format!("{name}.actual.wgsl")), source).unwrap();
        }
    }
    let components = composition::shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float, NativeArithmetic::CanonicalSse41).unwrap();
    let unification = unification::shader_source_with_arithmetic(wgpu::TextureFormat::Rgba32Float, NativeArithmetic::CanonicalSse41).unwrap();
    assert_eq!(shader_sources_from_components(&components, &unification).unwrap(), actual_shader_sources().unwrap());
    for (name, source) in actual_shader_sources().unwrap() {
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        fs::write(directory.join(format!("{name}.actual.wgsl")), source).unwrap();
    }
    let case = case("photo-moist-positive-clarity");
    let plan = case.plan(512);
    let mut file = fs::File::create(qa().join("production-pipeline.tsv")).unwrap();
    writeln!(
        file,
        "ordinal\tmodule\tentry\textent\thalo\tcomposition_reads\tcomposition_writes"
    )
    .unwrap();
    for p in plan.pipeline_plan().unwrap() {
        writeln!(
            file,
            "{}\t{}\t{}\t{:?}\t{:?}\t{:?}\t{:?}",
            p.ordinal, p.module, p.entry, p.extent, p.halo, p.reads, p.writes
        )
        .unwrap();
    }
    assert_eq!(
        plan.pipeline_plan().unwrap().len(),
        plan.composition().dispatch_count()
    );
    assert!(plan.composition().operations().len() < plan.composition().dispatch_count());
}
