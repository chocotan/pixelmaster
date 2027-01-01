//! Validate the production clarity and moisture shaders.

#[test]
fn runtime_sources_validate_without_changing_ordinary_clarity() {
    for source in [
        include_str!("../src/shaders/s3_runtime_clarity.wgsl").to_owned(),
        pm_gpu_engine::passes::portrait_beauty::moisture::byte_shader_sources()[1].clone(),
    ] {
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}
