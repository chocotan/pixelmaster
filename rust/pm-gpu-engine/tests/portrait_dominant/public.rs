pub use pm_gpu_engine::export::portrait_dominant;
#[test]
fn public_sources_and_bounded_descriptors() -> anyhow::Result<()> {
    let base = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/shaders/s3_glow.wgsl"
    ))?;
    let actual = portrait_dominant::actual_shader_sources()?;
    assert_eq!(
        actual,
        portrait_dominant::shader_sources_from_components(&base)?
    );
    let qa = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/portrait-dominant");
    std::fs::create_dir_all(&qa)?;
    std::fs::write(qa.join("coordinates.actual.wgsl"), &actual[0])?;
    std::fs::write(qa.join("reduction.actual.wgsl"), &actual[1])?;
    for source in actual {
        assert!(source.lines().count() < 350);
        let module = naga::front::wgsl::parse_str(&source)?;
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)?;
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx())?;
        for (_, global) in module.global_variables.iter() {
            if global.space == naga::AddressSpace::Uniform {
                assert!(layouter[global.ty].size <= 512);
            }
        }
    }
    assert!(portrait_dominant::shader_sources_from_components(
        &base.replace("let q=edge(vec2i(sx,sy));", "let q=vec2i(sx,sy);")
    )
    .is_err());
    Ok(())
}
