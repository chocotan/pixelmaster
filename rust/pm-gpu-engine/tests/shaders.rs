use pm_gpu_engine::export::{
    moisture_consumer, moisture_pyramid, portrait_checkpoint, portrait_dominant, portrait_stream,
};
use pm_gpu_engine::passes::{
    beauty_makeup,
    portrait_beauty::{
        arithmetic as native_arithmetic, composition, correction::CorrectionPass, moisture,
        unification, NativeArithmetic, SurfacePass,
    },
    s1_geometry::{source_bounds_gpu, GeometryPass},
    s2_denoise_dehaze::DenoiseDehazePass,
    s5_tone_local::hdr as hdr_tone,
    s7_color_finish::hdr as hdr_color,
    warp_build,
};
use pm_gpu_engine::raw_publication::dcp as raw_dcp;
use std::{fs, path::Path};
fn validate(label: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{label}: {error:?}"));
    let mut layouts = naga::proc::Layouter::default();
    layouts.update(module.to_ctx()).unwrap();
    for (_, variable) in module.global_variables.iter() {
        if variable.space == naga::AddressSpace::Uniform {
            assert!(
                layouts[variable.ty].size <= 4096,
                "{label}: uniform exceeds 4096B: {:?} is {}B",
                variable.name,
                layouts[variable.ty].size,
            );
        }
    }
}
#[test]
#[should_panic(expected = "uniform exceeds 4096B")]
fn oversized_uniform_is_rejected() {
    validate("uniform cap regression", "@group(0) @binding(0) var<uniform> p: array<vec4f,257>; @compute @workgroup_size(1) fn main() {let value=p[0];}");
}
fn boundary_fragment(name: &str) -> bool {
    // The first component is the base, which is also validated independently.
    hdr_tone::NATIVE_HDR_SHADER_COMPONENTS
        .iter()
        .skip(1)
        .chain(hdr_color::NATIVE_HDR_SHADER_COMPONENTS.iter().skip(1))
        .chain(
            source_bounds_gpu::SOURCE_BOUNDS_SHADER_COMPONENTS
                .iter()
                .skip(1),
        )
        .any(|component| *component == name)
}
#[test]
fn every_wgsl_file_parses_and_validates() {
    fn visit(path: &Path, count: &mut usize, fragments: &mut Vec<String>) {
        for entry in fs::read_dir(path).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, count, fragments);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("wgsl") {
                continue;
            }
            let name = path.file_name().unwrap().to_str().unwrap();
            if warp_build::SHADER_COMPONENTS.contains(&name)
                || beauty_makeup::SHADER_COMPONENTS.contains(&name)
                || boundary_fragment(name)
            {
                fragments.push(name.to_owned());
                continue;
            }
            validate(
                &path.display().to_string(),
                &fs::read_to_string(&path).unwrap(),
            );
            *count += 1;
        }
    }
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    let mut count = 0;
    let mut fragments = Vec::new();
    visit(&directory, &mut count, &mut fragments);
    for (names, preamble, production, separator) in [
        (
            &warp_build::SHADER_COMPONENTS[..],
            "",
            warp_build::shader_source(),
            "",
        ),
        (
            &beauty_makeup::SHADER_COMPONENTS[..],
            beauty_makeup::SHARED_ABI_WGSL,
            beauty_makeup::shader_source(),
            "\n",
        ),
    ] {
        for name in names {
            assert!(
                fragments.iter().any(|f| f == name),
                "missing production component {name}"
            );
        }
        let body = names
            .iter()
            .map(|name| fs::read_to_string(directory.join(name)).unwrap())
            .collect::<Vec<_>>()
            .join(separator);
        let assembled = if preamble.is_empty() {
            body
        } else {
            format!("{preamble}{separator}{body}")
        };
        assert_eq!(
            assembled, production,
            "test must validate actual production shader composition"
        );
        validate(&names.join(" + "), production);
    }
    for (names, compose, production) in [
        (
            hdr_tone::NATIVE_HDR_SHADER_COMPONENTS,
            hdr_tone::native_hdr_shader_from_components as fn(&str, &str) -> String,
            hdr_tone::native_hdr_shader_source as fn() -> String,
        ),
        (
            hdr_color::NATIVE_HDR_SHADER_COMPONENTS,
            hdr_color::native_hdr_shader_from_components as fn(&str, &str) -> String,
            hdr_color::native_hdr_shader_source as fn() -> String,
        ),
        (
            source_bounds_gpu::SOURCE_BOUNDS_SHADER_COMPONENTS,
            source_bounds_gpu::shader_from_components as fn(&str, &str) -> String,
            source_bounds_gpu::shader_source as fn() -> String,
        ),
    ] {
        let [base, boundary]: [&str; 2] = names
            .try_into()
            .expect("shader base and boundary components");
        assert!(
            fragments.iter().any(|fragment| fragment == boundary),
            "missing production boundary {boundary}"
        );
        let assembled = compose(
            &fs::read_to_string(directory.join(base)).unwrap(),
            &fs::read_to_string(directory.join(boundary)).unwrap(),
        );
        assert_eq!(
            assembled,
            production(),
            "test must use the actual production composition"
        );
        validate(&format!("{base} + {boundary} (production)"), &assembled);
    }
    assert_eq!(
        fragments.len(),
        warp_build::SHADER_COMPONENTS.len()
            + beauty_makeup::SHADER_COMPONENTS.len()
            + hdr_tone::NATIVE_HDR_SHADER_COMPONENTS.len()
            - 1
            + hdr_color::NATIVE_HDR_SHADER_COMPONENTS.len()
            - 1
            + source_bounds_gpu::SOURCE_BOUNDS_SHADER_COMPONENTS.len()
            - 1
    );
    let makeup_components = beauty_makeup::SHADER_COMPONENTS
        .iter()
        .map(|name| fs::read_to_string(directory.join(name)).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    for boundary in [
        beauty_makeup::MakeupBoundary::LegacyLinearF16,
        beauty_makeup::MakeupBoundary::LegacyLinearF32,
        beauty_makeup::MakeupBoundary::NativeDisplaySrgbF32,
    ] {
        let production =
            beauty_makeup::production_shader_from_components(boundary, &makeup_components);
        assert_eq!(
            production,
            beauty_makeup::production_shader_source(boundary)
        );
        validate(&format!("S6 production/{boundary:?}"), &production);
        let tiled = beauty_makeup::tile_shader_from_components(boundary, &makeup_components);
        assert_eq!(tiled, beauty_makeup::tile_shader_source(boundary));
        validate(&format!("S6 tiled production/{boundary:?}"), &tiled);
    }
    let correction_source = fs::read_to_string(directory.join("s3_correction.wgsl")).unwrap();
    let surface_source = fs::read_to_string(directory.join("s3_surface.wgsl")).unwrap();
    let hlf_source = fs::read_to_string(directory.join("s3_hlfreq.wgsl")).unwrap();
    let hlf_sse41 = fs::read_to_string(directory.join("s3_hlfreq_sse41.wgsl")).unwrap();
    let composition_components = composition::SHADER_COMPONENTS
        .map(|name| fs::read_to_string(directory.join(name)).unwrap());
    for arithmetic in [NativeArithmetic::HostFma, NativeArithmetic::CanonicalSse41] {
        let surface =
            SurfacePass::shader_source_from_components(&surface_source, arithmetic).unwrap();
        assert_eq!(surface, SurfacePass::shader_source(arithmetic).unwrap());
        validate(&format!("S3 surface leaf/{arithmetic:?}"), &surface);
        let correction =
            CorrectionPass::shader_source_from_components(&correction_source, arithmetic).unwrap();
        assert_eq!(
            correction,
            CorrectionPass::shader_source(arithmetic).unwrap()
        );
        validate(&format!("S3 correction leaf/{arithmetic:?}"), &correction);
    }
    for format in [
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureFormat::Rgba16Float,
    ] {
        let geometry = GeometryPass::shader_source_from_components(
            &fs::read_to_string(directory.join("s1_geometry.wgsl")).unwrap(),
            format,
        )
        .unwrap();
        assert_eq!(
            geometry,
            GeometryPass::shader_source_for_format(format).unwrap()
        );
        validate(&format!("S1 production/{format:?}"), &geometry);
        let denoise = DenoiseDehazePass::shader_source_from_components(
            &fs::read_to_string(directory.join("s2_denoise_dehaze.wgsl")).unwrap(),
            format,
        )
        .unwrap();
        assert_eq!(
            denoise,
            DenoiseDehazePass::shader_source_for_format(format).unwrap()
        );
        validate(&format!("S2 production/{format:?}"), &denoise);
        for arithmetic in [NativeArithmetic::HostFma, NativeArithmetic::CanonicalSse41] {
            let sources = composition::shader_sources_from_all_components(
                format,
                arithmetic,
                composition_components.each_ref().map(String::as_str),
            )
            .unwrap();
            assert_eq!(
                sources,
                composition::shader_sources_from_components(
                    format,
                    arithmetic,
                    &correction_source,
                    &surface_source,
                )
                .unwrap()
            );
            assert_eq!(
                sources,
                composition::shader_sources_with_arithmetic(format, arithmetic).unwrap()
            );
            if arithmetic == NativeArithmetic::HostFma {
                assert_eq!(sources, composition::shader_sources(format).unwrap());
            }
            for (name, source) in sources {
                if name == "frequency" {
                    assert_eq!(
                        source,
                        native_arithmetic::hlf_shader_from_components(
                            &hlf_source,
                            &hlf_sse41,
                            arithmetic,
                        )
                        .unwrap()
                    );
                }
                validate(
                    &format!("S3 composition/{name}/{format:?}/{arithmetic:?}"),
                    &source,
                );
            }
        }
    }
    let stream_base = composition::shader_sources_from_all_components(
        wgpu::TextureFormat::Rgba32Float,
        NativeArithmetic::CanonicalSse41,
        composition_components.each_ref().map(String::as_str),
    )
    .unwrap();
    let unification_disk = fs::read_to_string(directory.join("s3_unification.wgsl")).unwrap();
    for format in [
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureFormat::Rgba32Float,
    ] {
        for arithmetic in [NativeArithmetic::HostFma, NativeArithmetic::CanonicalSse41] {
            let source = unification::shader_source_from_components_with_arithmetic(
                format,
                &unification_disk,
                arithmetic,
            )
            .unwrap();
            assert_eq!(
                source,
                unification::shader_source_with_arithmetic(format, arithmetic).unwrap()
            );
            if arithmetic == NativeArithmetic::HostFma {
                assert_eq!(source, unification::shader_source(format).unwrap());
                assert_eq!(
                    source,
                    unification::shader_source_from_components(format, &unification_disk).unwrap()
                );
            }
            validate(
                &format!("S3 unification/{format:?}/{arithmetic:?}"),
                &source,
            );
        }
    }
    let unification = unification::shader_source_from_components_with_arithmetic(
        wgpu::TextureFormat::Rgba32Float,
        &unification_disk,
        NativeArithmetic::CanonicalSse41,
    )
    .unwrap();
    let streamed =
        portrait_stream::shader_sources_from_components(&stream_base, &unification).unwrap();
    assert_eq!(streamed, portrait_stream::actual_shader_sources().unwrap());
    for (name, source) in streamed {
        validate(&format!("S3 complete stream/{name}"), &source);
    }
    let checkpoint = portrait_checkpoint::shader_from_components(
        &fs::read_to_string(directory.join("s3_surface.wgsl")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        checkpoint,
        portrait_checkpoint::actual_shader_source().unwrap()
    );
    validate(
        "S3 original reference window checkpoint (production)",
        &checkpoint,
    );
    let dominant_disk = fs::read_to_string(directory.join("s3_glow.wgsl")).unwrap();
    for arithmetic in [NativeArithmetic::HostFma, NativeArithmetic::CanonicalSse41] {
        let dominant = portrait_dominant::shader_sources_from_components_with_arithmetic(
            &dominant_disk,
            arithmetic,
        )
        .unwrap();
        assert_eq!(
            dominant,
            portrait_dominant::actual_shader_sources_with_arithmetic(arithmetic).unwrap()
        );
        if arithmetic == NativeArithmetic::HostFma {
            assert_eq!(
                dominant,
                portrait_dominant::actual_shader_sources().unwrap()
            );
            assert_eq!(
                dominant,
                portrait_dominant::shader_sources_from_components(&dominant_disk).unwrap()
            );
        }
        for (label, source) in ["dominant-coordinates", "dominant-sparse"]
            .into_iter()
            .zip(dominant)
        {
            validate(&format!("{label}/{arithmetic:?}"), &source);
        }
    }
    let moisture_bytes = moisture::byte_shader_sources_from_components(
        &fs::read_to_string(directory.join("s3_moisture_pyramid.wgsl")).unwrap(),
        &fs::read_to_string(directory.join("s3_moisture_up.wgsl")).unwrap(),
    );
    assert_eq!(moisture_bytes, moisture::byte_shader_sources());
    let pyramid = moisture_pyramid::shader_source_from_components(&moisture_bytes[0]).unwrap();
    assert_eq!(pyramid, moisture_pyramid::actual_shader_source().unwrap());
    validate(
        "S3 moisture original integer pyramid window (production)",
        &pyramid,
    );
    let consumer = moisture_consumer::shader_sources_from_components(
        &fs::read_to_string(directory.join("s3_moisture_masks.wgsl")).unwrap(),
        &fs::read_to_string(directory.join("s3_moisture_filter.wgsl")).unwrap(),
        &moisture_bytes[1],
    )
    .unwrap();
    assert_eq!(
        consumer,
        moisture_consumer::actual_shader_sources().unwrap()
    );
    for (label, source) in ["masks", "filter", "up-finish", "mask-gather"]
        .into_iter()
        .zip(consumer)
    {
        validate(&format!("S3 moisture consumer/{label}"), &source);
    }
    for (index, source) in moisture_bytes.iter().enumerate() {
        validate(&format!("S3 moisture byte variant/{index}"), source);
    }
    assert_eq!(raw_dcp::SHADER_COMPONENTS, &["aux_raw_dcp.wgsl"]);
    let dcp = raw_dcp::shader_source_from_components(
        &fs::read_to_string(directory.join(raw_dcp::SHADER_COMPONENTS[0])).unwrap(),
    )
    .unwrap();
    assert_eq!(dcp, raw_dcp::actual_shader_source());
    validate("RAW full DCP profile transform (production)", &dcp);
    let export_directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/export");
    visit(&export_directory, &mut count, &mut fragments);
    let mip =
        fs::read_to_string(export_directory.join("product_renderer/source_mip.wgsl")).unwrap();
    assert_eq!(
        mip,
        pm_gpu_engine::export::product_renderer::source_mip_shader_source()
    );
    validate("bounded original-density source mip (production)", &mip);
    assert!(count > 0);
}

#[test]
fn wgsl_uniform_and_storage_structs_match_rust_abi() {
    let inspect_struct = |wgsl_src: &str, struct_name: &str| -> (usize, Vec<(String, u32)>) {
        let module = naga::front::wgsl::parse_str(wgsl_src).expect("parse WGSL");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        for (handle, ty) in module.types.iter() {
            if ty.name.as_deref() == Some(struct_name) {
                if let naga::TypeInner::Struct { members, span } = &ty.inner {
                    let offsets = members
                        .iter()
                        .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                        .collect();
                    return (*span as usize, offsets);
                }
                let _ = handle;
            }
        }
        panic!("missing WGSL struct {struct_name}");
    };
    let offset_of = |members: &[(String, u32)], field: &str| -> usize {
        members
            .iter()
            .find(|(name, _)| name == field)
            .unwrap_or_else(|| panic!("missing WGSL field {field}"))
            .1 as usize
    };

    // 1. LocalProGradingPass storage & uniform ABI
    let lpg = pm_gpu_engine::passes::local_pro_grading::SHADER_SOURCE;
    let (u_span, u_off) = inspect_struct(lpg, "ProGradingUniform");
    assert_eq!(
        u_span,
        std::mem::size_of::<pm_gpu_engine::passes::local_pro_grading::ProGradingUniform>()
    );
    assert_eq!(
        offset_of(&u_off, "config"),
        std::mem::offset_of!(
            pm_gpu_engine::passes::local_pro_grading::ProGradingUniform,
            config
        )
    );
    let (r_span, r_off) = inspect_struct(lpg, "ProGradingRecord");
    assert_eq!(
        r_span,
        std::mem::size_of::<pm_gpu_engine::passes::local_pro_grading::ProGradingRecordGpu>()
    );
    assert_eq!(
        offset_of(&r_off, "detail1"),
        std::mem::offset_of!(
            pm_gpu_engine::passes::local_pro_grading::ProGradingRecordGpu,
            detail1
        )
    );
    assert_eq!(
        offset_of(&r_off, "points"),
        std::mem::offset_of!(
            pm_gpu_engine::passes::local_pro_grading::ProGradingRecordGpu,
            points
        )
    );

    // 2. S5 ToneParams & S7 ColorParams ABI
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    let tone_wgsl = fs::read_to_string(dir.join("s5_tone_local.wgsl")).unwrap();
    let (t_span, t_off) = inspect_struct(&tone_wgsl, "ToneParams");
    assert_eq!(t_span, std::mem::size_of::<pm_gpu_engine::uniforms::tone::ToneParams>());
    assert_eq!(
        offset_of(&t_off, "wb_matrix"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::tone::ToneParams, wb_matrix)
    );
    assert_eq!(
        offset_of(&t_off, "resources"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::tone::ToneParams, resources)
    );

    let color_wgsl = fs::read_to_string(dir.join("s7_color_finish.wgsl")).unwrap();
    let (c_span, c_off) = inspect_struct(&color_wgsl, "Params");
    assert_eq!(
        c_span,
        std::mem::size_of::<pm_gpu_engine::uniforms::color::ColorParams>()
    );
    assert_eq!(
        offset_of(&c_off, "hsl"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::color::ColorParams, hsl)
    );
    assert_eq!(
        offset_of(&c_off, "guide_options"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::color::ColorParams, guide_options)
    );

    // 3. LensBlurPass uniform ABI
    let lb = pm_gpu_engine::passes::lens_blur::SHADER_SOURCE;
    let (lb_span, lb_off) = inspect_struct(lb, "LensBlurParams");
    assert_eq!(
        lb_span,
        std::mem::size_of::<pm_gpu_engine::passes::lens_blur::LensBlurUniform>()
    );
    assert_eq!(
        offset_of(&lb_off, "scale"),
        std::mem::offset_of!(pm_gpu_engine::passes::lens_blur::LensBlurUniform, scale)
    );

    // 4. S0 RawDemosaicPass uniform ABI
    let rd = pm_gpu_engine::passes::s0_raw_demosaic::SHADER_SOURCE;
    let (rd_span, rd_off) = inspect_struct(rd, "DemosaicParams");
    assert_eq!(
        rd_span,
        std::mem::size_of::<pm_gpu_engine::passes::s0_raw_demosaic::S0RawDemosaicUniform>()
    );
    assert_eq!(
        offset_of(&rd_off, "dims"),
        std::mem::offset_of!(pm_gpu_engine::passes::s0_raw_demosaic::S0RawDemosaicUniform, dims)
    );
    assert_eq!(
        offset_of(&rd_off, "gain_grid"),
        std::mem::offset_of!(
            pm_gpu_engine::passes::s0_raw_demosaic::S0RawDemosaicUniform,
            gain_grid
        )
    );

    // 5. PortraitRelightPass uniform ABI
    let pr = pm_gpu_engine::passes::portrait_relight::SHADER_SOURCE;
    let (pr_span, pr_off) = inspect_struct(pr, "RelightUniforms");
    assert_eq!(
        pr_span,
        std::mem::size_of::<pm_gpu_engine::uniforms::relight::RelightParams>()
    );
    assert_eq!(
        offset_of(&pr_off, "global_ctrl"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::relight::RelightParams, global_ctrl)
    );
    assert_eq!(
        offset_of(&pr_off, "surface_ctrl"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::relight::RelightParams, surface_ctrl)
    );
    assert_eq!(
        offset_of(&pr_off, "region"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::relight::RelightParams, region)
    );
    assert_eq!(
        offset_of(&pr_off, "camera"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::relight::RelightParams, camera)
    );
    assert_eq!(
        offset_of(&pr_off, "lights"),
        std::mem::offset_of!(pm_gpu_engine::uniforms::relight::RelightParams, lights)
    );
    let (ls_span, ls_off) = inspect_struct(pr, "LightSlot");
    assert_eq!(
        ls_span,
        std::mem::size_of::<pm_gpu_engine::uniforms::relight::RelightLightGpu>()
    );
    assert_eq!(
        offset_of(&ls_off, "cone_shadow"),
        std::mem::offset_of!(
            pm_gpu_engine::uniforms::relight::RelightLightGpu,
            cone_shadow
        )
    );
}
