#[path = "local_product/bindings.rs"]
mod bindings;
#[path = "local_product/nearest.rs"]
mod nearest;
use half::f16;
use pm_gpu_engine::{
    graph::node::NodeId,
    uniforms::{
        color::{ColorParams, ColorSidecars},
        denoise::DenoiseParams,
        geometry::GeometryParams,
        local::LocalControlRecord,
        tone::ToneParams,
        RenderParams,
    },
    SourceEncoding, WgpuRenderEngine,
};
#[test]
fn local_pipeline_shaders_validate_without_optional_gpu_capabilities() {
    for source in [
        include_str!("../src/shaders/s2_denoise_dehaze.wgsl"),
        include_str!("../src/shaders/s5_tone_local.wgsl"),
        include_str!("../src/shaders/aux_local_controls.wgsl"),
    ] {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}
fn params(w: u32, h: u32) -> RenderParams {
    RenderParams {
        geometry: GeometryParams {
            full_size: [w, h],
            canvas_size: [w, h],
            ..Default::default()
        },
        denoise: DenoiseParams {
            luminance_amount: 0.,
            chroma_amount: 0.,
            luminance_detail: 50.,
            luminance_contrast: 0.,
            color_detail: 50.,
            color_smoothness: 50.,
            dehaze: 0.,
            tone_high_ev: 0.,
            input_origin: [0; 2],
            padding: [0; 2],
        },
        tone: ToneParams::default(),
        color: ColorParams::default(),
        ..Default::default()
    }
}
fn source(w: u32, h: u32, value: f32) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            [value + (i % w) as f32 * 0.0002, value, value, 0.75]
                .into_iter()
                .flat_map(|v| f16::from_f32(v).to_le_bytes())
        })
        .collect()
}
fn record(mask: u32, exposure: f32, dehaze: f32) -> LocalControlRecord {
    let mut values = [0.; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT];
    values[0] = exposure;
    values[9] = dehaze;
    LocalControlRecord {
        mask,
        semantic: 0,
        values,
    }
}
#[test]
#[ignore = "actual public GPU API; PM_GPU_INDEX=0 --ignored --test-threads=1"]
fn local_public_api_masks_cache_source_reset_trim_and_frame_records_are_atomic() {
    let engine = std::sync::Arc::new(WgpuRenderEngine::new().unwrap());
    let (w, h) = (32, 24);
    let curves = ColorSidecars::default();
    let mut p = params(w, h);
    let bytes = source(w, h, 0.04);
    engine.load_source(w, h, &bytes, SourceEncoding::LinearSrgb).unwrap();
    let baseline = engine.render_adjusted_rgba(&p, &curves).unwrap().rgba;
    let background = [record(2, 0.5, 0.)];
    let global = engine
        .render_adjusted_rgba_with_local(&p, &curves, &background)
        .unwrap()
        .rgba;
    for (after, before) in global.chunks_exact(4).zip(baseline.chunks_exact(4)) {
        assert!(after[0] > before[0]);
        assert_eq!(after[3], before[3]);
    }
    let mut bank = vec![0u8; (w * h * 68) as usize];
    for y in 0..h {
        for x in 0..w {
            if x < w / 2 {
                bank[((y * w + x) * 68) as usize] = 255;
            }
        }
    }
    engine.set_local_mask_bank(w, h, 68, &bank).unwrap();
    let no_background = engine
        .render_adjusted_rgba_with_local(&p, &curves, &background)
        .unwrap()
        .rgba;
    assert_eq!(
        no_background, baseline,
        "explicit bank background channel11 is zero, not 1-union"
    );
    let mut records = [record(3, 0.35, 0.)];
    let left = engine
        .render_adjusted_rgba_with_local(&p, &curves, &records)
        .unwrap()
        .rgba;
    for (i, (after, before)) in left.chunks_exact(4).zip(baseline.chunks_exact(4)).enumerate() {
        if i % (w as usize) < (w / 2) as usize {
            assert!(after[0] > before[0]);
        } else {
            assert_eq!(after, before);
        }
    }
    assert_eq!(
        engine.render_adjusted_rgba_with_local(&p, &curves, &[]).unwrap().rgba,
        baseline,
        "empty frame records must not retain the previous local exposure"
    );
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local(&p, &curves, &records)
            .unwrap()
            .rgba,
        left,
        "empty frame records must keep host mask material available for the next frame"
    );
    records[0].values[0] = 0.65;
    let brighter = engine
        .render_adjusted_rgba_with_local(&p, &curves, &records)
        .unwrap()
        .rgba;
    assert_ne!(left, brighter);
    let stats = engine.graph_stats().unwrap();
    assert!(!stats.dirty.contains(NodeId::GeomWarp));
    assert!(stats.dirty.contains(NodeId::ToneExposureLocal));
    let mut custom = vec![0u8; 8 * 6 * 8];
    for pixel in custom.chunks_exact_mut(8) {
        pixel[0] = 128;
    }
    engine.set_custom_mask_bank(8, 6, 8, &custom).unwrap();
    let overlap = [record(3, 0.5, 0.), record(7, -0.25, 0.)];
    let mixed = engine
        .render_adjusted_rgba_with_local(&p, &curves, &overlap)
        .unwrap()
        .rgba;
    assert_ne!(mixed, brighter);
    assert!(!engine.graph_stats().unwrap().dirty.contains(NodeId::GeomWarp));
    p.denoise.luminance_amount = 15.;
    records[0].values[9] = 20.;
    engine.render_adjusted_rgba_with_local(&p, &curves, &records).unwrap();
    records[0].values[0] = 0.3;
    let with_dehaze = engine
        .render_adjusted_rgba_with_local(&p, &curves, &records)
        .unwrap()
        .rgba;
    let stats = engine.graph_stats().unwrap();
    assert!(!stats.dirty.contains(NodeId::GeomWarp));
    assert!(!stats.dirty.contains(NodeId::DenoiseDehaze));
    assert!(stats.dirty.contains(NodeId::ToneExposureLocal));
    records[0].values[9] = 40.;
    engine.render_adjusted_rgba_with_local(&p, &curves, &records).unwrap();
    assert!(engine.graph_stats().unwrap().dirty.contains(NodeId::DenoiseDehaze));
    records[0].values[9] = 20.;
    engine.render_adjusted_rgba_with_local(&p, &curves, &records).unwrap();
    let id = engine.source_identity();
    assert!(engine.load_source(w, h, &[], SourceEncoding::LinearSrgb).is_err());
    assert_eq!(engine.source_identity(), id);
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local(&p, &curves, &records)
            .unwrap()
            .rgba,
        with_dehaze
    );
    engine.trim_vram(true).unwrap();
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local(&p, &curves, &records)
            .unwrap()
            .rgba,
        with_dehaze
    );
    bank.fill(0);
    for y in 0..h {
        for x in w / 2..w {
            bank[((y * w + x) * 68) as usize] = 255;
        }
    }
    engine.set_local_mask_bank(w, h, 68, &bank).unwrap();
    engine.render_adjusted_rgba_with_local(&p, &curves, &records).unwrap();
    let stats = engine.graph_stats().unwrap();
    assert!(!stats.dirty.contains(NodeId::GeomWarp));
    assert!(stats.dirty.contains(NodeId::DenoiseDehaze));
    engine
        .load_source(w, h, &source(w, h, 0.08), SourceEncoding::LinearSrgb)
        .unwrap();
    assert_ne!(engine.source_identity(), id);
    let p = params(w, h);
    let neutral = engine.render_adjusted_rgba(&p, &curves).unwrap().rgba;
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local(&p, &curves, &[record(3, 0.7, 0.)])
            .unwrap()
            .rgba,
        neutral,
        "person mask must reset with source"
    );
    let expected_a = engine
        .render_adjusted_rgba_with_local(&p, &curves, &[record(2, 0.2, 0.)])
        .unwrap()
        .rgba;
    let expected_b = engine
        .render_adjusted_rgba_with_local(&p, &curves, &[record(2, 0.8, 0.)])
        .unwrap()
        .rgba;
    assert_ne!(expected_a, expected_b);
    let handles: Vec<_> = [(0.2, expected_a), (0.8, expected_b)]
        .into_iter()
        .map(|(amount, expected)| {
            let engine = engine.clone();
            let p = p.clone();
            std::thread::spawn(move || {
                for _ in 0..4 {
                    assert_eq!(
                        engine
                            .render_adjusted_rgba_with_local(&p, &ColorSidecars::default(), &[record(2, amount, 0.)])
                            .unwrap()
                            .rgba,
                        expected
                    );
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/local-product");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, frame) in [("baseline", baseline), ("person-left", left), ("overlap-custom", mixed)] {
        std::fs::write(dir.join(format!("{name}.rgba")), frame).unwrap();
    }
    std::fs::write(dir.join("public-api.txt"),"background fallback/person/custom overlap/cache domains/failed source/trim/source reset/atomic records: passed\n").unwrap();
}
