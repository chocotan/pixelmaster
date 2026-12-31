use super::*;
use crate::uniforms::{
    color::ColorParams, denoise::DenoiseParams, geometry::GeometryParams, tone::ToneParams,
};
use half::f16;

fn params(width: u32, height: u32) -> RenderParams {
    RenderParams {
        geometry: GeometryParams {
            full_size: [width, height],
            canvas_size: [width, height],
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
fn source(width: u32, height: u32, value: f32) -> SourcePyramid {
    source_with_alpha(width, height, value, 0.75)
}
fn source_with_alpha(width: u32, height: u32, value: f32, alpha: f32) -> SourcePyramid {
    let bytes: Vec<u8> = (0..width * height)
        .flat_map(|_| {
            [value, value, value, alpha]
                .into_iter()
                .flat_map(|v| f16::from_f32(v).to_le_bytes())
        })
        .collect();
    SourcePyramid::new(width, height, &bytes, crate::SourceEncoding::LinearSrgb).unwrap()
}
#[test]
fn core_source_modes_lod_and_identity_do_not_alias() {
    let image = source(64, 48, 0.04);
    let roi = NodeRoi {
        width: 32,
        height: 24,
        canvas_width: 32,
        canvas_height: 24,
        ..Default::default()
    };
    let key = CoreResources::source_key(&image, roi);
    assert_ne!(
        key.parameters,
        fingerprint(&image.encoding),
        "bare and linear-core modes must not alias"
    );
    assert_eq!(
        key,
        CoreResources::source_key(
            &image,
            NodeRoi {
                origin_x: 3,
                origin_y: 2,
                width: 17,
                height: 11,
                ..roi
            }
        )
    );
    let smaller = CoreResources::source_key(
        &image,
        NodeRoi {
            canvas_width: 8,
            canvas_height: 6,
            ..roi
        },
    );
    assert_ne!(key, smaller);
    assert_eq!(smaller.roi.mip, 2);
    assert_ne!(key, CoreResources::source_key(&source(64, 48, 0.04), roi));
}
fn ppm(frame: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for pixel in frame.chunks_exact(4) {
        bytes.extend_from_slice(&pixel[..3]);
    }
    bytes
}
// Independent physical breakdown: S5 LUT, S1 fallbacks + identity optical LUT, S5 fallbacks, ToneFields fallback.
const BASE_ASSET_BYTES: u64 = 2056 + (28 + pm_render_contract::OpticalCorrectionLut::BYTE_SIZE as u64) + 64 + 16;
const F32_GEOMETRY_BYTES: u64 = 28 + pm_render_contract::OpticalCorrectionLut::BYTE_SIZE as u64;
const F32_TONE_BYTES: u64 = 2056 + 64;
fn budgeted_core(ctx: &GpuContext, budget: u64) -> (CorePipeline, TexturePool) {
    assert_eq!(TonePass::IMMUTABLE_ASSET_BYTES, 2056);
    assert_eq!(CorePipeline::IMMUTABLE_ASSET_BYTES, BASE_ASSET_BYTES);
    assert_eq!(BASE_ASSET_BYTES, 6308);
    let mut pool = TexturePool::new(budget);
    pool.reserve_pipeline_assets(BASE_ASSET_BYTES).unwrap();
    let pipeline = CorePipeline::new(&ctx.device).unwrap();
    ctx.check().unwrap();
    assert_eq!(pool.allocated_bytes(), BASE_ASSET_BYTES);
    assert!(pipeline.geometry_f32.is_none() && pipeline.tone_f32.is_none());
    (pipeline, pool)
}
fn fixed_assets(pipeline: &CorePipeline, pool: &TexturePool, geometry: bool, tone: bool) -> u64 {
    assert_eq!(pipeline.geometry_f32.is_some(), geometry);
    assert_eq!(pipeline.tone_f32.is_some(), tone);
    assert!(pipeline.repair.is_none());
    let expected = BASE_ASSET_BYTES
        + u64::from(geometry) * F32_GEOMETRY_BYTES
        + u64::from(tone) * F32_TONE_BYTES;
    assert_eq!(pool.pipeline_asset_bytes(), expected);
    expected
}
#[test]
#[ignore = "explicit GPU only; PM_GPU_INDEX=0 cargo test -p pm-gpu-engine --lib core_pipeline -- --ignored --test-threads=1"]
fn gpu_core_exposure_cpu_frames_cache_roi_and_source_replacement() {
    let root = std::env::var_os("PM_CORE_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase1/core")
        });
    std::fs::create_dir_all(&root).unwrap();
    let _ = std::fs::remove_file(root.join("report.txt"));
    let ctx = GpuContext::new().unwrap();
    let (mut pipeline, mut pool) = budgeted_core(&ctx, crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    let mut graph = RenderGraph::default();
    let mut staging = StagingRing::default();
    let source = source(32, 24, 0.04);
    let mut params = params(32, 24);
    let sidecars = ColorSidecars::default();
    let baseline = pipeline
        .render(
            &ctx,
            &mut pool,
            &mut graph,
            &mut staging,
            &source,
            &params,
            &sidecars,
        )
        .unwrap();
    assert_eq!(graph.last_stats.dispatches, 3);
    let input = f16::from_f32(0.04).to_f32();
    let encode = |v: f32| {
        if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        }
    };
    let expected = (encode(input) * 255. + 0.5) as u8;
    let cpu: Vec<u8> = (0..32 * 24)
        .flat_map(|_| [expected, expected, expected, 191])
        .collect();
    let max = baseline
        .rgba
        .iter()
        .zip(&cpu)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max <= 1,
        "neutral core must match analytic linear-gray sRGB CPU frame, max={max}"
    );
    params.tone.basic[0] = 1.;
    let exposed = pipeline
        .render(
            &ctx,
            &mut pool,
            &mut graph,
            &mut staging,
            &source,
            &params,
            &sidecars,
        )
        .unwrap();
    assert_ne!(baseline.rgba, exposed.rgba);
    assert_eq!(graph.last_stats.dispatches, 2);
    assert!(graph.last_stats.hits >= 1);
    assert!(!graph.last_stats.dirty.contains(NodeId::GeomWarp));
    // Halide exposure uses the measured ProPhoto response LUT, not linear RGB * 2.
    for (pixel, before) in exposed
        .rgba
        .chunks_exact(4)
        .zip(baseline.rgba.chunks_exact(4))
    {
        for c in 0..3 {
            assert!(pixel[c] > before[c]);
        }
    }
    params.color.controls[2] = 25.;
    let colored = pipeline
        .render(
            &ctx,
            &mut pool,
            &mut graph,
            &mut staging,
            &source,
            &params,
            &sidecars,
        )
        .unwrap();
    assert_ne!(exposed.rgba, colored.rgba);
    assert_eq!(graph.last_stats.dispatches, 1);
    assert!(graph.last_stats.hits >= 2);
    assert!(!graph.last_stats.dirty.contains(NodeId::GeomWarp));
    assert!(!graph.last_stats.dirty.contains(NodeId::ToneExposureLocal));
    let repeated = pipeline
        .render(
            &ctx,
            &mut pool,
            &mut graph,
            &mut staging,
            &source,
            &params,
            &sidecars,
        )
        .unwrap();
    assert_eq!(colored.rgba, repeated.rgba);
    assert_eq!(graph.last_stats.dispatches, 0);
    params.geometry.tile_origin = [3, 2];
    let roi = NodeRoi {
        origin_x: 3,
        origin_y: 2,
        width: 17,
        height: 11,
        canvas_width: 32,
        canvas_height: 24,
        mip: 0,
    };
    let cropped = pipeline
        .render_roi(
            &ctx,
            &mut pool,
            &mut graph,
            &mut staging,
            &source,
            &params,
            &sidecars,
            roi,
        )
        .unwrap();
    assert_eq!((cropped.width, cropped.height), (17, 11));
    assert!(graph.last_stats.dirty.contains(NodeId::GeomWarp));
    let replacement = self::source(32, 24, 0.09);
    let replaced = pipeline
        .render_roi(
            &ctx,
            &mut pool,
            &mut graph,
            &mut staging,
            &replacement,
            &params,
            &sidecars,
            roi,
        )
        .unwrap();
    assert_ne!(cropped.rgba, replaced.rgba);
    assert!(graph.last_stats.dirty.contains(NodeId::GeomWarp));
    // Exercise real S1 halo -> DetailGuide -> S2 -> pre-S2 ToneAux -> S5 -> S7 glow.
    params.geometry.tile_origin = [0, 0];
    params.denoise.dehaze = 10.;
    params.tone.basic[2] = 20.;
    params.tone.detail[1] = 15.;
    params.color.controls[3] = 10.;
    let detailed = pipeline
        .render(
            &ctx,
            &mut pool,
            &mut graph,
            &mut staging,
            &replacement,
            &params,
            &sidecars,
        )
        .unwrap();
    assert_eq!(detailed.rgba.len(), 32 * 24 * 4);
    assert_eq!(
        graph.last_stats.dispatches, 5,
        "S1, S2, pre-S2 ToneFields, S5 and S7"
    );
    std::fs::write(root.join("neutral-cpu.ppm"), ppm(&cpu, 32, 24)).unwrap();
    std::fs::write(root.join("neutral-wgpu.ppm"), ppm(&baseline.rgba, 32, 24)).unwrap();
    std::fs::write(root.join("exposure-wgpu.ppm"), ppm(&exposed.rgba, 32, 24)).unwrap();
    std::fs::write(root.join("color-wgpu.ppm"), ppm(&colored.rgba, 32, 24)).unwrap();
    pipeline.clear(&mut pool);
    graph.clear(&mut pool);
    pool.trim(true);
    staging.trim();
    pool.reserve_staging(0).unwrap();
    let retained = fixed_assets(&pipeline, &pool, true, true);
    assert_eq!(retained, BASE_ASSET_BYTES + F32_GEOMETRY_BYTES + F32_TONE_BYTES);
    assert_eq!(
        pool.allocated_bytes(),
        retained,
        "only live fixed passes survive clear/trim"
    );
    assert!(graph.cache.is_empty());
    assert_eq!(staging.allocated_bytes(), 0);
    drop(pipeline);
    ctx.device.poll(wgpu::Maintain::Wait);
    pool.reserve_pipeline_assets(0).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    // Each constrained pool owns a fresh, pre-reserved Core; no free pass transfer.
    for (label, wide, budget, guide, geometry_f32, tone_f32, allocations) in [
        // Source71 reserves native guide upload bytes before acquiring guide scratch.
        ("opaque-guide", false, 64 * 1024, true, false, false, 3),
        ("opaque-S1", false, 32 * 1024, false, false, false, 2),
        ("transparent-guide", true, 64 * 1024, true, false, false, 3),
        ("transparent-S1", true, 32 * 1024, false, true, false, 1),
        ("transparent-S5", true, 48 * 1024, false, true, true, 3),
    ] {
        let (mut pipeline, mut pool) = budgeted_core(&ctx, budget);
        let mut graph = RenderGraph::default();
        let mut staging = StagingRing::default();
        let source = source_with_alpha(32, 24, 0.09, if wide { 0.75 } else { 1. });
        let render_params = if guide {
            params.clone()
        } else {
            self::params(32, 24)
        };
        let error = pipeline
            .render(
                &ctx,
                &mut pool,
                &mut graph,
                &mut staging,
                &source,
                &render_params,
                &sidecars,
            )
            .err()
            .unwrap();
        assert!(error.to_string().contains("budget"), "{label}: {error}");
        assert_eq!(pipeline.resources.alpha_wide(), wide, "{label}");
        let fixed = fixed_assets(&pipeline, &pool, geometry_f32, tone_f32);
        let source_bytes = 32 * 24 * if wide { 16 } else { 8 };
        let expected = fixed + source_bytes;
        assert_eq!(
            pool.allocated_bytes(),
            expected,
            "{label}: only prepared source and actual fixed assets"
        );
        assert_eq!(
            pool.allocation_count(),
            allocations,
            "{label}: expected partial-allocation checkpoint"
        );
        assert_eq!(
            graph.cache.len(),
            usize::from(!wide),
            "{label}: no candidate node published"
        );
        assert_eq!(graph.last_stats.dispatches, 0, "{label}");
        assert_eq!(graph.last_stats.dirty, Default::default(), "{label}");
        assert_eq!(
            staging.allocated_bytes(),
            0,
            "{label}: no physical staging buffer"
        );
        // A hit without a new allocation proves the exact remaining bytes own a real prepared texture.
        let (prepared, key, hit) = pipeline
            .resources
            .source(
                &ctx,
                &mut pool,
                &mut graph,
                &source,
                CorePipeline::roi(&render_params),
                wide,
            )
            .unwrap();
        assert!(hit, "{label}: prepared source must survive failure");
        assert_eq!(
            prepared.format(),
            if wide {
                wgpu::TextureFormat::Rgba32Float
            } else {
                wgpu::TextureFormat::Rgba16Float
            }
        );
        assert_eq!((prepared.width(), prepared.height()), (32, 24));
        assert_eq!(key.node, NodeId::SourcePyramid);
        assert_eq!(
            graph.cache.get(key).is_some(),
            !wide,
            "{label}: F16 graph-owned / F32 Core-owned"
        );
        assert_eq!(
            pool.allocation_count(),
            allocations,
            "{label}: source query must not repair missing ownership"
        );
        assert_eq!(pool.allocated_bytes(), expected, "{label}");
        drop(prepared);
        pool.trim(true);
        assert_eq!(
            pool.allocated_bytes(),
            expected,
            "{label}: no idle scratch leaked by failure"
        );
        pipeline.clear(&mut pool);
        graph.clear(&mut pool);
        staging.trim();
        pool.reserve_staging(0).unwrap();
        pool.trim(true);
        assert_eq!(
            pool.allocated_bytes(),
            fixed,
            "{label}: strict live fixed-asset remainder"
        );
        assert_eq!(
            fixed_assets(&pipeline, &pool, geometry_f32, tone_f32),
            fixed
        );
        assert!(graph.cache.is_empty());
        drop(pipeline);
        ctx.device.poll(wgpu::Maintain::Wait);
        pool.reserve_pipeline_assets(0).unwrap();
        assert_eq!(
            pool.allocated_bytes(),
            0,
            "{label}: dropped Core releases owned charge"
        );
        ctx.check().unwrap();
        eprintln!("ownership: {label} budget={budget} prepared_source={source_bytes} fixed={fixed} failure_total={expected} allocations={allocations} staging=0 candidates=0 clear={fixed} drop=0");
    }
    std::fs::write(root.join("report.txt"),format!("adapter: {}\nreference: analytic CPU linear-gray to sRGB\nneutral_max_lsb: {max}\nexposure: +1 EV passed\ntail_color_dispatches: 1\nrepeat_dispatches: 0\nsource_and_roi_invalidation: passed\nhalo_s2_tone_aux_glow: passed\nbudget_failure_cleanup: passed\n",ctx.identity.name)).unwrap();
}
