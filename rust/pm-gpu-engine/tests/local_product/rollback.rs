use crate::{
    texture_pool::TexturePool,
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
#[ignore = "selected GPU; verifies public API publication after coexisting peak reservations"]
fn public_mask_and_source_upload_failure_retains_old_host_gpu_revision_and_pixels() {
    let engine = WgpuRenderEngine::new().unwrap();
    assert!(engine.set_local_mask_bank(1, 1, 1, &[255]).is_err());
    engine.inner.lock().unwrap().pool = TexturePool::new(128 * 1024);
    let bytes: Vec<u8> = (0..8 * 8)
        .flat_map(|_| {
            [0.04, 0.04, 0.04, 1.]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    engine.load_source(8, 8, &bytes, SourceEncoding::LinearSrgb).unwrap();
    let params = RenderParams {
        geometry: GeometryParams {
            full_size: [8, 8],
            canvas_size: [8, 8],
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
    };
    let mut bank = vec![0; 32 * 32 * 68];
    for pixel in bank.chunks_exact_mut(68) {
        pixel[0] = 255;
    }
    engine.set_local_mask_bank(32, 32, 68, &bank).unwrap();
    let mut values = [0.; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT];
    values[0] = 0.5;
    let records = [LocalControlRecord {
        mask: 3,
        semantic: 0,
        values,
    }];
    let old = engine
        .render_adjusted_rgba_with_local(&params, &ColorSidecars::default(), &records)
        .unwrap()
        .rgba;
    let (revision, gpu_bytes) = {
        let inner = engine.inner.lock().unwrap();
        (inner.sidecars.revision(), inner.sidecars.gpu_bytes())
    };
    for channels in [0, 2, 13, 67, 69] {
        assert!(engine
            .set_local_mask_bank(1, 1, channels, &vec![0; channels as usize])
            .is_err());
        let inner = engine.inner.lock().unwrap();
        assert_eq!(inner.sidecars.revision(), revision);
        assert_eq!(inner.sidecars.gpu_bytes(), gpu_bytes);
    }
    assert!(engine.set_custom_mask_bank(1, 1, 9, &[0; 9]).is_err());
    let error = engine
        .set_local_mask_bank(32, 32, 68, &vec![0; bank.len()])
        .unwrap_err();
    assert!(error.to_string().contains("budget"), "{error}");
    {
        let inner = engine.inner.lock().unwrap();
        assert_eq!(inner.sidecars.revision(), revision);
        assert_eq!(inner.sidecars.gpu_bytes(), gpu_bytes);
    }
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local(&params, &ColorSidecars::default(), &records)
            .unwrap()
            .rgba,
        old
    );
    let candidate: Vec<_> = (0..128 * 128)
        .flat_map(|_| {
            [0.08, 0.08, 0.08, 1.]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    assert!(engine
        .load_source(128, 128, &candidate, SourceEncoding::LinearSrgb)
        .is_err());
    assert_eq!(engine.inner.lock().unwrap().sidecars.revision(), revision);
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local(&params, &ColorSidecars::default(), &records)
            .unwrap()
            .rgba,
        old
    );
    engine.trim_vram(true).unwrap();
    assert_eq!(engine.inner.lock().unwrap().sidecars.gpu_bytes(), 0);
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local(&params, &ColorSidecars::default(), &records)
            .unwrap()
            .rgba,
        old
    );
    engine.context.check().unwrap();
}
