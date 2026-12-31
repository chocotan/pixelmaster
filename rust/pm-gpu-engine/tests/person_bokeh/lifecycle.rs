use super::*;
use crate::{
    aux::local_controls::MaskMetadata,
    graph::node::NodeId,
    uniforms::{
        color::{ColorParams, ColorSidecars},
        denoise::DenoiseParams,
        geometry::GeometryParams,
        tone::ToneParams,
        RenderParams,
    },
    SourceEncoding, WgpuRenderEngine,
};

#[test]
#[ignore = "GPU; native person mask residency, peak-budget rollback, layout and source lifetime"]
fn person_provider_budget_failure_retains_ai_bank_and_existing_view() {
    let ctx = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(4096);
    let mut store = SidecarStore::default();
    let source = (0x1_0000_0001, 2);
    store.reset(source, &mut pool).unwrap();
    let metadata = MaskMetadata {
        width: 4,
        height: 2,
        channels: 68,
    };
    let mut bytes = vec![0; 4 * 2 * 68];
    for pixel in bytes.chunks_exact_mut(68) {
        pixel[34] = 255;
        pixel[11] = 3;
    }
    store
        .replace(&ctx, &mut pool, metadata, &bytes, false)
        .unwrap();
    assert!(store.person.host.is_none());
    let texture = store
        .person_mask(&ctx, &mut pool, source)
        .unwrap()
        .unwrap()
        .texture
        .clone();
    let count = pool.allocation_count();
    let revision = store.ai_revision;
    let host = store.person.host.as_ref().unwrap().rgba.clone();
    for bad_len in [0, bytes.len() - 1] {
        assert!(store
            .replace(&ctx, &mut pool, metadata, &bytes[..bad_len], false)
            .is_err());
        assert_eq!(store.ai_revision, revision);
        assert_eq!(pool.allocation_count(), count);
    }
    assert!(host.chunks_exact(4).all(|p| p == [255, 3, 0, 255]));
    for _ in 0..3 {
        assert_eq!(
            store
                .person_mask(&ctx, &mut pool, source)
                .unwrap()
                .unwrap()
                .texture,
            &texture
        );
    }
    assert_eq!(pool.allocation_count(), count);
    store
        .replace(
            &ctx,
            &mut pool,
            MaskMetadata {
                width: 2,
                height: 2,
                channels: 1,
            },
            &[0; 4],
            true,
        )
        .unwrap();
    assert_eq!(store.ai_revision, revision);
    assert_eq!(
        store
            .person_mask(&ctx, &mut pool, source)
            .unwrap()
            .unwrap()
            .texture,
        &texture
    );
    let old_bytes = pool.allocated_bytes();
    let next_buffers = metadata.packed_byte_len().unwrap();
    pool.reserve_assets(4096 - old_bytes - next_buffers)
        .unwrap();
    let before = pool.allocated_bytes();
    let err = store
        .replace(&ctx, &mut pool, metadata, &vec![0; bytes.len()], false)
        .unwrap_err();
    assert!(err.to_string().contains("budget"), "{err}");
    assert_eq!(pool.allocated_bytes(), before);
    assert_eq!(store.ai_revision, revision);
    assert_eq!(&*store.ai.host, bytes);
    assert_eq!(
        store
            .person_mask(&ctx, &mut pool, source)
            .unwrap()
            .unwrap()
            .texture,
        &texture
    );
    assert!(Arc::ptr_eq(
        &host,
        &store.person.host.as_ref().unwrap().rgba
    ));
    pool.reserve_assets(0).unwrap();
    store.trim(&mut pool).unwrap();
    assert!(store.person.gpu.is_none());
    assert!(Arc::ptr_eq(
        &host,
        &store.person.host.as_ref().unwrap().rgba
    ));
    store.person_mask(&ctx, &mut pool, source).unwrap().unwrap();
    assert!(Arc::ptr_eq(
        &host,
        &store.person.host.as_ref().unwrap().rgba
    ));
    for channels in [1, 20, 48] {
        let metadata = MaskMetadata {
            width: 2,
            height: 2,
            channels,
        };
        store
            .replace(
                &ctx,
                &mut pool,
                metadata,
                &vec![255; 4 * channels as usize],
                false,
            )
            .unwrap();
        assert!(store
            .person_mask(&ctx, &mut pool, source)
            .unwrap()
            .is_none());
        assert!(store.person.host.is_none());
    }
    assert!(store.person_mask(&ctx, &mut pool, (source.0, 3)).is_err());
    store.reset((7, 1), &mut pool).unwrap();
    assert!(store.person.host.is_none());
    assert!(store.person.gpu.is_none());
    ctx.check().unwrap();
}

fn render_params() -> RenderParams {
    RenderParams {
        geometry: GeometryParams {
            full_size: [128, 96],
            canvas_size: [128, 96],
            portrait_blur: 100.,
            ..Default::default()
        },
        tone: ToneParams::default(),
        color: ColorParams::default(),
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
        ..Default::default()
    }
}
#[test]
#[ignore = "GPU; S1 person dependency must exclude unrelated bank/curve updates and inactive bokeh"]
fn person_graph_dependency_is_lazy_ai_only_and_restores_after_trim() {
    let engine = WgpuRenderEngine::new().unwrap();
    let source: Vec<_> = (0..128 * 96)
        .flat_map(|i| {
            [
                if (i % 128) / 3 % 2 == 0 { 0.25 } else { 0.7 },
                (i / 128) as f32 / 96.,
                0.4,
                1.,
            ]
            .into_iter()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    engine
        .load_source(128, 96, &source, SourceEncoding::GammaSrgb)
        .unwrap();
    let mut p = render_params();
    let curves = ColorSidecars::default();
    let fallback = engine.render_adjusted_rgba(&p, &curves).unwrap().rgba;
    let mut bank = vec![0; 16 * 12 * 68];
    for pixel in bank.chunks_exact_mut(68) {
        pixel[51] = 255;
    }
    engine.set_local_mask_bank(16, 12, 68, &bank).unwrap();
    let protected = engine.render_adjusted_rgba(&p, &curves).unwrap().rgba;
    assert_ne!(
        fallback, protected,
        "person coverage must visibly suppress bokeh"
    );
    assert!(engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::GeomWarp));
    let (texture, host, count) = {
        let inner = engine.inner.lock().unwrap();
        (
            inner.sidecars.person.gpu.as_ref().unwrap().texture.clone(),
            inner.sidecars.person.host.as_ref().unwrap().rgba.clone(),
            inner.pool.allocation_count(),
        )
    };
    engine.render_adjusted_rgba(&p, &curves).unwrap();
    assert_eq!(engine.graph_stats().unwrap().dispatches, 0);
    assert_eq!(engine.inner.lock().unwrap().pool.allocation_count(), count);
    engine.set_custom_mask_bank(1, 1, 1, &[255]).unwrap();
    let lut: Vec<_> = (0..110 * 256)
        .map(|i| [(i % 256) as f32 / 255.; 4])
        .collect();
    engine.set_local_curve_lut(&lut).unwrap();
    engine.render_adjusted_rgba(&p, &curves).unwrap();
    assert_eq!(engine.graph_stats().unwrap().dispatches, 0);
    {
        let inner = engine.inner.lock().unwrap();
        assert_eq!(inner.sidecars.person.gpu.as_ref().unwrap().texture, texture);
        assert!(Arc::ptr_eq(
            &host,
            &inner.sidecars.person.host.as_ref().unwrap().rgba
        ));
        assert_eq!(inner.pool.allocation_count(), count);
    }
    engine.trim_vram(true).unwrap();
    assert!(engine.inner.lock().unwrap().sidecars.person.gpu.is_none());
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        protected
    );
    assert!(Arc::ptr_eq(
        &host,
        &engine
            .inner
            .lock()
            .unwrap()
            .sidecars
            .person
            .host
            .as_ref()
            .unwrap()
            .rgba
    ));
    p.geometry.portrait_blur = 0.;
    engine.render_adjusted_rgba(&p, &curves).unwrap();
    engine
        .set_local_mask_bank(16, 12, 68, &vec![0; bank.len()])
        .unwrap();
    engine.render_adjusted_rgba(&p, &curves).unwrap();
    assert_eq!(
        engine.graph_stats().unwrap().dispatches,
        0,
        "inactive S1 must not depend on AI bank"
    );
    engine
        .load_source(128, 96, &source, SourceEncoding::GammaSrgb)
        .unwrap();
    assert!(engine.inner.lock().unwrap().sidecars.person.host.is_none());
    p.geometry.portrait_blur = 100.;
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        fallback
    );
    engine.context.check().unwrap();
}
