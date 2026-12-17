use pm_gpu_engine::{
    passes::{
        s2_denoise_dehaze::DenoiseDehazePass,
        s5_tone_local::{ToneAux, TonePass},
    },
    texture_pool::{TextureKey, TexturePool},
    uniforms::{denoise::DenoiseParams, tone::ToneParams},
    GpuContext,
};
#[test]
#[ignore = "GPU validation; explicit source-grid coordinates must not silently become core coordinates"]
fn source_local_grid_rejects_missing_coordinates_wrong_extent_and_layers() {
    let ctx = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(128 * 1024);
    let mut tex = |w, h, format, layers| {
        pool.acquire_array(
            &ctx.device,
            TextureKey {
                width: w,
                height: h,
                format,
            },
            layers,
        )
        .unwrap()
    };
    let f16 = wgpu::TextureFormat::Rgba16Float;
    let f32 = wgpu::TextureFormat::Rgba32Float;
    let input = tex(4, 4, f16, 1);
    let output = tex(4, 4, f16, 1);
    let detail = tex(4, 4, f32, 1);
    let coordinates = tex(4, 4, f32, 1);
    let bad_coordinates = tex(2, 2, f32, 1);
    let grid = tex(2, 2, f32, 3);
    let bad_grid = tex(2, 2, f32, 2);
    let halo = tex(12, 12, f16, 1);
    let tone = TonePass::new(&ctx.device);
    let mut params = ToneParams::default();
    params.statistics = [-16., -8., 0., 1.];
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    let aux = |coords| ToneAux {
        detail: Some(&detail.texture),
        support: None,
        local_controls: Some(&grid.texture),
        local_coordinates: coords,
    };
    assert!(tone
        .encode_with_aux(
            &ctx.device,
            &mut encoder,
            &input.texture,
            &output.texture,
            &params,
            aux(None)
        )
        .is_err());
    assert!(tone
        .encode_with_aux(
            &ctx.device,
            &mut encoder,
            &input.texture,
            &output.texture,
            &params,
            aux(Some(&bad_coordinates.texture))
        )
        .is_err());
    tone.encode_with_aux(
        &ctx.device,
        &mut encoder,
        &input.texture,
        &output.texture,
        &params,
        aux(Some(&coordinates.texture)),
    )
    .unwrap();
    let denoise = DenoiseDehazePass::new(&ctx.device);
    let params = DenoiseParams {
        luminance_amount: 0.,
        chroma_amount: 0.,
        luminance_detail: 50.,
        luminance_contrast: 0.,
        color_detail: 50.,
        color_smoothness: 50.,
        dehaze: 0.,
        tone_high_ev: 0.,
        input_origin: [4, 4],
        padding: [0; 2],
    };
    assert!(denoise
        .encode_with_local(
            &ctx.device,
            &mut encoder,
            &halo.texture,
            &detail.texture,
            &coordinates.texture,
            &output.texture,
            &params,
            Some(&bad_grid.texture)
        )
        .is_err());
    ctx.queue.submit([encoder.finish()]);
    ctx.device.poll(wgpu::Maintain::Wait);
    ctx.check().unwrap();
}
