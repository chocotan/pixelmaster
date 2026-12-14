use super::*;
use crate::export::{OutputContract, TilePixels};
use pm_render_contract::{render_parameter_index as ix, RenderParameterBlock};
fn contract(ev: f32) -> (OutputContract, NativeHdrParams) {
    let mut block = RenderParameterBlock::default();
    block.set(ix::HDR_ENABLED, 1.);
    block.set(ix::EXPORT_HDR, 1.);
    block.set(ix::HDR_MAX_EV, ev);
    (OutputContract::from_parameters(&block).unwrap(), NativeHdrParams::new(true, ev, true, [0.; 6]).unwrap())
}
fn parameters(size: [u32; 2]) -> RenderParams {
    RenderParams { geometry: crate::uniforms::geometry::GeometryParams {
        full_size: size, canvas_size: size, ..Default::default()
    }, tone: Default::default(), color: Default::default(),
        denoise: crate::uniforms::denoise::DenoiseParams {
            luminance_amount: 0., chroma_amount: 0., luminance_detail: 50.,
            luminance_contrast: 0., color_detail: 50., color_smoothness: 50.,
            dehaze: 0., tone_high_ev: 0., input_origin: [0; 2], padding: [0; 2],
        } }
}
struct FloatSource;
impl crate::export::SourceReader for FloatSource {
    fn descriptor(&self) -> crate::export::SourceDescriptor {
        crate::export::SourceDescriptor {extent:pm_render_contract::RenderExtent {width:5,height:3},
            identity:(71,19),encoding:crate::SourceEncoding::LinearSrgb,element_type:pm_render_contract::ElementType::F32}
    }
    fn read_window(&mut self, window: crate::export::SourceWindow, bytes: &mut [u8]) -> Result<()> {
        ensure!(bytes.len() == window.byte_len(self.descriptor())?, "F32 fixture window");
        for pixel in bytes.chunks_exact_mut(16) {
            pixel.copy_from_slice(bytemuck::cast_slice(&[2.1234567f32,0.0878123,0.7312345,0.1234567]));
        }
        Ok(())
    }
}
#[test]
#[ignore = "explicit real GPU native F32 source, alpha and device loss"]
fn gpu_hdr_typed_source_precision_and_device_loss_preserve_accepted() {
    let engine = crate::WgpuRenderEngine::new().unwrap();
    let reader = std::sync::Arc::new(std::sync::Mutex::new(Box::new(FloatSource) as Box<dyn crate::export::SourceReader + Send>));
    let source = SourcePyramid::from_f32_reader(reader, (71,19)).unwrap();
    {
        let mut inner = engine.inner.lock().unwrap();
        let crate::Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.reset((71,19), pool).unwrap();
        inner.source = Some(source);
    }
    let params = parameters([5,3]);
    let (output,hdr) = contract(3.);
    let first = engine.render_adjusted_hdr_f32(&params,&Default::default(),output,&hdr).unwrap();
    for pixel in first.rgba.chunks_exact(4) {
        assert_eq!(pixel[3].to_bits(),0.1234567f32.to_bits());
        assert_ne!(pixel[3],half::f16::from_f32(pixel[3]).to_f32());
    }
    let mut active = crate::uniforms::portrait::PortraitParams::default();
    active.makeup.eye_red = 23.;
    assert!(engine.render_adjusted_roi_hdr_f32_with_portrait(&params,&Default::default(),&[],&Default::default(),
        &active,None,output,&hdr).is_err(), "missing masks must not become a silent HDR effect bypass");
    assert_eq!(engine.render_adjusted_hdr_f32(&params,&Default::default(),output,&hdr).unwrap().rgba,first.rgba);
    engine.set_face_mask_rgba(1,1,&[0;4]).unwrap();
    assert_eq!(engine.render_adjusted_roi_hdr_f32_with_portrait(&params,&Default::default(),&[],&Default::default(),
        &active,None,output,&hdr).unwrap().rgba,first.rgba,"verified empty S6 coverage aliases display/headroom");
    let accepted = engine.inner.lock().unwrap().graph.cache.snapshot(NodeId::ToneExposureLocal).unwrap();
    let identity = engine.source_identity();
    engine.context.device.destroy();
    engine.context.device.poll(wgpu::Maintain::Wait);
    assert!(engine.render_adjusted_hdr_f32(&params,&Default::default(),output,&hdr).is_err());
    assert_eq!(engine.source_identity(),identity);
    let retained = engine.inner.lock().unwrap().graph.cache.snapshot(NodeId::ToneExposureLocal).unwrap();
    assert_eq!(retained,accepted);
    eprintln!("native F32 source alpha bits retained; real device destroy rejects HDR work; accepted source/cache identity retained");
}
#[test]
#[ignore = "explicit real GPU final Float whole/tile bitidentity with active effects"]
fn gpu_hdr_active_whole_tile_float_and_alpha_exact() {
    let engine = crate::WgpuRenderEngine::new().unwrap();
    let bytes: Vec<_> = (0..31*17).flat_map(|i| {
        let x=(i%31) as f32/30.;let y=(i/31) as f32/16.;
        [x*x*2.3+0.001,(1.-x)*1.1+0.01*y,y*y*1.7,[0.,0.2,0.5,1.][i as usize%4]]
            .into_iter().flat_map(|v|half::f16::from_f32(v).to_le_bytes())
    }).collect();
    engine.load_source(31,17,&bytes,crate::SourceEncoding::LinearSrgb).unwrap();
    let mut p=parameters([63,35]);p.geometry.full_size=[31,17];
    p.geometry.distortion=17.;p.geometry.keystone_vertical=-11.;p.geometry.color_dispersion=7.;p.geometry.radial_blur=9.;
    p.denoise.luminance_amount=17.;p.denoise.chroma_amount=11.;p.denoise.dehaze=9.;
    p.tone.basic=[0.3,17.,-23.,11.];p.tone.detail=[13.,9.,0.,0.];
    p.color.controls[3]=11.;p.color.finish[0]=23.;
    let (output,hdr)=contract(3.);
    let whole=engine.render_adjusted_hdr_f32(&p,&Default::default(),output,&hdr).unwrap();
    let mut stitched=vec![0.;whole.rgba.len()];let mut tiles=0;
    for y in (0..35).step_by(11) {for x in (0..63).step_by(17) {
        let (w,h)=(17.min(63-x),11.min(35-y));p.geometry.tile_origin=[x,y];
        let tile=engine.render_adjusted_roi_hdr_f32_with_portrait(&p,&Default::default(),&[],&Default::default(),
            &Default::default(),Some([x,y,w,h]),output,&hdr).unwrap();
        for row in 0..h as usize {
            let offset=((y as usize+row)*63+x as usize)*4;
            stitched[offset..offset+w as usize*4].copy_from_slice(&tile.rgba[row*w as usize*4..(row+1)*w as usize*4]);
        }
        tiles+=1;
    }}
    assert_eq!(stitched.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),whole.rgba.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
        "same-GPU same-contract Float RGB/alpha seams must be exact");
    if let Some(out)=std::env::var_os("PM_HDR_PRODUCT_OUTPUT") {
        let dir=std::path::PathBuf::from(out).join("core-whole-tile");std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("whole.f32"),bytemuck::cast_slice(&whole.rgba)).unwrap();
        std::fs::write(dir.join("tiled.f32"),bytemuck::cast_slice(&stitched)).unwrap();
    }
    eprintln!("HDR active S1/nonlinear/radial/S2/tone/glow/global-grain whole/tile Float+alpha exact: {tiles} odd tiles; peak={}",engine.peak_gpu_bytes().unwrap());
}
#[test]
fn hdr_output_and_companion_must_agree() {
    let (output, hdr) = contract(3.);
    output::validate_hdr(output, &hdr).unwrap();
    let sdr = OutputContract::from_parameters(&Default::default()).unwrap();
    assert!(output::validate_hdr(sdr, &hdr).is_err());
    assert!(output::validate_hdr(output, &contract(1.).1).is_err());
    assert!(output::validate_hdr(output, &NativeHdrParams::new(true, 3., false, [0.; 6]).unwrap()).is_err());
}
#[test]
#[ignore = "explicit real GPU Core HDR contract, bundle and rollback"]
fn gpu_hdr_f32_bundle_cache_alpha_roi_and_failure() {
    let ctx = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    pool.reserve_pipeline_assets(CorePipeline::IMMUTABLE_ASSET_BYTES).unwrap();
    let mut core = CorePipeline::new(&ctx.device).unwrap();
    let mut graph = RenderGraph::default();
    let mut staging = StagingRing::default();
    let bytes: Vec<_> = (0..17 * 13).flat_map(|i| [2.123, 0.087, 0.731,
        [0., 0.2, 0.5, 1.][i % 4]].into_iter().flat_map(|v| half::f16::from_f32(v).to_le_bytes())).collect();
    let source = SourcePyramid::new(17, 13, &bytes, crate::SourceEncoding::LinearSrgb).unwrap();
    let mut params = parameters([17, 13]);
    let curves = ColorSidecars::default();
    let (output, hdr) = contract(0.5);
    let render = |core: &mut CorePipeline, pool: &mut TexturePool, graph: &mut RenderGraph,
        staging: &mut StagingRing, params: &RenderParams, roi: NodeRoi| {
        core.run(&ctx, pool, graph, staging, &source, params, &curves,
            None, &[], None, &Default::default(), roi, Some((output, &hdr)))
    };
    let roi = CorePipeline::roi(&params);
    let first = render(&mut core, &mut pool, &mut graph, &mut staging, &params, roi).unwrap().into_hdr(output).unwrap();
    assert!(first.rgba.chunks_exact(4).any(|p| p[..3].iter().any(|v| *v > 1.)));
    for (p, original) in first.rgba.chunks_exact(4).zip(bytes.chunks_exact(8)) {
        let a = half::f16::from_le_bytes(original[6..8].try_into().unwrap()).to_f32();
        assert_eq!(p[3].to_bits(), a.to_bits());
    }
    let (tone_key, display) = graph.cache.snapshot(NodeId::ToneExposureLocal).unwrap();
    let headroom = graph.cache.auxiliary(tone_key, 0).unwrap();
    assert_eq!(display.format(), wgpu::TextureFormat::Rgba32Float);
    assert_eq!(headroom.format(), wgpu::TextureFormat::R32Float);
    for (name, texture) in [("s5-display", &display), ("s5-headroom", &headroom),
        ("s1-alpha-source", &graph.cache.snapshot(NodeId::GeomWarp).unwrap().1)] {
        pool.reserve_staging(staging.projected_bytes_for_format(17,13,texture.format()).unwrap()).unwrap();
        let bytes = staging.read_texture(&ctx.device,&ctx.queue,ctx.device.create_command_encoder(&Default::default()),
            texture,17,13).unwrap();
        if name == "s5-headroom" {
            let values: Vec<_> = bytes.chunks_exact(4).map(|v|f32::from_ne_bytes(v.try_into().unwrap())).collect();
            assert!(values.iter().all(|v|*v>=1.));
            assert!(values.iter().any(|v|*v>hdr.peak()), "S5 headroom must not be preclamped to the final peak");
        }
        if let Some(out) = std::env::var_os("PM_HDR_PRODUCT_OUTPUT") {
            let dir=std::path::PathBuf::from(out).join("core-bundle");std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(format!("{name}.f32")),bytes).unwrap();
        }
    }
    pool.reserve_staging(staging.allocated_bytes()).unwrap();
    assert_eq!(graph.cache.snapshot(NodeId::GeomWarp).unwrap().1.format(), wgpu::TextureFormat::Rgba32Float);
    let repeated = render(&mut core, &mut pool, &mut graph, &mut staging, &params, roi).unwrap().into_hdr(output).unwrap();
    assert_eq!(first.rgba, repeated.rgba);
    assert_eq!(graph.last_stats.dispatches, 0);
    assert_eq!(graph.cache.auxiliary(tone_key, 0).unwrap(), headroom);
    // Fail after preparing S5's replacement display but before its headroom allocation.
    pool.trim(true);
    let retained = pool.allocated_bytes();
    let reservation = pool.reserve_external(crate::texture_pool::DEFAULT_TEXTURE_BUDGET - retained - 1).unwrap();
    params.tone.basic[0] = 0.5;
    assert!(render(&mut core, &mut pool, &mut graph, &mut staging, &params, roi).is_err());
    assert_eq!(graph.cache.get(tone_key).unwrap(), display);
    assert_eq!(graph.cache.auxiliary(tone_key, 0).unwrap(), headroom);
    assert_eq!(graph.last_stats.dispatches, 0);
    drop(reservation);
    params.tone.basic[0] = 0.;
    assert_eq!(render(&mut core, &mut pool, &mut graph, &mut staging, &params, roi).unwrap().into_hdr(output).unwrap().rgba, first.rgba);
    params.denoise.dehaze = 5.;
    let _ = render(&mut core, &mut pool, &mut graph, &mut staging, &params, roi).unwrap();
    assert_eq!(graph.cache.snapshot(NodeId::DenoiseDehaze).unwrap().1.format(), wgpu::TextureFormat::Rgba32Float);
    params.denoise.dehaze = 0.;
    let sub = NodeRoi { origin_x: 3, origin_y: 2, width: 9, height: 7, ..roi };
    params.geometry.tile_origin = [3, 2];
    let TilePixels::Rgba32Float(tile) = render(&mut core, &mut pool, &mut graph, &mut staging, &params, sub).unwrap().pixels else { panic!("Float tile") };
    for y in 0..7 {
        assert_eq!(&tile[y * 9 * 4..(y + 1) * 9 * 4], &first.rgba[((y + 2) * 17 + 3) * 4..((y + 2) * 17 + 12) * 4]);
    }
    eprintln!("HDR real GPU: bundle atomic; alpha exact; S1/S2 F32; repeat dispatch0; odd ROI exact; replacement-headroom budget failure preserves accepted bundle; peak={}", pool.peak_allocated_bytes());
    ctx.check().unwrap();
}
