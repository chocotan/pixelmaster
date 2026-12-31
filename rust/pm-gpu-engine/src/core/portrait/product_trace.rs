//! Exact real-Core replay from read-only captured WgpuBackend POD arguments.
use super::*;
use crate::{uniforms::{beauty::BeautyParams,color::{ColorParams,ColorSidecars},denoise::DenoiseParams,geometry::GeometryParams,local::LocalControlRecord,makeup::MakeupParams,portrait::PortraitParams,skin::SkinToneParams,tone::ToneParams,RenderParams},SourceEncoding,WgpuRenderEngine};
use std::{fs,path::Path};
use wgpu::util::DeviceExt;
fn actual_s3_bytes(e:&WgpuRenderEngine,out:&Path,p:&BeautyParams) {
    use crate::passes::portrait_beauty::{composition::*,correction::{CorrectionKey,InpaintProtection},moisture::SourcePrecision,unification::SemanticPackedMask,resource_plan::MaskCoverage,BeautyInputs};
    let (input,fields,geometry_key,actual)={let inner=e.inner.lock().unwrap();let (k,t)=inner.graph.cache.snapshot(NodeId::GeomWarp).unwrap();(t,inner.graph.cache.auxiliary(k,0).unwrap(),k,inner.graph.cache.snapshot(NodeId::PortraitBeauty).unwrap().1)};
    let (portrait,sidecars)={let mut inner=e.inner.lock().unwrap();let crate::Inner {sidecars,pool,source,..}=&mut *inner;let source=source.as_ref().unwrap();(sidecars.portrait(&e.context,pool,source,crate::uniforms::skin::ActiveFace::All).unwrap().unwrap(),sidecars.beauty_frame(&e.context,pool,source).unwrap())};
    let sk=portrait.statistics_key;
    let key=CorrectionKey {source_id:sk.source_id,source_revision:sk.source_revision,mask_revision:portrait.mask_revision,geometry_revision:geometry_key.fingerprint(),repair_revision:sidecars.repair_revision,canvas:[191,143]};
    let inputs=CompositionInputs {beauty:BeautyInputs {face_mask:Some(&sidecars.mask),source_fields:Some(&fields),coverage:MaskCoverage::Present,mask_revision:key.mask_revision,geometry_revision:key.geometry_revision,canvas:key.canvas,tile_origin:[0,0]},source_precision:SourcePrecision::LinearRgba32,key,inpaint:Some(InpaintProtection {occupancy:&sidecars.occupancy,key}),statistics:portrait.beauty_statistics.as_deref(),statistics_key:sk,semantics:portrait.masks().1.map(|s|SemanticPackedMask {buffer:s.buffer,extent:[s.metadata.width,s.metadata.height],key:sk}),hlf_mask:None};
    let mut plan=CompositionPlan::new(191,143,p,MaskCoverage::Present).unwrap();plan.allocation_keys.clear();for image in &mut plan.images {image.physical_slot=plan.allocation_keys.len();plan.allocation_keys.push(image.key);}
    let output=e.inner.lock().unwrap().pool.acquire(&e.context.device,crate::texture_pool::TextureKey {width:191,height:143,format:wgpu::TextureFormat::Rgba32Float}).unwrap();
    let caller=CallerReservation::for_inputs(&input,&output.texture,&inputs,0).unwrap();
    let allocation={let mut inner=e.inner.lock().unwrap();plan.allocate_borrowing(&e.context.device,&mut inner.pool,key,caller,caller).unwrap()};
    let pass=CompositionPass::with_output_format_and_arithmetic(&e.context.device,wgpu::TextureFormat::Rgba32Float,crate::passes::portrait_beauty::NativeArithmetic::CanonicalSse41).unwrap();let mut encoder=e.context.device.create_command_encoder(&Default::default());pass.encode(&e.context.device,&mut encoder,&input,&output.texture,&plan,&inputs,Some(&allocation)).unwrap();e.context.queue.submit([encoder.finish()]);
    let exit=read(e,&output.texture);assert!(exit==read(e,&actual),"isolated production byte checkpoints must use exact actual Core input/params and equal the Core output");
    let mut metadata=String::from("name\twidth\theight\tformat\tfile\n");
    for (i,image) in plan.images.iter().enumerate() {if image.first_dispatch==usize::MAX {continue;}let file=format!("s3-{}.bin",image.name.replace(' ',"-"));fs::write(out.join(&file),read(e,allocation.image(&plan,i))).unwrap();metadata+=&format!("{}\t{}\t{}\t{:?}\t{file}\n",image.name,image.key.width,image.key.height,image.key.format);}
    fs::write(out.join("actual-core-s3-byte-checkpoints.tsv"),metadata).unwrap();
    if let Some(s)=&portrait.beauty_statistics {fs::write(out.join("actual-core-host-statistics.f32"),std::iter::once(s.mean().mean_luma()).chain(s.body_deltas().iter().flatten().copied()).flat_map(f32::to_le_bytes).collect::<Vec<_>>()).unwrap();}
    e.context.device.poll(wgpu::Maintain::Wait);let mut inner=e.inner.lock().unwrap();allocation.release(&mut inner.pool).unwrap();inner.pool.discard(output);
}
fn native_byte_exit(e:&WgpuRenderEngine,out:&Path) {
    let native=out.parent().unwrap().join("roi-native-observed/roi-precision/all/native-after-runtime-byte.bin");
    if !native.exists() { return; }
    let bytes=fs::read(native).unwrap();assert_eq!(bytes.len(),191*143*3);
    let rgba:Vec<_>=bytes.chunks_exact(3).flat_map(|p|[p[0],p[1],p[2],0]).collect();
    let (original,fields)={let inner=e.inner.lock().unwrap();let (key,t)=inner.graph.cache.snapshot(NodeId::GeomWarp).unwrap();(t,inner.graph.cache.auxiliary(key,0).unwrap())};
    let acquire=|width,height,format|e.inner.lock().unwrap().pool.acquire(&e.context.device,crate::texture_pool::TextureKey {width,height,format}).unwrap();
    let mask=acquire(64,48,wgpu::TextureFormat::Rgba8Unorm);let image=acquire(191,143,wgpu::TextureFormat::Rgba8Uint);let output=acquire(191,143,wgpu::TextureFormat::Rgba32Float);
    crate::passes::s0_source_pyramid::write_f16(&e.context.queue,&mask.texture,64,48,&fs::read(out.parent().unwrap().join("roi-precision/face.u8")).unwrap(),4);
    crate::passes::s0_source_pyramid::write_f16(&e.context.queue,&image.texture,191,143,&rgba,4);
    let previous={let mut inner=e.inner.lock().unwrap();let n=inner.pool.pipeline_asset_bytes();inner.pool.reserve_pipeline_assets(n+32).unwrap();n};
    let source=crate::passes::portrait_beauty::composition::shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float,crate::passes::portrait_beauty::NativeArithmetic::CanonicalSse41).unwrap().into_iter().find(|(name,_)|*name=="exit").unwrap().1;
    let m=e.context.device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("DIAGNOSTIC production exit, fixed observed Native bytes"),source:wgpu::ShaderSource::Wgsl(source.into())});
    let pipe=e.context.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:None,layout:None,module:&m,entry_point:Some("finish"),compilation_options:Default::default(),cache:None});
    let mut u=bytemuck::cast_slice(&[191u32,143,0,0]).to_vec();u.extend_from_slice(bytemuck::cast_slice(&[0f32;4]));
    let uniform=e.context.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:None,contents:&u,usage:wgpu::BufferUsages::UNIFORM});
    let views=[&original,&mask.texture,&fields,&image.texture,&output.texture].map(|t|t.create_view(&Default::default()));
    let mut entries:Vec<_>=views.iter().enumerate().map(|(i,v)|wgpu::BindGroupEntry {binding:i as u32,resource:wgpu::BindingResource::TextureView(v)}).collect();entries.push(wgpu::BindGroupEntry {binding:5,resource:uniform.as_entire_binding()});
    let b=e.context.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipe.get_bind_group_layout(0),entries:&entries});let mut encoder=e.context.device.create_command_encoder(&Default::default());
    {let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipe);p.set_bind_group(0,&b,&[]);p.dispatch_workgroups(191u32.div_ceil(8),143u32.div_ceil(8),1);}
    e.context.queue.submit([encoder.finish()]);fs::write(out.join("diagnostic-native-byte-same-gpu-exit.f32"),read(e,&output.texture)).unwrap();
    e.context.device.poll(wgpu::Maintain::Wait);e.context.check().unwrap();let mut inner=e.inner.lock().unwrap();inner.pool.reserve_pipeline_assets(previous).unwrap();for t in [mask,image,output] {inner.pool.discard(t);}
}
fn pod<T:bytemuck::Pod>(path:&Path)->T {
    let bytes=fs::read(path).unwrap();assert_eq!(bytes.len(),std::mem::size_of::<T>());
    bytemuck::pod_read_unaligned(&bytes)
}
fn read(e:&WgpuRenderEngine,t:&wgpu::Texture)->Vec<u8> {
    let bpp=match t.format() {wgpu::TextureFormat::Rgba32Float=>16,wgpu::TextureFormat::Rgba16Float=>8,_=>4};
    let stride=(t.width()*bpp).div_ceil(256)*256;let size=u64::from(stride)*u64::from(t.height());
    let previous={let mut inner=e.inner.lock().unwrap();let previous=inner.pool.pipeline_asset_bytes();inner.pool.reserve_pipeline_assets(previous+size).unwrap();previous};
    let b=e.context.device.create_buffer(&wgpu::BufferDescriptor {label:Some("QA real Core checkpoint readback"),size,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    let mut encoder=e.context.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(t.as_image_copy(),wgpu::TexelCopyBufferInfo {buffer:&b,layout:wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(stride),rows_per_image:Some(t.height())}},t.size());
    e.context.queue.submit([encoder.finish()]);let (tx,rx)=std::sync::mpsc::channel();b.slice(..).map_async(wgpu::MapMode::Read,move|r|tx.send(r).unwrap());e.context.device.poll(wgpu::Maintain::Wait);rx.recv().unwrap().unwrap();
    let map=b.slice(..).get_mapped_range();let out=map.chunks_exact(stride as usize).flat_map(|r|r[..(t.width()*bpp) as usize].iter().copied()).collect();drop(map);b.unmap();b.destroy();
    e.inner.lock().unwrap().pool.reserve_pipeline_assets(previous).unwrap();e.context.check().unwrap();out
}
#[test]
#[ignore="GPU + read-only captured actual WgpuBackend ROI arguments; DIAGNOSTIC ONLY"]
fn real_core_roi_trace_matches_actual_product_bytes() {
    let out=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase2/s3-product/core-trace");
    let roi=out.parent().unwrap().join("roi-precision");
    let engine=WgpuRenderEngine::new().unwrap();
    engine.load_source(191,143,&fs::read(roi.join("source.f16")).unwrap(),SourceEncoding::GammaSrgb).unwrap();
    engine.set_face_mask_rgba(64,48,&fs::read(roi.join("face.u8")).unwrap()).unwrap();
    engine.set_local_mask_bank(64,48,68,&fs::read(roi.join("semantic.u8")).unwrap()).unwrap();
    let p=RenderParams {geometry:GeometryParams {full_size:[191,143],canvas_size:[191,143],..Default::default()},tone:pod::<ToneParams>(&out.join("tone.bin")),color:pod::<ColorParams>(&out.join("color.bin")),denoise:pod::<DenoiseParams>(&out.join("denoise.bin")),..Default::default()};
    let portrait=PortraitParams {skin_texture_overrides:[None;pm_render_contract::semantics::PERSON_SLOTS],beauty:pod::<BeautyParams>(&out.join("beauty.bin")),skin:SkinToneParams {whiten:31.,..Default::default()},makeup:MakeupParams {teeth_white:41.,teeth_desaturation:70.,teeth_brightness:70.,eye_white:80.,eye_highlight:80.,eye_pupil:100.,..Default::default()}};
    let records=[LocalControlRecord {mask:3,semantic:3,values:[0.17,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.]}];
    let actual=engine.render_adjusted_roi_rgba_with_portrait(&p,&ColorSidecars::default(),&records,&Default::default(),&portrait,None).unwrap();
    let product=fs::read(roi.join("all/wgpu.rgba8")).unwrap();
    assert!(actual.rgba==product,"checkpoint replay must equal actual WgpuBackend byte output before its traces are usable");
    fs::write(out.join("actual-core-output.rgba8"),&actual.rgba).unwrap();
    let mut metadata=String::from("node\twidth\theight\tformat\tkey\tfile\n");
    for id in [NodeId::GeomWarp,NodeId::DenoiseDehaze,NodeId::PortraitBeauty,NodeId::SkinToneLut,NodeId::ToneExposureLocal,NodeId::BeautyMakeup,NodeId::ColorGradeFinish] {
        let snapshot=engine.inner.lock().unwrap().graph.cache.snapshot(id);
        if let Some((key,texture))=snapshot {
            let file=format!("{id:?}.bin");fs::write(out.join(&file),read(&engine,&texture)).unwrap();
            metadata+=&format!("{id:?}\t{}\t{}\t{:?}\t{}\t{file}\n",texture.width(),texture.height(),texture.format(),key.fingerprint());
        }
    }
    fs::write(out.join("actual-core-checkpoints.tsv"),metadata).unwrap();
    native_byte_exit(&engine,&out);
    actual_s3_bytes(&engine,&out,&portrait.beauty);
    fs::write(out.join("replay-result.txt"),"DIAGNOSTIC ONLY: captured real WgpuBackend parameters; actual Core graph replay exactly equals saved real product RGBA. No reference input was fed to the candidate.\n").unwrap();
}
