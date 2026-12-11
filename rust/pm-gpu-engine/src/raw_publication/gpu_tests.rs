//! Failure-only fixtures: no accepted RAW evidence, NN ticket or fake receipt is made.
use super::*;
use pm_render_contract::{AiTransaction,AiTransform,BayerMetadata,MappingDescriptor,MappingRole,TensorModel};
struct Pixel;
impl SourceReader for Pixel {
    fn descriptor(&self)->SourceDescriptor {SourceDescriptor{extent:RenderExtent{width:1,height:1},identity:(71,9),encoding:pm_render_contract::SourceEncoding::LinearSrgb,element_type:ElementType::F32}}
    fn read_window(&mut self,w:SourceWindow,dest:&mut[u8])->Result<()> {
        ensure!(dest.len()==w.byte_len(self.descriptor())?,"test F32 window");
        dest.copy_from_slice(bytemuck::cast_slice(&[0.1234567f32,1.75,0.33,0.375]));Ok(())
    }
}
fn evidence(engine:&WgpuRenderEngine)->Result<Arc<LineageEvidence>> {
    let raw=MappingDescriptor::tight(MappingRole::Sidecar,ElementType::U16,4,4,1,71,9)?;
    let epoch=ImageEpoch{raw,metadata:BayerMetadata{cfa_channels:[[0,1],[3,2]],red_offset:[0,0],black:0,channel_black:[0;4],
        black_pattern_width:0,black_pattern_height:0,black_pattern:vec![],white_level:4095,daylight_wb:[1.;4],rgb_cam:[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]],orientation:0,crop:[0,0,1,1]},
        model:crate::aux::raw_denoise::image::ModelIdentity{session:1,weights_sha256:[1;32]},transaction:AiTransaction{model:TensorModel::RawNindBayer,request_id:1,source_id:71,source_revision:9,
            source_analysis_revision:5,tensor_revision:7,ai_revision:11,auxiliary_revision:13,transform:AiTransform{identity:1,output_width:4,output_height:4,source_from_output:[1.,0.,0.,0.,1.,0.]}}};
    let plan=RawImagePlan::new(epoch,1,16*1024*1024,crate::aux::raw_denoise::job::ModelRuntimeMemory{host_bytes:1,gpu_bytes:0})?;
    let residents=engine.reserve_raw_residents(&plan,&RawHostBudget::new(1024*1024))?;
    let original_source = Arc::new(PublishedSource {
        material: engine.inner.lock().unwrap().source.as_ref().unwrap().retain_material(),
        key: plan.publication_key(0.)?,
    });
    Ok(Arc::new(LineageEvidence{plan:Arc::new(plan),original:Arc::new(Mutex::new(Box::new(Pixel))),original_source,cleaned:Mutex::new(spool::CleanedEvidence{candidate:None,quota:None}),residents,proxy_cache:std::sync::Weak::new()}))
}
fn engine()->Result<WgpuRenderEngine> {
    let engine=WgpuRenderEngine::new()?;
    engine.inner.lock().unwrap().pool=crate::texture_pool::TexturePool::new(crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    let bytes:Vec<u8>=[0.25,0.5,0.75,1.].into_iter().flat_map(|v|half::f16::from_f32(v).to_le_bytes()).collect();
    engine.load_source(1,1,&bytes,pm_render_contract::SourceEncoding::LinearSrgb)?;Ok(engine)
}
#[test]
#[ignore="real GPU; source preparation OOM must preserve accepted graph/frame and inflight global reservation"]
fn gpu_source_candidate_oom_keeps_accepted_frame_and_inflight_charge()->Result<()> {
    let engine=engine()?;let before=engine.render_preview_rgba(1,1)?.rgba;
    let expected=engine.raw_source_stamp()?;let evidence=evidence(&engine)?;let epoch=evidence.plan.epoch().clone();
    let charge={let mut inner=engine.inner.lock().unwrap();inner.pool.trim(true);let used=inner.pool.allocated_bytes();inner.pool.reserve_external(crate::texture_pool::DEFAULT_TEXTURE_BUDGET-used)?};
    let reader:SharedSourceReader=Arc::new(Mutex::new(Box::new(Pixel)));
    assert!(engine.prepare_raw_reader(expected,reader,evidence,epoch,None,0.5,&mut|_|Ok(())).is_err());
    assert_eq!(engine.raw_source_stamp()?,expected);
    assert_eq!(engine.resident_gpu_bytes()?,crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    engine.trim_vram(true)?;assert!(engine.resident_gpu_bytes()?>0);
    drop(charge);assert_eq!(engine.render_preview_rgba(1,1)?.rgba,before);Ok(())
}
#[test]
#[ignore="real GPU; device destroy must reject private source and retain accepted source identity"]
fn gpu_device_loss_rejects_candidate_before_bridge_and_keeps_accepted_source()->Result<()> {
    let engine=engine()?;let before=engine.render_preview_rgba(1,1)?.rgba;
    let expected=engine.raw_source_stamp()?;let evidence=evidence(&engine)?;let epoch=evidence.plan.epoch().clone();
    let reader:SharedSourceReader=Arc::new(Mutex::new(Box::new(Pixel)));
    let candidate=engine.prepare_raw_reader(expected,reader,evidence,epoch,None,0.5,&mut|_|Ok(()))?;
    assert_eq!(engine.render_preview_rgba(1,1)?.rgba,before);
    engine.context.device.destroy();engine.context.device.poll(wgpu::Maintain::Wait);
    let bridge=HostTensorBridge::new(crate::aux::ai_region::SourceEpoch{source_id:71,source_revision:9,source_analysis_revision:5})?;
    let result=engine.publish_raw_source(candidate,&bridge,|_|anyhow::bail!("guard must not run after lost device"));
    assert!(result.is_err());assert!(engine.context.check().is_err());
    assert_eq!(engine.raw_source_stamp()?,expected);assert_eq!(engine.source_size(),Some((1,1)));Ok(())
}
