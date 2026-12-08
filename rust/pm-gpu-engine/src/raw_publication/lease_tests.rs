use super::*;
use crate::aux::raw_denoise::{image::ModelIdentity,job::ModelRuntimeMemory};
use pm_render_contract::{AiTransaction,AiTransform,BayerMetadata,MappingDescriptor,MappingRole,TensorModel};
fn plan(source:u64,revision:u64,runtime:ModelRuntimeMemory)->Result<RawImagePlan> {
    let raw=MappingDescriptor::tight(MappingRole::Sidecar,ElementType::U16,4,4,1,source,revision)?;
    RawImagePlan::new(ImageEpoch{raw,metadata:BayerMetadata{cfa_channels:[[0,1],[3,2]],red_offset:[0,0],black:0,channel_black:[0;4],
        black_pattern_width:0,black_pattern_height:0,black_pattern:vec![],white_level:4095,daylight_wb:[1.;4],
        rgb_cam:[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]],orientation:0,crop:[0,0,4,4]},
        model:ModelIdentity{session:101,weights_sha256:[3;32]},transaction:AiTransaction{model:TensorModel::RawNindBayer,request_id:1,
            source_id:source,source_revision:revision,source_analysis_revision:5,tensor_revision:7,ai_revision:11,auxiliary_revision:13,
            transform:AiTransform{identity:1,output_width:4,output_height:4,source_from_output:[1.,0.,0.,0.,1.,0.]}}},
        4,16*1024*1024,runtime)
}
#[test]
#[ignore="actual engine ONE pool and source/session lease drop order"]
fn shared_runtime_across_sources_retains_one_charge_until_last_owner()->Result<()> {
    let engine=WgpuRenderEngine::new()?;let host=RawHostBudget::new(1024);
    let p=plan(71,9,ModelRuntimeMemory{host_bytes:400,gpu_bytes:0})?;
    let q=plan(72,10,ModelRuntimeMemory{host_bytes:400,gpu_bytes:0})?;
    let unrelated=engine.inner.lock().unwrap().pool.reserve_external(64*1024*1024)?;
    let runtime=engine.reserve_raw_runtime(&p,&host)?;assert_eq!(host.used_bytes(),400);
    let a=engine.reserve_raw_for_runtime(&p,&host,runtime.clone())?;
    let b=engine.reserve_raw_for_runtime(&q,&host,runtime.clone())?;
    assert_eq!(host.used_bytes(),464);assert!(Arc::ptr_eq(a.session(),b.session()));
    a.check(&p)?;b.check(&q)?;assert!(a.check(&q).is_err());
    let old_reader_owner=a.clone();drop(a);drop(runtime);assert_eq!(host.used_bytes(),464);
    let old_session=b.session().clone();drop(b);assert_eq!(host.used_bytes(),432);
    drop(old_reader_owner);assert_eq!(host.used_bytes(),400);
    engine.trim_vram(true)?;assert_eq!(engine.resident_gpu_bytes()?,64*1024*1024);
    drop(old_session);assert_eq!(host.used_bytes(),0);
    drop(unrelated);assert_eq!(engine.resident_gpu_bytes()?,0);Ok(())
}
#[test]
#[ignore="actual GPU typed DCP LUT larger than 8 MiB shares the engine pool"]
fn large_dcp_payload_uses_typed_storage_and_releases_its_real_one_pool_charge()->Result<()> {
    use wgpu::util::DeviceExt;
    let engine=WgpuRenderEngine::new()?;let host=RawHostBudget::new(128*1024*1024);
    let profile=dcp::PreparedDcp::from_components(dcp::DcpKey{profile_sha256:[1;32],prepared_revision:1,
        source:(71,9),crop:[0,0,1,1],wb_kelvin_bits:5500f32.to_bits(),wb_tint_bits:0f32.to_bits(),profile_amount_bits:100f32.to_bits()},
        [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],
        Some(dcp::DcpTable{dimensions:[128,128,64],srgb_value:true,data:vec![[0.,1.,1.];128*128*64]}),None,None,1.,true)?;
    assert!(profile.payload_bytes()>8*1024*1024);assert_eq!(profile.uniform_bytes().len(),160);
    let host_charge=host.reserve(profile.host_bytes())?;
    let bytes=profile.gpu_bytes()+32;
    let charge=engine.inner.lock().unwrap().pool.reserve_external(bytes)?;
    engine.context.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pass=dcp::DcpPass::new(&engine.context.device,&engine.context.queue,profile)?;
    let pixels=engine.context.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:Some("large DCP storage QA"),
        contents:bytemuck::cast_slice(&[0.2f32,0.4,0.6,0.375]),usage:wgpu::BufferUsages::STORAGE});
    pass.apply(&engine.context.device,&engine.context.queue,&pixels,1)?;
    engine.context.device.poll(wgpu::Maintain::Wait);
    assert!(pollster::block_on(engine.context.device.pop_error_scope()).is_none());engine.context.check()?;
    assert_eq!(engine.resident_gpu_bytes()?,bytes);
    drop(pass);drop(pixels);drop(charge);drop(host_charge);
    assert_eq!(engine.resident_gpu_bytes()?,0);assert_eq!(host.used_bytes(),0);Ok(())
}
#[test]
#[ignore="actual GPU runtime rejection before any charge or work"]
fn runtime_guard_rejects_uuid_overbudget_and_foreign_host_model_without_leaks()->Result<()> {
    let engine=WgpuRenderEngine::new()?;let host=RawHostBudget::new(1024);
    for gpu_bytes in [1,384*1024*1024+1] {
        let p=plan(71,9,ModelRuntimeMemory{host_bytes:400,gpu_bytes})?;
        let error=engine.reserve_raw_runtime(&p,&host).err().context("nonzero GPU runtime unexpectedly accepted")?;
        assert!(error.to_string().contains(if gpu_bytes==1{"UUID"}else{"384 MiB"}));
        assert_eq!(host.used_bytes(),0);assert_eq!(engine.resident_gpu_bytes()?,0);
    }
    let p=plan(71,9,ModelRuntimeMemory{host_bytes:400,gpu_bytes:0})?;
    let runtime=engine.reserve_raw_runtime(&p,&host)?;
    assert!(engine.reserve_raw_for_runtime(&p,&RawHostBudget::new(1024),runtime.clone()).is_err());
    let mut epoch=plan(72,9,ModelRuntimeMemory{host_bytes:400,gpu_bytes:0})?.epoch().clone();epoch.model.session+=1;
    let other=RawImagePlan::new(epoch.clone(),4,16*1024*1024,runtime.memory())?;
    assert!(engine.reserve_raw_for_runtime(&other,&host,runtime.clone()).is_err());
    epoch.model=p.epoch().model;epoch.model.weights_sha256=[7;32];
    let other=RawImagePlan::new(epoch,4,16*1024*1024,runtime.memory())?;
    assert!(engine.reserve_raw_for_runtime(&other,&host,runtime.clone()).is_err());
    let exhaustion=host.reserve(624)?;assert!(engine.reserve_raw_for_runtime(&p,&host,runtime.clone()).is_err());
    assert_eq!(host.used_bytes(),1024);drop(exhaustion);drop(runtime);assert_eq!(host.used_bytes(),0);Ok(())
}
