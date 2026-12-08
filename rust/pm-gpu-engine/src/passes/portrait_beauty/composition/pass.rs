use super::{CompositionPlan,CompositionInputs,CompositionAllocation,stages::{Operation,TextureRef}};
use super::super::{NativeArithmetic,BeautyDispatch,correction::{CorrectionPass,CorrectionResources,CorrectionByteState},unification::{UnificationPass,UnificationByteState},moisture::{MoisturePass,MoistureParams,MoistureInputs,MoistureResources}};
use anyhow::{ensure,Result};
use std::collections::HashMap;
use wgpu::util::DeviceExt;
pub struct CompositionPass {
    pipelines:HashMap<(&'static str,&'static str),wgpu::ComputePipeline>,
    correction:CorrectionPass,unification:UnificationPass,moisture:MoisturePass,
    format:wgpu::TextureFormat,
    arithmetic:NativeArithmetic,
}
impl CompositionPass {
    pub fn new(device:&wgpu::Device)->Result<Self> {Self::with_output_format(device,wgpu::TextureFormat::Rgba32Float)}
    pub fn with_output_format(device:&wgpu::Device,format:wgpu::TextureFormat)->Result<Self> {
        Self::with_output_format_and_arithmetic(device,format,NativeArithmetic::HostFma)
    }
    pub fn with_output_format_and_arithmetic(device:&wgpu::Device,format:wgpu::TextureFormat,arithmetic:NativeArithmetic)->Result<Self> {
        let sources=super::shader_sources_with_arithmetic(format,arithmetic)?;let correction=CorrectionPass::with_arithmetic(device,arithmetic)?;let unification=UnificationPass::with_output_format_and_arithmetic(device,wgpu::TextureFormat::Rgba32Float,arithmetic)?;let moisture=MoisturePass::new(device)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);let mut pipelines=HashMap::new();
        for (name,source) in sources {
            let names:&[&str]=match name {"prepare"=>&["prepare"],"surface"=>&["triangular","skin_reference","skin_wide","finish_byte"],"glow"=>&["dominant_rows","dominant_finish","luma_horizontal","water_byte"],"texture"=>&["horizontal","finish_byte"],"frequency"=>&["decompose_h","decompose_v","surface_h","surface_v","reconstruct"],"clarity"=>&["finish_byte"],_=>&["finish"]};
            let module=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some(name),source:wgpu::ShaderSource::Wgsl(source.into())});
            for &entry in names {let pipeline=device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some(entry),layout:None,module:&module,entry_point:Some(entry),compilation_options:Default::default(),cache:None});pipelines.insert((name,entry),pipeline);}
        }
        if let Some(error)=pollster::block_on(device.pop_error_scope()) {anyhow::bail!("S3 composition pipeline validation: {error}");}
        Ok(Self {pipelines,correction,unification,moisture,format,arithmetic})
    }
    pub fn arithmetic(&self)->NativeArithmetic {self.arithmetic}
    pub fn output_format(&self)->wgpu::TextureFormat {self.format}
    /// Single graph boundary; every inner operation stays in native byte space.
    pub fn encode(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,plan:&CompositionPlan,inputs:&CompositionInputs<'_>,allocation:Option<&CompositionAllocation>)->Result<BeautyDispatch> {
        if plan.is_identity() {return Ok(BeautyDispatch::Bypassed);}
        self.validate(device,input,output,plan,inputs,allocation)?;
        let a=allocation.unwrap();let get=|id|a.image(plan,id);let [src,masks,_,_,fine,coarse,regional,wide]=plan.refs;
        for operation in &plan.operations {
            match operation {
                Operation::Compute(op)=> {
                    let pipeline=&self.pipelines[&(op.module,op.entry)];
                    let textures:Vec<_>=op.textures.iter().map(|(binding,r)|(*binding,match r {TextureRef::Original=>input,TextureRef::Output=>output,TextureRef::Mask=>inputs.beauty.face_mask.unwrap(),TextureRef::Fields=>inputs.beauty.source_fields.unwrap(),TextureRef::Occupancy=>inputs.inpaint.unwrap().occupancy,TextureRef::Image(i)|TextureRef::Write(i)=>get(*i)})).collect();
                    let views:Vec<_>=textures.iter().map(|(b,t)|(*b,t.create_view(&Default::default()))).collect();
                    let mut entries:Vec<_>=views.iter().map(|(b,v)|wgpu::BindGroupEntry {binding:*b,resource:wgpu::BindingResource::TextureView(v)}).collect();
                    let uniform=(!op.uniform.is_empty()).then(||device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some(op.entry),contents:&op.uniform,usage:wgpu::BufferUsages::UNIFORM}));
                    if let Some(u)=&uniform {entries.push(wgpu::BindGroupEntry {binding:op.uniform_binding,resource:u.as_entire_binding()});}
                    if op.table {entries.push(wgpu::BindGroupEntry {binding:14,resource:a.high_lut.as_ref().unwrap().as_entire_binding()});}
                    let bind=device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some(op.entry),layout:&pipeline.get_bind_group_layout(0),entries:&entries});
                    let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some(op.entry),timestamp_writes:None});pass.set_pipeline(pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(op.workgroups[0],op.workgroups[1],1);
                }
                Operation::Correction {output,scratch}=> {
                    let state=CorrectionByteState {source:get(src),masks:get(masks),fine:get(fine),coarse:get(coarse),key:inputs.key};
                    let resources=CorrectionResources {images:scratch.iter().map(|i|get(*i)).collect(),key:inputs.key};
                    self.correction.encode_byte(device,encoder,&state,inputs.key,get(*output),&super::correction_params(&plan.params),inputs.beauty.coverage,Some(&resources))?;
                }
                Operation::Unification {current,output,dominant}=> {
                    let state=UnificationByteState {water_rgb:get(*current),masks:get(masks),fine:get(fine),coarse:get(coarse),regional:get(regional),wide:get(wide),dominant:get(*dominant),key:inputs.statistics_key,geometry_revision:inputs.beauty.geometry_revision};
                    self.unification.encode_byte(device,encoder,&state,get(*output),&super::unification_params(&plan.params),&inputs.unification())?;
                }
                Operation::Moisture {current,output}=> {
                    let params=MoistureParams {face_amount:plan.params.moisturize[0].max(0.),body_amount:plan.params.moisturize[1].max(0.),reserved:[0.;2]};
                    self.moisture.encode_byte(device,encoder,get(*current),get(*output),&params,&MoistureInputs {beauty:inputs.beauty,source_precision:inputs.source_precision},&MoistureResources {buffers:a.buffers.iter().collect(),tables:a.moisture_table.as_ref().unwrap(),table_revision:1})?;
                }
            }
        }
        Ok(BeautyDispatch::Encoded {dispatches:plan.dispatch_count().try_into()?})
    }
    pub fn validate(&self,device:&wgpu::Device,input:&wgpu::Texture,output:&wgpu::Texture,plan:&CompositionPlan,inputs:&CompositionInputs<'_>,allocation:Option<&CompositionAllocation>)->Result<()> {
        if plan.is_identity() {return Ok(());}
        inputs.validate(device,plan.size,&plan.params)?;
        for t in [input,output] {super::resources::texture(device,t)?;}
        ensure!(input!=output && [input.width(),input.height()]==plan.size && [output.width(),output.height()]==plan.size && input.format()==inputs.source_precision.format() && output.format()==self.format && input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),"S3 composition typed boundary/alias/usage mismatch");
        let a=allocation.ok_or_else(||anyhow::anyhow!("S3 composition missing complete caller reservation"))?;a.key.require_key(inputs.key)?;
        ensure!(bytemuck::bytes_of(&a.params)==bytemuck::bytes_of(&plan.params) && a.textures.len()==plan.allocation_keys.len() && a.buffers.len()==plan.moisture.slots.len(),"S3 stale composition allocation plan");
        let required=super::CallerReservation::for_inputs(input,output,inputs,a.caller.staging_bytes)?;
        ensure!(a.caller.external_bytes>=required.external_bytes && a.covered_bytes()>=plan.reserved_bytes()+required.external_bytes+required.staging_bytes,"S3 caller external/staging reservation shortfall");
        let external=[input,output,inputs.beauty.face_mask.unwrap(),inputs.beauty.source_fields.unwrap(),inputs.inpaint.unwrap().occupancy];
        for (i,t) in a.textures.iter().enumerate() {super::resources::texture(device,t)?;let k=plan.allocation_keys[i];ensure!([t.width(),t.height()]==[k.width,k.height] && t.format()==k.format && !external.contains(&t) && !a.textures[..i].contains(t),"S3 physical texture allocation/alias mismatch");}
        Ok(())
    }
}
