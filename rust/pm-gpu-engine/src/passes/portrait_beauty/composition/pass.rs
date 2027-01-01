use super::{CompositionPlan,CompositionInputs,CompositionAllocation,stages::{Operation,TextureRef}};
use super::super::{NativeArithmetic,BeautyDispatch,correction::{CorrectionPass,CorrectionResources,CorrectionByteState},unification::{UnificationPass,UnificationByteState},moisture::{MoisturePass,MoistureParams,MoistureInputs,MoistureResources}};
use anyhow::{ensure,Result};
use std::collections::HashMap;
use wgpu::util::DeviceExt;
pub struct CompositionPass {
    pipelines:HashMap<(&'static str,&'static str),wgpu::ComputePipeline>,
    correction:CorrectionPass,unification:UnificationPass,moisture:MoisturePass,
    format:wgpu::TextureFormat,
    empty_semantic_bank:wgpu::Buffer,
    hlf_lut:wgpu::Buffer,
    moisture_table:wgpu::Buffer,
    arithmetic:NativeArithmetic,
}
impl CompositionPass {
    pub fn immutable_asset_bytes()->u64 {4+super::super::moisture::table_bytes().len() as u64+super::super::hlf_math::LUT_BYTES}
    pub fn new(device:&wgpu::Device)->Result<Self> {Self::with_output_format(device,wgpu::TextureFormat::Rgba32Float)}
    pub fn with_output_format(device:&wgpu::Device,format:wgpu::TextureFormat)->Result<Self> {
        Self::with_output_format_and_arithmetic(device,format,NativeArithmetic::HostFma)
    }
    pub fn with_output_format_and_arithmetic(device:&wgpu::Device,format:wgpu::TextureFormat,arithmetic:NativeArithmetic)->Result<Self> {
        Self::with_output_format_and_arithmetic_cached(device,format,arithmetic,None)
    }
    pub fn with_output_format_and_arithmetic_cached(device:&wgpu::Device,format:wgpu::TextureFormat,arithmetic:NativeArithmetic,cache:Option<&wgpu::PipelineCache>)->Result<Self> {
        let sources=super::shader_sources_with_arithmetic(format,arithmetic)?;let correction=CorrectionPass::with_arithmetic_cached(device,arithmetic,cache)?;let unification=UnificationPass::with_output_format_and_arithmetic_cached(device,wgpu::TextureFormat::Rgba32Float,arithmetic,cache)?;let moisture=MoisturePass::new_cached(device,cache)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);let mut pipelines=HashMap::new();
        for (name,source) in sources {
            let names:&[&str]=match name {"prepare"=>&["prepare"],"surface"=>&["triangular","skin_reference","skin_wide","finish_byte"],"glow"=>&["dominant_rows","dominant_finish"],"skin_texture"=>super::skin_texture::ENTRIES,"frequency"=>super::hlf::ENTRIES,_=>&["finish"]};
            let module=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some(name),source:wgpu::ShaderSource::Wgsl(source.into())});
            for &entry in names {let pipeline=device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some(entry),layout:None,module:&module,entry_point:Some(entry),compilation_options:Default::default(),cache});pipelines.insert((name,entry),pipeline);}
        }
        if let Some(error)=pollster::block_on(device.pop_error_scope()) {anyhow::bail!("S3 composition pipeline validation: {error}");}
        let empty_semantic_bank=device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 fallback empty semantic bank"),contents:&[0u8;4],usage:wgpu::BufferUsages::STORAGE});
        let moisture_table=device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 resident moisture tables"),contents:&super::super::moisture::table_bytes(),usage:wgpu::BufferUsages::STORAGE});
        let hlf_lut=device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 exact HLF natural cubic LOW8 LUT"),contents:bytemuck::cast_slice(super::super::hlf_math::packed_brightness_lut()),usage:wgpu::BufferUsages::STORAGE});
        Ok(Self {pipelines,correction,unification,moisture,format,arithmetic,empty_semantic_bank,hlf_lut,moisture_table})
    }
    pub fn arithmetic(&self)->NativeArithmetic {self.arithmetic}
    pub fn output_format(&self)->wgpu::TextureFormat {self.format}
    /// Single graph boundary; every inner operation stays in native byte space.
    pub fn encode(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,plan:&CompositionPlan,inputs:&CompositionInputs<'_>,allocation:Option<&CompositionAllocation>)->Result<BeautyDispatch<u32>> {
        self.encode_cached(device,encoder,input,output,plan,inputs,allocation,None,false)
    }
    /// Reference images are graph-owned and independent of beauty/makeup controls.
    pub fn encode_cached(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,plan:&CompositionPlan,inputs:&CompositionInputs<'_>,allocation:Option<&CompositionAllocation>,references:Option<&[wgpu::Texture;8]>,references_ready:bool)->Result<BeautyDispatch<u32>> {
        if plan.is_identity() {return Ok(BeautyDispatch::Bypassed);}
        self.validate(device,input,output,plan,inputs,allocation)?;
        let a=allocation.unwrap();let [src,masks,_,_,fine,coarse,regional,wide]=plan.refs;
        let reference_ids=[src,masks,fine,coarse,regional,wide];
        let get=|id|references.and_then(|textures|reference_ids.iter().position(|i|*i==id).map(|index|&textures[index])).unwrap_or_else(||a.image(plan,id));
        // Views represent the same live allocation; they are not a content cache.
        let planes=plan.skin_planes.iter().map(|plane|super::skin_texture::upload(device,encoder,plane)).collect::<Result<Vec<_>>>()?;
        let skin_window=(!planes.is_empty()).then(||device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label:Some("S3 full skin window"),contents:&[0;32],usage:wgpu::BufferUsages::UNIFORM,
        }));
        let mut texture_views:Vec<(&wgpu::Texture,wgpu::TextureView)>=Vec::new();
        for texture in a.textures.iter().chain(&planes).chain([input,output,inputs.beauty.face_mask.unwrap(),inputs.beauty.source_fields.unwrap(),inputs.inpaint.unwrap().occupancy]).chain(inputs.hlf_mask).chain(references.into_iter().flatten()) {
            if !texture_views.iter().any(|(existing,_)|*existing==texture) {texture_views.push((texture,texture.create_view(&Default::default())));}
        }
        let mut skipped=0;
        let mut reference_dispatches=0;
        let mut features_ready=references_ready;
        for operation in &plan.operations {
            let reference_operation=matches!(operation,Operation::Compute(op) if op.module=="prepare" || (op.module=="surface" && matches!(op.entry,"triangular"|"skin_reference"|"skin_wide")));
            if !reference_operation && !features_ready {
                if let Some(references)=references {
                    let state=CorrectionByteState {source:get(src),masks:get(masks),fine:get(fine),coarse:get(coarse),key:inputs.key};
                    self.correction.encode_reference_features(device,encoder,&state,[&references[6],&references[7]])?;
                    reference_dispatches=2;features_ready=true;
                }
            }
            if references_ready && reference_operation {skipped+=1;continue;}
            match operation {
                Operation::Compute(op)=> {
                    let pipeline=&self.pipelines[&(op.module,op.entry)];
                    let textures:Vec<_>=op.textures.iter().map(|(binding,r)|(*binding,match r {TextureRef::Skin(i)=>&planes[*i],TextureRef::Original=>input,TextureRef::Output=>output,TextureRef::Mask=>inputs.beauty.face_mask.unwrap(),TextureRef::HlfMask=>inputs.hlf_mask.unwrap(),TextureRef::Fields=>inputs.beauty.source_fields.unwrap(),TextureRef::Occupancy=>inputs.inpaint.unwrap().occupancy,TextureRef::Image(i)|TextureRef::Write(i)=>get(*i)})).collect();
                    let views:Vec<_>=textures.iter().map(|(b,t)|(*b,&texture_views.iter().find(|(existing,_)|*existing==*t).unwrap().1)).collect();
                    let mut entries:Vec<_>=views.iter().map(|(b,v)|wgpu::BindGroupEntry {binding:*b,resource:wgpu::BindingResource::TextureView(v)}).collect();
                    if op.module=="skin_texture" {
                        entries.push(wgpu::BindGroupEntry {binding:12,resource:skin_window.as_ref().unwrap().as_entire_binding()});
                    }
                    let is_surface_finish=op.module=="surface" && op.entry=="finish_byte";
                    let mut uniform_bytes;
                    let uniform_slice=if is_surface_finish {
                        uniform_bytes=op.uniform.clone();
                        if let Some(sem)=inputs.semantics {
                            uniform_bytes[48..64].copy_from_slice(bytemuck::cast_slice(&[sem.extent[0],sem.extent[1],1u32,inputs.statistics.map_or(0,|s|s.semantic_slots())]));
                        }
                        uniform_bytes.as_slice()
                    } else {
                        op.uniform.as_slice()
                    };
                    let uniform=(!uniform_slice.is_empty()).then(||device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some(op.entry),contents:uniform_slice,usage:wgpu::BufferUsages::UNIFORM}));
                    if let Some(u)=&uniform {entries.push(wgpu::BindGroupEntry {binding:op.uniform_binding,resource:u.as_entire_binding()});}
                    let data=(!op.data.is_empty()).then(||device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("HLF exact resize axes"),contents:&op.data,usage:wgpu::BufferUsages::STORAGE}));
                    if let Some(data)=&data {entries.push(wgpu::BindGroupEntry {binding:13,resource:data.as_entire_binding()});}
                    if is_surface_finish {
                        let bank=inputs.semantics.map_or(&self.empty_semantic_bank,|s|s.buffer);
                        entries.push(wgpu::BindGroupEntry {binding:14,resource:bank.as_entire_binding()});
                    } else if op.table {
                        entries.push(wgpu::BindGroupEntry {binding:14,resource:self.hlf_lut.as_entire_binding()});
                    }
                    let bind=device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some(op.entry),layout:&pipeline.get_bind_group_layout(0),entries:&entries});
                    let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some(op.entry),timestamp_writes:None});pass.set_pipeline(pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(op.workgroups[0],op.workgroups[1],1);
                }
                Operation::Correction {output,scratch}=> {
                    let state=CorrectionByteState {source:get(src),masks:get(masks),fine:get(fine),coarse:get(coarse),key:inputs.key};
                    let resources=CorrectionResources {images:scratch.iter().map(|i|get(*i)).collect(),key:inputs.key};
                    let params=super::correction_params(&plan.params);
                    let features=references.map(|r|[&r[6],&r[7]]);
                    self.correction.encode_byte_cached(device,encoder,&state,inputs.key,get(*output),&params,inputs.beauty.coverage,Some(&resources),features)?;
                    if features.is_some() {skipped+=usize::from(params.degrees[0]>0.)+usize::from(params.degrees[1]>0.);}
                }
                Operation::Unification {current,output,dominant}=> {
                    let state=UnificationByteState {water_rgb:get(*current),masks:get(masks),fine:get(fine),coarse:get(coarse),regional:get(regional),wide:get(wide),dominant:get(*dominant),key:inputs.statistics_key,geometry_revision:inputs.beauty.geometry_revision};
                    let planes=plan.unification_guard_planes();
                    let guard=inputs.hlf_mask.filter(|_| planes > 0).map(|g| (g, planes));
                    self.unification.encode_byte_with_guard(device,encoder,&state,get(*output),&super::unification_params(&plan.params),&inputs.unification(),guard)?;
                }
                Operation::Moisture {current,output}=> {
                    let params=MoistureParams {face_amount:plan.params.moisturize[0].max(0.),body_amount:plan.params.moisturize[1].max(0.),reserved:[0.;2]};
                    let guard = inputs.hlf_mask.filter(|_| plan.uses_moisture_guard());
                    self.moisture.encode_byte_with_guard(device,encoder,get(*current),get(*output),&params,&MoistureInputs {beauty:inputs.beauty,source_precision:inputs.source_precision},&MoistureResources {buffers:a.buffers.iter().collect(),tables:&self.moisture_table,table_revision:1},plan.canvas,guard,&plan.moisture)?;
                }
            }
        }
        Ok(BeautyDispatch::Encoded {dispatches:(plan.dispatch_count()-skipped+reference_dispatches).try_into()?})
    }
    pub fn validate(&self,device:&wgpu::Device,input:&wgpu::Texture,output:&wgpu::Texture,plan:&CompositionPlan,inputs:&CompositionInputs<'_>,allocation:Option<&CompositionAllocation>)->Result<()> {
        if plan.is_identity() {return Ok(());}
        inputs.validate(device,plan.size,&plan.params)?;
        ensure!(!plan.uses_hlf_mask() || inputs.hlf_mask.is_some(),"S3 per-face ROI HLF requires an uploaded face HLF mask");
        for t in [input,output] {super::resources::texture(device,t)?;}
        ensure!(input!=output && [input.width(),input.height()]==plan.size && [output.width(),output.height()]==plan.size && input.format()==inputs.source_precision.format() && output.format()==self.format && input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),"S3 composition typed boundary/alias/usage mismatch");
        let a=allocation.ok_or_else(||anyhow::anyhow!("S3 composition missing complete caller reservation"))?;a.key.require_key(inputs.key)?;
        ensure!(bytemuck::bytes_of(&a.params)==bytemuck::bytes_of(&plan.params) && a.textures.len()==plan.allocation_keys.len() && a.buffers.len()==plan.moisture.slots.len(),"S3 stale composition allocation plan");
        let required=super::CallerReservation::for_inputs(input,output,inputs,a.caller.staging_bytes)?;
        ensure!(a.caller.external_bytes>=required.external_bytes && a.covered_bytes()>=plan.reserved_bytes()+required.external_bytes+required.staging_bytes,"S3 caller external/staging reservation shortfall");
        let mut external=vec![input,output,inputs.beauty.face_mask.unwrap(),inputs.beauty.source_fields.unwrap(),inputs.inpaint.unwrap().occupancy];
        if let Some(hlf)=inputs.hlf_mask {external.push(hlf);}
        for (i,t) in a.textures.iter().enumerate() {super::resources::texture(device,t)?;let k=plan.allocation_keys[i];ensure!([t.width(),t.height()]==[k.width,k.height] && t.format()==k.format && !external.contains(&t) && !a.textures[..i].contains(t),"S3 physical texture allocation/alias mismatch");}
        Ok(())
    }
}
