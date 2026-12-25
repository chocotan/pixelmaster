//! Comparison-only F32 probe of the public production WGSL before its byte store.
use super::super::support::*;
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::composition::*};
use std::{fs,path::Path};
use wgpu::util::DeviceExt;
pub fn capture(ctx:&GpuContext,plan:&CompositionPlan,inputs:&CompositionInputs<'_>,a:&CompositionAllocation,dir:&Path) {
    let row=fs::read_to_string(dir.parent().unwrap().join("cases.tsv")).unwrap().lines().find(|line|line.split_whitespace().next()==dir.file_name().and_then(|v|v.to_str())).unwrap().to_owned();
    let p:Vec<f32>=row.split_whitespace().skip(6).map(|v|v.parse().unwrap()).collect();let size=plan.size;
    let index=|name|plan.images.iter().position(|i|i.name==name).unwrap();
    let current=plan.stages.iter().find(|s|s.name=="deoil_unification").unwrap().reads[0];
    let ids=[current,index("native masks"),index("original fine"),index("original coarse"),index("original regional"),index("original wide"),index("global dominant")];
    let mut source=include_str!("../../src/shaders/s3_unification.wgsl").to_owned();
    source.push_str("\n@compute @workgroup_size(8,8) fn probe_float(@builtin(global_invocation_id) id:vec3u) {if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);var value=unified(xy,body_delta(xy))*255.;if p.bank.z==1u {let cur=vec3f(textureLoad(current_rgb,xy,0).rgb)*(1./255.);value=deoil(cur,xy,f32(textureLoad(masks,xy,0).r)*(1./255.));}if p.bank.z==2u {value=body_delta(xy);}textureStore(linear_out,xy,vec4f(value,0.));}\n");
    let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("comparison-only unification F32 probe"),source:wgpu::ShaderSource::Wgsl(source.into())});
    let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:None,layout:None,module:&module,entry_point:Some("probe_float"),compilation_options:Default::default(),cache:None});
    let output=texture(&ctx.device,size[0],size[1],wgpu::TextureFormat::Rgba32Float);
    let mut views:Vec<_>=ids.iter().map(|id|a.image(plan,*id).create_view(&Default::default())).collect();views.push(inputs.beauty.source_fields.unwrap().create_view(&Default::default()));
    let outview=output.create_view(&Default::default());let sem=inputs.semantics.as_ref().unwrap();
    for (stage,name) in [(0,"round_input"),(1,"du_do"),(2,"body_delta")] {
        let mut u=bytemuck::cast_slice(&[size[0],size[1],0,0]).to_vec();u.extend_from_slice(bytemuck::cast_slice(&[p[16]/100.,p[17]/100.,0.,p[14]/100.]));u.extend_from_slice(bytemuck::cast_slice(inputs.statistics.unwrap().body_deltas()));u.extend_from_slice(bytemuck::cast_slice(&[sem.extent[0],sem.extent[1],stage,0]));
        assert_eq!(u.len(),128);let uniform=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:None,contents:&u,usage:wgpu::BufferUsages::UNIFORM});
        let mut entries:Vec<_>=views.iter().enumerate().map(|(i,v)|wgpu::BindGroupEntry {binding:i as u32,resource:wgpu::BindingResource::TextureView(v)}).collect();entries.extend([wgpu::BindGroupEntry {binding:8,resource:sem.buffer.as_entire_binding()},wgpu::BindGroupEntry {binding:9,resource:uniform.as_entire_binding()},wgpu::BindGroupEntry {binding:12,resource:wgpu::BindingResource::TextureView(&outview)}]);
        let bind=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});let mut e=ctx.device.create_command_encoder(&Default::default());{let mut p=e.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&bind,&[]);p.dispatch_workgroups(size[0].div_ceil(8),size[1].div_ceil(8),1);}
        fs::write(dir.join(format!("{name}.gpu.f32")),read(ctx,e,&output)).unwrap();
    }
}
