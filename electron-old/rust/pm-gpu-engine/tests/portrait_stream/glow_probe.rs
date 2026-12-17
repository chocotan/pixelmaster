use super::{io,support::*};
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::{composition::{shader_sources_with_arithmetic,Operation,TextureRef},NativeArithmetic}};
use std::fs;
use wgpu::util::DeviceExt;
#[test]
#[ignore="GPU: observe exact water operation boundaries without Native feedback"]
fn canonical_water_operations() {
    let ctx=GpuContext::new().unwrap();
    let mut source=shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float,NativeArithmetic::CanonicalSse41).unwrap().into_iter().find(|(n,_)|*n=="glow").unwrap().1;
    let old="return quant(fma(lit,vec3f(mask_byte),base*(1.-skin))*(1./255.));";
    assert_eq!(source.matches(old).count(),1);
    let dominant_proposal=std::env::var_os("S3_CLOSURE_DOMINANT_PROPOSAL").is_some();
    let proposed=std::env::var_os("S3_CLOSURE_WATER_PROPOSAL").is_some();
    let scaled=if proposed {"fma(vec3f(1.),fma(lit,vec3f(mask_byte),vec3f(0.)),fma(base,vec3f(1.-skin),vec3f(0.)))*(1./255.)"} else {"fma(lit,vec3f(mask_byte),base*(1.-skin))*(1./255.)"};
    if proposed {source=source.replace(old,&format!("return quant({scaled});"));}
    let ret=if proposed {format!("return quant({scaled});")}else{old.to_owned()};
    for name in std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap().split(',') {
        let c=case(name);let size=c.epoch.source.extent;let plan=c.plan(31);
        let op=plan.composition().operations().iter().find_map(|o|match o {Operation::Compute(v) if v.module=="glow"&&v.entry=="water_byte"=>Some(v),_=>None}).unwrap();
        let dir=qa().join("gpu").join(name);let index=fs::read_to_string(dir.join("stages.tsv")).unwrap();
        let bindings=[0,1,2,3,4,6];let mut textures=Vec::new();
        for binding in bindings {
            let id=op.textures.iter().find_map(|(b,r)|match r {TextureRef::Image(i) if *b==binding=>Some(*i),_=>None}).unwrap();
            let file=index.lines().skip(1).find_map(|l|{let v:Vec<_>=l.split('\t').collect();(v[0].parse::<usize>().unwrap()==id).then(||dir.join(v[3]))}).unwrap();
            let image=&plan.composition().images[id];let t=io::texture(&ctx.device,image.key.width,image.key.height,image.key.format);
            let bytes=fs::read(if binding==6&&dominant_proposal {dir.join("dominant-sse41-global.f32")}else{file}).unwrap();
            io::upload(&ctx,&t,&bytes);textures.push(t);
        }
        let ub=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&op.uniform,usage:wgpu::BufferUsages::UNIFORM});
        fs::write(dir.join("water-uniform.bin"),&op.uniform).unwrap();
        let scaled_expr=format!("({scaled})*255.");
        for (field,expr) in [("cy","vec3f(cy)"),("fine","vec3f(fine)"),("fy_sum","vec3f(fy_sum)"),("fy_norm","vec3f(fy_norm)"),("env","vec3f(env)"),("broad","vec3f(broad)"),("spec","vec3f(spec)"),("micro","vec3f(micro)"),("total","vec3f(total)"),("ratio","vec3f(ratio)"),("pearl_part","vec3f(pearl_part)"),("lit","lit"),("scaled",scaled_expr.as_str())] {
            let mut observed=source.replace(&ret,&format!("return {expr};"));
            if field=="scaled" {observed=observed.replace("if p.controls.x<=0.||skin<=0. {return cur;}","if p.controls.x<=0.||skin<=0. {return cur*255.;}");}
            let code=observed+"\n@group(0) @binding(15) var probe_out:texture_storage_2d<rgba32float,write>;\n@compute @workgroup_size(8,8) fn probe(@builtin(global_invocation_id) id:vec3u){if any(id.xy>=p.size.xy){return;}let xy=vec2i(id.xy);let m=textureLoad(masks,xy,0).rg;let cur=vec3f(textureLoad(current_rgb,xy,0).rgb)*(1./255.);textureStore(probe_out,xy,vec4f(water(xy,cur,m),1.));}";
            let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some(field),source:wgpu::ShaderSource::Wgsl(code.into())});let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&module,entry_point:Some("probe"),compilation_options:Default::default(),cache:None});
            let output=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba32Float);let views:Vec<_>=textures.iter().map(|t|t.create_view(&Default::default())).collect();let ov=output.create_view(&Default::default());
            let mut entries:Vec<_>=views.iter().zip(bindings).map(|(v,b)|wgpu::BindGroupEntry{binding:b,resource:wgpu::BindingResource::TextureView(v)}).collect();entries.extend([wgpu::BindGroupEntry{binding:12,resource:ub.as_entire_binding()},wgpu::BindGroupEntry{binding:15,resource:wgpu::BindingResource::TextureView(&ov)}]);
            let bind=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});let mut encoder=ctx.device.create_command_encoder(&Default::default());{let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&bind,&[]);p.dispatch_workgroups(size.width.div_ceil(8),size.height.div_ceil(8),1);}
            fs::write(dir.join(format!("water-v2-{}{}{field}.f32",if dominant_proposal{"dominant-"}else{""},if proposed{"proposed-"}else{""})),io::read(&ctx,encoder,&output)).unwrap();ctx.check().unwrap();
        }
    }
}
