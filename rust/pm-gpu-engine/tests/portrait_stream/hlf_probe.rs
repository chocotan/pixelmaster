use super::{io,support::*};
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::{composition::{shader_sources_with_arithmetic,Operation,TextureRef},NativeArithmetic}};
use std::fs;
use wgpu::util::DeviceExt;
#[test]
#[ignore="GPU: observe canonical HLF reconstruction operations"]
fn canonical_hlf_operations() {
    let ctx=GpuContext::new().unwrap();
    let source=shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float,NativeArithmetic::CanonicalSse41).unwrap().into_iter().find(|(n,_)|*n=="frequency").unwrap().1;
    let old="textureStore(byte_out,xy,vec4u(byte(mix(source,blended,coverage)),0u));";
    assert_eq!(source.matches(old).count(),1);
    for name in std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap().split(',') {
        let c=case(name);let size=c.epoch.source.extent;let plan=c.plan(31);
        let op=plan.composition().operations().iter().find_map(|o|match o{Operation::Compute(v) if v.module=="frequency" && v.entry=="reconstruct"=>Some(v),_=>None}).unwrap();
        let dir=qa().join("gpu").join(name);let index=fs::read_to_string(dir.join("stages.tsv")).unwrap();
        let mut textures=Vec::new();
        for binding in [4,5,6,7] {
            let id=op.textures.iter().find_map(|(b,r)|match r {TextureRef::Image(i) if *b==binding=>Some(*i),_=>None}).unwrap();
            let file=index.lines().skip(1).find_map(|l|{let v:Vec<_>=l.split('\t').collect();(v[0].parse::<usize>().unwrap()==id).then(||dir.join(v[3]))}).unwrap();
            let t=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba8Uint);io::upload(&ctx,&t,&fs::read(file).unwrap());textures.push(t);
        }
        let ub=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&op.uniform,usage:wgpu::BufferUsages::UNIFORM});
        for (field,expr) in [("source","source"),("low","low"),("base","base"),("amount","a"),("high","high"),("recon","recon"),("blended","blended"),("coverage","vec3f(coverage)"),("scaled","mix(source,blended,coverage)"),("proposed_scaled","fma(vec3f(1.),fma(fma(recon-source,vec3f(a.x),vec3f(0.)),vec3f(coverage),vec3f(0.)),source)"),("proposed_recon_scaled","fma(vec3f(1.),fma(fma(clamp(fma(vec3f(1.),fma(2.*(high-128.),vec3f(gain),vec3f(0.)),low),vec3f(0.),vec3f(255.))-source,vec3f(a.x),vec3f(0.)),vec3f(coverage),vec3f(0.)),source)")] {
            let code=source.replace(old,&format!("textureStore(probe_out,xy,vec4f({expr},1.));"))+"\n@group(0) @binding(12) var probe_out:texture_storage_2d<rgba32float,write>;\n";
            let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some(field),source:wgpu::ShaderSource::Wgsl(code.into())});
            let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&module,entry_point:Some("reconstruct"),compilation_options:Default::default(),cache:None});
            let output=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba32Float);let views:Vec<_>=textures.iter().map(|t|t.create_view(&Default::default())).collect();let ov=output.create_view(&Default::default());
            let mut entries:Vec<_>=views.iter().enumerate().map(|(i,v)|wgpu::BindGroupEntry{binding:i as u32+4,resource:wgpu::BindingResource::TextureView(v)}).collect();entries.extend([wgpu::BindGroupEntry{binding:12,resource:wgpu::BindingResource::TextureView(&ov)},wgpu::BindGroupEntry{binding:11,resource:ub.as_entire_binding()}]);
            let group=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});let mut encoder=ctx.device.create_command_encoder(&Default::default());{let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&group,&[]);p.dispatch_workgroups(size.width.div_ceil(8),size.height.div_ceil(8),1);}
            fs::write(dir.join(format!("hlf-{field}.operations.f32")),io::read(&ctx,encoder,&output)).unwrap();ctx.check().unwrap();
        }
    }
}
