use super::{io,support::*};
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::{composition::{shader_sources_with_arithmetic,Operation,TextureRef},NativeArithmetic}};
use std::fs;
use wgpu::util::DeviceExt;
#[test]
#[ignore="GPU: observe canonical HLF reconstruction operations"]
fn canonical_hlf_operations() {
    let ctx=GpuContext::new().unwrap();
    let source=shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float,NativeArithmetic::CanonicalSse41).unwrap().into_iter().find(|(n,_)|*n=="frequency").unwrap().1;
    let old="return mix(source,blended,coverage);";
    assert_eq!(source.matches(old).count(),1);
    for name in std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap().split(',') {
        let c=case(name);let size=c.epoch.source.extent;let plan=c.plan(31);
        let op=plan.composition().operations().iter().find_map(|o|match o{Operation::Compute(v) if v.module=="frequency" && v.entry=="reconstruct_byte"=>Some(v),_=>None}).unwrap();
        let dir=qa().join("gpu").join(name);let index=fs::read_to_string(dir.join("stages.tsv")).unwrap();
        let mut textures=Vec::new();
        for (binding, fmt) in [(12, wgpu::TextureFormat::Rgba8Uint), (5, wgpu::TextureFormat::Rgba8Uint), (6, wgpu::TextureFormat::Rgba16Float), (7, wgpu::TextureFormat::Rgba16Float)] {
            let id=op.textures.iter().find_map(|(b,r)|match r {TextureRef::Image(i) if *b==binding=>Some(*i),_=>None}).unwrap();
            let file=index.lines().skip(1).find_map(|l|{let v:Vec<_>=l.split('\t').collect();(v[0].parse::<usize>().unwrap()==id).then(||dir.join(v[3]))}).unwrap();
            let t=io::texture(&ctx.device,size.width,size.height,fmt);io::upload(&ctx,&t,&fs::read(file).unwrap());textures.push((binding, t));
        }
        let ub=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&op.uniform,usage:wgpu::BufferUsages::UNIFORM});
        for (field,expr) in [("low","low"),("base","base"),("amount","a"),("high","high"),("recon","recon"),("blended","blended"),("coverage","vec3f(coverage)"),("scaled","mix(source,blended,coverage)")] {
            let code=source.replace(old,&format!("textureStore(probe_out,xy,vec4f({expr},1.)); return source;"))+"\n@group(0) @binding(13) var probe_out:texture_storage_2d<rgba32float,write>;\n";
            let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some(field),source:wgpu::ShaderSource::Wgsl(code.into())});
            let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&module,entry_point:Some("reconstruct_byte"),compilation_options:Default::default(),cache:None});
            let output=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba32Float);let views:Vec<_>=textures.iter().map(|(b,t)|(*b, t.create_view(&Default::default()))).collect();let ov=output.create_view(&Default::default());
            let mut entries:Vec<_>=views.iter().map(|(b,v)|wgpu::BindGroupEntry{binding:*b,resource:wgpu::BindingResource::TextureView(v)}).collect();entries.extend([wgpu::BindGroupEntry{binding:13,resource:wgpu::BindingResource::TextureView(&ov)},wgpu::BindGroupEntry{binding:11,resource:ub.as_entire_binding()}]);
            let group=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});let mut encoder=ctx.device.create_command_encoder(&Default::default());{let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&group,&[]);p.dispatch_workgroups(size.width.div_ceil(8),size.height.div_ceil(8),1);}
            fs::write(dir.join(format!("hlf-{field}.operations.f32")),io::read(&ctx,encoder,&output)).unwrap();ctx.check().unwrap();
        }
    }
}
