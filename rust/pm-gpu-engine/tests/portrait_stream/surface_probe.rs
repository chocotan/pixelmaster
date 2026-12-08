use super::{io,support::*};
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::{composition::{shader_sources_with_arithmetic,Operation,TextureRef},NativeArithmetic}};
use std::fs;
use wgpu::util::DeviceExt;
#[test]
#[ignore="GPU: observe actual canonical HLF surface V float operations"]
fn canonical_hlf_surface_operations() {
    let ctx=GpuContext::new().unwrap();
    let mut source=shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float,NativeArithmetic::CanonicalSse41).unwrap().into_iter().find(|(n,_)|*n=="frequency").unwrap().1;
    let proposed=std::env::var_os("S3_CLOSURE_HLF_WEIGHT_PROPOSAL").is_some();
    if proposed {
        let old="weights[i]=fma(-distance,vec3f(coverage),vec3f(coverage));";
        assert_eq!(source.matches(old).count(),1);
        source=source.replace(old,"weights[i]=fma(vec3f(1.)-distance,vec3f(coverage),vec3f(0.));");
    }
    let start=source.find("fn surface_pixel(").unwrap();let end=start+source[start..].find("@compute").unwrap();
    let function=source[start..end].replace("fn surface_pixel(","fn observed_surface(").replace("->vec3u","->vec3f").replace("return vec3u(center);","return center;");
    let old="return byte(quotient+fma(-quotient,norm,sum)/norm);";assert_eq!(function.matches(old).count(),1);
    for name in std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap().split(',') {
        let c=case(name);let size=c.epoch.source.extent;let plan=c.plan(31);
        let op=plan.composition().operations().iter().find_map(|o|match o {Operation::Compute(v) if v.module=="frequency"&&v.entry=="surface_v"=>Some(v),_=>None}).unwrap();
        let dir=qa().join("gpu").join(name);let index=fs::read_to_string(dir.join("stages.tsv")).unwrap();
        let mut textures=Vec::new();
        for binding in [3,5] {
            let id=op.textures.iter().find_map(|(b,r)|match r {TextureRef::Image(i) if *b==binding=>Some(*i),_=>None}).unwrap();
            let file=index.lines().skip(1).find_map(|l|{let v:Vec<_>=l.split('\t').collect();(v[0].parse::<usize>().unwrap()==id).then(||dir.join(v[3]))}).unwrap();
            let t=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba8Uint);io::upload(&ctx,&t,&fs::read(file).unwrap());textures.push(t);
        }
        let ub=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&op.uniform,usage:wgpu::BufferUsages::UNIFORM});
        fs::write(dir.join("hlf-v-uniform.bin"),&op.uniform).unwrap();
        let mut fields=vec![("sum".to_owned(),"sum".to_owned()),("norm".into(),"norm".into()),("quotient".into(),"quotient".into()),("refined".into(),"quotient+fma(-quotient,norm,sum)/norm".into()),("cutoff".into(),"vec3f(cutoff)".into())];
        for i in 0..14 {fields.push((format!("weight-{i}"),format!("weights[{i}]")));fields.push((format!("value-{i}"),format!("values[{i}]")));}
        for (field,expr) in fields {
            let code=format!("{source}\n{}\n@group(0) @binding(12) var probe_out:texture_storage_2d<rgba32float,write>;\n@compute @workgroup_size(8,8) fn probe(@builtin(global_invocation_id) id:vec3u){{if any(id.xy>=p.size.xy){{return;}}textureStore(probe_out,vec2i(id.xy),vec4f(observed_surface(vec2i(id.xy),vec2i(0,1)),1.));}}",function.replace(old,&format!("return {expr};")));
            let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some(&field),source:wgpu::ShaderSource::Wgsl(code.into())});
            let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&module,entry_point:Some("probe"),compilation_options:Default::default(),cache:None});
            let output=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba32Float);let views:Vec<_>=textures.iter().map(|t|t.create_view(&Default::default())).collect();let ov=output.create_view(&Default::default());
            let entries=[wgpu::BindGroupEntry{binding:3,resource:wgpu::BindingResource::TextureView(&views[0])},wgpu::BindGroupEntry{binding:5,resource:wgpu::BindingResource::TextureView(&views[1])},wgpu::BindGroupEntry{binding:11,resource:ub.as_entire_binding()},wgpu::BindGroupEntry{binding:12,resource:wgpu::BindingResource::TextureView(&ov)}];
            let bind=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});let mut encoder=ctx.device.create_command_encoder(&Default::default());{let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&bind,&[]);p.dispatch_workgroups(size.width.div_ceil(8),size.height.div_ceil(8),1);}
            fs::write(dir.join(format!("hlf-v-{}{field}.f32",if proposed{"proposed-"}else{""})),io::read(&ctx,encoder,&output)).unwrap();ctx.check().unwrap();
        }
    }
}
