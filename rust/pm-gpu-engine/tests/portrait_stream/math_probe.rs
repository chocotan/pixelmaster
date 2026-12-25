use super::{io,support::*};
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::{composition::{shader_sources_with_arithmetic,Operation},NativeArithmetic,surface_lut::high_frequency_codes}};
use std::fs;
use wgpu::util::DeviceExt;
#[test]
#[ignore="GPU: observe canonical surface float operation boundaries"]
fn canonical_surface_operations() {
    let ctx=GpuContext::new().unwrap();
    let mut source=shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float,NativeArithmetic::CanonicalSse41).unwrap().into_iter().find(|(n,_)|*n=="surface").unwrap().1.replace("rgba16float","rgba32float");
    let variant=std::env::var_os("S3_CLOSURE_SURFACE_PROPOSAL").is_some();
    if variant {
        for (old,new) in [
            ("let coarse_coefficient=fma(-wf,0x1.1ab45p-9f,1./255.);","let coarse_coefficient=fma(1.,fma(-wf,0x1.1ab45p-9f,0.),1./255.);"),
            ("let environment=fma(round(wide*255.),vec3f(0x1.9b34dp-10f),round(regional*255.)*0x1.34679cp-9f);","let environment=fma(vec3f(1.),fma(round(wide*255.),vec3f(0x1.9b34dp-10f),vec3f(0.)),fma(round(regional*255.),vec3f(0x1.34679cp-9f),vec3f(0.)));"),
            ("let wide_color=fma(round(coarse*255.),vec3f(coarse_coefficient),environment*(wf*0.55));","let wide_color=fma(vec3f(1.),fma(round(coarse*255.),vec3f(coarse_coefficient),vec3f(0.)),fma(environment,vec3f(fma(wf,0.55,0.)),vec3f(0.)));"),
            ("let low=round(clamp(fma(vec3f(wf),wide_color-fine,fine),vec3f(0.),vec3f(1.))*255.);","let low=round(clamp(fma(vec3f(1.),fma(vec3f(wf),wide_color-fine,vec3f(0.)),fine),vec3f(0.),vec3f(1.))*255.);")
        ] {assert_eq!(source.matches(old).count(),1);source=source.replace(old,new);}
    }
    let ret="return quant(fma(vec3f(1.),fma(cons,vec3f(0.30),vec3f(0.)),fma(applied_byte,vec3f(0x1.67ce36p-9f),vec3f(0.))));";
    assert_eq!(source.matches(ret).count(),1);
    let entry="\n@compute @workgroup_size(8,8) fn probe(@builtin(global_invocation_id) id:vec3u){if any(id.xy>=p.size.xy){return;}let xy=vec2i(id.xy);let m=textureLoad(masks,xy,0).rg;let cur=vec3f(textureLoad(source_byte,xy,0).rgb)*(1./255.);let fine=vec3f(textureLoad(fine_image,xy,0).rgb)*(1./255.);let coarse=vec3f(textureLoad(coarse_image,xy,0).rgb)*(1./255.);let regional=vec3f(textureLoad(reference_image,xy,0).rgb)*(1./255.);let wide=vec3f(textureLoad(wide_image,xy,0).rgb)*(1./255.);textureStore(linear_out,xy,vec4f(skin_smooth(cur,fine,coarse,regional,wide,f32(m.x)*(1./255.)),1.));}\n";
    for name in std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap().split(',') {
        let c=case(name);let size=c.epoch.source.extent;let plan=c.plan(31);
        let uniform=plan.composition().operations().iter().find_map(|o|match o {Operation::Compute(v) if v.module=="surface" && v.entry=="finish_byte"=>Some(v.uniform.clone()),_=>None}).unwrap();
        let dir=qa().join("gpu").join(name);let text=fs::read_to_string(dir.join("stages.tsv")).unwrap();
        let find=|name:&str|text.lines().skip(1).find_map(|l|{let v:Vec<_>=l.split('\t').collect();(v[1]==name).then(||dir.join(v[3]))}).unwrap();
        let current=if text.contains("\tpost pouch\t"){find("post pouch")}else{find("original bytes")};
        let files=[current,find("native masks"),find("original fine"),find("original coarse"),find("original regional"),find("original wide")];
        let textures:Vec<_>=files.iter().map(|f|{let t=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba8Uint);io::upload(&ctx,&t,&fs::read(f).unwrap());t}).collect();
        let ub=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&uniform,usage:wgpu::BufferUsages::UNIFORM});
        let table=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:high_frequency_codes(),usage:wgpu::BufferUsages::STORAGE});
        for (field,expr) in [("smooth",""),("scaled","clamp(fma(vec3f(1.),fma(cons,vec3f(0.30),vec3f(0.)),fma(applied_byte,vec3f(0x1.67ce36p-9f),vec3f(0.))),vec3f(0.),vec3f(1.))*255."),("wf","vec3f(wf)"),("wide_color","wide_color"),("cons","cons"),("applied_byte","applied_byte"),("low","low"),("consumer_wf","vec3f(consumer_wf)"),("retouched","retouched"),("mixed","mixed"),("reconstructed","reconstructed")] {
            let code=if expr.is_empty(){source.clone()}else{source.replace(ret,&format!("return {expr};"))}+entry;
            eprintln!("SURFACE-OPS {name}/{field}");
            let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some(field),source:wgpu::ShaderSource::Wgsl(code.into())});
            let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&module,entry_point:Some("probe"),compilation_options:Default::default(),cache:None});
            let output=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba32Float);
            let views:Vec<_>=textures.iter().map(|t|t.create_view(&Default::default())).collect();let ov=output.create_view(&Default::default());
            let mut entries:Vec<_>=views.iter().enumerate().map(|(i,v)|wgpu::BindGroupEntry{binding:i as u32+4,resource:wgpu::BindingResource::TextureView(v)}).collect();
            entries.extend([wgpu::BindGroupEntry{binding:12,resource:wgpu::BindingResource::TextureView(&ov)},wgpu::BindGroupEntry{binding:13,resource:ub.as_entire_binding()},wgpu::BindGroupEntry{binding:14,resource:table.as_entire_binding()}]);
            let bind=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});
            let mut encoder=ctx.device.create_command_encoder(&Default::default());{let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&bind,&[]);p.dispatch_workgroups(size.width.div_ceil(8),size.height.div_ceil(8),1);}
            fs::write(dir.join(format!("{field}.{}.f32",if variant{"proposed-operations"}else{"operations"})),io::read(&ctx,encoder,&output)).unwrap();ctx.check().unwrap();
        }
    }
}
