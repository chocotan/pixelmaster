use super::{io,support::*};
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::{composition::{shader_sources_with_arithmetic,Operation,TextureRef},NativeArithmetic}};
use std::fs;
use wgpu::util::DeviceExt;
#[test]
#[ignore="GPU: establish original dominant-row causal arithmetic from production inputs"]
fn canonical_dominant_operations() {
    let ctx=GpuContext::new().unwrap();
    let source=shader_sources_with_arithmetic(wgpu::TextureFormat::Rgba32Float,NativeArithmetic::CanonicalSse41).unwrap().into_iter().find(|(n,_)|*n=="glow").unwrap().1;
    for name in std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap().split(',') {
        let c=case(name);let plan=c.plan(31);
        let op=plan.composition().operations().iter().find_map(|o|match o {Operation::Compute(v) if v.module=="glow"&&v.entry=="dominant_rows"=>Some(v),_=>None}).unwrap();
        let dir=qa().join("gpu").join(name);let index=fs::read_to_string(dir.join("stages.tsv")).unwrap();let mut textures=Vec::new();
        for binding in [1,2] {
            let id=op.textures.iter().find_map(|(b,r)|match r {TextureRef::Image(i) if *b==binding=>Some(*i),_=>None}).unwrap();
            let file=index.lines().skip(1).find_map(|l|{let v:Vec<_>=l.split('\t').collect();(v[0].parse::<usize>().unwrap()==id).then(||dir.join(v[3]))}).unwrap();let image=&plan.composition().images[id];
            let t=io::texture(&ctx.device,image.key.width,image.key.height,image.key.format);io::upload(&ctx,&t,&fs::read(file).unwrap());textures.push(t);
        }
        let ub=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&op.uniform,usage:wgpu::BufferUsages::UNIFORM});
        for variant in ["original","pair","sample","both","sse41"] {
            let mut code=source.clone();
            if variant=="pair"||variant=="both"||variant=="sse41" {
                let old="return vec4f(fma(a.rgb,vec3f(a.a),b.rgb*b.a),a.a+b.a);";assert_eq!(code.matches(old).count(),1);
                code=code.replace(old,"return vec4f(fma(vec3f(1.),fma(a.rgb,vec3f(a.a),vec3f(0.)),fma(b.rgb,vec3f(b.a),vec3f(0.))),a.a+b.a);");
            }
            if variant=="sample"||variant=="both"||variant=="sse41" {
                for (old,new) in [
                    ("let light=fma(rgb.b,0.114f*(1.f/255.f),fma(rgb.g,0.587f*(1.f/255.f),fma(rgb.r,0.299f*(1.f/255.f),-0.54)));","let light=fma(1.,fma(rgb.b,0.114f*(1.f/255.f),0.),fma(1.,fma(rgb.g,0.587f*(1.f/255.f),0.),fma(1.,fma(rgb.r,0.299f*(1.f/255.f),0.),-0.54)));"),
                    ("let rp=fma(max((rgb.r-rgb.g)*(1./255.),0.14),8.,-1.12);","let rp=fma(1.,fma(max((rgb.r-rgb.g)*(1./255.),0.14),8.,0.),-1.12);"),
                    ("fma(rp,rp,1.)","fma(1.,fma(rp,rp,0.),1.)")
                ] {assert_eq!(code.matches(old).count(),1);code=code.replace(old,new);}
            }
            if variant=="sse41" {
                let old="let light=fma(1.,fma(rgb.b,0.114f*(1.f/255.f),0.),fma(1.,fma(rgb.g,0.587f*(1.f/255.f),0.),fma(1.,fma(rgb.r,0.299f*(1.f/255.f),0.),-0.54)));";
                assert_eq!(code.matches(old).count(),1);
                code=code.replace(old,"let light=fma(1.,fma(1.,fma(rgb.r,0.299f*(1.f/255.f),0.),-0.54),fma(1.,fma(rgb.g,0.587f*(1.f/255.f),0.),fma(rgb.b,0.114f*(1.f/255.f),0.)));");
                let old="let sum=(a+c)+(b+d);";assert_eq!(code.matches(old).count(),1);code=code.replace(old,"let sum=(a+b)+(c+d);");
                assert_eq!(code,pm_gpu_engine::passes::portrait_beauty::arithmetic::glow_shader_from_components(&source,NativeArithmetic::CanonicalSse41).unwrap());
            }
            let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some(variant),source:wgpu::ShaderSource::Wgsl(code.into())});
            let rows=io::texture(&ctx.device,2,12,wgpu::TextureFormat::Rgba32Float);let dom=io::texture(&ctx.device,2,1,wgpu::TextureFormat::Rgba32Float);
            for entry in ["dominant_rows","dominant_finish"] {
                let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&module,entry_point:Some(entry),compilation_options:Default::default(),cache:None});
                let views:Vec<_>=if entry=="dominant_rows" {vec![textures[0].create_view(&Default::default()),textures[1].create_view(&Default::default()),rows.create_view(&Default::default())]}else{vec![rows.create_view(&Default::default()),dom.create_view(&Default::default())]};
                let bindings:Vec<_>=if entry=="dominant_rows"{vec![1,2,9]}else{vec![5,10]};
                let mut entries:Vec<_>=views.iter().zip(bindings).map(|(v,b)|wgpu::BindGroupEntry{binding:b,resource:wgpu::BindingResource::TextureView(v)}).collect();
                if entry=="dominant_rows" {entries.push(wgpu::BindGroupEntry{binding:12,resource:ub.as_entire_binding()});}
                let bind=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});let mut encoder=ctx.device.create_command_encoder(&Default::default());{let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&bind,&[]);p.dispatch_workgroups(2,if entry=="dominant_rows"{12}else{1},1);}
                ctx.queue.submit([encoder.finish()]);
            }
            for (label,t) in [("rows",&rows),("global",&dom)] {fs::write(dir.join(format!("dominant-{variant}-{label}.f32")),io::read(&ctx,ctx.device.create_command_encoder(&Default::default()),t)).unwrap();}
            ctx.check().unwrap();
        }
    }
}
