use super::{io,support::*};
use pm_gpu_engine::{GpuContext,passes::portrait_beauty::{composition::Operation,unification}};
use std::fs;
use wgpu::util::DeviceExt;
#[test]
#[ignore="GPU: downstream unification causality from candidate-only computed dominant"]
fn canonical_unification_dominant_causality() {
    unification_observations(false);
}
#[test]
#[ignore="GPU: observe independent unification float boundaries before any shared edit"]
fn canonical_unification_float_operations() {
    unification_observations(true);
}
fn unification_observations(observe:bool) {
    let ctx=GpuContext::new().unwrap();
    let source=unification::shader_source(wgpu::TextureFormat::Rgba32Float).unwrap();
    for name in std::env::var("PM_PORTRAIT_STREAM_CASES").unwrap().split(',') {
        let c=case(name);let size=c.epoch.source.extent;let plan=c.plan(31);let dir=qa().join("gpu").join(name);let index=fs::read_to_string(dir.join("stages.tsv")).unwrap();
        let (current,dominant)=plan.composition().operations().iter().find_map(|o|match o {Operation::Unification{current,dominant,..}=>Some((*current,*dominant)),_=>None}).unwrap();
        let refs=plan.composition().references();let ids=[current,refs[1],refs[4],refs[5],refs[6],refs[7],dominant];
        let mut u=bytemuck::cast_slice(&[size.width,size.height,0,0]).to_vec();
        u.extend_from_slice(bytemuck::cast_slice(&[c.p.unify[0].max(0.)*0.01,c.p.unify[1].max(0.)*0.01,0.,c.p.repair[2].max(0.)*0.01]));
        u.extend_from_slice(bytemuck::cast_slice(c.stats.body_deltas()));u.extend_from_slice(bytemuck::cast_slice(&[c.mask.d.extent.width,c.mask.d.extent.height,0,0]));assert_eq!(u.len(),128);
        let ub=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&u,usage:wgpu::BufferUsages::UNIFORM});
        let semantic=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor{label:None,contents:&fs::read(&c.semantics.reader.path).unwrap(),usage:wgpu::BufferUsages::STORAGE});
        let mut variants:Vec<(String,String)>=vec![("byte".into(),source.clone())];
        if observe {
            variants.clear();
            for mode in ["original","pow-first","pow-sse"] {
                let mut code=source.clone();
                if mode=="pow-first" {
                    let old="var even=fma(0.05111976432738144643,r2,0.14971993724699017569);";assert_eq!(code.matches(old).count(),1);
                    code=code.replace(old,"var even=fma(1.,fma(0.05111976432738144643,r2,0.),0.14971993724699017569);");
                }
                if mode=="pow-sse" {
                    let start=code.find("fn native_pow(").unwrap();let end=code[start..].find("fn decode_channel(").unwrap()+start;
                    code=format!("{}{}{}\nfn observed_sse_madd(a:f32,b:f32,c:f32)->f32{{return fma(1.,fma(a,b,0.),c);}}",&code[..start],code[start..end].replace("fma(","observed_sse_madd("),&code[end..]);
                }
                let old="return select(after_face,weighted(after_face,body_val,bw),bw>0.);";assert_eq!(code.matches(old).count(),1);
                for (field,expr) in [("cur","cur"),("deoiled","deoiled"),("fine_lab","fine_lab"),("wide_lab","wide_lab"),("body_low","body_low"),("face_y","vec3f(face_y)"),("normal","normal"),("pore","pore"),("face_val","face_val"),("body_val","body_val"),("after_face","after_face"),("scaled","select(after_face,weighted(after_face,body_val,bw),bw>0.)*255.")] {
                    let observed=code.replace(old,&format!("return {expr};")).replace("textureStore(byte_out,xy,vec4u(vec3u(round(clamp(unified(xy,body_delta(xy)),vec3f(0.),vec3f(1.))*255.)),0u));","textureStore(linear_out,xy,vec4f(unified(xy,body_delta(xy)),1.));");
                    variants.push((format!("{mode}-{field}"),observed));
                }
            }
        }
        for (field,source) in variants {for proposed in if observe {vec![true]}else{vec![false,true]} {
            let mut textures=Vec::new();
            for (binding,id) in ids.iter().enumerate() {
                let file=index.lines().skip(1).find_map(|l|{let v:Vec<_>=l.split('\t').collect();(v[0].parse::<usize>().unwrap()==*id).then(||dir.join(v[3]))}).unwrap();
                let image=&plan.composition().images[*id];let t=io::texture(&ctx.device,image.key.width,image.key.height,image.key.format);
                let bytes=fs::read(if binding==6&&proposed {dir.join("dominant-sse41-global.f32")}else{file}).unwrap();io::upload(&ctx,&t,&bytes);textures.push(t);
            }
            let fields=io::texture(&ctx.device,size.width,size.height,wgpu::TextureFormat::Rgba32Float);io::upload(&ctx,&fields,&fs::read(&c.fields.path).unwrap());textures.push(fields);
            let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:None,source:wgpu::ShaderSource::Wgsl(source.clone().into())});let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&module,entry_point:Some(if c.p.unify[1]>0.{"unify"}else{"unify_face"}),compilation_options:Default::default(),cache:None});
            let output=io::texture(&ctx.device,size.width,size.height,if observe{wgpu::TextureFormat::Rgba32Float}else{wgpu::TextureFormat::Rgba8Uint});let views:Vec<_>=textures.iter().map(|t|t.create_view(&Default::default())).collect();let ov=output.create_view(&Default::default());
            let mut entries:Vec<_>=views.iter().enumerate().map(|(i,v)|wgpu::BindGroupEntry{binding:i as u32,resource:wgpu::BindingResource::TextureView(v)}).collect();entries.extend([wgpu::BindGroupEntry{binding:8,resource:semantic.as_entire_binding()},wgpu::BindGroupEntry{binding:9,resource:ub.as_entire_binding()},wgpu::BindGroupEntry{binding:if observe{12}else{10},resource:wgpu::BindingResource::TextureView(&ov)}]);
            if c.p.unify[1]<=0. {entries.retain(|e|e.binding!=7&&e.binding!=8);}
            let bind=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});let mut encoder=ctx.device.create_command_encoder(&Default::default());{let mut p=encoder.begin_compute_pass(&Default::default());p.set_pipeline(&pipeline);p.set_bind_group(0,&bind,&[]);p.dispatch_workgroups(size.width.div_ceil(8),size.height.div_ceil(8),1);}
            let file=if observe {format!("unification-{field}.f32")}else{format!("unification-{}-dominant.u8",if proposed{"sse41"}else{"original"})};
            fs::write(dir.join(file),io::read(&ctx,encoder,&output)).unwrap();ctx.check().unwrap();
        }}
    }
}
