//! Texture-only production acceptance and explicitly labelled expression diagnostics.
#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
#[path = "portrait/support.rs"] mod support;
use support::*;
use pm_gpu_engine::{GpuContext, graph::node::RenderPassNode, texture_pool::TexturePool,
    passes::portrait_beauty::{BeautyInputs, resource_plan::MaskCoverage,
        texture::{TextureNode,TextureParams,TexturePass,TexturePlan,TextureResources}}};
use std::{fs,path::Path};
use wgpu::util::DeviceExt;
#[test]
#[ignore = "requires saved production texture JIT fixtures and explicitly selected GPU"]
fn standalone_texture_native_checkpoints() {
    let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir=root.join("ml/qa/wgpu-phase2/portrait/texture-exact");
    let tag=std::env::var("PM_TEXTURE_EXACT_TAG").unwrap_or_else(|_|"after".into());
    assert!(["before","after"].contains(&tag.as_str()));
    let manifest=fs::read_to_string(dir.join("native-manifest.json")).unwrap();
    for file in ["source.f16","source.rgb8","face_mask.rgba8","mask.rgba8","cases.tsv"] {
        assert!(manifest.contains(&sha(&dir.join(file))),"stale input {file}");
    }
    let ctx=GpuContext::new().unwrap();let (w,h)=(127,67);
    let pass=TexturePass::new(&ctx.device).unwrap();
    let input=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba16Float);
    let output=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba16Float);
    let mask=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba8Unorm);
    let fields=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba32Float);
    let source=fs::read(dir.join("source.f16")).unwrap();upload(&ctx,&input,&source,8);
    upload(&ctx,&mask,&fs::read(dir.join("face_mask.rgba8")).unwrap(),4);
    let uv:Vec<[f32;4]>=(0..w*h).map(|i|[((i%w)as f32+0.5)/w as f32,((i/w)as f32+0.5)/h as f32,0.,0.]).collect();
    upload(&ctx,&fields,bytemuck::cast_slice(&uv),16);
    let inputs=BeautyInputs {face_mask:Some(&mask),source_fields:Some(&fields),coverage:MaskCoverage::Present,
        mask_revision:1,geometry_revision:0,canvas:[w,h],tile_origin:[0,0]};
    let mut pool=TexturePool::new(u64::from(w*h)*12);let mut rows=Vec::new();
    for row in fs::read_to_string(dir.join("cases.tsv")).unwrap().lines() {
        let columns:Vec<_>=row.split_whitespace().collect();let name=columns[0];
        let p=TextureParams {amount:columns[1].parse().unwrap(),..Default::default()};
        let plan=TexturePlan::new(w,h,&p,inputs.coverage).unwrap();
        let images:Vec<_>=plan.keys.iter().map(|key|pool.acquire(&ctx.device,*key).unwrap()).collect();
        let resources=if images.is_empty(){None}else{Some(TextureResources {source:&images[0].texture,masks:&images[1].texture,horizontal:&images[2].texture})};
        let node=TextureNode::new(&pass,p,inputs,resources).unwrap();
        let mut e=ctx.device.create_command_encoder(&Default::default());
        node.encode(&ctx.device,&mut e,&input,&output).unwrap();
        let bytes=if node.is_identity(){ctx.queue.submit(Some(e.finish()));source.clone()}else{read(&ctx,e,&output)};
        for (a,b) in bytes.chunks_exact(8).zip(source.chunks_exact(8)){assert_eq!(&a[6..8],&b[6..8]);}
        let actual=encoded_rgb(&bytes);let expected=fs::read(dir.join(reference_fixture::name(&format!("{name}.reference.rgb8")))).unwrap();
        assert!(manifest.contains(&sha(&dir.join(reference_fixture::name(&format!("{name}.reference.rgb8"))))));
        let(max,square,count)=actual.iter().zip(&expected).fold((0u8,0u64,0usize),|(m,s,n),(a,b)|{let d=a.abs_diff(*b);(m.max(d),s+u64::from(d).pow(2),n+usize::from(d!=0))});
        let psnr=if square==0{f64::INFINITY}else{10.*(255f64.powi(2)/(square as f64/actual.len()as f64)).log10()};
        assert!(max<=1 && psnr>=52.,"native texture {name}: max={max} PSNR={psnr}");
        if tag=="after" || name!="positive-25" {assert_eq!(actual,expected,"texture byte-exact regression {name}");}
        if !images.is_empty() {
            for (label,i) in [("source",0),("masks",1),("horizontal",2)] {
                let data=read(&ctx,ctx.device.create_command_encoder(&Default::default()),&images[i].texture);
                fs::write(dir.join(format!("{tag}-{name}.{label}.gpu.rgba8")),&data).unwrap();
                let rgb:Vec<_>=data.chunks_exact(4).flat_map(|v|v[..3].iter().copied()).collect();
                if label=="source" {assert_eq!(rgb,fs::read(dir.join("source.rgb8")).unwrap());}
                if label=="masks" {let native=fs::read(dir.join("mask.rgba8")).unwrap();assert!(data.chunks_exact(4).zip(native.chunks_exact(4)).all(|(a,b)|a[..2]==b[..2]),"texture mask RG mismatch");}
            }
            if name=="positive-25" {
                diagnostics(&ctx,&input,&images[0].texture,&images[1].texture,&images[2].texture,&dir,&tag,plan.step,include_str!("../src/shaders/s3_texture.wgsl"));
                let baseline=fs::read_to_string(dir.join("before.wgsl")).unwrap();
                diagnostics(&ctx,&input,&images[0].texture,&images[1].texture,&images[2].texture,&dir,"before-replay",plan.step,&baseline);
            }
        }
        fs::write(dir.join(format!("{tag}-{name}.gpu.rgb8")),&actual).unwrap();
        fs::write(dir.join(format!("{tag}-{name}.gpu.f16")),&bytes).unwrap();
        eprintln!("texture exact {tag}/{name}: max={max} count={count} PSNR={psnr}");
        rows.push(format!("{{\"case\":\"{name}\",\"max_delta\":{max},\"different_channels\":{count},\"psnr_db\":{},\"passed\":true}}",if psnr.is_finite(){psnr.to_string()}else{"null".into()}));
        drop(node);for image in images {pool.recycle(image);}
    }
    let shader_sha=sha(&root.join("rust/pm-gpu-engine/src/shaders/s3_texture.wgsl"));
    fs::write(dir.join(format!("{tag}-report.json")),format!("{{\"scope\":\"Actual TexturePass production path; no reference injection\",\"gpu\":\"{}\",\"shader_sha256\":\"{shader_sha}\",\"cases\":[{}]}}\n",ctx.identity.name,rows.join(","))).unwrap();ctx.check().unwrap();
}
fn diagnostics(ctx:&GpuContext,input:&wgpu::Texture,source:&wgpu::Texture,masks:&wgpu::Texture,horizontal:&wgpu::Texture,dir:&Path,tag:&str,step:f32,shader_source:&str) {
    let(w,h)=(input.width(),input.height());
    for observe_source in [false,true] {
    let mut shader=shader_source.to_owned();
    let marker="    textureStore(linear_out,xy,vec4f(decode(quant(result))+max(original_value.rgb-1.,vec3f(0.)),original_value.a));";
    assert_eq!(shader.matches(marker).count(),1);
    let fields=if observe_source{3}else{2};
    let mut capture=format!("    diagnostic[(id.y*p.size.x+id.x)*{fields}u]=vec4f(blurred,skin);\n    diagnostic[(id.y*p.size.x+id.x)*{fields}u+1u]=vec4f(result,0.);\n");
    if observe_source{capture.push_str("    diagnostic[(id.y*p.size.x+id.x)*3u+2u]=vec4f(source,0.);\n");}
    shader=shader.replace(marker,&capture);
    shader.push_str("\n@group(0) @binding(14) var<storage,read_write> diagnostic:array<vec4f>;\n");
    let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("Texture expression diagnostics only"),source:wgpu::ShaderSource::Wgsl(shader.into())});
    let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:None,layout:None,module:&module,entry_point:Some("finish"),compilation_options:Default::default(),cache:None});
    let mut u=bytemuck::cast_slice(&[w,h,0,0]).to_vec();u.extend_from_slice(bytemuck::cast_slice(&[0.25f32,step,0.,0.]));u.extend_from_slice(&[0u8;32]);
    let uniform=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:None,contents:&u,usage:wgpu::BufferUsages::UNIFORM});
    let size=u64::from(w*h)*16*fields;let dump=ctx.device.create_buffer(&wgpu::BufferDescriptor {label:None,size,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
    let staging=ctx.device.create_buffer(&wgpu::BufferDescriptor {label:None,size,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
    let fallback=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba16Float);
    let views:Vec<_>=[(0,input),(3,horizontal),(4,source),(5,masks),(12,&fallback)].into_iter().map(|(b,t)|(b,t.create_view(&Default::default()))).collect();
    let mut entries:Vec<_>=views.iter().map(|(b,v)|wgpu::BindGroupEntry {binding:*b,resource:wgpu::BindingResource::TextureView(v)}).collect();
    entries.push(wgpu::BindGroupEntry {binding:13,resource:uniform.as_entire_binding()});entries.push(wgpu::BindGroupEntry {binding:14,resource:dump.as_entire_binding()});
    let bind=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&entries});
    let mut e=ctx.device.create_command_encoder(&Default::default());{let mut pass=e.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(w.div_ceil(8),h.div_ceil(8),1);}
    e.copy_buffer_to_buffer(&dump,0,&staging,0,size);ctx.queue.submit(Some(e.finish()));
    let(tx,rx)=std::sync::mpsc::channel();staging.slice(..).map_async(wgpu::MapMode::Read,move|r|tx.send(r).unwrap());ctx.device.poll(wgpu::Maintain::Wait);rx.recv().unwrap().unwrap();
    let kind=if observe_source{"source-diagnostic"}else{"expression-diagnostic"};
    fs::write(dir.join(format!("{tag}-positive-25.{kind}.f32")),staging.slice(..).get_mapped_range().as_ref()).unwrap();staging.unmap();
    }
}
