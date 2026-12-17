//! Diagnostic-only RGB SSE-rounding proposals on the complete unchanged production S1 source.
use super::io;
use crate::GpuContext;
use std::{fs,path::Path};
use wgpu::util::DeviceExt;
const WEIGHTS:&str="fn weights(t: f32) -> vec4<f32> {\n    return vec4<f32>(t * (-0.5 + t * (1.0 - 0.5 * t)),\n        1.0 + t * t * (-2.5 + 1.5 * t), t * (0.5 + t * (2.0 - 1.5 * t)),\n        t * t * (-0.5 + 0.5 * t));\n}";
const ROW:&str="let r = a * wx.x + b * wx.y + c * wx.z + d * wx.w;";
const ROW_SSE:&str="let r = fma(a,vec4f(wx.x),vec4f(0.)) + fma(b,vec4f(wx.y),vec4f(0.)) + fma(c,vec4f(wx.z),vec4f(0.)) + fma(d,vec4f(wx.w),vec4f(0.));";
pub fn run(ctx:&GpuContext,dir:&Path,mip_bytes:&[u8],warp:&wgpu::Texture,flipped:bool)->Vec<(String,Vec<u8>)> {
    let input=io::texture(&ctx.device,129,64,wgpu::TextureFormat::Rgba32Float);io::upload(ctx,&input,mip_bytes);
    let output=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);
    let fields=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);
    let mask=io::texture(&ctx.device,1,1,wgpu::TextureFormat::Rgba8Unorm);io::upload(ctx,&mask,&[0;4]);
    let mut words=[0f32;44];words[..4].copy_from_slice(&[257.,127.,127.,63.]);
    words[6..8].copy_from_slice(&[129./257.,64./127.]);words[8]=257.;words[13]=127.;
    words[24..32].copy_from_slice(&[1./257.,1./127.,17./257.,13./127.,257./127.,127./63.,1./257.,1./127.]);
    if flipped {words[8]=-257.;words[10]=257.;words[11]=1.;}
    words[33]=1.;words[34]=1.;words[36..38].copy_from_slice(&[129.,64.]);words[40..44].copy_from_slice(&[127.,63.,129.,64.]);
    fs::write(dir.join("s1-actual-contract-uniform.f32"),bytemuck::cast_slice(&words)).unwrap();
    let uniform=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:None,contents:bytemuck::cast_slice(&words),usage:wgpu::BufferUsages::UNIFORM});
    let base=crate::passes::s1_geometry::GeometryPass::shader_source_for_format(wgpu::TextureFormat::Rgba32Float).unwrap();
    let modes:&[&str]=if base.contains("fn weights(t: f32) -> vec4<f32> {\n    return alpha_weights(t);\n}") {&["original"]} else {&["original","weights","products","both"]};
    let mut outputs=Vec::new();
    for &mode in modes {
        let mut source=base.clone();
        if mode=="weights"||mode=="both" {assert_eq!(source.matches(WEIGHTS).count(),1);source=source.replace(WEIGHTS,"fn weights(t:f32)->vec4f {return alpha_weights(t);}");}
        if mode=="products"||mode=="both" {
            assert_eq!(source.matches(ROW).count(),1);source=source.replace(ROW,ROW_SSE);
            assert_eq!(source.matches("result += r * wy[row];").count(),1);source=source.replace("result += r * wy[row];","result += fma(r,vec4f(wy[row]),vec4f(0.));");
        }
        fs::write(dir.join(format!("s1-{mode}.wgsl")),&source).unwrap();
        let module=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some(mode),source:wgpu::ShaderSource::Wgsl(source.into())});
        let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some(mode),layout:None,module:&module,entry_point:Some("main"),compilation_options:Default::default(),cache:None});
        let views=[&input,&output,warp,&mask,&fields].map(|t|t.create_view(&Default::default()));
        let bindings=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
            wgpu::BindGroupEntry {binding:0,resource:wgpu::BindingResource::TextureView(&views[0])},
            wgpu::BindGroupEntry {binding:1,resource:wgpu::BindingResource::TextureView(&views[1])},
            wgpu::BindGroupEntry {binding:2,resource:uniform.as_entire_binding()},
            wgpu::BindGroupEntry {binding:3,resource:wgpu::BindingResource::TextureView(&views[2])},
            wgpu::BindGroupEntry {binding:4,resource:wgpu::BindingResource::TextureView(&views[3])},
            wgpu::BindGroupEntry {binding:5,resource:wgpu::BindingResource::TextureView(&views[4])}]});
        let mut encoder=ctx.device.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bindings,&[]);pass.dispatch_workgroups(16,8,1);}
        let bytes=io::read(ctx,encoder,&output);
        if mode=="original" {assert_eq!(bytes,fs::read(dir.join("source32.f32")).unwrap(),"proposal harness must first reproduce the real public SourceWindowFactory exactly");}
        fs::write(dir.join(format!("s1-{mode}.f32")),&bytes).unwrap();outputs.push((mode.into(),bytes));
    }
    outputs
}
