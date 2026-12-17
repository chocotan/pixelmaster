//! Original Float AOT inverse-CAT/RGB reduction, including catastrophic cancellation.
use super::*;
#[test]
#[ignore = "requires selected GPU"]
fn native_wb_nine_term_order_is_bitexact_for_captured_cones() {
    let ctx=GpuContext::new().unwrap();
    let boundary=include_str!("../../src/shaders/s5_hdr_display.wgsl");
    let source=format!("{boundary}\n{}",r#"
@group(0) @binding(0) var input: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba32float,write>;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x>=textureDimensions(output).x { return; }
    let cone=textureLoad(input,vec2<i32>(i32(id.x),0),0);
    textureStore(output,vec2<i32>(i32(id.x),0),vec4(native_from_cat(cone.rgb),cone.a));
}
"#);
    let shader=ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("captured native AOT WB"),source:wgpu::ShaderSource::Wgsl(source.into())});
    let pipeline=ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor{label:None,layout:None,module:&shader,entry_point:Some("main"),compilation_options:Default::default(),cache:None});
    let cones=[254.74363708496094,308.69451904296875,3287.52734375,0.,
        0.967802882194519,1.2489442825317383,0.2375885248184204,1.,
        0.9312317371368408,1.2016931772232056,0.22859957814216614,1.,
        0.8972175121307373,1.1577049493789673,0.22023111581802368,1.];
    // Original archive allocation 34/35/36, first four pixels; never JIT output.
    let expected:[f32;16]=[0.0013427734375,0.00030517578125,3616.96630859375,0.,
        0.00007846951484680176,1.6067256927490234,0.,1.,
        0.0003128722310066223,1.5458920001983643,0.000000014901161193847656,1.,
        0.0007031410932540894,1.4892250299453735,0.,1.];
    let input=texture(&ctx,4,1,1,wgpu::TextureFormat::Rgba32Float);upload(&ctx,&input,&cones);
    let output=texture(&ctx,4,1,1,wgpu::TextureFormat::Rgba32Float);
    let iv=input.create_view(&Default::default());let ov=output.create_view(&Default::default());
    let group=ctx.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
        wgpu::BindGroupEntry{binding:0,resource:wgpu::BindingResource::TextureView(&iv)},
        wgpu::BindGroupEntry{binding:1,resource:wgpu::BindingResource::TextureView(&ov)}]});
    let mut encoder=ctx.device.create_command_encoder(&Default::default());
    {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&group,&[]);pass.dispatch_workgroups(1,1,1);}
    ctx.queue.submit([encoder.finish()]);
    let actual=read(&ctx,&output);
    assert_eq!(actual.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),expected.map(f32::to_bits));
    ctx.check().unwrap();
}
