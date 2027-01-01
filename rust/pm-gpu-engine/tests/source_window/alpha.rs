use super::support::*;
use pm_gpu_engine::{export::SourceDescriptor, passes::s1_geometry::{window::*, SourceWindowFactory}, texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET}, uniforms::geometry::GeometryParams, GpuContext};
use pm_render_contract::{ElementType,RenderExtent,SourceEncoding};
use std::sync::atomic::AtomicBool;

fn weights(t:f32)->[f32;4] {
    [t*(-0.5+t*(1.-0.5*t)),1.+t*t*(-2.5+1.5*t),t*(0.5+t*(2.-1.5*t)),t*t*(-0.5+0.5*t)]
}
fn alpha(source:&[[f32;4]],p:[f32;2])->f32 {
    let i=p.map(|v|v.floor()as i32);let wx=weights(p[0]-p[0].floor());let wy=weights(p[1]-p[1].floor());
    let at=|x:i32,y:i32|source[(y.clamp(0,63)*129+x.clamp(0,128))as usize][3];
    let mut sum=0.;
    for row in 0..4 {
        let y=i[1]+row as i32-1;
        let r=at(i[0]-1,y)*wx[0]+at(i[0],y)*wx[1]+at(i[0]+1,y)*wx[2]+at(i[0]+2,y)*wx[3];
        sum+=r*wy[row];
    }
    sum.max(0.)
}

#[test]
#[ignore="explicit GPU; exact SSE alpha sampling rounding independent of RGB/fields and F16 stores"]
fn catmull_alpha_rounds_each_f32_product_before_addition() {
    let ctx=GpuContext::new().unwrap();let mut pool=TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let domain=GeometryWindowDomain{geometry:GeometryParams{full_size:[257,127],canvas_size:[127,63],..Default::default()},
        render_origin:[0,0],render_extent:[127,63],mip:WholeSourceMip{extent:[129,64],level:1}};
    let descriptor=SourceDescriptor{extent:RenderExtent::source(129,64).unwrap(),identity:(119,1),encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32};
    // S1 uses bilinear taps at rest. Exercise the Catmull branch with an
    // exactly representable, non-zero translation in full-resolution pixels.
    let translation = [1.0_f32, -1.0];
    let warp_tex=texture(&ctx,[17,13],wgpu::TextureFormat::Rg32Float);
    upload(&ctx,&warp_tex,bytemuck::cast_slice(&[translation;17*13]),8);
    let warp=Some(GeometryWindowTexture::new(&ctx.device,&warp_tex,1));
    // Arbitrary native F32 alpha and HDR RGB canaries; neither is rounded to F16 in the source.
    let source:Vec<[f32;4]>=(0..129*64u32).map(|i|[3.1234567,0.33123457,1.4321987,((i.wrapping_mul(1664525).wrapping_add(1013904223))>>8)as f32/16777216.]).collect();
    let opaque:Vec<[f32;4]>=source.iter().map(|p|[p[0],p[1],p[2],1.]).collect();
    for format in [wgpu::TextureFormat::Rgba32Float,wgpu::TextureFormat::Rgba16Float] {
        let factory=SourceWindowFactory::new(&ctx.device,format).unwrap();
        let binding=factory.preflight(&ctx,&mut pool,domain,descriptor,warp,None,SourceWindowBudget::default(),&AtomicBool::new(false)).unwrap();
        let (image,fields)=render(&ctx,&factory,&mut pool,&binding,bytemuck::cast_slice(&source),warp,None,format);
        let (opaque_image,opaque_fields)=render(&ctx,&factory,&mut pool,&binding,bytemuck::cast_slice(&opaque),warp,None,format);
        assert_eq!(fields,opaque_fields,"original alpha must not affect coordinates/coverage fields");
        let bpp=if format==wgpu::TextureFormat::Rgba32Float{16}else{8};
        for(a,b)in image.chunks_exact(bpp).zip(opaque_image.chunks_exact(bpp)){assert_eq!(&a[..bpp*3/4],&b[..bpp*3/4],"original alpha must not affect RGB");}
        let image=floats(&image,format);
        for y in 0..63 {for x in 0..127 {
            let full_x=(x as f32+0.5)*257./127.-0.5;let full_y=(y as f32+0.5)*127./63.-0.5;
            let p=[(full_x+translation[0]+0.5)*129./257.-0.5,(full_y+translation[1]+0.5)*64./127.-0.5];
            let expected=alpha(&source,p);
            let expected=if format==wgpu::TextureFormat::Rgba16Float{half::f16::from_f32(expected).to_f32()}else{expected};
            assert_eq!(image[(y*127+x)*4+3].to_bits(),expected.to_bits(),"{format:?} ({x},{y})");
        }}
    }
    ctx.check().unwrap();
}
