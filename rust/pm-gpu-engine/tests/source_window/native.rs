#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
use super::{fixtures::*,support::*};
use pm_gpu_engine::{export::{SourceDescriptor, SourceWindow}, passes::s1_geometry::{window::*, SourceWindowFactory}, texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET}, GpuContext};
use pm_render_contract::{ElementType,RenderExtent,SourceEncoding};
use std::{io::Write,path::PathBuf,sync::atomic::AtomicBool};
#[test]
#[ignore="explicit native JIT and GPU; ml/tools/verify_source_window.sh"]
fn native_s1_all_taps_window_and_whole_mip() {
    let qa=PathBuf::from(std::env::var("PM_SOURCE_WINDOW_QA").expect("scoped QA directory required"));
    std::fs::create_dir_all(&qa).unwrap();
    std::fs::write(qa.join("gpu-executable.txt"),format!("{}\n",std::env::current_exe().unwrap().display())).unwrap();
    let cases=cases();let mut paths=String::new();
    for case in &cases {
        let prefix=qa.join(&case.name);paths.push_str(&format!("{}\n",prefix.display()));
        let src=source(case);let(ws,flow)=flow(case);let(ms,mask)=mask(case);let d=case.domain;
        let header=[d.mip.extent[0] as i32,d.mip.extent[1] as i32,ws[0] as i32,ws[1] as i32,ms[0] as i32,ms[1] as i32,
            d.geometry.full_size[0] as i32,d.geometry.full_size[1] as i32,d.geometry.canvas_size[0] as i32,d.geometry.canvas_size[1] as i32,
            d.render_origin[0],d.render_origin[1],d.render_extent[0] as i32,d.render_extent[1] as i32];
        std::fs::write(prefix.with_extension("header.i32"),bytemuck::cast_slice(&header)).unwrap();
        write_f32(prefix.with_extension("source-native.f32"),&src);write_f32(prefix.with_extension("warp.f32"),&flow);
        std::fs::write(prefix.with_extension("mask.rgba8"),&mask).unwrap();
        let mut p=vec![0f32;1920];let g=d.geometry;
        for(i,v)in [(1749,g.long_legs),(1752,g.portrait_blur),(1753,g.color_dispersion),(1754,g.radial_blur),
            (1755,g.distortion),(1756,g.chromatic_aberration),(1757,g.keystone_vertical),(1758,g.keystone_horizontal)]{p[i]=v;}
        if let Some(a)=g.crop_affine{p[1770]=1.;p[1771..1777].copy_from_slice(&a);}write_f32(prefix.with_extension("params.f32"),&p);
    }
    std::fs::write(qa.join("cases.txt"),paths).unwrap();
    let native=std::process::Command::new(std::env::var("PM_SOURCE_WINDOW_NATIVE").expect("native S1 JIT required")).arg(qa.join("cases.txt")).output().unwrap();
    std::fs::write(qa.join("native-jit.log"),&native.stdout).unwrap();assert!(native.status.success(),"{}",String::from_utf8_lossy(&native.stderr));
    let ctx=GpuContext::new().unwrap();std::fs::write(qa.join("adapter.txt"),format!("{:?}\n",ctx.identity)).unwrap();
    let mut csv=std::fs::File::create(qa.join("metrics.csv")).unwrap();
    writeln!(csv,"case,output,mip,window_x,window_y,window_w,window_h,taps,escapes,max_abs,max_ulp,field_abs,alpha_abs,byte_max,psnr,peak_pool_bytes").unwrap();
    for format in [wgpu::TextureFormat::Rgba32Float,wgpu::TextureFormat::Rgba16Float] {
        let factory=SourceWindowFactory::new(&ctx.device,format).unwrap();
        for (index,case) in cases.iter().enumerate() {
            let prefix=qa.join(&case.name);let src=source(case);
            let bytes=if case.half{src.iter().flat_map(|v|half::f16::from_f32(*v).to_le_bytes()).collect::<Vec<_>>()}else{bytemuck::cast_slice(&src).to_vec()};
            let(ws,flow)=flow(case);let(ms,mask_bytes)=mask(case);
            let warp_tex=texture(&ctx,ws,wgpu::TextureFormat::Rg32Float);upload(&ctx,&warp_tex,bytemuck::cast_slice(&flow),8);
            let mask_tex=texture(&ctx,ms,wgpu::TextureFormat::Rgba8Unorm);upload(&ctx,&mask_tex,&mask_bytes,4);
            let warp=(case.flow>0).then_some(GeometryWindowTexture::new(&ctx.device,&warp_tex,3));
            let mask=case.mask.then_some(GeometryWindowTexture::new(&ctx.device,&mask_tex,4));
            let descriptor=SourceDescriptor{extent:RenderExtent::source(case.domain.mip.extent[0],case.domain.mip.extent[1]).unwrap(),
                identity:(index as u64+1,7),encoding:SourceEncoding::LinearSrgb,element_type:if case.half{ElementType::F16}else{ElementType::F32}};
            let mut pool=TexturePool::new(DEFAULT_TEXTURE_BUDGET);pool.reserve_staging(4096).unwrap();pool.reserve_sidecars(2048).unwrap();
            let initial=pool.allocated_bytes();let cancel=AtomicBool::new(false);
            let binding=factory.preflight(&ctx,&mut pool,case.domain,descriptor,warp,mask,SourceWindowBudget::default(),&cancel).unwrap();
            assert_eq!(pool.allocated_bytes(),initial);
            let escapes=factory.bounds().escaping_taps(&ctx,&mut pool,&binding,binding.window(),warp,mask,SourceWindowBudget::default(),&cancel).unwrap();
            assert_eq!(escapes,0,"{} all actual taps must land in window",case.name);
            let w=binding.window();
            if w.extent.width>1 {
                let too_small=SourceWindow{extent:RenderExtent::source(w.extent.width-1,w.extent.height).unwrap(),..w};
                assert!(binding.with_window(too_small).is_err());
                assert!(factory.bounds().escaping_taps(&ctx,&mut pool,&binding,too_small,warp,mask,SourceWindowBudget::default(),&cancel).unwrap()>0);
            }
            let whole=binding.with_window(SourceWindow{origin:[0,0],extent:descriptor.extent}).unwrap();
            let (window_image,window_fields)=render(&ctx,&factory,&mut pool,&binding,&bytes,warp,mask,format);
            let (whole_image,whole_fields)=render(&ctx,&factory,&mut pool,&whole,&bytes,warp,mask,format);
            assert_eq!(window_image,whole_image,"{} window/full mip pixels",case.name);
            assert_eq!(window_fields,whole_fields,"{} full-source F32 fields",case.name);
            assert_eq!(pool.allocated_bytes(),initial);
            if [case.domain.geometry.portrait_blur,case.domain.geometry.color_dispersion,
                case.domain.geometry.chromatic_aberration,case.domain.geometry.radial_blur].iter().any(|v|*v!=0.) {
                let mut base=case.domain;
                base.geometry.portrait_blur=0.;base.geometry.color_dispersion=0.;
                base.geometry.chromatic_aberration=0.;base.geometry.radial_blur=0.;
                let base_binding=factory.preflight(&ctx,&mut pool,base,descriptor,warp,mask,SourceWindowBudget::default(),&cancel).unwrap();
                let (base_image,_)=render(&ctx,&factory,&mut pool,&base_binding,&bytes,warp,mask,format);
                let pixel_bytes=if format==wgpu::TextureFormat::Rgba32Float{16}else{8};
                for(a,b)in window_image.chunks_exact(pixel_bytes).zip(base_image.chunks_exact(pixel_bytes)) {
                    assert_eq!(&a[pixel_bytes*3/4..],&b[pixel_bytes*3/4..],"{} FX altered base alpha",case.name);
                }
            }
            let gpu=floats(&window_image,format);let fields=floats(&window_fields,wgpu::TextureFormat::Rgba32Float);
            let reference=load_f32(prefix.with_extension(&reference_fixture::name("reference.f32")));let reference_fields=load_f32(prefix.with_extension(&reference_fixture::name("reference-fields.f32")));
            let max_abs=absolute_error(&gpu,&reference);let max_ulp=gpu.iter().zip(&reference).map(|(a,b)|ordered_bits(*a).abs_diff(ordered_bits(*b))).max().unwrap();
            let field_abs=absolute_error(&fields,&reference_fields);assert!(field_abs<3e-6,"{} fields {field_abs}",case.name);
            assert!(fields.chunks_exact(4).all(|p|p[2]==0.));
            let alpha_abs=gpu.chunks_exact(4).zip(reference.chunks_exact(4)).map(|(a,b)|(a[3]-b[3]).abs()).fold(0f32,f32::max);
            assert!(max_abs<0.0011,"{} original S1 float contract {max_abs}",case.name);
            let actual=rgba8(&gpu);let expected=rgba8(&reference);
            let byte_max=actual.iter().zip(&expected).map(|(a,b)|a.abs_diff(*b)).max().unwrap();
            let mse=actual.iter().zip(&expected).enumerate().filter(|(i,_)|i%4!=3)
                .map(|(_, (a,b))|(*a as f64-*b as f64).powi(2)).sum::<f64>()/(actual.len()/4*3) as f64;
            let psnr=if mse==0.{f64::INFINITY}else{10.*(255.*255./mse).log10()};
            let floor=if case.name.starts_with("neutral"){65.}else{54.};
            assert!(byte_max<=1 && psnr>=floor,"{} {:?} max={byte_max} psnr={psnr}",case.name,format);
            let tag=if format==wgpu::TextureFormat::Rgba32Float{"f32"}else{"f16"};
            write_f32(qa.join(format!("{}.gpu-{tag}.f32",case.name)),&gpu);
            write_f32(qa.join(format!("{}.fields.f32",case.name)),&fields);
            std::fs::write(qa.join(format!("{}.gpu-{tag}.rgba8",case.name)),actual).unwrap();
            std::fs::write(prefix.with_extension(&reference_fixture::name("reference.rgba8")),expected).unwrap();
            writeln!(csv,"{},{tag},{},{},{},{},{},{},0,{max_abs},{max_ulp},{field_abs},{alpha_abs},{byte_max},{psnr},{}",case.name,
                case.domain.mip.level,w.origin[0],w.origin[1],w.extent.width,w.extent.height,binding.tap_count(),pool.peak_allocated_bytes()).unwrap();
            if case.name=="grid-interior-peak" && format==wgpu::TextureFormat::Rgba32Float {
                let mut corner_max=0;
                for x in [0,case.domain.render_extent[0]-1] {for y in [0,case.domain.render_extent[1]-1] {
                    let mut d=case.domain;d.render_origin[0]+=x as i32;d.render_origin[1]+=y as i32;d.render_extent=[1,1];
                    let corner=factory.preflight(&ctx,&mut pool,d,descriptor,warp,mask,SourceWindowBudget::default(),&cancel).unwrap().window();
                    corner_max=corner_max.max(corner.origin[0]+corner.extent.width-1);
                }}
                assert!(w.origin[0]+w.extent.width-1>corner_max,"interior grid peak must exceed all four corner tap rectangles");
            }
        }
    }
    ctx.check().unwrap();
}
fn ordered_bits(v:f32)->u32 {let bits=v.to_bits();if bits&0x80000000!=0{!bits}else{bits|0x80000000}}
fn absolute_error(a:&[f32],b:&[f32])->f32 {assert_eq!(a.len(),b.len());a.iter().zip(b).map(|(a,b)|(a-b).abs()).fold(0.,f32::max)}
fn rgba8(pixels:&[f32])->Vec<u8> {pixels.iter().enumerate().map(|(i,v)|{
    let v=if i%4==3{*v}else if *v<=0.0031308{*v*12.92}else{1.055*v.max(0.).powf(1./2.4)-0.055};
    (v.clamp(0.,1.)*255.+0.5) as u8
}).collect()}
