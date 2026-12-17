#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::{GpuContext,graph::node::RenderPassNode,passes::portrait_beauty::{BeautyInputs,glow::*,moisture::SourcePrecision,resource_plan::MaskCoverage,surface_lut::high_frequency_codes},texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET},uniforms::beauty::BeautyParams};
use wgpu::util::DeviceExt;
use std::{fs,path::Path};
#[path="portrait/support.rs"] mod support;
use support::*;
#[test]
fn root_glow_contract_rejects_other_active_operators() {
    let mut root=BeautyParams::default();root.smooth[3]=73.;root.smooth[0]=25.;root.smooth[2]=30.;root.repair[2]=50.;let p=GlowParams::try_from(&root).unwrap();assert_eq!(p.glow[0],73.);assert_eq!(p.surface.effects,[25.,50.,30.,50.]);
    root.moisturize[0]=10.;assert!(GlowParams::try_from(&root).is_err());root.moisturize[0]=0.;root.unify[1]=20.;assert!(GlowParams::try_from(&root).is_err());
    assert!(GlowPlan::new(127,67,&p,MaskCoverage::Empty).unwrap().is_identity());assert!(GlowPlan::new(127,67,&GlowParams::default(),MaskCoverage::Present).unwrap().is_identity());
}
#[test]
#[ignore="selected GPU and externally configured native fixtures"]
fn real_surface_water_deoil_root_parameter_combinations() {
    let ctx=GpuContext::new().unwrap();let pass=GlowPass::new(&ctx.device).unwrap();let codes=high_frequency_codes();let table=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 caller-reserved immutable surface LUT"),contents:&codes,usage:wgpu::BufferUsages::STORAGE});
    for directory in ["glow","glow-small","glow-hdr","glow-flip"] {
        let dir=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase2/portrait").join(directory);let report=dir.join("report.json");if report.exists() {fs::remove_file(&report).unwrap();}
        let provenance=fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();let (w,h)=if directory=="glow-small" {(37,19)} else {(127,67)};
        for name in ["source.f16","source.rgb8","mask.rgba8","face_mask.rgba8","cases.tsv"] {assert!(provenance.contains(&sha(&dir.join(name))));}
        let source=fs::read(dir.join("source.f16")).unwrap();let face=fs::read(dir.join("face_mask.rgba8")).unwrap();let mut field=Vec::new();for y in 0..h {for x in 0..w {let nx=(x as f32+0.5)/w as f32;for f in [if directory=="glow-flip" {1.-nx} else {nx},(y as f32+0.5)/h as f32,0.,0.] {field.extend(f.to_le_bytes());}}}
        let mask=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba8Unorm);let coords=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba32Float);let output=texture(&ctx.device,w,h,wgpu::TextureFormat::Rgba16Float);upload(&ctx,&mask,&face,4);upload(&ctx,&coords,&field,16);
        let mut pool=TexturePool::new(DEFAULT_TEXTURE_BUDGET);pool.reserve_pipeline_assets(65536).unwrap();let index=fs::read_to_string(dir.join("cases.tsv")).unwrap();let mut results=Vec::new();
        for precision in [SourcePrecision::LinearRgba16,SourcePrecision::LinearRgba32] {
            let (format,pixel_bytes,data)=if precision==SourcePrecision::LinearRgba16 {(wgpu::TextureFormat::Rgba16Float,8,source.clone())} else {(wgpu::TextureFormat::Rgba32Float,16,source.chunks_exact(2).flat_map(|b|half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32().to_le_bytes()).collect())};
            pool.reserve_sidecars(u64::from(w)*u64::from(h)*(pixel_bytes as u64+8+16+4)).unwrap();let input=texture(&ctx.device,w,h,format);upload(&ctx,&input,&data,pixel_bytes);
            let inputs=GlowInputs {beauty:BeautyInputs {face_mask:Some(&mask),source_fields:Some(&coords),coverage:MaskCoverage::Present,mask_revision:1,geometry_revision:u64::from(directory=="glow-flip"),canvas:[w,h],tile_origin:[0,0]},source_precision:precision};
            for line in index.lines() {
                let c:Vec<_>=line.split_whitespace().collect();let name=c[0];let v:Vec<f32>=c[1..].iter().map(|s|s.parse().unwrap()).collect();let mut root=BeautyParams::default();root.smooth=[v[1],v[2],v[3],v[0]];root.repair[2]=v[4];let p=GlowParams::try_from(&root).unwrap();let plan=GlowPlan::new(w,h,&p,MaskCoverage::Present).unwrap();
                let owned:Vec<_>=plan.keys.iter().map(|key|pool.acquire(&ctx.device,*key).unwrap()).collect();let resources=(!plan.is_identity()).then(||GlowResources {images:owned.iter().map(|t|&t.texture).collect(),high_lut:(plan.asset_bytes()>0).then_some((&table,1))});
                let node=GlowNode::new(&pass,p,inputs,resources).unwrap();assert_eq!(node.parameters(),bytemuck::bytes_of(&p));let mut encoder=ctx.device.create_command_encoder(&Default::default());node.encode(&ctx.device,&mut encoder,&input,&output).unwrap();let bytes=if node.is_identity() {ctx.queue.submit(Some(encoder.finish()));source.clone()} else {read(&ctx,encoder,&output)};drop(node);
                for (a,b) in bytes.chunks_exact(8).zip(source.chunks_exact(8)) {assert_eq!(&a[6..8],&b[6..8],"glow alpha");}
                let actual=encoded_rgb(&bytes);let reference=dir.join(reference_fixture::name(&format!("{name}.reference.rgb8")));assert!(provenance.contains(&sha(&reference)));let mut expected=fs::read(reference).unwrap();
                if directory=="glow-hdr" {for pixel in 0..(w*h) as usize {for channel in 0..3 {let o=pixel*8+channel*2;let original=half::f16::from_bits(u16::from_le_bytes(source[o..o+2].try_into().unwrap())).to_f32();if original>1. {let v=expected[pixel*3+channel] as f32/255.;let linear=if v<=0.04045 {v/12.92} else {((v+0.055)/1.055).powf(2.4)};let correct=half::f16::from_f32(linear+(original-1.));let observed=u16::from_le_bytes(bytes[o..o+2].try_into().unwrap());assert!(observed.abs_diff(correct.to_bits())<=1,"glow HDR residual: {name} {pixel}/{channel}");let x=correct.to_f32();let encoded=if x<=0.0031308 {x*12.92} else {1.055*x.powf(1./2.4)-0.055};expected[pixel*3+channel]=(encoded.clamp(0.,1.)*255.+0.5).floor() as u8;}}}}
                let mut max=0u8;let mut square=0u64;let mut diff=Vec::new();for (a,b) in actual.iter().zip(&expected) {let d=a.abs_diff(*b);max=max.max(d);square+=u64::from(d)*u64::from(d);diff.push(d.saturating_mul(16));}let psnr=if square==0 {f64::INFINITY} else {10.*(255f64.powi(2)/(square as f64/actual.len() as f64)).log10()};let gate=if plan.is_identity() {65.} else {52.};let ok=max<=1&&psnr>=gate;eprintln!("water glow {directory} {precision:?} {name}: max={max} psnr={psnr:.4}");
                let label=format!("{name}-{precision:?}");ppm(&dir.join(format!("{label}-gpu.ppm")),&actual,w,h);ppm(&dir.join(reference_fixture::name(&format!("{name}-reference.ppm"))),&expected,w,h);ppm(&dir.join(format!("{label}-diff-x16.ppm")),&diff,w,h);fs::write(dir.join(format!("{label}.gpu.f16")),bytes).unwrap();results.push((ok,format!("{{\"case\":\"{name}\",\"precision\":\"{precision:?}\",\"max_delta\":{max},\"psnr_db\":{},\"temporary_bytes\":{},\"physical_textures\":{},\"passed\":{ok}}}",if psnr.is_finite() {psnr.to_string()} else {"null".into()},plan.temporary_bytes(),plan.keys.len())));
                for t in owned {pool.recycle(t);}assert!(pool.allocated_bytes()<=DEFAULT_TEXTURE_BUDGET);
            }
            let p=GlowParams {glow:[100.,0.,0.,0.],..Default::default()};let plan=GlowPlan::new(w,h,&p,MaskCoverage::Present).unwrap();assert!(GlowNode::new(&pass,p,inputs,None).is_err());let empty=GlowInputs {beauty:BeautyInputs {coverage:MaskCoverage::Empty,..inputs.beauty},..inputs};assert!(GlowNode::new(&pass,p,empty,None).unwrap().is_identity());let tiled=GlowInputs {beauty:BeautyInputs {tile_origin:[1,0],..inputs.beauty},..inputs};assert!(GlowNode::new(&pass,p,tiled,None).is_err());
            let mut tiny=TexturePool::new(plan.temporary_bytes()-1);let mut allocations=Vec::new();let mut refused=false;for key in &plan.keys {match tiny.acquire(&ctx.device,*key) {Ok(t)=>allocations.push(t),Err(_)=> {refused=true;break;}}}assert!(refused);for t in allocations {tiny.discard(t);}tiny.trim(true);assert_eq!(tiny.allocated_bytes(),0);assert!(pool.reuse_count()>0);
        }
        let all=results.iter().all(|r|r.0);fs::write(report,format!("{{\"scope\":\"real native Surface-water-deoil root parameter group, not complete S3 factory\",\"reference\":{provenance},\"cases\":[{}]}}",results.iter().map(|r|r.1.as_str()).collect::<Vec<_>>().join(","))).unwrap();assert!(all,"native water-glow gate failed in {directory}");
    }
}
