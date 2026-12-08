//! Original F16 -> independently qualified mip -> existing shared S1/S3, no Native feed.
#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
use super::{exact, io, support::*};
use crate::{GpuContext, passes::{
    s1_geometry::{SourceWindowFactory,window::*},
    portrait_beauty::statistics::*},
    uniforms::{geometry::GeometryParams,skin::ActiveFace},
    texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET}};
use pm_gpu_engine::export::{SourceDescriptor,SourceWindow};
use pm_render_contract::{RenderExtent,SourceEncoding,ElementType};
use pm_gpu_engine::passes::skin_tone::{SkinMeanPixels,SkinMeanSource};
use std::{fs,sync::atomic::AtomicBool};
#[test]
#[ignore="selected DCP actual source/parameter diagnostic, no Native input"]
fn original_dcp_source_shared_s0_s1_s3_checkpoints() {
    let ctx=GpuContext::new().unwrap();
    let old=root().join("ml/qa/wgpu-phase3/raw-dcp-runtime/implementation/dual-look-curve");
    let original=fs::read(old.join("amount-0-local-s3.source.f16")).unwrap();
    let rgba:Vec<[f32;4]>=original.chunks_exact(8).map(|p|std::array::from_fn(|c| {
        let v=half::f16::from_le_bytes(p[c*2..c*2+2].try_into().unwrap()).to_f32();assert!(v.is_finite());
        if c==3 {v.clamp(0.,1.)}else{v.max(0.)}
    })).collect();
    let base=qa().join("dcp-generated");let dir=base.join("dcp-local-s3");fs::create_dir_all(&dir).unwrap();
    let at=|x:usize,y:usize|rgba[y.min(126)*257+x.min(256)];
    let mut values=Vec::new();
    for y in 0..64 {for x in 0..129 {
        let taps=[at(x*2,y*2),at(x*2+1,y*2),at(x*2,y*2+1),at(x*2+1,y*2+1)];
        values.push(std::array::from_fn::<f32,4,_>(|c|((taps[0][c]+taps[1][c])+taps[2][c]+taps[3][c])*0.25));
    }}
    let mip_bytes=bytemuck::cast_slice::<[f32;4],u8>(&values).to_vec();
    fs::write(dir.join("source-mip.f32"),&mip_bytes).unwrap();
    let descriptor=SourceDescriptor {extent:RenderExtent {width:129,height:64},identity:(7,2),encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32};
    let mut reader=pm_gpu_engine::export::SliceSource::new(descriptor,&mip_bytes,129*16).unwrap();
    let mut pool=TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let output=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);
    let fields=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);
    let factory=SourceWindowFactory::new(&ctx.device,wgpu::TextureFormat::Rgba32Float).unwrap();
    let warp=io::texture(&ctx.device,17,13,wgpu::TextureFormat::Rg32Float);
    let warp_bytes=fs::read(old.join("amount-0-local-s3.warp")).unwrap();
    assert_eq!(warp_bytes,vec![0;17*13*8]);
    ctx.queue.write_texture(warp.as_image_copy(),&warp_bytes,wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(17*8),rows_per_image:Some(13)},warp.size());
    let warp_view=Some(GeometryWindowTexture::new(&ctx.device,&warp,1));
    let domain=GeometryWindowDomain {geometry:GeometryParams {full_size:[257,127],canvas_size:[127,63],..Default::default()},
        render_origin:[0,0],render_extent:[127,63],mip:WholeSourceMip {extent:[129,64],level:1}};
    let cancel=AtomicBool::new(false);let budget=SourceWindowBudget::default();
    let binding=factory.preflight(&ctx,&mut pool,domain,descriptor,warp_view,None,budget,&cancel).unwrap()
        .with_window(SourceWindow {origin:[0,0],extent:descriptor.extent}).unwrap();
    factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,1),
        Some(GeometryWindowTexture::new(&ctx.device,&fields,1)),warp_view,None,budget,&cancel).unwrap();
    fs::write(dir.join("source32.f32"),io::read(&ctx,ctx.device.create_command_encoder(&Default::default()),&output)).unwrap();
    fs::write(dir.join("fields.f32"),io::read(&ctx,ctx.device.create_command_encoder(&Default::default()),&fields)).unwrap();
    let face=fs::read(old.join("amount-0-local-s3.face")).unwrap();let semantics=fs::read(old.join("amount-0-local-s3.bank")).unwrap();
    fs::write(dir.join("face.u8"),&face).unwrap();fs::write(dir.join("semantic.u8"),&semantics).unwrap();fs::write(dir.join("lookup.u8"),[0;4]).unwrap();
    let key=StatisticsKey::new([7,2],1,1,1,ActiveFace::All,StatisticsOrigin::Original).unwrap();
    let stats=measure_portrait_statistics(StatisticsSource {pixels:SkinMeanSource {extent:[257,127],pixels:SkinMeanPixels::LinearF32(&rgba)},origin:StatisticsOrigin::Original},
        Some(StatisticsMask {extent:[43,23],channels:4,bytes:&face}),Some(StatisticsMask {extent:[43,23],channels:68,bytes:&semantics}),key).unwrap().unwrap();
    fs::write(dir.join(&reference_fixture::name("stats.reference.f32")),std::iter::once(stats.mean().mean_luma()).chain(stats.body_deltas().iter().flatten().copied()).flat_map(f32::to_le_bytes).collect::<Vec<_>>()).unwrap();
    let mut c=Case::load_at("dcp-local-s3 127 63 43 23 0 19 55 50 0 0 55 50 0 0 50 0 0 0 0 0 0 0 0 0 0 0 0 0 0",&base);
    c.stats=stats.clone();c.epoch.prepared.mip_extent=RenderExtent {width:257,height:127};
    let bytes=exact::whole(&ctx,&mut pool,&c);let plan=c.plan(31);
    let mut index=String::from("id\tname\tformat\tfile\n");
    for (id,image) in plan.composition().images.iter().enumerate() {
        if let Some(raw)=bytes.get(&id) {let file=format!("{id}-{}.bin",image.name.replace(' ',"-"));fs::write(dir.join(&file),raw).unwrap();
            index+=&format!("{id}\t{}\t{:?}\t{file}\n",image.name,image.key.format);}
    }
    fs::write(dir.join("stages.tsv"),index).unwrap();fs::write(dir.join("s3-final.f32"),bytes.get(&plan.composition().images.len()).unwrap()).unwrap();
    assert_eq!(pool.allocated_bytes(),0);
    for (variant,source_bytes) in super::dcp_s1_probe::run(&ctx,&dir,&mip_bytes,&warp,false) {
        if variant=="original" {continue;}
        let name=format!("dcp-local-s3-{variant}");let vd=base.join(&name);fs::create_dir_all(&vd).unwrap();
        fs::write(vd.join("source32.f32"),&source_bytes).unwrap();
        for file in ["fields.f32","face.u8","semantic.u8","lookup.u8",&reference_fixture::name("stats.reference.f32")] {fs::copy(dir.join(file),vd.join(file)).unwrap();}
        let mut candidate=Case::load_at(&format!("{name} 127 63 43 23 0 19 55 50 0 0 55 50 0 0 50 0 0 0 0 0 0 0 0 0 0 0 0 0 0"),&base);
        candidate.stats=stats.clone();candidate.epoch.prepared.mip_extent=RenderExtent {width:257,height:127};
        let stages=exact::whole(&ctx,&mut pool,&candidate);let plan=candidate.plan(31);
        for (id,image) in plan.composition().images.iter().enumerate() {
            if ["original bytes","HLFreq u8"].contains(&image.name) {fs::write(vd.join(format!("{}.rgba8",image.name.replace(' ',"-"))),&stages[&id]).unwrap();}
        }
        fs::write(vd.join("s3-final.f32"),&stages[&plan.composition().images.len()]).unwrap();
        assert_eq!(pool.allocated_bytes(),0);
    }
    let wd=base.join("dcp-warp-repair");fs::create_dir_all(&wd).unwrap();
    let warp_bytes=fs::read(old.join("amount-0-warp-repair.warp")).unwrap();
    assert_eq!(warp_bytes.len(),17*13*8);
    ctx.queue.write_texture(warp.as_image_copy(),&warp_bytes,wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(17*8),rows_per_image:Some(13)},warp.size());
    let warp_view=Some(GeometryWindowTexture::new(&ctx.device,&warp,2));
    let flipped=GeometryWindowDomain {geometry:GeometryParams {crop_affine:Some([-257.,0.,257.,0.,127.,0.]),..domain.geometry},..domain};
    let binding=factory.preflight(&ctx,&mut pool,flipped,descriptor,warp_view,None,budget,&cancel).unwrap()
        .with_window(SourceWindow {origin:[0,0],extent:descriptor.extent}).unwrap();
    factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,2),
        Some(GeometryWindowTexture::new(&ctx.device,&fields,2)),warp_view,None,budget,&cancel).unwrap();
    fs::write(wd.join("source32.f32"),io::read(&ctx,ctx.device.create_command_encoder(&Default::default()),&output)).unwrap();
    let field_bytes=io::read(&ctx,ctx.device.create_command_encoder(&Default::default()),&fields);fs::write(wd.join("fields.f32"),&field_bytes).unwrap();
    for (variant,bytes) in super::dcp_s1_probe::run(&ctx,&wd,&mip_bytes,&warp,true) {
        let composed=super::dcp_repair_probe::compose(&ctx,&old.join("amount-0-warp-repair"),&bytes,&field_bytes);
        fs::write(wd.join(format!("sampled-{variant}.f32")),&composed).unwrap();
    }
    ctx.check().unwrap();
}
