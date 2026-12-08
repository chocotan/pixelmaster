use super::{fixtures::*,support::*};
use pm_gpu_engine::{export::{SourceDescriptor,SourceReader,SourceWindow}, passes::s1_geometry::{source_bounds_gpu,window::*,SourceWindowFactory}, texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET},GpuContext};
use pm_render_contract::{ElementType,RenderExtent,SourceEncoding};
use std::sync::atomic::AtomicBool;
#[test]
fn production_bounds_composition_and_domain_validation() {
    let source=source_bounds_gpu::shader_source();
    let module=naga::front::wgsl::parse_str(&source).unwrap_or_else(|e|panic!("{}",e.emit_to_string(&source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&module).unwrap();
    let uniform=module.types.iter().find(|(_,ty)|ty.name.as_deref()==Some("Params")).unwrap().1;
    match uniform.inner {naga::TypeInner::Struct{span,..}=>assert_eq!(span,176),_=>panic!("S1 uniform must be a struct")}
    assert!(!source.contains("fn main("));assert!(source.contains("fn sample_geometry("));
    assert!(source.len()<30000);
    let base_source=std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders/s1_geometry.wgsl")).unwrap();
    for format in [wgpu::TextureFormat::Rgba16Float,wgpu::TextureFormat::Rgba32Float] {
        let actual=pm_gpu_engine::passes::s1_geometry::GeometryPass::shader_source_for_format(format).unwrap();
        assert_eq!(actual,pm_gpu_engine::passes::s1_geometry::GeometryPass::shader_source_from_components(&base_source,format).unwrap());
        let module=naga::front::wgsl::parse_str(&actual).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
    assert!(pm_gpu_engine::passes::s1_geometry::GeometryPass::shader_source_for_format(wgpu::TextureFormat::Rgba8Unorm).is_err());
    let base=cases()[0].domain;assert!(base.validate().is_ok());
    let mut bad=base;bad.mip.extent[0]-=1;assert!(bad.validate().is_err());
    bad=base;bad.mip.level=32;assert!(bad.validate().is_err());
    bad=base;bad.mip=WholeSourceMip{extent:[1,1],level:31};assert!(bad.validate().is_err());
    bad=base;bad.render_extent=[0,3];assert!(bad.validate().is_err());
    bad=base;bad.render_origin=[i32::MIN,0];assert!(bad.validate().is_err());
    bad=base;bad.geometry.distortion=f32::NAN;assert!(bad.validate().is_err());
    bad=base;bad.geometry.crop_affine=Some([1.,2.,0.,2.,4.,0.]);assert!(bad.validate().is_err());
}
#[test]
fn source_reader_gathers_original_bytes_without_conversion() {
    for element_type in [ElementType::F16,ElementType::F32] {
        let descriptor=SourceDescriptor{extent:RenderExtent::source(7,5).unwrap(),identity:(5,9),encoding:SourceEncoding::LinearSrgb,element_type};
        let bpp=descriptor.bytes_per_pixel().unwrap() as usize;let stride=7*bpp+16;
        let original=(0..stride*5).map(|i|(i*37+113) as u8).collect::<Vec<_>>();
        let window=SourceWindow{origin:[2,1],extent:RenderExtent::source(3,2).unwrap()};
        let mut reader=pm_gpu_engine::export::SliceSource::new(descriptor,&original,stride).unwrap();
        let mut gathered=vec![0;window.byte_len(descriptor).unwrap()];reader.read_window(window,&mut gathered).unwrap();
        let expected=[&original[stride+2*bpp..stride+5*bpp],&original[2*stride+2*bpp..2*stride+5*bpp]].concat();
        assert_eq!(gathered,expected);assert_eq!(reader.descriptor(),descriptor);
        assert!(reader.read_window(window,&mut gathered[..3]).is_err());
    }
}
struct Reader { descriptor:SourceDescriptor, calls:u32, mutate:bool, fail:bool, cancel:Option<std::sync::Arc<AtomicBool>> }
impl SourceReader for Reader {
    fn descriptor(&self)->SourceDescriptor{self.descriptor}
    fn read_window(&mut self,_:SourceWindow,dst:&mut[u8])->anyhow::Result<()> {
        self.calls+=1;if self.fail{anyhow::bail!("expected I/O failure")};
        if self.mutate{self.descriptor.identity.1+=1;}
        if let Some(cancel)=&self.cancel{cancel.store(true,std::sync::atomic::Ordering::Release);}
        dst.fill(0);Ok(())
    }
}
#[test]
#[ignore="explicit GPU; ml/tools/verify_source_window.sh"]
fn gpu_budget_stale_alias_device_cancel_and_density_contracts() {
    let ctx=GpuContext::new().unwrap();let factory=SourceWindowFactory::new(&ctx.device,wgpu::TextureFormat::Rgba32Float).unwrap();
    assert!(SourceWindowFactory::new(&ctx.device,wgpu::TextureFormat::Rgba8Unorm).is_err());
    let case=&cases()[0];let domain=case.domain;
    let desc=SourceDescriptor{extent:RenderExtent::source(domain.mip.extent[0],domain.mip.extent[1]).unwrap(),identity:(19,23),encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32};
    let cancel=AtomicBool::new(false);let mut pool=TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    pool.reserve_staging(128).unwrap();pool.reserve_sidecars(256).unwrap();pool.reserve_pipeline_assets(512).unwrap();
    let baseline=pool.allocated_bytes();
    let binding=factory.preflight(&ctx,&mut pool,domain,desc,None,None,SourceWindowBudget::default(),&cancel).unwrap();
    assert_eq!(pool.allocated_bytes(),baseline);
    assert!(pool.peak_allocated_bytes()>=baseline+source_bounds_gpu::BOUNDS_GPU_BYTES);
    let mut insufficient=TexturePool::new(source_bounds_gpu::BOUNDS_GPU_BYTES-1);
    assert!(factory.preflight(&ctx,&mut insufficient,domain,desc,None,None,SourceWindowBudget::default(),&cancel).is_err());assert_eq!(insufficient.allocated_bytes(),0);
    assert_eq!(insufficient.peak_allocated_bytes(),0,"refusal happens before allocating preflight buffers");
    let mut host_budget=SourceWindowBudget::default();host_budget.host_limit=source_bounds_gpu::BOUNDS_HOST_BYTES-1;
    assert!(factory.preflight(&ctx,&mut pool,domain,desc,None,None,host_budget,&cancel).is_err());assert_eq!(pool.allocated_bytes(),baseline);
    let stopped=AtomicBool::new(true);assert!(factory.preflight(&ctx,&mut pool,domain,desc,None,None,SourceWindowBudget::default(),&stopped).is_err());
    let mut wrong=desc;wrong.encoding=SourceEncoding::GammaSrgb;assert!(factory.preflight(&ctx,&mut pool,domain,wrong,None,None,SourceWindowBudget::default(),&cancel).is_err());
    wrong=desc;wrong.extent.width-=1;assert!(factory.preflight(&ctx,&mut pool,domain,wrong,None,None,SourceWindowBudget::default(),&cancel).is_err());
    wrong=desc;wrong.element_type=ElementType::U8;assert!(factory.preflight(&ctx,&mut pool,domain,wrong,None,None,SourceWindowBudget::default(),&cancel).is_err());
    let output=texture(&ctx,domain.render_extent,wgpu::TextureFormat::Rgba32Float);
    let fields=texture(&ctx,domain.render_extent,wgpu::TextureFormat::Rgba32Float);
    let mut reader=Reader{descriptor:desc,calls:0,mutate:false,fail:false,cancel:None};
    let mut tiny=TexturePool::new(32);
    assert!(factory.render(&ctx,&mut tiny,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&fields,0)),None,None,SourceWindowBudget::default(),&cancel).is_err());
    assert_eq!(reader.calls,0);assert_eq!(tiny.allocated_bytes(),0);
    let no_host=SourceWindowBudget{resident_host_bytes:0,host_limit:0};
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),None,None,None,no_host,&cancel).is_err());
    assert_eq!(reader.calls,0);assert_eq!(pool.allocated_bytes(),baseline);
    let gather_only=SourceWindowBudget{resident_host_bytes:0,host_limit:binding.window().byte_len(desc).unwrap() as u64+176};
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),None,None,None,gather_only,&cancel).is_err());
    assert_eq!(reader.calls,0);assert_eq!(pool.allocated_bytes(),baseline);
    let wrong_output=texture(&ctx,domain.render_extent,wgpu::TextureFormat::Rgba16Float);
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&wrong_output,0),None,None,None,SourceWindowBudget::default(),&cancel).is_err());
    let wrong_fields=texture(&ctx,[3,2],wgpu::TextureFormat::Rgba32Float);
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&wrong_fields,0)),None,None,SourceWindowBudget::default(),&cancel).is_err());
    assert_eq!(reader.calls,0);
    assert!(factory.preflight(&ctx,&mut pool,domain,desc,Some(GeometryWindowTexture::new(&ctx.device,&output,1)),None,SourceWindowBudget::default(),&cancel).is_err());
    assert_eq!(pool.allocated_bytes(),baseline);
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&output,0)),None,None,SourceWindowBudget::default(),&cancel).is_err());assert_eq!(reader.calls,0);
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&fields,0)),None,None,SourceWindowBudget::default(),&stopped).is_err());assert_eq!(reader.calls,0);
    reader.descriptor.identity.1+=1;
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&fields,0)),None,None,SourceWindowBudget::default(),&cancel).is_err());assert_eq!(reader.calls,0);
    reader.descriptor=desc;reader.mutate=true;
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&fields,0)),None,None,SourceWindowBudget::default(),&cancel).is_err());assert_eq!(reader.calls,1);assert_eq!(pool.allocated_bytes(),baseline);
    reader.descriptor=desc;reader.mutate=false;reader.fail=true;
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&fields,0)),None,None,SourceWindowBudget::default(),&cancel).is_err());assert_eq!(pool.allocated_bytes(),baseline);
    reader.fail=false;let during=std::sync::Arc::new(AtomicBool::new(false));reader.cancel=Some(during.clone());
    let seeded=vec![0.25f32;(domain.render_extent[0]*domain.render_extent[1]*4) as usize];
    upload(&ctx,&output,bytemuck::cast_slice(&seeded),16);
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),None,None,None,SourceWindowBudget::default(),&during).is_err());
    assert_eq!(read(&ctx,&output),bytemuck::cast_slice::<f32,u8>(&seeded));
    assert_eq!(pool.allocated_bytes(),baseline);reader.cancel=None;
    let warp_tex=texture(&ctx,[7,7],wgpu::TextureFormat::Rg32Float);let warp=GeometryWindowTexture::new(&ctx.device,&warp_tex,1);
    let warped=factory.preflight(&ctx,&mut pool,domain,desc,Some(warp),None,SourceWindowBudget::default(),&cancel).unwrap();
    reader.calls=0;reader.fail=false;
    assert!(factory.render(&ctx,&mut pool,&warped,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&fields,0)),Some(GeometryWindowTexture::new(&ctx.device,&warp_tex,2)),None,SourceWindowBudget::default(),&cancel).is_err());assert_eq!(reader.calls,0);
    let person_tex=texture(&ctx,[5,3],wgpu::TextureFormat::Rgba8Unorm);
    let person=GeometryWindowTexture::new(&ctx.device,&person_tex,4);
    let masked=factory.preflight(&ctx,&mut pool,domain,desc,None,Some(person),SourceWindowBudget::default(),&cancel).unwrap();
    assert!(factory.render(&ctx,&mut pool,&masked,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),None,None,Some(GeometryWindowTexture::new(&ctx.device,&person_tex,5)),SourceWindowBudget::default(),&cancel).is_err());
    assert_eq!(reader.calls,0);
    let w=binding.window();let width=w.extent.width+2;let extent=RenderExtent::source(width,w.extent.height).unwrap();
    let a=binding.with_window(SourceWindow{origin:[w.origin[0]-1,w.origin[1]],extent}).unwrap();
    let b=binding.with_window(SourceWindow{origin:[w.origin[0]-2,w.origin[1]],extent}).unwrap();
    assert_ne!(a.cache_key(wgpu::TextureFormat::Rgba32Float,true),b.cache_key(wgpu::TextureFormat::Rgba32Float,true));
    assert_ne!(a.cache_key(wgpu::TextureFormat::Rgba16Float,true),a.cache_key(wgpu::TextureFormat::Rgba32Float,true));
    assert_ne!(a.cache_key(wgpu::TextureFormat::Rgba32Float,false),a.cache_key(wgpu::TextureFormat::Rgba32Float,true));
    let bytes=bytemuck::cast_slice::<f32,u8>(&source(case)).to_vec();
    assert_eq!(render(&ctx,&factory,&mut pool,&a,&bytes,None,None,wgpu::TextureFormat::Rgba32Float),render(&ctx,&factory,&mut pool,&b,&bytes,None,None,wgpu::TextureFormat::Rgba32Float));
    let other=GpuContext::new().unwrap();
    assert!(factory.preflight(&other,&mut pool,domain,desc,None,None,SourceWindowBudget::default(),&cancel).is_err());
    assert!(factory.render(&other,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),None,None,None,SourceWindowBudget::default(),&cancel).is_err());
    let foreign=texture(&other,[7,7],wgpu::TextureFormat::Rg32Float);
    assert!(factory.preflight(&ctx,&mut pool,domain,desc,Some(GeometryWindowTexture::new(&other.device,&foreign,1)),None,SourceWindowBudget::default(),&cancel).is_err());
    let foreign_output=texture(&other,domain.render_extent,wgpu::TextureFormat::Rgba32Float);
    assert!(factory.render(&ctx,&mut pool,&binding,&mut reader,GeometryWindowTexture::new(&other.device,&foreign_output,0),None,None,None,SourceWindowBudget::default(),&cancel).is_err());
    assert_eq!(pool.allocated_bytes(),baseline);ctx.check().unwrap();other.check().unwrap();
}
