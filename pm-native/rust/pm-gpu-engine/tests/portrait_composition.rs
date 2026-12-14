#[path="unification/support.rs"]
mod support;
#[path="composition/native.rs"]
mod native;
#[path="composition/diagnostics.rs"]
mod diagnostics;
#[path="composition/contracts.rs"]
mod contracts;
use pm_gpu_engine::{passes::portrait_beauty::{self,composition::*,moisture::byte_shader_sources,resource_plan::MaskCoverage},uniforms::beauty::BeautyParams,GpuContext};
#[test]
fn all_composed_variants_and_physical_lifetimes() {
    for format in [wgpu::TextureFormat::Rgba32Float,wgpu::TextureFormat::Rgba16Float] {
        for (name,source) in shader_sources(format).unwrap().into_iter().chain(byte_shader_sources().into_iter().map(|s|("moisture byte",s))) {
            let module=naga::front::wgsl::parse_str(&source).unwrap_or_else(|e|panic!("{name}: {}",e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::empty()).validate(&module).unwrap_or_else(|e|panic!("{name}: {e}"));
        }
    }
    let mut p=BeautyParams::default();let neutral=CompositionPlan::new(127,67,&p,MaskCoverage::Present).unwrap();assert!(neutral.is_identity());assert_eq!(neutral.reserved_bytes(),0);
    p.smooth[1]=100.;p.face_hl[1]=0.;assert!(!native_enabled(&p));
    p.smooth=[75.,39.,61.,83.];p.repair=[85.,63.,44.,-72.];p.unify=[65.,57.,48.,0.];p.face_hl=[70.,31.,85.,0.];p.body_hl=[50.,72.,12.,0.];p.moisturize=[48.,79.,0.,0.];
    let plan=CompositionPlan::new(127,67,&p,MaskCoverage::Present).unwrap();assert!(!plan.is_identity());assert!(plan.requires_full_canvas());assert!(plan.requires_global_reduction());assert!(plan.allocation_keys.len()<plan.images.len());
    assert_eq!(plan.asset_bytes(),65536+528+portrait_beauty::hlf_math::LUT_BYTES);assert!(plan.uniform_bytes()>0);
    for (a,x) in plan.images.iter().enumerate() {for y in &plan.images[a+1..] {if x.first_dispatch<=y.last_dispatch && y.first_dispatch<=x.last_dispatch {assert_ne!(x.physical_slot,y.physical_slot,"{} aliases {}",x.name,y.name);}}}
    assert_eq!(CompositionPlan::new(127,67,&p,MaskCoverage::Empty).unwrap().reserved_bytes(),0);
    p=BeautyParams::default();p.repair[0]=-50.;let plan=CompositionPlan::new(127,67,&p,MaskCoverage::Present).unwrap();assert_eq!(plan.stages.len(),2);assert_eq!(plan.allocation_keys.len(),2);
}
#[test]
#[ignore="GPU factory validation"]
fn factory_pipelines_validate_on_real_gpu() {
    let ctx=GpuContext::new().unwrap();CompositionPass::new(&ctx.device).unwrap();CompositionPass::with_output_format(&ctx.device,wgpu::TextureFormat::Rgba16Float).unwrap();
}
