#[path = "support/hlf_prepared_fixture.rs"]
mod prepared_fixture;
#[path = "support/hlf_prepared_gpu.rs"]
mod prepared_gpu;
use pm_gpu_engine::{passes::portrait_beauty::{self, composition::{CompositionPlan, Operation, TextureRef}, hlf_math::{self, Preset}, resource_plan::{BeautyResourcePlan, MaskCoverage}}, uniforms::beauty::BeautyParams};

#[test]
fn prepared_hlf_shader_validates_for_both_boundaries_and_profiles() {
    for format in [wgpu::TextureFormat::Rgba32Float, wgpu::TextureFormat::Rgba16Float] {
        for arithmetic in [portrait_beauty::NativeArithmetic::HostFma, portrait_beauty::NativeArithmetic::CanonicalSse41] {
            for (name, source) in portrait_beauty::composition::shader_sources_with_arithmetic(format, arithmetic).unwrap() {
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
                if name == "frequency" {
                    assert_eq!(module.entry_points.len(), 12);
                    assert!(!source.contains("rgba16float"));
                    assert!(!source.contains("exp("));
                    assert!(source.contains("fn mean64("));
                }
            }
        }
    }
}

#[test]
fn standalone_and_composition_share_byte_dag_and_complete_budget() {
    let mut p = BeautyParams::default();
    assert!(BeautyResourcePlan::new(127, 67, &p, MaskCoverage::Present).unwrap().is_identity());
    p.face_hl = [81., 55., 50., 0.];
    let a = BeautyResourcePlan::new_for_canvas(127, 67, 4688, 7032, &p, MaskCoverage::Present).unwrap();
    let b = CompositionPlan::new_for_canvas(127, 67, 4688, 7032, &p, MaskCoverage::Present).unwrap();
    assert_eq!(a.dispatches as usize, b.dispatch_count());
    assert_eq!(a.temporary_bytes(), b.temporary_bytes()+4);
    assert_eq!(b.asset_bytes(), hlf_math::LUT_BYTES);
    assert!(b.requires_global_reduction()); assert_eq!(b.halo(), 7032);
    assert!(b.operations().iter().any(|o| matches!(o, Operation::Compute(c) if c.entry=="resize_byte" && !c.data.is_empty())));
    for image in &a.images {
        assert!(image.first_dispatch <= image.last_dispatch && image.last_dispatch < a.dispatches);
        assert!(matches!(image.key.format, wgpu::TextureFormat::Rgba8Uint | wgpu::TextureFormat::Rgba32Uint));
    }
    let bytes: u64 = a.allocation_keys().iter().map(|k| u64::from(k.width)*u64::from(k.height)*if k.format==wgpu::TextureFormat::Rgba32Uint {16} else {4}).sum();
    assert_eq!(a.temporary_bytes(), bytes);
    for pair in a.images.iter().enumerate().flat_map(|(i,left)| a.images[i+1..].iter().map(move |right| (left,right))) {
        if a.allocation_slot(pair.0.id)==a.allocation_slot(pair.1.id) {assert!(pair.0.last_dispatch<pair.1.first_dispatch || pair.1.last_dispatch<pair.0.first_dispatch);}
    }
    p.smooth[0]=20.; assert!(BeautyResourcePlan::new(127, 67, &p, MaskCoverage::Present).is_err());
    assert!(BeautyResourcePlan::new(127, 67, &p, MaskCoverage::Empty).unwrap().is_identity());
}

#[test]
fn both_presets_share_unchanged_source_and_mask_once() {
    let p=BeautyParams {face_hl:[50., 55., 40., 0.],body_hl:[60., 65., 70., 0.],..Default::default()};
    let plan=CompositionPlan::new_for_canvas(127,67,2048,1024,&p,MaskCoverage::Present).unwrap();
    let frequency:Vec<_>=plan.operations().iter().filter_map(|op|match op {Operation::Compute(c) if c.module=="frequency"=>Some(c),_=>None}).collect();
    let reconstruct:Vec<_>=frequency.iter().filter(|c|c.entry=="reconstruct_byte").collect();
    assert_eq!(reconstruct.len(),2);
    let binding=|c:&portrait_beauty::composition::Compute,binding|c.textures.iter().find(|(b,_)|*b==binding).unwrap().1;
    assert_eq!(binding(reconstruct[0],0),binding(reconstruct[1],0));
    let combine=frequency.last().unwrap();assert_eq!(combine.entry,"combine_byte");
    assert_eq!(binding(combine,0),binding(reconstruct[0],0));
    assert_eq!(frequency.iter().filter(|c|c.entry=="combine_byte").count(),1);
    assert_eq!(u32::from_ne_bytes(reconstruct[0].uniform[16..20].try_into().unwrap()),0);
    assert_eq!(u32::from_ne_bytes(reconstruct[1].uniform[16..20].try_into().unwrap()),1);
    assert_ne!(reconstruct[0].uniform,reconstruct[1].uniform);
    assert!(matches!(binding(combine,1),TextureRef::Image(_)));
    assert!(reconstruct.iter().all(|c|c.table));
    let data_bytes:u64=frequency.iter().map(|c|c.data.len() as u64).sum();
    assert!(data_bytes>0);assert!(plan.uniform_bytes()>data_bytes);
}

#[test]
fn all_six_project_controls_have_observable_prepared_routes() {
    let size=[24u32,18];
    let source:Vec<_>=(0..size[0]*size[1]).map(|i| {
        let x=i%size[0];let y=i/size[0];
        let v=(70+((x*31+y*17)%130)) as u8;[v,v.saturating_add(25),v.saturating_sub(20)]
    }).collect();
    let mask=vec![255u8;source.len()];
    for preset in [Preset::Face,Preset::Body] {
        let run=|amount, high, low|hlf_math::prepared(&source,&mask,None,size,hlf_math::resolve(size,[1024,768],preset,low),amount,high,0.5).unwrap().output;
        let baseline=run(0.5,0.55,0.5);
        assert_eq!(run(0.,0.55,0.5),source);
        assert_ne!(run(1.,0.55,0.5),baseline,"amount {preset:?}");
        assert_ne!(run(0.5,0.8,0.5),baseline,"high {preset:?}");
        assert_ne!(run(0.5,0.55,1.),baseline,"low {preset:?}");
    }
}

#[test]
fn cpu_generated_lut_is_exact_low8_and_has_complete_budget() {
    let packed=hlf_math::packed_brightness_lut();assert_eq!(packed.len() as u64*4,hlf_math::LUT_BYTES);
    for (mean,old) in [(0u8,0u8),(100,100),(255,255),(199,83),(43,244)] {
        let table=hlf_math::brightness_lut(mean,old.saturating_add(2));
        for (i,expected) in table.into_iter().enumerate() {
            let index=(usize::from(mean)*256+usize::from(old))*256+i;
            assert_eq!(((packed[index/4]>>((index%4)*8))&255) as u8,expected);
        }
    }
}
