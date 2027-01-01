use pm_gpu_engine::{
    passes::portrait_beauty::{
        glow::{GlowParams, GlowPlan},
        resource_plan::MaskCoverage,
    },
    uniforms::beauty::BeautyParams,
};

#[test]
fn root_glow_contract_rejects_other_active_operators() {
    let mut root=BeautyParams::default();root.smooth[3]=73.;root.smooth[0]=25.;root.smooth[2]=30.;root.repair[2]=50.;let p=GlowParams::try_from(&root).unwrap();assert_eq!(p.glow[0],73.);assert_eq!(p.surface.effects,[25.,50.,30.,50.]);
    root.moisturize[0]=10.;assert!(GlowParams::try_from(&root).is_err());root.moisturize[0]=0.;root.unify[1]=20.;assert!(GlowParams::try_from(&root).is_err());
    assert!(GlowPlan::new(127,67,&p,MaskCoverage::Empty).unwrap().is_identity());assert!(GlowPlan::new(127,67,&GlowParams::default(),MaskCoverage::Present).unwrap().is_identity());
}
