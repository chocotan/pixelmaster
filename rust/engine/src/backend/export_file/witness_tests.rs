//! CPU-only contract checks for complete admission and locked work-view retry publication.
use super::*;
use super::super::snapshot::{AcceptedGraphNode, WgpuSidecarSnapshot};
use super::super::wgpu_adapter::bounded_export::BoundedExportGuard;
use pm_gpu_engine::export::product_renderer::ProducerPins;

struct Current { checks: Cell<u32> }
impl ExportFileGuard for Current {
    fn check(&self) -> Result<()> { self.checks.set(self.checks.get() + 1); Ok(()) }
    fn commit(&self, publish: &mut dyn FnMut() -> Result<()>) -> Result<()> { self.check()?; publish() }
}
fn backend(amount: Option<f32>) -> BackendRevisionSnapshot {
    BackendRevisionSnapshot::Wgpu {
        source_content: (11, 23, 0),
        sidecars: WgpuSidecarSnapshot { source: (11, 23), mask_bank: 3, ai_mask: 4,
            portrait_mask: 5, active_face: -1, geometry: 6, optical_lut: 13, relight: 14, local_curve: 7, repair: 8,
            repair_strength_bits: 0, analysis_key: Some(9), statistics_key: Some((11,23,0,4,5,-1,0)),
            custom_key: Some((11,23,4,5,10)), local_data_key: Some(12) },
        accepted_graph: vec![AcceptedGraphNode { node: 1, upstream: 23, parameters: 24,
            sidecars: 25, roi: [0,0,1,1,1,1,0] }],
        curves: std::array::from_fn(|_| vec![(0.,0.),(1.,1.)]),
        local_curves: vec![std::array::from_fn(|_| vec![(0.,0.),(1.,1.)])], raw_amount: amount,
    }
}
fn snapshot() -> JobSnapshot {
    let pin = [1;32];
    JobSnapshot { revisions: pm_render_contract::RevisionSnapshot::default(), cancellation_generation: 0,
        pins: ProducerPins { source:pin,analysis:pin,prepared:pin,guide_mips:pin,local_masks:pin,
            repair:pin,warp:pin,curves:pin,dcp:pin,ai_aux:pin,tensor:pin,provider:pin,model:pin,
            executable:pin,shaders:pin,assets:pin,device:pin } }
}
#[test]
fn failed_admission_never_publishes_retry_and_context_keeps_typed_root() {
    let error = bind_retry_witness(anyhow::anyhow!("stale native bounded export witness"), false,
        |_| panic!("stale admission must not read a current snapshot"));
    assert!(error.downcast_ref::<ExportRetryWitness>().is_none());
    let error = bind_retry_witness(anyhow::anyhow!("RAW global host budget exceeded"), true,
        |_| panic!("no locked work evidence must not read a current snapshot"));
    assert!(error.downcast_ref::<ExportRetryWitness>().is_none());
    let root = std::io::Error::other("typed root survives bounded export contexts");
    let error = anyhow::Error::new(root).context(ExportRetryWitness { backend:backend(Some(0.)) });
    assert!(error.is::<std::io::Error>());
}

#[test]
fn only_resource_roots_can_capture_work_and_context_cannot_promote_stale() {
    use pm_gpu_engine::export::product_renderer::ExportWorkError;
    for message in ["stale native bounded export witness", "SDK operation cancelled", "export input changed",
        "source photograph changed", "encoded output exceeded disk reservation", "invalid geometry 384"] {
        let error = ExportWorkError::capture(anyhow::anyhow!(message).context("previous capacity exceeded"),
            || panic!("non-resource failure must not capture a new witness"));
        let error = bind_retry_witness(error, true, |_| panic!("non-resource failure must not bind a witness"));
        assert!(error.downcast_ref::<ExportRetryWitness>().is_none());
        assert_eq!(error.root_cause().to_string(), message);
    }
    for message in ["RAW global host budget exceeded", "RAW retained disk quota exceeded",
        "texture budget exceeded: 100 live bytes + 1 requested > 100",
        "product window exceeds the ONE 384 MiB pool (test)",
        "export tile needs 101 host bytes, budget is 100"] {
        assert!(ExportWorkError::is_resource_failure(&anyhow::anyhow!(message).context("unchanged native root")));
    }
}

#[test]
fn raw_export_retry_binds_own_cache_cleanup_and_rejects_every_external_field() -> Result<()> {
    for amount in [None, Some(0.5), Some(0.)] {
        let original = backend(amount);
        let mut work = original.clone();
        let BackendRevisionSnapshot::Wgpu { accepted_graph, sidecars, .. } = &mut work else { unreachable!() };
        accepted_graph.clear(); sidecars.custom_key = None; sidecars.local_data_key = None;
        let current = Current { checks: Cell::new(0) }; let snapshot = snapshot();
        let old = Guard { backend:&original, current:&current, snapshot:&snapshot, committing:Cell::new(false) };
        old.validate_backend(&original)?;
        let error = old.validate_backend(&work).unwrap_err();
        assert_eq!(error.to_string(), "stale native bounded export witness; changed fields: accepted_graph, sidecars.custom_key, sidecars.local_data_key");
        let published = bind_retry_witness(pm_gpu_engine::export::product_renderer::ExportWorkError::capture(
            anyhow::anyhow!("RAW global host budget exceeded"),
            || pm_gpu_engine::revision_snapshot::GpuRevisionWitness {
                    source_content: (11,23,0), graph_keys: Vec::new(),
                    sidecars: pm_gpu_engine::revision_snapshot::NativeSidecarWitness {
                        source:(11,23),mask_bank:3,ai_mask:4,portrait_mask:5,active_face:-1,
                        geometry:6,optical_lut:13,relight:0,local_curve:7,repair:8,repair_strength_bits:0,analysis_key:Some(9),
                        statistics_key:None,custom_key:None,local_data_key:None,
                    },
                }), true, |_| work.clone());
        assert_eq!(published.root_cause().to_string(), "RAW global host budget exceeded");
        let proof = &published.downcast_ref::<ExportRetryWitness>().expect("admitted own work publishes proof").backend;
        assert_eq!(proof, &work);
        let retry = Guard { backend:proof, current:&current, snapshot:&snapshot, committing:Cell::new(false) };
        retry.validate_backend(&work)?;
        let BackendRevisionSnapshot::Wgpu { source_content, sidecars, curves, local_curves, raw_amount, accepted_graph } = &work else { unreachable!() };
        let mut changed = Vec::new();
        for component in 0..3 {
            let mut source = *source_content;
            match component { 0 => source.0 += 1, 1 => source.1 += 1, _ => source.2 += 1 }
            changed.push(BackendRevisionSnapshot::Wgpu { source_content:source, sidecars:sidecars.clone(), curves:curves.clone(), local_curves:local_curves.clone(), raw_amount:*raw_amount, accepted_graph:accepted_graph.clone() });
        }
        for field in ["geometry", "mask_bank", "ai_mask", "portrait_mask", "relight", "local_curve", "repair", "active_face", "analysis_key", "statistics_key", "custom_key", "local_data_key", "source", "repair_strength_bits"] {
            let mut candidate = work.clone();
            let BackendRevisionSnapshot::Wgpu { sidecars, .. } = &mut candidate else { unreachable!() };
            match field {
                "geometry" => sidecars.geometry += 1, "mask_bank" => sidecars.mask_bank += 1,
                "ai_mask" => sidecars.ai_mask += 1, "portrait_mask" => sidecars.portrait_mask += 1,
                "relight" => sidecars.relight += 1, "local_curve" => sidecars.local_curve += 1, "repair" => sidecars.repair += 1,
                "active_face" => sidecars.active_face += 1, "analysis_key" => sidecars.analysis_key = None,
                "statistics_key" => sidecars.statistics_key = None, "custom_key" => sidecars.custom_key = Some((1,2,3,4,5)),
                "local_data_key" => sidecars.local_data_key = Some(77), "source" => sidecars.source.1 += 1,
                "repair_strength_bits" => sidecars.repair_strength_bits += 1, _ => unreachable!(),
            }
            changed.push(candidate);
        }
        for field in 0..4 {
            let mut candidate = work.clone();
            let BackendRevisionSnapshot::Wgpu { curves, local_curves, raw_amount, accepted_graph, .. } = &mut candidate else { unreachable!() };
            match field { 0 => curves[0][0].1 = 0.1, 1 => local_curves[0][0][0].1 = 0.1,
                2 => *raw_amount = Some(0.25), _ => accepted_graph.push(AcceptedGraphNode { node:1,upstream:1,parameters:1,sidecars:1,roi:[0;7] }) }
            changed.push(candidate);
        }
        for candidate in changed {
            let checks = current.checks.get();
            let error = retry.validate_backend(&candidate).unwrap_err();
            assert!(error.to_string().starts_with("stale native bounded export witness; changed fields:"));
            assert_eq!(current.checks.get(), checks, "changed backend reached SDK/commit checks");
        }
    }
    Ok(())
}
