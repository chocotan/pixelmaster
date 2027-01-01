mod raw_owned_job {
    pub mod fixtures;
}
use pm_gpu_engine::aux::raw_denoise::{job::*, PreparedRaw};
use pm_gpu_engine::aux::ai_region::{AiTicket, HostTensorBridge};
use raw_owned_job::fixtures::*;

fn tickets(bridge: &HostTensorBridge, p: &PreparedRaw) -> Vec<AiTicket> {
    p.tile_indices()
        .iter()
        .map(|i| bridge.begin(transaction(p, *i)).unwrap())
        .collect()
}

#[test]
fn maximum_roi_gpu_reservation_stays_bounded_for_100mp_descriptor() {
    let c = fixture(0, true);
    let mut metadata = c.metadata.clone();
    metadata.crop = [0, 0, c.descriptor.width, c.descriptor.height];
    let p = PreparedRaw::new(c.descriptor, &metadata, [0, 0, 1024, 1024]).unwrap();
    let b = bridge();
    let job = RawOwnedJob::new(p.clone(), tickets(&b, &p), 1.0).unwrap();
    let r = job.resource_plan();
    assert_eq!(r.raw_gpu_bytes + r.staging_bytes, 115_392_760);
    assert_eq!(
        r.raw_gpu_bytes + r.staging_bytes + r.upload_bytes,
        132_171_000
    );
    let mut d = c.descriptor;
    d.width = 10000;
    d.height = 10000;
    d.row_stride_bytes = 20000;
    d.byte_len = 200000000;
    metadata.crop = [0, 0, d.width, d.height];
    let hp = PreparedRaw::new(d, &metadata, [0, 0, 1024, 1024]).unwrap();
    let hb = bridge();
    let huge = RawOwnedJob::new(hp.clone(), tickets(&hb, &hp), 1.0).unwrap();
    assert_eq!(r.raw_gpu_bytes, huge.resource_plan().raw_gpu_bytes);
    assert_eq!(r.staging_bytes, huge.resource_plan().staging_bytes);
    assert_eq!(r.upload_bytes, huge.resource_plan().upload_bytes);
}

#[test]
fn public_plan_rejects_mismatched_transactions_and_has_sensor_independent_gpu_peak() {
    let c = fixture(0, false);
    let p = prepared(&c);
    let bridge = bridge();
    let job = RawOwnedJob::new(p.clone(), tickets(&bridge, &p), 1.0).unwrap();
    let runtime = ModelRuntimeMemory {
        host_bytes: 512 * 1024 * 1024,
        gpu_bytes: 0,
    };
    let plan = job.resource_plan();
    let exact = JobReservation {
        gpu_bytes: plan.required_gpu_bytes(runtime).unwrap(),
        host_bytes: plan.required_host_bytes(runtime).unwrap(),
        runtime,
    };
    plan.validate_reservation(exact).unwrap();
    assert!(plan
        .validate_reservation(JobReservation {
            gpu_bytes: exact.gpu_bytes - 1,
            ..exact
        })
        .is_err());
    assert!(plan
        .validate_reservation(JobReservation {
            host_bytes: exact.host_bytes - 1,
            ..exact
        })
        .is_err());
    assert!(plan
        .required_host_bytes(ModelRuntimeMemory {
            host_bytes: 0,
            gpu_bytes: 0
        })
        .is_err());
    assert!(plan
        .required_gpu_bytes(ModelRuntimeMemory {
            gpu_bytes: u64::MAX,
            ..runtime
        })
        .is_err());
    let mut huge = c.descriptor;
    huge.width = 10000;
    huge.height = 10000;
    huge.row_stride_bytes = 20000;
    huge.byte_len = 200000000;
    let mut metadata = c.metadata.clone();
    metadata.crop = [0, 0, 10000, 10000];
    let hp = PreparedRaw::new(huge, &metadata, c.roi).unwrap();
    let hb = self::bridge();
    let hj = RawOwnedJob::new(hp.clone(), tickets(&hb, &hp), 1.0).unwrap();
    assert_eq!(
        plan.required_gpu_bytes(runtime).unwrap(),
        hj.resource_plan().required_gpu_bytes(runtime).unwrap()
    );
    assert!(
        hj.resource_plan().host_bytes > plan.host_bytes,
        "retained integer source must be accounted"
    );

    for field in 0..8 {
        let b = self::bridge();
        let mut t = transaction(&p, 0);
        match field {
            0 => t.model = pm_render_contract::TensorModel::Pose,
            1 => t.transform.identity += 1,
            2 => t.transform.source_from_output[2] += 2.0,
            3 => t.transform.output_width += 2,
            4 => t.source_id += 1,
            5 => t.source_revision += 1,
            6 => t.source_analysis_revision += 1,
            _ => t.request_id = 0,
        }
        if let Ok(ticket) = b.begin(t) {
            assert!(RawOwnedJob::new(p.clone(), vec![ticket], 1.0).is_err());
        }
    }
    let large = fixture(2, true);
    let lp = prepared(&large);
    assert!(lp.tile_indices().len() > 1);
    for field in 0..3 {
        let b = self::bridge();
        let ts = lp
            .tile_indices()
            .iter()
            .enumerate()
            .map(|(n, i)| {
                let mut t = transaction(&lp, *i);
                if n == 1 {
                    match field {
                        0 => t.tensor_revision += 1,
                        1 => t.auxiliary_revision += 1,
                        _ => t.source_analysis_revision += 1,
                    }
                }
                b.begin(t)
            })
            .collect::<anyhow::Result<Vec<_>>>();
        if let Ok(ts) = ts {
            assert!(RawOwnedJob::new(lp.clone(), ts, 1.0).is_err());
        }
    }
    assert!(RawOwnedJob::new(p.clone(), vec![], 1.0).is_err());
    assert!(RawOwnedJob::new(p.clone(), job.tickets().to_vec(), f32::NAN).is_err());
    bridge
        .cancel(
            &job.tickets()[0],
            pm_render_contract::AiDiscardReason::Cancelled,
        )
        .unwrap();
    assert!(RawOwnedJob::new(p, job.tickets().to_vec(), 1.0).is_err());
}
