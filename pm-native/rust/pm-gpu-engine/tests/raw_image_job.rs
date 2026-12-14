#[path = "raw_image_job/atomic.rs"]
mod atomic;
#[path = "raw_owned_job/fixtures.rs"]
mod fixtures;
use pm_gpu_engine::aux::raw_denoise::job::ModelRuntimeMemory;
use pm_gpu_engine::aux::{ai_region::*, raw_denoise::image::*};
use pm_render_contract::AiDiscardReason;

#[test]
fn checkpoints_reuse_the_real_eight_slot_table_and_receipts_are_exact() {
    let c = fixtures::fixture(0, false, 1.0);
    let p = fixtures::prepared(&c);
    let b = fixtures::bridge();
    let epoch = fixtures::transaction(&p, 0);
    let job = b.begin_private_job(epoch.clone()).unwrap();
    let mut batch = vec![];
    for n in 0..8 {
        let mut t = epoch.clone();
        t.request_id += n;
        batch.push(b.begin_private_ticket(&job, t).unwrap());
    }
    let mut ninth = epoch.clone();
    ninth.request_id += 8;
    assert!(b.begin_private_ticket(&job, ninth.clone()).is_err());
    assert!(b.checkpoint_private(&job, &batch[..7]).is_err());
    let old = b.checkpoint_private(&job, &batch).unwrap();
    assert_eq!((old.checkpoints(), old.tickets()), (1, 8));
    for t in batch {
        assert!(b.check(&t).is_err());
    }
    let t = b.begin_private_ticket(&job, ninth).unwrap();
    assert!(b.check_private_receipt(&job, &old).is_err());
    let final_receipt = b.checkpoint_private(&job, &[t]).unwrap();
    assert!(b.check_private_receipt(&job, &old).is_err());
    let other = fixtures::bridge();
    assert!(other.check_private_receipt(&job, &final_receipt).is_err());
    let mut accepted = vec![7u8];
    assert!(b
        .publish_private(&job, &final_receipt, || -> anyhow::Result<()> {
            anyhow::bail!("final metadata/crop guard")
        })
        .is_err());
    assert_eq!(accepted, vec![7]);
    let job = b.begin_private_job(epoch.clone()).unwrap();
    let mut t = epoch.clone();
    t.request_id += 20;
    let t = b.begin_private_ticket(&job, t).unwrap();
    let receipt = b.checkpoint_private(&job, &[t]).unwrap();
    b.publish_private(&job, &receipt, || {
        accepted = vec![9];
        Ok(())
    })
    .unwrap();
    assert_eq!(accepted, vec![9]);
    assert!(b.publish_private(&job, &receipt, || Ok(())).is_err());
}

#[test]
fn source_analysis_cancel_supersession_and_every_epoch_field_reject_private_work() {
    for field in 0..7 {
        let c = fixtures::fixture(0, false, 1.0);
        let p = fixtures::prepared(&c);
        let b = fixtures::bridge();
        let e = fixtures::transaction(&p, 0);
        let job = b.begin_private_job(e.clone()).unwrap();
        let mut t = e.clone();
        t.request_id += 1;
        match field {
            0 => t.source_id += 1,
            1 => t.source_revision += 1,
            2 => t.source_analysis_revision += 1,
            3 => t.tensor_revision += 1,
            4 => t.ai_revision += 1,
            5 => t.auxiliary_revision += 1,
            _ => t.model = pm_render_contract::TensorModel::Pose,
        }
        assert!(b.begin_private_ticket(&job, t).is_err());
        b.check_private_job(&job).unwrap();
        let ticket = b.begin_private_ticket(&job, e.clone()).unwrap();
        if field == 0 {
            b.cancel(&ticket, AiDiscardReason::Cancelled).unwrap();
            assert!(b.checkpoint_private(&job, &[ticket]).is_err());
        } else {
            let receipt = b.checkpoint_private(&job, &[ticket]).unwrap();
            if field == 1 {
                b.replace_source(SourceEpoch {
                    source_analysis_revision: 6,
                    source_id: 71,
                    source_revision: 9,
                })
                .unwrap();
            } else if field == 2 {
                let mut newer = e.clone();
                newer.request_id += 99;
                newer.ai_revision += 1;
                b.begin(newer).unwrap();
            } else {
                b.discard_private(&job).unwrap();
            }
            assert!(b.check_private_receipt(&job, &receipt).is_err());
        }
    }
}

#[test]
fn complete_crop_planning_is_bounded_for_odd_extents_and_100mp_is_descriptor_only() {
    let c = fixtures::fixture(0, true, 1.0);
    let p = fixtures::prepared(&c);
    let epoch = ImageEpoch {
        transaction: fixtures::transaction(&p, 0),
        raw: c.descriptor,
        metadata: c.metadata,
        model: ModelIdentity {
            session: 1,
            weights_sha256: [1; 32],
        },
    };
    let runtime = ModelRuntimeMemory {
        gpu_bytes: 0,
        host_bytes: 1024 * 1024 * 1024,
    };
    let plan = RawImagePlan::new(epoch.clone(), 1024, 64 * 1024 * 1024, runtime).unwrap();
    let windows: Vec<_> = plan.windows().collect();
    assert_eq!(windows.len(), 4);
    assert_eq!(
        windows.iter().map(|w| w.extent.pixels()).sum::<u64>(),
        u64::from(epoch.metadata.crop[2]) * u64::from(epoch.metadata.crop[3])
    );
    assert!(plan.memory_plan().unwrap().gpu_bytes < 134 * 1024 * 1024);
    let mut huge = epoch.clone();
    huge.raw.width = 10000;
    huge.raw.height = 10000;
    huge.raw.byte_len = 200000000;
    huge.raw.row_stride_bytes = 20000;
    huge.metadata.crop = [0, 0, 10000, 10000];
    let huge = RawImagePlan::new(huge, 1024, 64 * 1024 * 1024, runtime).unwrap();
    assert_eq!(
        plan.memory_plan().unwrap().gpu_bytes,
        huge.memory_plan().unwrap().gpu_bytes
    );
    assert_eq!(huge.windows().count(), 100);
    assert!(RawImagePlan::new(epoch.clone(), 1025, 64 * 1024 * 1024, runtime).is_err());
    assert!(RawImagePlan::new(epoch, 1024, 1, runtime).is_err());
}
