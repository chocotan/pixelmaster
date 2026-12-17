use super::*;
use crate::aux::ai_region::{HostTensorBridge, SourceEpoch};
use pm_render_contract::{AiTransform, BayerMetadata, ElementType, MappingDescriptor, MappingRole};
use pm_render_contract::raw_timing::{measure, RawPhase, RawRequestScope};
use std::{sync::{Arc, Barrier}, thread::{self, ThreadId}};

struct CpuMock { owner: ThreadId, calls: u64 }
impl OwnedModelExecutor for CpuMock {
    fn model(&self) -> TensorModel { TensorModel::RawNindBayer }
    fn execute_owned(&mut self, input: OwnedPreparedAiInput) -> Result<OwnedTensorBundle> {
        assert_eq!(thread::current().id(), self.owner, "RAW bridge/cache moved execution to an unscoped thread");
        measure(RawPhase::Execution, || {
            self.calls += 1;
            measure(RawPhase::OrtRun, || {
                OwnedTensorBundle::pack(&input.transaction, TensorDirection::Output, vec![TensorValues {
                    slot: 0, shape: vec![1,3,1024,1024], values: vec![0.25;3*1024*1024],
                }])
            })
        })
    }
}
fn epoch() -> Result<ImageEpoch> {
    Ok(ImageEpoch {
        raw: MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U16, 4,4,1,71,9)?,
        metadata: BayerMetadata { cfa_channels:[[0,1],[3,2]], red_offset:[0,0], black:0,
            channel_black:[0;4], black_pattern_width:0, black_pattern_height:0, black_pattern:vec![],
            white_level:4095, daylight_wb:[1.;4], rgb_cam:[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]],
            orientation:0, crop:[0,0,4,4] },
        model: super::super::ModelIdentity { session:1, weights_sha256:[3;32] },
        transaction: AiTransaction { model:TensorModel::RawNindBayer, request_id:1,
            source_id:71, source_revision:9, source_analysis_revision:5, tensor_revision:7,
            ai_revision:11, auxiliary_revision:13, transform:AiTransform { identity:1,
                output_width:4, output_height:4, source_from_output:[1.,0.,0.,0.,1.,0.] } },
    })
}
fn input(transaction: AiTransaction) -> Result<OwnedPreparedAiInput> {
    let bundle = OwnedTensorBundle::pack(&transaction, TensorDirection::Input, vec![TensorValues {
        slot:0, shape:vec![1,4,512,512], values:vec![0.25;4*512*512],
    }])?;
    Ok(OwnedPreparedAiInput { transaction, bundle })
}
#[test]
fn concurrent_real_bridge_cache_calls_stay_scoped_and_hits_run_zero() -> Result<()> {
    let barrier = Arc::new(Barrier::new(2));
    let workers: Vec<_> = (0..2).map(|_| {
        let barrier = barrier.clone();
        thread::spawn(move || -> Result<()> {
            let epoch = epoch()?;
            let bridge = HostTensorBridge::new(SourceEpoch { source_id:71, source_revision:9, source_analysis_revision:5 })?;
            let mut executor = CpuMock { owner:thread::current().id(), calls:0 };
            let mut cache = PredictionCache::new(&mut executor, &epoch, 64<<20);
            let request = RawRequestScope::start();
            barrier.wait();
            let ticket = bridge.begin(epoch.transaction.clone())?;
            bridge.execute(&ticket, &mut cache, input(epoch.transaction.clone())?)?;
            let cold = request.finish(true);
            assert_eq!((cold.inference.attempts,cold.inference.completed), (1,1));
            assert_eq!((cold.inference.run_attempts,cold.inference.run_completed), (1,1));
            assert!(cold.ort_run_ms()>0. && cold.ort_run_ms()<=cold.wall_ms);
            let request = RawRequestScope::start();
            let mut transaction = epoch.transaction.clone(); transaction.request_id += 1;
            let ticket = bridge.begin(transaction.clone())?;
            bridge.execute(&ticket, &mut cache, input(transaction)?)?;
            let hit = request.finish(true);
            assert_eq!(hit.inference.attempts,0);
            assert_eq!(hit.ort_run_ms(),0.);
            assert_eq!((cache.stats.model_calls,cache.stats.cache_hits),(1,1));
            let request = RawRequestScope::start();
            let mut transaction = epoch.transaction.clone(); transaction.request_id += 2;
            let ticket = bridge.begin(transaction.clone())?;
            bridge.cancel(&ticket, pm_render_contract::AiDiscardReason::Cancelled)?;
            assert!(bridge.execute(&ticket,&mut cache,input(transaction)?).is_err());
            let cancelled = request.finish(false);
            assert!(!cancelled.success);
            assert_eq!(cancelled.inference.completed,0);
            drop(cache);
            assert_eq!(executor.calls,1);
            Ok(())
        })
    }).collect();
    for worker in workers { worker.join().unwrap()?; }
    Ok(())
}
