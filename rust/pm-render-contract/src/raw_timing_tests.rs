use super::*;
use std::sync::{Arc, Barrier};

fn work() -> Result<(), ()> {
    let mut value = 1u64;
    for n in 1..1000 { value = std::hint::black_box(value.wrapping_mul(n).wrapping_add(n)); }
    std::hint::black_box(value);
    Ok(())
}
fn mock_run() -> Result<(), ()> {
    measure(RawPhase::Execution, || {
        measure(RawPhase::InputCopy, work)?;
        measure(RawPhase::OrtRun, work)?;
        measure(RawPhase::OutputCopy, work)
    })
}
#[test]
fn cold_calibration_production_and_replay_are_distinct_nested_intervals() {
    let request = RawRequestScope::start();
    measure(RawPhase::ModelLoad, work).unwrap();
    measure(RawPhase::Calibration, || {
        for _ in 0..3 { mock_run()?; }
        Ok::<_, ()>(())
    }).unwrap();
    mock_run().unwrap();
    measure(RawPhase::Replay, || measure(RawPhase::ReplaySpoolWrite, work)).unwrap();
    let cold = request.finish(true);
    assert!(cold.success);
    assert_eq!((cold.model_load.attempts, cold.model_load.completed), (1, 1));
    assert_eq!((cold.calibration.runs.attempts, cold.calibration.runs.completed), (3, 3));
    assert_eq!((cold.inference.run_attempts, cold.inference.run_completed), (1, 1));
    assert!(cold.calibration.runs.run_ms > 0.0 && cold.inference.run_ms > 0.0);
    assert!(cold.ort_run_ms() <= cold.wall_ms);
    assert!(cold.model_load.wall_ms + cold.calibration.measurement.wall_ms + cold.inference.wall_ms
        + cold.replay.operation.wall_ms <= cold.wall_ms);
    assert!(cold.calibration.runs.wall_ms <= cold.calibration.measurement.wall_ms);
    assert!(cold.inference.input_copy_ms + cold.inference.run_ms + cold.inference.output_copy_ms <= cold.inference.wall_ms);
    assert!(cold.replay.spool_write_ms <= cold.replay.operation.wall_ms);
    assert_eq!(cold.windows.spool_write_ms, 0.0);
    let json = serde_json::to_value(&cold).unwrap();
    assert_eq!(json["calibration"]["runs"]["runAttempts"], 3);
    assert_eq!(json["inference"]["runCompleted"], 1);
    assert_eq!(serde_json::from_value::<RawProfileCounters>(json).unwrap(), cold);

    let replay = RawRequestScope::start();
    measure(RawPhase::Replay, work).unwrap();
    let replay = replay.finish(true);
    assert_eq!(replay.inference, RunStats::default());
    assert_eq!(replay.calibration.runs, RunStats::default());
    assert_eq!(replay.model_load, ModelTiming::default());
    assert_eq!(replay.ort_run_ms(), 0.0);
    assert!(replay.replay.operation.wall_ms > 0.0);
    assert_eq!(RawRequestScope::start().finish(true).ort_run_ms(), 0.0);
}
#[test]
fn publication_success_failure_and_cancel_do_not_double_charge_source_build() {
    let request = RawRequestScope::start();
    measure(RawPhase::Replay, || measure(RawPhase::SourceBuild, work)).unwrap();
    measure(RawPhase::Publication, work).unwrap();
    assert!(measure(RawPhase::Publication, || Err::<(), _>(())).is_err());
    drop(RawTimer::start(RawPhase::Publication));
    let timing = request.finish(false);
    assert!(!timing.success);
    assert_eq!((timing.publication.attempts, timing.publication.completed), (3, 1));
    assert_eq!(timing.source_build.completed, 1);
    assert!(timing.source_build.wall_ms <= timing.replay.operation.wall_ms);
    assert!(timing.replay.operation.wall_ms + timing.publication.wall_ms <= timing.wall_ms);
    assert_eq!(timing.ort_run_ms(), 0.0);
}

#[test]
fn failures_cancellation_and_unscoped_background_work_do_not_report_success() {
    let request = RawRequestScope::start();
    let failure = measure(RawPhase::Execution, || {
        measure(RawPhase::OrtRun, work)?;
        Err::<(), _>(()) // Output validation/cancellation after a real run is not a completed execution.
    });
    assert!(failure.is_err());
    let cancelled = RawTimer::start(RawPhase::Execution);
    drop(cancelled);
    let failed = request.finish(false);
    assert!(!failed.success);
    assert_eq!((failed.inference.attempts, failed.inference.completed), (2, 0));
    assert_eq!((failed.inference.run_attempts, failed.inference.run_completed), (1, 1));
    assert!(failed.inference.run_ms > 0.0);
    mock_run().unwrap(); // No active request: prewarm must not be charged to the next request.
    assert_eq!(RawRequestScope::start().finish(true).inference, RunStats::default());
}
#[test]
fn parallel_and_nested_requests_keep_calibration_and_runs_with_their_owner() {
    let barrier = Arc::new(Barrier::new(3));
    let threads: Vec<_> = (1..=2).map(|count| {
        let barrier = barrier.clone();
        std::thread::spawn(move || {
            let request = RawRequestScope::start();
            barrier.wait();
            if count == 1 {
                measure(RawPhase::Calibration, mock_run).unwrap();
            }
            for _ in 0..count { mock_run().unwrap(); }
            barrier.wait();
            request.finish(true)
        })
    }).collect();
    barrier.wait();
    mock_run().unwrap(); // Background work on another thread has no request owner.
    barrier.wait();
    for (index, thread) in threads.into_iter().enumerate() {
        let result = thread.join().unwrap();
        assert_eq!(result.inference.attempts, index as u64 + 1);
        assert_eq!(result.calibration.runs.attempts, u64::from(index == 0));
        assert!(result.ort_run_ms() <= result.wall_ms);
    }
    let outer = RawRequestScope::start();
    mock_run().unwrap();
    let inner = RawRequestScope::start();
    measure(RawPhase::Calibration, mock_run).unwrap();
    assert_eq!(inner.finish(true).calibration.runs.attempts, 1);
    mock_run().unwrap();
    let outer = outer.finish(true);
    assert_eq!(outer.inference.attempts, 2);
    assert_eq!(outer.calibration.runs.attempts, 0);
}
