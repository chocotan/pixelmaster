use super::*;

#[test]
fn historical_process_hwm_is_not_a_second_runtime_allocation() -> Result<()> {
    let gib = 1024 * 1024 * 1024;
    // The two actual failures exceed the unchanged RAW policy before any source charge.
    for measurement in [4_152_840_192, 4_604_518_400] {
        assert!(measurement > 3 * gib);
    }
    // Five GiB of pre-existing application residency and any earlier HWM are not this load.
    assert_eq!(host_estimate(5 * gib, 5 * gib + 512 * 1024 * 1024, 32 * 1024 * 1024, 128 * 1024 * 1024)?,
               544 * 1024 * 1024);
    Ok(())
}

#[test]
fn runtime_estimate_keeps_initialization_peak_and_growth_margin() -> Result<()> {
    // Peak includes model bytes, ORT initialization and warmup, not just final retained RSS.
    assert_eq!(host_estimate(100, 700, 80, 300)?, 680);
    assert_eq!(host_estimate(100, 180, 80, 0)?, 160);
    Ok(())
}

#[test]
fn subsequent_load_does_not_recharge_previous_process_residency() -> Result<()> {
    let first = host_estimate(1_000, 1_600, 100, 512)?;
    let second = host_estimate(1_600, 2_200, 100, 512)?;
    assert_eq!(first, 700);
    assert_eq!(second, first, "earlier session RSS must not be charged as a new allocation");
    Ok(())
}

#[test]
fn invalid_or_unobserved_host_memory_is_not_silently_zero_charged() {
    assert!(host_estimate(10, 9, 1, 0).is_err());
    assert!(host_estimate(10, 10, 0, 0).is_err());
    assert!(host_estimate(0, u64::MAX, 1, 0).is_err());
    assert!(host_estimate(0, 1, 1, u64::MAX).is_err());
    assert_eq!(host_estimate(10, 10, 7, 0).unwrap(), 7);
}

#[test]
fn reused_rss_still_charges_the_actual_retained_host_arena() -> Result<()> {
    assert_eq!(host_estimate(1_000, 1_000, 0, 512)?, 512);
    assert_eq!(host_estimate(1_000, 1_100, 20, 512)?, 532);
    assert_eq!(host_estimate(1_000, 1_600, 20, 512)?, 620,
        "RSS and arena observations overlap and must not be added twice");
    Ok(())
}

#[test]
fn gpu_diagnostics_do_not_subtract_unattributed_process_residency() -> Result<()> {
    // Raw138's charge stays intact until all process owners have actual attribution evidence.
    assert_eq!(gpu_estimate(4_753_752_064, 0, 256 << 20)?, 4_753_752_064);
    assert_eq!(gpu_estimate(700, 80, 300)?, 780);
    assert_eq!(gpu_estimate(180, 80, 700)?, 780);
    assert_eq!(gpu_estimate(0, 0, 0)?, 0, "explicit CPU runtime remains zero GPU");
    assert!(gpu_estimate(u64::MAX, 1, 0).is_err());
    assert!(gpu_estimate(0, 1, u64::MAX).is_err());
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn failed_or_cancelled_load_scope_joins_its_cpu_sampler() -> Result<()> {
    let collector = Collector::start(None)?;
    let worker = std::sync::Arc::downgrade(&collector.run);
    assert!(worker.strong_count() >= 2);
    drop(collector);
    assert!(worker.upgrade().is_none(), "sampler thread survived load error/cancellation cleanup");
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn completed_load_scope_retains_its_measured_baseline() -> Result<()> {
    let measurement = LoadMeasurement::start(true)?;
    let worker = std::sync::Arc::downgrade(&measurement.0.run);
    let memory = measurement.finish()?;
    assert!(memory.baseline_rss_bytes > 0);
    assert!(memory.peak_rss_bytes >= memory.baseline_rss_bytes);
    assert!(memory.gpu.is_none(), "explicit CPU load must not probe GPU owners");
    assert!(worker.upgrade().is_none(), "finished sampler was not joined");
    Ok(())
}
