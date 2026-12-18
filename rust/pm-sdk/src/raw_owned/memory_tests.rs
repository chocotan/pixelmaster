use super::*;

#[test]
fn raw_host_policy_boundary_and_rejected_session_requests_remain_transactional() -> Result<()> {
    let state = State::default();
    for bytes in [4_152_840_192, 4_604_518_400, u64::MAX] {
        assert!(state.budget.host.reserve(bytes).is_err());
        assert_eq!(state.budget.host.used_bytes(), 0);
    }
    let full = state.budget.host.reserve(HOST_LIMIT_BYTES)?;
    assert_eq!(state.budget.host.used_bytes(), HOST_LIMIT_BYTES);
    assert!(state.budget.host.reserve(1).is_err());
    assert_eq!(state.budget.host.used_bytes(), HOST_LIMIT_BYTES);
    drop(full);
    assert_eq!(state.budget.host.used_bytes(), 0);
    Ok(())
}

#[test]
fn shared_runtime_reservation_counts_once_and_outlives_cancelled_callers() -> Result<()> {
    let mut state = State::default();
    let runtime = Arc::new(state.budget.host.reserve(700)?);
    let first_source = runtime.clone();
    let second_source = runtime.clone();
    assert!(Arc::ptr_eq(&first_source, &second_source));
    assert_eq!(state.budget.host.used_bytes(), 700);
    let cancelled_request = state.budget.host.reserve(80)?;
    drop(cancelled_request);
    state.reset_for_photo();
    state.close();
    drop(runtime);
    drop(first_source);
    assert_eq!(state.budget.host.used_bytes(), 700, "retained reader must keep its live runtime charge");
    drop(second_source);
    assert_eq!(state.budget.host.used_bytes(), 0);
    Ok(())
}

#[test]
fn decoded_original_remains_separately_charged_and_shared_through_close() -> Result<()> {
    let mut state = State::default();
    let source = Arc::new(DecodedImage {
        width: 2, height: 1, pixels_f16: vec![0; 16],
        encoding: pm_render_contract::SourceEncoding::LinearSrgb,
        as_shot_wb: None, format: "host-accounting".into(), exif: Default::default(), optical: None,
    });
    state.source_loaded(source.clone());
    let first = state.original_reader(source.clone(), (17, 1))?;
    let second = state.original_reader(source.clone(), (17, 2))?;
    let export = state.reserve_export_decoded(&[source.clone(), source.clone()])?;
    assert!(export.is_empty(), "export must reuse the exact existing decoded source lease");
    assert_eq!(state.budget.host.used_bytes(), 16);
    state.close();
    drop(first);
    assert_eq!(state.budget.host.used_bytes(), 16);
    drop(second);
    assert_eq!(state.budget.host.used_bytes(), 0);
    // An allocation without a retained reader must still be charged, once per export.
    let export = state.reserve_export_decoded(&[source.clone(), source])?;
    assert_eq!(export.len(), 1);
    assert_eq!(state.budget.host.used_bytes(), 16);
    drop(export);
    assert_eq!(state.budget.host.used_bytes(), 0);
    Ok(())
}
