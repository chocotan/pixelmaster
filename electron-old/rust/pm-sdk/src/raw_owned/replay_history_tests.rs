use super::*;

// No fake lineage/receipts: exercise the production history transaction with real
// host/file owners. Source acceptance and cancellation stay in the actual SDK test.
#[derive(Clone)]
struct Entry {
    input: Arc<()>,
    amount: f32,
    pin: Arc<(RawHostReservation, tempfile::TempDir)>,
}
fn entry(input: &Arc<()>, amount: f32, budget: &RawHostBudget) -> Result<Entry> {
    let directory = tempfile::tempdir()?;
    fs::write(directory.path().join("pin"), [1, 2, 3, 4])?;
    Ok(Entry { input: input.clone(), amount, pin: Arc::new((budget.reserve(16)?, directory)) })
}
fn commit(history: &mut Vec<Entry>, previous: Option<Entry>, next: &Entry) {
    retain_replay(history, previous, next.amount,
        |a| Arc::ptr_eq(&next.input, &a.input), |a| a.amount);
}
#[test]
fn fifty_zero_hundred_zero_fifty_reuses_both_material_pins_and_releases_on_replacement() -> Result<()> {
    let budget = RawHostBudget::new(64);
    let input = Arc::new(());
    let pristine = entry(&input, 0., &budget)?;
    let mut active = entry(&input, 0.5, &budget)?;
    let fifty = Arc::downgrade(&active.pin);
    let fifty_path = active.pin.1.path().join("pin");
    let mut history = Vec::new();
    let mut hundred = None;
    for requested in [0., 1., 0., 0.5] {
        let next = if requested == 0. { pristine.clone() } else {
            history.iter().find(|a: &&Entry| a.amount == requested && Arc::ptr_eq(&a.input, &input))
                .cloned().map(Ok).unwrap_or_else(|| entry(&input, requested, &budget))?
        };
        if requested == 1. { hundred = Some(Arc::downgrade(&next.pin)); }
        if requested == 0.5 {
            assert!(Arc::ptr_eq(&next.pin, &fifty.upgrade().unwrap()), "50 rebuilt its native material");
        }
        commit(&mut history, Some(active), &next);
        active = next;
        assert!(history.len() + usize::from(active.amount > 0.) <= 2);
        assert_eq!(budget.used_bytes(), if hundred.is_some() { 48 } else { 32 });
    }
    assert!(fifty_path.exists());
    assert_eq!(history.iter().map(|a| a.amount).collect::<Vec<_>>(), [1.]);
    assert!(Arc::ptr_eq(&history[0].pin, &hundred.as_ref().unwrap().upgrade().unwrap()));
    // Rejected candidate allocations do not mutate accepted or replay owners.
    assert!(budget.reserve(17).is_err());
    assert!(fifty.upgrade().is_some() && hundred.as_ref().unwrap().upgrade().is_some());
    let replacement = entry(&Arc::new(()), 0.5, &budget)?;
    commit(&mut history, None, &replacement);
    assert!(history.is_empty() && hundred.unwrap().upgrade().is_none());
    assert!(fifty.upgrade().is_some(), "active material was released before replacement");
    drop(active);
    assert!(fifty.upgrade().is_none() && !fifty_path.exists());
    drop(pristine);
    drop(replacement);
    assert_eq!(budget.used_bytes(), 0);
    Ok(())
}
#[test]
fn cancelled_publication_keeps_history_pins_even_after_cancel_reset() -> Result<()> {
    let budget = RawHostBudget::new(64);
    let input = Arc::new(());
    let mut history = vec![entry(&input, 0.5, &budget)?, entry(&input, 1., &budget)?];
    let pins: Vec<_> = history.iter().map(|a| Arc::downgrade(&a.pin)).collect();
    let paths: Vec<_> = history.iter().map(|a| a.pin.1.path().join("pin")).collect();
    let cancellation = crate::CancellationToken::default();
    let stamp = cancellation.capture();
    cancellation.cancel();
    for reset in [false, true] {
        if reset { cancellation.reset(); }
        let candidate = entry(&Arc::new(()), 0.73, &budget)?;
        let rejected = cancellation.with_current_operation_commit(&stamp, || {
            commit(&mut history, None, &candidate);
            Ok(())
        });
        assert!(rejected.unwrap_err().is::<crate::SdkCancellation>());
        drop(candidate);
        assert_eq!(history.len(), 2);
        assert_eq!(budget.used_bytes(), 32);
        for (index, pin) in pins.iter().enumerate() {
            assert!(Arc::ptr_eq(&pin.upgrade().unwrap(), &history[index].pin));
            assert!(paths[index].exists());
        }
    }
    drop(history);
    assert!(pins.iter().all(|pin| pin.upgrade().is_none()));
    assert!(paths.iter().all(|path| !path.exists()));
    assert_eq!(budget.used_bytes(), 0);
    Ok(())
}
#[test]
fn third_amount_evicts_oldest_and_repeated_amount_does_not_duplicate_pin() -> Result<()> {
    let budget = RawHostBudget::new(64);
    let input = Arc::new(());
    let oldest = entry(&input, 0.25, &budget)?;
    let pin = Arc::downgrade(&oldest.pin);
    let mut history = vec![oldest];
    let previous = entry(&input, 0.5, &budget)?;
    let next = entry(&input, 1., &budget)?;
    commit(&mut history, Some(previous), &next);
    assert!(pin.upgrade().is_none());
    assert_eq!(history.len(), 1);
    commit(&mut history, Some(next.clone()), &next);
    assert_eq!(history.len(), 1);
    assert_eq!(budget.used_bytes(), 32);
    drop(history);
    drop(next);
    assert_eq!(budget.used_bytes(), 0);
    Ok(())
}
