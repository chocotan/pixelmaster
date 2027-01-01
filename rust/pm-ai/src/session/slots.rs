//! Inspection and eviction for native models whose slots each own one session.
//! The caller retains the cache, role ordering and device selection policy.
use std::sync::Mutex;

pub(crate) fn provider_label<T>(
    slot: &Mutex<Option<T>>,
    label: impl Fn(&T) -> &'static str,
) -> &'static str {
    first_provider_label(std::slice::from_ref(slot), label)
}

/// Inspect in slot order, skipping empty or poisoned slots. "CPU" is the
/// existing diagnostic fallback, not proof that a CPU session was loaded.
pub(crate) fn first_provider_label<T>(
    slots: &[Mutex<Option<T>>],
    label: impl Fn(&T) -> &'static str,
) -> &'static str {
    slots
        .iter()
        .find_map(|slot| {
            let guard = slot.lock().ok()?;
            guard.as_ref().map(&label)
        })
        .unwrap_or("CPU")
}

/// Inference holds its slot until the run completes. Wait for one slot at a
/// time and drop its session under the same lock before advancing.
pub(crate) fn unload_idle_sessions<T>(slots: &[Mutex<Option<T>>]) -> usize {
    let mut unloaded = 0;
    for slot in slots {
        if let Ok(mut guard) = slot.lock() {
            if guard.take().is_some() {
                unloaded += 1;
            }
        }
    }
    unloaded
}
