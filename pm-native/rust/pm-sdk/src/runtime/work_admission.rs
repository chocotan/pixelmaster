//! Cooperative dispatch for the single device shared by display, export and headless prep.
//! This limits work in flight, not allocations: the GPU ledger still admits actual resources.
use super::GlobalGpuBudgetCoordinator;
use anyhow::Result;
use pm_ai::portrait_trace as trace;
use pm_render_contract::gpu_budget::{GpuBudgetCoordinator, GpuPriority};
use serde_json::json;
use std::{
    cell::Cell,
    marker::PhantomData,
    rc::Rc,
    sync::{atomic::{AtomicU64, Ordering}, Condvar, Mutex},
    time::{Duration, Instant},
};

// One maximum preview's worth of work. Compare model workspace with four float RGBA planes.
const PIXEL_WEIGHT: u64 = 4 * 16;
const WINDOW: u64 = pm_render_contract::MAX_PREVIEW_PIXELS * PIXEL_WEIGHT;
const PROMOTE_AFTER: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Priority {
    Interactive,
    Settled,
    Export,
    Background,
}

thread_local! {
    static DISPLAY: Cell<Priority> = const { Cell::new(Priority::Interactive) };
    static ADMITTED: Cell<bool> = const { Cell::new(false) };
}

/// Carry the window's actual intent through the synchronous display adapter. No work is
/// reserved here: the adapter may decline the request or need shared materials first.
pub fn display_intent(interactive: bool) -> impl Drop {
    struct Restore(Priority, PhantomData<Rc<()>>);
    impl Drop for Restore {
        fn drop(&mut self) { DISPLAY.set(self.0); }
    }
    Restore(DISPLAY.replace(if interactive { Priority::Interactive } else { Priority::Settled }), PhantomData)
}

struct Entry {
    id: u64,
    priority: Priority,
    weight: u64,
    ready: Instant,
    started: Option<Instant>,
}

// A headless hub can still have the default device key when the display already has a UUID.
static QUEUE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static CHANGED: Condvar = Condvar::new();
// Stamp transitions under the queue lock; trace I/O runs outside it and may reorder lines.
static SEQUENCE: AtomicU64 = AtomicU64::new(1);

pub(crate) struct Permit(u64, PhantomData<Rc<()>>);

impl Drop for Permit {
    fn drop(&mut self) {
        let mut queue = QUEUE.lock().unwrap_or_else(|p| p.into_inner());
        let index = queue.iter().position(|e| e.id == self.0).unwrap();
        let entry = queue.swap_remove(index);
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        drop(queue);
        if entry.started.is_some() { ADMITTED.set(false); }
        CHANGED.notify_all();
        trace::event(if entry.started.is_some() { "work_release" } else { "work_withdraw" }, || json!({
            "seq":seq, "ticket":self.0, "priority":entry.priority, "weight":entry.weight,
            "run_ms":trace::ms(entry.started), "elapsed_ms":trace::ms(Some(entry.ready)),
        }));
    }
}

fn admit(
    gpu: &GlobalGpuBudgetCoordinator, unit: &str, rect: Option<[u32; 4]>, weight: u64,
    priority: impl Fn() -> Priority, check: impl Fn() -> Result<()>, blocking: bool,
) -> Result<Option<Permit>> {
    check()?;
    // A paired model lease must not wait on its own outer lease.
    if ADMITTED.get() { return Ok(None); }
    let initial = priority();
    let weight = weight.clamp(1, WINDOW);
    let mut queue = QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let ready = Instant::now();
    queue.push(Entry { id, priority: initial, weight, ready, started: None });
    drop(queue);
    let permit = Permit(id, PhantomData);
    trace::event("work_ready", || json!({
        "seq":id, "ticket":id, "device":gpu.device_key().canonical_uuid_or_key(), "unit":unit,
        "rect":rect, "priority":initial, "weight":weight, "window":WINDOW,
        "promote_after_ms":PROMOTE_AFTER.as_millis(),
    }));
    let mut yielded = false;
    loop {
        // Neither cancellation nor shared-flight priority may take owner locks under QUEUE.
        check()?;
        let role = priority();
        let mut queue = QUEUE.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        let mine = queue.iter().position(|e| e.id == id).unwrap();
        queue[mine].priority = role;
        // Reserve the next fitting boundary for the oldest overdue ticket. A stream of
        // small arrivals cannot keep consuming the space needed by a larger unit.
        let head = queue.iter().filter(|e| e.started.is_none()).min_by_key(|e| {
            let aged = now.duration_since(e.ready) >= PROMOTE_AFTER;
            (!aged, if aged { Priority::Interactive } else { e.priority }, e.ready, e.id)
        }).unwrap();
        let active = queue.iter().filter(|e| e.started.is_some());
        let used: u64 = active.clone().map(|e| e.weight).sum();
        let running = active.min_by_key(|e| (e.priority, e.id)).map(|e| (e.priority, e.id));
        debug_assert!(used <= WINDOW);
        let wait = now.duration_since(ready);
        let promoted = wait >= PROMOTE_AFTER;
        let reason = if head.id != id { Some("queued_priority") }
            else if used + weight > WINDOW { Some("weight") }
            else if !promoted && running.is_some_and(|(p, _)| p < role) { Some("active_priority") }
            else { None };
        if reason.is_none() || !yielded {
            let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let next = (head.id, head.priority);
            if reason.is_none() {
                queue[mine].started = Some(now);
                ADMITTED.set(true);
            }
            drop(queue);
            CHANGED.notify_all();
            trace::event(if reason.is_none() { "work_admit" } else { "work_yield" }, || json!({
                "seq":seq, "ticket":id, "unit":unit, "priority":role, "weight":weight, "reason":reason,
                "running_priority":running.map(|r| r.0), "running_ticket":running.map(|r| r.1),
                "active_weight":used, "head_ticket":next.0, "head_priority":next.1,
                "wait_ms":wait.as_secs_f64()*1000., "promoted":promoted,
            }));
            if reason.is_none() {
                check()?;
                return Ok(Some(permit));
            }
            if !blocking { return Ok(None); }
            yielded = true;
            continue;
        }
        // Cancellation and subscriber changes don't signal this condvar.
        drop(CHANGED.wait_timeout(queue, Duration::from_millis(10)).unwrap_or_else(|p| p.into_inner()));
    }
}

pub(crate) fn raster(
    gpu: &GlobalGpuBudgetCoordinator, unit: &str, rect: [u32; 4], role: Priority,
    check: impl Fn() -> Result<()>,
) -> Result<Option<Permit>> {
    let pixels = u64::from(rect[2]) * u64::from(rect[3]);
    admit(gpu, unit, Some(rect), pixels.saturating_mul(PIXEL_WEIGHT), || role, check, true)
}

#[cfg(feature = "wgpu-backend")]
pub(crate) fn try_display(
    gpu: &GlobalGpuBudgetCoordinator, width: u32, height: u32, check: impl Fn() -> Result<()>,
) -> Result<Option<Permit>> {
    let weight = u64::from(width) * u64::from(height) * PIXEL_WEIGHT;
    admit(gpu, "display", Some([0, 0, width, height]), weight, || DISPLAY.get(), check, false)
}

/// Call before acquiring pool tickets, model locks or workspace. Re-evaluate live subscribers
/// while waiting, so foreground joins promote a background producer without restarting it.
pub(crate) fn admit_model(
    gpu: &GlobalGpuBudgetCoordinator, model: &str, workspace_bytes: u64,
    priority: impl Fn() -> GpuPriority, check: impl Fn() -> Result<()>,
) -> Result<Option<Permit>> {
    admit(gpu, model, None, workspace_bytes, || match priority() {
        GpuPriority::Foreground => Priority::Interactive,
        GpuPriority::ExportActive => Priority::Export,
        GpuPriority::BackgroundPrep | GpuPriority::Speculative => Priority::Background,
    }, check, true)
}
