//! Cooperative dispatch for the single device shared by display, export and headless prep.
//! This limits work in flight, not allocations: the GPU ledger still admits actual resources.
use super::GlobalGpuBudgetCoordinator;
use anyhow::Result;
use pm_ai::portrait_trace as trace;
use pm_render_contract::gpu_budget::{peak_reservation_bytes, GpuBudgetCoordinator, GpuPriority};
use serde_json::json;
use std::{
    cell::Cell,
    cmp::Reverse,
    marker::PhantomData,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, Ordering},
        Condvar, Mutex,
    },
    time::{Duration, Instant},
};

// One maximum preview's worth of work. Compare model workspace with four float RGBA planes.
const PIXEL_WEIGHT: u64 = 4 * 16;
const WINDOW: u64 = pm_render_contract::MAX_PREVIEW_PIXELS * PIXEL_WEIGHT;
const PATH_BYPASS_LIMIT: Duration = Duration::from_millis(100);
const PROMOTE_AFTER: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Priority {
    Interactive,
    Settled,
    Export,
    Background,
    Speculative,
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
        fn drop(&mut self) {
            DISPLAY.set(self.0);
        }
    }
    Restore(
        DISPLAY.replace(if interactive {
            Priority::Interactive
        } else {
            Priority::Settled
        }),
        PhantomData,
    )
}

struct Entry {
    id: u64,
    priority: Priority,
    priority_since: Instant,
    export_since: Option<Instant>,
    remaining_steps: usize,
    weight: u64,
    kind: WorkKind,
    ready: Instant,
    started: Option<Instant>,
}

impl Entry {
    fn fifo_due(&self, now: Instant) -> bool {
        self.promoted(now) || now.duration_since(self.priority_since) >= PATH_BYPASS_LIMIT
    }

    fn promoted(&self, now: Instant) -> bool {
        self.export_since.is_some_and(|since| {
            since <= self.priority_since && now.duration_since(since) >= PROMOTE_AFTER
        })
    }

    fn rank(&self, now: Instant) -> (Priority, bool, Reverse<usize>, Instant, u64) {
        // An overdue export joins the interactive FIFO, never jumps ahead of older peers.
        let (class, since) = if self.promoted(now) {
            (Priority::Interactive, self.export_since.unwrap())
        } else {
            (self.priority, self.priority_since)
        };
        let fifo = self.fifo_due(now);
        (
            class,
            !fifo,
            Reverse(if fifo { 0 } else { self.remaining_steps }),
            since,
            self.id,
        )
    }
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
        if entry.started.is_some() {
            ADMITTED.set(false);
        }
        CHANGED.notify_all();
        trace::event(
            if entry.started.is_some() {
                "work_release"
            } else {
                "work_withdraw"
            },
            || {
                json!({
                    "seq":seq, "ticket":self.0, "priority":entry.priority, "weight":entry.weight,
                    "run_ms":trace::ms(entry.started), "elapsed_ms":trace::ms(Some(entry.ready)),
                })
            },
        );
    }
}

fn admit(
    gpu: &GlobalGpuBudgetCoordinator,
    unit: &str,
    rect: Option<[u32; 4]>,
    weight: u64,
    priority: impl Fn() -> (Priority, Option<Instant>, Option<Instant>),
    check: impl Fn() -> Result<()>,
    kind: WorkKind,
) -> Result<Option<Permit>> {
    check()?;
    // A paired model lease must not wait on its own outer lease.
    if ADMITTED.get() {
        return Ok(None);
    }
    let (initial, _, _) = priority();
    let node = kind
        .is_gpu_model()
        .then(pm_ai::analyzer::current_analysis_node)
        .flatten();
    let remaining_steps = node.map_or(1, |(_, steps)| steps);
    let weight = weight.clamp(1, WINDOW);
    let mut queue = QUEUE.lock().unwrap_or_else(|p| p.into_inner());
    let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let ready = Instant::now();
    queue.push(Entry {
        id,
        priority: initial,
        priority_since: ready,
        export_since: (initial == Priority::Export).then_some(ready),
        remaining_steps,
        weight,
        kind,
        ready,
        started: None,
    });
    drop(queue);
    let permit = Permit(id, PhantomData);
    trace::event("work_ready", || {
        json!({
            "seq":id, "ticket":id, "device":gpu.device_key().canonical_uuid_or_key(), "unit":unit,
            "rect":rect, "kind":kind, "priority":initial, "weight":weight, "window":WINDOW,
            "promote_after_ms":PROMOTE_AFTER.as_millis(),
            "path_bypass_limit_ms":PATH_BYPASS_LIMIT.as_millis(),
            "analysis_node":node.map(|(port, _)| port), "remaining_steps":remaining_steps,
        })
    });
    let mut yielded = false;
    loop {
        // Neither cancellation nor shared-flight priority may take owner locks under QUEUE.
        check()?;
        let (role, interest_since, export_since) = priority();
        let mut queue = QUEUE.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        let mine = queue.iter().position(|e| e.id == id).unwrap();
        queue[mine].priority = role;
        let priority_since = interest_since.map_or(ready, |joined| joined.max(ready));
        queue[mine].priority_since = priority_since;
        let export_since = if role == Priority::Export {
            Some(priority_since)
        } else {
            export_since.map(|joined| joined.max(ready))
        };
        queue[mine].export_since = export_since;
        let active = queue.iter().filter(|e| e.started.is_some());
        let active_model = active
            .clone()
            .find(|e| e.kind.is_gpu_model())
            .map(|e| e.kind);
        let model_busy = |kind| match kind {
            WorkKind::ExclusiveModel => active_model.is_some(),
            WorkKind::CalibratedModel => active_model == Some(WorkKind::ExclusiveModel),
            WorkKind::Display | WorkKind::Shared => false,
        };
        let used: u64 = active.clone().map(|e| e.weight).sum();
        let running = active
            .min_by_key(|e| (e.priority, e.id))
            .map(|e| (e.priority, e.id));
        debug_assert!(used <= WINDOW);
        let waiting = queue.iter().filter(|e| e.started.is_none());
        // Background work must not refill space needed by a larger foreground request.
        let best_waiting = waiting.clone().map(|e| e.priority).min().unwrap();
        // Stop refilling a busy model lane ahead of an aged peer. Only exports
        // may override higher priorities, and only after their own deadline.
        let drain_models = waiting
            .clone()
            .filter(|e| e.fifo_due(now) && e.kind.is_gpu_model())
            .min_by_key(|e| e.rank(now))
            .filter(|e| model_busy(e.kind));
        let head = waiting
            .filter(|e| e.priority < Priority::Background || e.priority == best_waiting)
            .filter(|e| !model_busy(e.kind))
            .filter(|e| {
                !e.kind.is_gpu_model()
                    || !drain_models.is_some_and(|older| older.rank(now) <= e.rank(now))
            })
            // Aged work reserves capacity within its class even when smaller arrivals fit.
            .filter(|e| e.fifo_due(now) || used + e.weight <= WINDOW)
            .min_by_key(|e| e.rank(now))
            .map(|e| (e.id, e.priority));
        let wait = now.duration_since(ready);
        let fifo = queue[mine].fifo_due(now);
        let promoted = queue[mine].promoted(now);
        let reason = if model_busy(kind) {
            Some("exclusive_model")
        } else if used + weight > WINDOW {
            Some("weight")
        } else if head.map(|h| h.0) != Some(id) {
            Some("queued_priority")
        } else if !promoted && running.is_some_and(|(p, _)| p < role) {
            Some("active_priority")
        } else {
            None
        };
        if reason.is_none() || !yielded {
            let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            if reason.is_none() {
                queue[mine].started = Some(now);
                ADMITTED.set(true);
            }
            drop(queue);
            CHANGED.notify_all();
            trace::event(
                if reason.is_none() {
                    "work_admit"
                } else {
                    "work_yield"
                },
                || {
                    json!({
                        "seq":seq, "ticket":id, "unit":unit, "priority":role, "weight":weight, "reason":reason,
                        "running_priority":running.map(|r| r.0), "running_ticket":running.map(|r| r.1),
                        "active_weight":used, "head_ticket":head.map(|h| h.0), "head_priority":head.map(|h| h.1),
                        "wait_ms":wait.as_secs_f64()*1000., "promoted":promoted, "fifo_due":fifo,
                        "priority_wait_ms":now.duration_since(priority_since).as_secs_f64()*1000.,
                        "export_wait_ms":export_since.map(|since| now.duration_since(since).as_secs_f64()*1000.),
                    })
                },
            );
            if reason.is_none() {
                check()?;
                return Ok(Some(permit));
            }
            if kind == WorkKind::Display {
                return Ok(None);
            }
            yielded = true;
            continue;
        }
        // Cancellation and subscriber changes don't signal this condvar.
        drop(
            CHANGED
                .wait_timeout(queue, Duration::from_millis(10))
                .unwrap_or_else(|p| p.into_inner()),
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum WorkKind {
    Display,
    Shared,
    CalibratedModel,
    ExclusiveModel,
}

impl WorkKind {
    fn is_gpu_model(self) -> bool {
        matches!(self, Self::CalibratedModel | Self::ExclusiveModel)
    }
}

pub(crate) fn raster(
    gpu: &GlobalGpuBudgetCoordinator,
    unit: &str,
    rect: [u32; 4],
    role: Priority,
    check: impl Fn() -> Result<()>,
) -> Result<Option<Permit>> {
    let pixels = u64::from(rect[2]) * u64::from(rect[3]);
    admit(
        gpu,
        unit,
        Some(rect),
        pixels.saturating_mul(PIXEL_WEIGHT),
        || (role, None, None),
        check,
        WorkKind::Shared,
    )
}

#[cfg(feature = "wgpu-backend")]
pub(crate) fn try_display(
    gpu: &GlobalGpuBudgetCoordinator,
    width: u32,
    height: u32,
    check: impl Fn() -> Result<()>,
) -> Result<Option<Permit>> {
    let weight = u64::from(width) * u64::from(height) * PIXEL_WEIGHT;
    admit(
        gpu,
        "display",
        Some([0, 0, width, height]),
        weight,
        || (DISPLAY.get(), None, None),
        check,
        WorkKind::Display,
    )
}

/// Call before acquiring pool tickets, model locks or workspace. Re-evaluate live subscribers
/// while waiting, so foreground joins promote a background producer without restarting it.
pub(crate) fn admit_model(
    gpu: &GlobalGpuBudgetCoordinator,
    model: &str,
    cpu: bool,
    verified_peak_workspace_bytes: Option<u64>,
    fallback_workspace_bytes: u64,
    priority: impl Fn() -> (GpuPriority, Option<Instant>, Option<Instant>),
    check: impl Fn() -> Result<()>,
) -> Result<Option<Permit>> {
    if cpu {
        check()?;
        return Ok(None);
    }
    // Mirror the ledger's reservation and exclusivity rules before taking QUEUE.
    let kind = if verified_peak_workspace_bytes.is_none() || gpu.resolved_tier().0.conservative_mode
    {
        WorkKind::ExclusiveModel
    } else {
        WorkKind::CalibratedModel
    };
    let workspace_bytes = match (kind, verified_peak_workspace_bytes) {
        // No concurrent raster admission during an uncalibrated GPU unit.
        (WorkKind::ExclusiveModel, _) => WINDOW,
        (_, Some(peak)) => peak_reservation_bytes(peak),
        _ => fallback_workspace_bytes,
    };
    admit(
        gpu,
        model,
        None,
        workspace_bytes,
        || {
            let (role, since, export_since) = priority();
            let class = match role {
                GpuPriority::Foreground => Priority::Interactive,
                GpuPriority::ExportActive => Priority::Export,
                GpuPriority::BackgroundPrep => Priority::Background,
                GpuPriority::Speculative => Priority::Speculative,
            };
            (class, since, export_since)
        },
        check,
        kind,
    )
}
