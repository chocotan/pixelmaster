//! Deadlock-free SingleFlight coordinator with foreground promotion, waiter-safe cancellation,
//! panic-safe Drop cleanup, and decoupled disk durability status.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FlightState {
    InFlight,
    CompletedInMemory,
    DurableReady,
    Failed,
    Cancelled,
}

#[derive(Debug, Default)]
struct ConsumerRefs {
    waiters: usize,
    creator_waiting: bool,
    background_pinned: bool,
    held_by_export: bool,
}

impl ConsumerRefs {
    fn has_active_interest(&self) -> bool {
        self.waiters > 0 || self.creator_waiting || self.background_pinned || self.held_by_export
    }
}

struct SharedFlight<V> {
    state: Mutex<FlightOutcome<V>>,
    cv: Condvar,
    foreground_promoted: AtomicBool,
    cancelled: AtomicBool,
    refs: Mutex<ConsumerRefs>,
    on_promote: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    on_cancel: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
}

#[derive(Debug)]
enum FlightOutcome<V> {
    Pending { durable: bool },
    Ok { value: Arc<V>, durable: bool },
    Err { error: String },
    Cancelled,
}

impl<V> SharedFlight<V> {
    fn new(foreground: bool, background_pinned: bool, held_by_export: bool) -> Self {
        Self {
            state: Mutex::new(FlightOutcome::Pending { durable: false }),
            cv: Condvar::new(),
            foreground_promoted: AtomicBool::new(foreground),
            cancelled: AtomicBool::new(false),
            refs: Mutex::new(ConsumerRefs {
                waiters: 0,
                creator_waiting: foreground,
                background_pinned,
                held_by_export,
            }),
            on_promote: Mutex::new(None),
            on_cancel: Mutex::new(None),
        }
    }

    fn promote_to_foreground(&self) {
        if !self.foreground_promoted.swap(true, Ordering::AcqRel) {
            if let Some(cb) = self.on_promote.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
                cb();
            }
        }
    }

    fn maybe_cancel_if_unreferenced(&self) {
        let should_cancel = {
            let refs = self.refs.lock().unwrap_or_else(|p| p.into_inner());
            !refs.has_active_interest()
        };
        if should_cancel && !self.cancelled.swap(true, Ordering::AcqRel) {
            if let Some(cb) = self.on_cancel.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
                cb();
            }
        }
    }
}

pub struct FlightControl<V> {
    shared: Arc<SharedFlight<V>>,
}

impl<V> Clone for FlightControl<V> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<V> FlightControl<V> {
    pub fn is_foreground_promoted(&self) -> bool {
        self.shared.foreground_promoted.load(Ordering::Acquire)
    }

    pub fn is_cancelled(&self) -> bool {
        self.shared.cancelled.load(Ordering::Acquire)
    }

    pub fn set_on_promote(&self, hook: impl Fn() + Send + Sync + 'static) {
        *self
            .shared
            .on_promote
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Box::new(hook));
        if self.is_foreground_promoted() {
            if let Some(cb) = self
                .shared
                .on_promote
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
            {
                cb();
            }
        }
    }

    pub fn set_on_cancel(&self, hook: impl Fn() + Send + Sync + 'static) {
        *self
            .shared
            .on_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Box::new(hook));
        if self.is_cancelled() {
            if let Some(cb) = self
                .shared
                .on_cancel
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
            {
                cb();
            }
        }
    }

    pub fn detach_creator_interest(&self) {
        {
            let mut refs = self.shared.refs.lock().unwrap_or_else(|p| p.into_inner());
            refs.creator_waiting = false;
        }
        self.shared.maybe_cancel_if_unreferenced();
    }

    pub fn unpin_background(&self) {
        {
            let mut refs = self.shared.refs.lock().unwrap_or_else(|p| p.into_inner());
            refs.background_pinned = false;
        }
        self.shared.maybe_cancel_if_unreferenced();
    }

    pub fn active_waiters(&self) -> usize {
        self.shared
            .refs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .waiters
    }
}

pub enum JoinResult<K: Eq + Hash + Clone, V> {
    Producer(ProducerHandle<K, V>),
    Waiter(WaiterHandle<V>),
}

pub struct SingleFlight<K: Eq + Hash + Clone, V> {
    active: Arc<Mutex<HashMap<K, Arc<SharedFlight<V>>>>>,
    durable_keys: Arc<Mutex<HashMap<K, FlightState>>>,
}

impl<K: Eq + Hash + Clone, V> Default for SingleFlight<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Clone, V> SingleFlight<K, V> {
    pub fn new() -> Self {
        Self {
            active: Arc::new(Mutex::new(HashMap::new())),
            durable_keys: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Join an existing flight or become the single producer.
    /// Waiters joining with `foreground = true` immediately promote the running producer.
    /// Callers MUST NOT hold Session / GPU / SQLite locks while calling `wait()`.
    pub fn join_or_start(
        &self,
        key: K,
        foreground: bool,
        background_pinned: bool,
        held_by_export: bool,
    ) -> JoinResult<K, V> {
        let mut map = self.active.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = map.get(&key).cloned() {
            {
                let mut refs = existing.refs.lock().unwrap_or_else(|p| p.into_inner());
                refs.waiters += 1;
                if background_pinned {
                    refs.background_pinned = true;
                }
                if held_by_export {
                    refs.held_by_export = true;
                }
            }
            if foreground {
                existing.promote_to_foreground();
            }
            drop(map);
            return JoinResult::Waiter(WaiterHandle {
                shared: existing,
                released: false,
            });
        }

        let shared = Arc::new(SharedFlight::new(
            foreground,
            background_pinned,
            held_by_export,
        ));
        map.insert(key.clone(), Arc::clone(&shared));
        drop(map);
        JoinResult::Producer(ProducerHandle {
            key,
            active: Arc::clone(&self.active),
            durable_keys: Arc::clone(&self.durable_keys),
            shared,
            finished: false,
        })
    }

    pub fn mark_durable_ready(&self, key: &K) {
        self.durable_keys
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key.clone(), FlightState::DurableReady);
        if let Some(flight) = self
            .active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .cloned()
        {
            let mut st = flight.state.lock().unwrap_or_else(|p| p.into_inner());
            match &mut *st {
                FlightOutcome::Pending { durable } | FlightOutcome::Ok { durable, .. } => {
                    *durable = true;
                }
                _ => {}
            }
        }
    }

    pub fn state_of(&self, key: &K) -> Option<FlightState> {
        if let Some(flight) = self
            .active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .cloned()
        {
            let st = flight.state.lock().unwrap_or_else(|p| p.into_inner());
            return Some(match &*st {
                FlightOutcome::Pending { .. } => FlightState::InFlight,
                FlightOutcome::Ok { durable: true, .. } => FlightState::DurableReady,
                FlightOutcome::Ok { durable: false, .. } => FlightState::CompletedInMemory,
                FlightOutcome::Err { .. } => FlightState::Failed,
                FlightOutcome::Cancelled => FlightState::Cancelled,
            });
        }
        self.durable_keys
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .copied()
    }
}

pub struct ProducerHandle<K: Eq + Hash + Clone, V> {
    key: K,
    active: Arc<Mutex<HashMap<K, Arc<SharedFlight<V>>>>>,
    durable_keys: Arc<Mutex<HashMap<K, FlightState>>>,
    shared: Arc<SharedFlight<V>>,
    finished: bool,
}

impl<K: Eq + Hash + Clone, V> ProducerHandle<K, V> {
    pub fn control(&self) -> FlightControl<V> {
        FlightControl {
            shared: Arc::clone(&self.shared),
        }
    }

    pub fn complete_in_memory(mut self, value: Arc<V>) {
        self.finished = true;
        self.remove_from_active();
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            let durable = matches!(&*st, FlightOutcome::Pending { durable: true });
            *st = FlightOutcome::Ok { value, durable };
        }
        self.shared.cv.notify_all();
    }

    pub fn fail(mut self, error: impl Into<String>) {
        self.finished = true;
        self.remove_from_active();
        *self.shared.state.lock().unwrap_or_else(|p| p.into_inner()) = FlightOutcome::Err {
            error: error.into(),
        };
        self.shared.cv.notify_all();
    }

    pub fn mark_cancelled(mut self) {
        self.finished = true;
        self.remove_from_active();
        *self.shared.state.lock().unwrap_or_else(|p| p.into_inner()) = FlightOutcome::Cancelled;
        self.shared.cv.notify_all();
    }

    pub fn mark_durable_ready(&self) {
        self.durable_keys
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(self.key.clone(), FlightState::DurableReady);
        let mut st = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        match &mut *st {
            FlightOutcome::Pending { durable } | FlightOutcome::Ok { durable, .. } => {
                *durable = true;
            }
            _ => {}
        }
    }

    fn remove_from_active(&self) {
        let mut map = self.active.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(cur) = map.get(&self.key) {
            if Arc::ptr_eq(cur, &self.shared) {
                map.remove(&self.key);
            }
        }
    }
}

impl<K: Eq + Hash + Clone, V> Drop for ProducerHandle<K, V> {
    fn drop(&mut self) {
        if !self.finished {
            self.remove_from_active();
            *self.shared.state.lock().unwrap_or_else(|p| p.into_inner()) = FlightOutcome::Err {
                error: "single-flight producer dropped or panicked before completing".to_string(),
            };
            self.shared.cv.notify_all();
        }
    }
}

pub struct WaiterHandle<V> {
    shared: Arc<SharedFlight<V>>,
    released: bool,
}

#[derive(Debug)]
pub enum WaiterOutcome<V> {
    Ok(Arc<V>),
    Err(String),
    Cancelled,
}

impl<V> WaiterHandle<V> {
    /// Block waiting for the producer result.
    /// Waiter's `waiters` slot stays registered until `WaiterHandle` completes or cancels.
    pub fn wait(mut self) -> WaiterOutcome<V> {
        let mut guard = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        let res = loop {
            match &*guard {
                FlightOutcome::Pending { .. } => {
                    guard = self.shared.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                FlightOutcome::Ok { value, .. } => break WaiterOutcome::Ok(Arc::clone(value)),
                FlightOutcome::Err { error } => break WaiterOutcome::Err(error.clone()),
                FlightOutcome::Cancelled => break WaiterOutcome::Cancelled,
            }
        };
        drop(guard);
        self.release_slot(false);
        res
    }

    /// Cancel only this waiter; producer continues for any remaining waiters or export holders.
    pub fn cancel(mut self) {
        self.release_slot(true);
    }

    fn release_slot(&mut self, check_cancel: bool) {
        if !self.released {
            self.released = true;
            {
                let mut refs = self.shared.refs.lock().unwrap_or_else(|p| p.into_inner());
                refs.waiters = refs.waiters.saturating_sub(1);
            }
            if check_cancel {
                self.shared.maybe_cancel_if_unreferenced();
            }
        }
    }
}

impl<V> Drop for WaiterHandle<V> {
    fn drop(&mut self) {
        self.release_slot(true);
    }
}
