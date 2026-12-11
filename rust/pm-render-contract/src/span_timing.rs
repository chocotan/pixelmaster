//! Synchronous per-request fine-grained backend phase spans.
//! Background threads have no active scope and pay zero allocation/clock cost.
//! Spans carry an explicit `parent` and must never be summed with their parent.

use serde::{Deserialize, Serialize};
use std::{cell::RefCell, rc::Rc, time::Instant};

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PhaseSpan {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub ms: f64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub derived: bool,
}

type SpanStore = Rc<RefCell<Vec<PhaseSpan>>>;

thread_local! {
    static ACTIVE: RefCell<Option<SpanStore>> = const { RefCell::new(None) };
}

/// Owned by one synchronous render request. Restores any outer scope on drop.
pub struct SpanRequestScope {
    store: SpanStore,
    previous: Option<SpanStore>,
}

impl SpanRequestScope {
    pub fn start() -> Self {
        let store = Rc::new(RefCell::new(Vec::with_capacity(24)));
        let previous = ACTIVE.with(|slot| slot.replace(Some(store.clone())));
        Self { store, previous }
    }

    pub fn spans(&self) -> Vec<PhaseSpan> {
        self.store.borrow().clone()
    }
}

impl Drop for SpanRequestScope {
    fn drop(&mut self) {
        ACTIVE.with(|slot| {
            slot.replace(self.previous.take());
        });
    }
}

/// Snapshot all spans collected so far in the active request scope on this thread.
pub fn snapshot() -> Vec<PhaseSpan> {
    ACTIVE.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|store| store.borrow().clone())
            .unwrap_or_default()
    })
}

/// Record a directly measured duration (in ms) under `(id, parent)` if a scope is active.
/// Repeated observations with the same `(id, parent)` aggregate into one entry.
pub fn record(id: &'static str, parent: &'static str, ms: f64) {
    if !ms.is_finite() || ms < 0.0 {
        return;
    }
    ACTIVE.with(|slot| {
        let borrow = slot.borrow();
        let Some(store) = borrow.as_ref() else {
            return;
        };
        let mut spans = store.borrow_mut();
        if let Some(existing) = spans
            .iter_mut()
            .find(|s| s.id == id && s.parent.as_deref() == Some(parent) && !s.derived)
        {
            existing.ms += ms;
        } else {
            spans.push(PhaseSpan {
                id: id.to_owned(),
                parent: Some(parent.to_owned()),
                ms,
                derived: false,
            });
        }
    });
}

/// RAII timer that records elapsed wall ms on drop only when a `SpanRequestScope` is active.
pub struct SpanTimer {
    active: Option<(SpanStore, Instant)>,
    id: &'static str,
    parent: &'static str,
}

impl SpanTimer {
    #[inline]
    pub fn start(id: &'static str, parent: &'static str) -> Self {
        let active = ACTIVE.with(|slot| {
            slot.borrow()
                .as_ref()
                .map(|store| (store.clone(), Instant::now()))
        });
        Self { active, id, parent }
    }
}

impl Drop for SpanTimer {
    fn drop(&mut self) {
        let Some((store, started)) = self.active.take() else {
            return;
        };
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut spans = store.borrow_mut();
        if let Some(existing) = spans
            .iter_mut()
            .find(|s| s.id == self.id && s.parent.as_deref() == Some(self.parent) && !s.derived)
        {
            existing.ms += ms;
        } else {
            spans.push(PhaseSpan {
                id: self.id.to_owned(),
                parent: Some(self.parent.to_owned()),
                ms,
                derived: false,
            });
        }
    }
}

#[inline]
pub fn measure<T>(id: &'static str, parent: &'static str, f: impl FnOnce() -> T) -> T {
    let _timer = SpanTimer::start(id, parent);
    f()
}
