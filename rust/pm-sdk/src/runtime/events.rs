//! Observer / Domain Event Bus for `pm-sdk`.
//! Decouples session lifecycle mutations from telemetry, cache watchers, and audit hooks.
use crate::runtime::RenderKind;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub enum DomainEvent {
    PhotoOpened {
        path: PathBuf,
        width: u32,
        height: u32,
        is_raw: bool,
    },
    AnalysisInstalled {
        faces: u32,
        poses: u32,
        from_cache: bool,
    },
    RetouchInvalidated {
        reason: &'static str,
    },
    RenderCompleted {
        kind: RenderKind,
        width: u32,
        height: u32,
        gpu_ms: f64,
        total_ms: f64,
    },
    DepthMapReady {
        sha256: [u8; 32],
    },
}

pub type EventListener = Arc<dyn Fn(&DomainEvent) + Send + Sync>;

#[derive(Default)]
pub struct EventBus {
    listeners: Vec<EventListener>,
}

impl EventBus {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn subscribe(&mut self, listener: EventListener) {
        self.listeners.push(listener);
    }

    pub fn emit(&self, event: DomainEvent) {
        for listener in &self.listeners {
            listener(&event);
        }
    }

    pub(crate) fn listeners_snapshot(&self) -> Vec<EventListener> {
        self.listeners.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn event_bus_notifies_all_subscribers() {
        let mut bus = EventBus::new();
        let hits = Arc::new(AtomicUsize::new(0));
        let h1 = hits.clone();
        bus.subscribe(Arc::new(move |ev| {
            if matches!(ev, DomainEvent::RetouchInvalidated { .. }) {
                h1.fetch_add(1, Ordering::SeqCst);
            }
        }));
        let h2 = hits.clone();
        bus.subscribe(Arc::new(move |_| {
            h2.fetch_add(10, Ordering::SeqCst);
        }));

        bus.emit(DomainEvent::RetouchInvalidated {
            reason: "dcp_changed",
        });
        assert_eq!(hits.load(Ordering::SeqCst), 11);
    }
}
