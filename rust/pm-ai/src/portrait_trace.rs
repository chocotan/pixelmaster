//! Opt-in diagnostics for real SDK calls. No extra sessions or inference.
use crate::analysis_models::AnalysisModelKind;
use ort::{
    session::{builder::SessionBuilder, Session},
    AsPointer,
};
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    io::Write,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy)]
pub struct Call {
    id: u64,
    parent: Option<u64>,
    source: Option<[u8; 32]>,
}

thread_local! {
    static CURRENT: Cell<Option<Call>> = const { Cell::new(None) };
    // Landmark142 and Ext52 are leased together; the innermost lease is not always the runner.
    static LEASES: RefCell<Vec<Arc<SessionTrace>>> = const { RefCell::new(Vec::new()) };
}

pub fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn start(source: Option<[u8; 32]>) -> Option<Call> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    ENABLED
        .get_or_init(|| std::env::var("PM_PORTRAIT_TRACE").as_deref() == Ok("1"))
        .then(|| Call {
            id: next_id(),
            parent: CURRENT.get().map(|c| c.id),
            source,
        })
}

pub(crate) fn capture() -> Option<Call> {
    CURRENT.get()
}

pub fn active() -> bool {
    CURRENT.get().is_some()
}

pub struct Scope(Option<Call>, std::marker::PhantomData<std::rc::Rc<()>>);
impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

pub fn enter(call: Option<Call>) -> Scope {
    Scope(CURRENT.replace(call), std::marker::PhantomData)
}

pub fn event(name: &str, fields: impl FnOnce() -> Value) {
    let Some(call) = CURRENT.get() else { return };
    let mut row = fields();
    row["event"] = json!(name);
    row["pid"] = json!(std::process::id());
    row["call_id"] = json!(call.id);
    row["parent_call_id"] = json!(call.parent);
    row["source_sha256"] = json!(call.source.map(hex));
    row["unix_us"] = json!(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros());
    let _ = writeln!(std::io::stderr().lock(), "[pm-portrait] {row}");
}

pub fn timer() -> Option<Instant> {
    active().then(Instant::now)
}
pub fn ms(start: Option<Instant>) -> f64 {
    start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0)
}

pub struct SessionTrace {
    pub id: u64,
    pub kind: AnalysisModelKind,
    key: usize,
    profile: AtomicBool,
}

impl SessionTrace {
    pub(crate) fn configure(
        mut builder: SessionBuilder,
        kind: AnalysisModelKind,
    ) -> (SessionBuilder, Option<Self>) {
        if !active() {
            return (builder, None);
        }
        let id = next_id();
        builder = builder
            .with_config_entry("session.record_ep_graph_assignment_info", "1")
            .unwrap_or_else(|e| {
                event(
                    "assignment_unavailable",
                    || json!({"model":kind.filename(),"reason":e.to_string()}),
                );
                e.recover()
            });
        let mut profile = false;
        if let Some(dir) = std::env::var_os("PM_PORTRAIT_PROFILE_DIR").filter(|p| !p.is_empty()) {
            let dir = std::path::PathBuf::from(dir);
            if dir.is_dir() {
                let prefix = dir.join(format!("{}-{id}-{}", std::process::id(), kind.filename()));
                builder = match builder.with_profiling(prefix) {
                    Ok(b) => {
                        profile = true;
                        b
                    }
                    Err(e) => {
                        event(
                            "profile_unavailable",
                            || json!({"model":kind.filename(),"reason":e.to_string()}),
                        );
                        e.recover()
                    }
                };
            } else {
                event(
                    "profile_unavailable",
                    || json!({"model":kind.filename(),"reason":"directory_missing"}),
                );
            }
        }
        (
            builder,
            Some(Self {
                id,
                kind,
                key: 0,
                profile: AtomicBool::new(profile),
            }),
        )
    }

    pub(crate) fn loaded(mut self, session: &Session, ep: &str) -> Arc<Self> {
        self.key = session.ptr() as usize;
        let graph = crate::denoise::graph_assignments(session);
        event("session", || {
            json!({
                "model":self.kind.filename(), "session_id":self.id, "session_ep":ep,
                "graph_assignments":graph.as_ref().ok(), "assignment_error":graph.as_ref().err().map(ToString::to_string),
                "intra_threads":self.kind.intra_threads(ep), "strict_fp32":self.kind.strict_fp32(),
                "profiling":self.profile.load(Ordering::Relaxed),
            })
        });
        Arc::new(self)
    }

    pub fn lease(self: &Arc<Self>) -> Lease {
        LEASES.with_borrow_mut(|stack| stack.push(self.clone()));
        Lease(std::marker::PhantomData)
    }

    pub(crate) fn current(session: &Session) -> Option<Arc<Self>> {
        if !active() {
            return None;
        }
        LEASES.with_borrow(|stack| {
            stack
                .iter()
                .find(|s| s.key == session.ptr() as usize)
                .cloned()
        })
    }

    pub(crate) fn finish_run(&self, session: &mut Session, run_ms: f64, ok: bool) {
        event(
            "ort_run",
            || json!({"model":self.kind.filename(), "session_id":self.id,"run_ms":run_ms,"ok":ok}),
        );
        if self.profile.swap(false, Ordering::Relaxed) {
            let started = timer();
            let profile = session.end_profiling();
            event("profile", || {
                json!({"model":self.kind.filename(), "session_id":self.id,
                "file":profile.as_ref().ok(), "error":profile.as_ref().err().map(ToString::to_string), "flush_ms":ms(started)})
            });
        }
    }
}

pub struct Lease(std::marker::PhantomData<std::rc::Rc<()>>);
impl Drop for Lease {
    fn drop(&mut self) {
        LEASES.with_borrow_mut(|stack| stack.pop());
    }
}
