//! Lightweight end-to-end performance trace channel shared across `pm-ai`, `pm-sdk`, and `pm-desktop`.
//!
//! Emits structured single-line `[pm-trace] id=<id> phase=<phase> ...` records to stderr (and
//! optionally appends JSONL lines to `PM_TRACE_LOG` when set) with near-zero overhead when inactive.

use std::{
    cell::Cell,
    fs::OpenOptions,
    io::{BufWriter, Write},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex, OnceLock,
    },
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT_TRACE_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static CURRENT_TRACE_ID: Cell<u64> = const { Cell::new(0) };
}

/// Allocate a fresh non-zero trace ID for a UI action or headless SDK request.
pub fn next_trace_id() -> u64 {
    NEXT_TRACE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Return the active thread-local trace ID (`0` when unbound).
#[inline]
pub fn current_id() -> u64 {
    CURRENT_TRACE_ID.get()
}

/// RAII scope binding `trace_id` on the current thread.
pub struct TraceScope {
    prev: u64,
}

impl Drop for TraceScope {
    fn drop(&mut self) {
        CURRENT_TRACE_ID.set(self.prev);
    }
}

/// Bind `trace_id` for the duration of the returned scope. Passing `0` preserves the current ID
/// if one is already active so nested SDK calls inherit the caller's trace ID cleanly.
pub fn enter(trace_id: u64) -> TraceScope {
    let prev = CURRENT_TRACE_ID.get();
    if trace_id != 0 {
        CURRENT_TRACE_ID.set(trace_id);
    }
    TraceScope { prev }
}

fn env_mode() -> i8 {
    static MODE: OnceLock<i8> = OnceLock::new();
    *MODE.get_or_init(|| {
        if let Ok(v) = std::env::var("PM_TRACE") {
            let trimmed = v.trim();
            if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
                return -1;
            }
            if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
                return 1;
            }
        }
        if std::env::var_os("PM_TRACE_LOG").is_some_and(|p| !p.is_empty()) {
            return 1;
        }
        0
    })
}

/// True when tracing should emit for the current thread (`trace_id > 0` or `PM_TRACE=1`),
/// unless explicitly muted via `PM_TRACE=0`.
#[inline]
pub fn enabled() -> bool {
    let mode = env_mode();
    if mode < 0 {
        return false;
    }
    mode > 0 || CURRENT_TRACE_ID.get() > 0
}

fn jsonl_sink() -> Option<&'static Mutex<BufWriter<std::fs::File>>> {
    static SINK: OnceLock<Option<Mutex<BufWriter<std::fs::File>>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("PM_TRACE_LOG").filter(|p| !p.is_empty())?;
        if let Some(parent) = std::path::Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let file = OpenOptions::new().create(true).append(true).open(path).ok()?;
        Some(Mutex::new(BufWriter::new(file)))
    })
    .as_ref()
}

/// Emit a structured `[pm-trace]` event using the current thread-local trace ID.
pub fn emit(phase: &str, detail: &str) {
    if !enabled() {
        return;
    }
    emit_with_id(CURRENT_TRACE_ID.get(), phase, detail);
}

/// Emit a structured `[pm-trace]` event with an explicit `trace_id`.
pub fn emit_with_id(id: u64, phase: &str, detail: &str) {
    let mode = env_mode();
    if mode < 0 || (mode == 0 && id == 0) {
        return;
    }
    let _ = writeln!(std::io::stderr().lock(), "[pm-trace] id={id} phase={phase} {detail}");
    if let Some(sink) = jsonl_sink() {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        if let Ok(mut w) = sink.lock() {
            let row = serde_json::json!({
                "ts_ms": ts_ms,
                "pid": std::process::id(),
                "id": id,
                "phase": phase,
                "detail": detail,
            });
            let _ = writeln!(w, "{row}");
            let _ = w.flush();
        }
    }
}
