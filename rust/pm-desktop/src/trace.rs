//! Non-blocking end-to-end UI -> Worker -> SDK -> GPU Present performance trace pipeline.
//!
//! Emits structured `[pm-trace]` single-line logs to `stderr` (unless `PM_TRACE=0`) and
//! structured JSONL records to a rotating log file (`PM_TRACE_LOG`, or `ml/logs/pm_trace.jsonl`
//! when running inside the repo, or `<cache_dir>/pm_trace.jsonl`). All formatting and disk I/O
//! runs on a dedicated background thread with a bounded channel so UI/GPU frames never stall.

use serde_json::{Map, Value};
use std::{
    env, fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Mutex, OnceLock,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_LOG_BYTES: u64 = 32 * 1024 * 1024;
const CHANNEL_CAP: usize = 2048;
/// Re-use a fresh UI trigger across commands dispatched within the same interaction window.
const ACTION_REUSE_WINDOW: Duration = Duration::from_millis(600);

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static LATEST_UI: OnceLock<Mutex<LatestUiAction>> = OnceLock::new();
static SINK: OnceLock<mpsc::SyncSender<TraceEvent>> = OnceLock::new();

#[derive(Clone)]
struct LatestUiAction {
    id: u64,
    at: Instant,
    kind: &'static str,
    target: String,
    slider_active: Option<(String, Instant)>,
}

struct TraceEvent {
    id: u64,
    ts_ms: u128,
    phase: &'static str,
    fields: Vec<(&'static str, FieldValue)>,
}

#[derive(Clone)]
pub enum FieldValue {
    Str(String),
    StaticStr(&'static str),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
}

impl From<&'static str> for FieldValue {
    fn from(v: &'static str) -> Self {
        Self::StaticStr(v)
    }
}

impl From<String> for FieldValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

impl From<u64> for FieldValue {
    fn from(v: u64) -> Self {
        Self::U64(v)
    }
}

impl From<usize> for FieldValue {
    fn from(v: usize) -> Self {
        Self::U64(v as u64)
    }
}

impl From<u32> for FieldValue {
    fn from(v: u32) -> Self {
        Self::U64(u64::from(v))
    }
}

impl From<i64> for FieldValue {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}

impl From<f64> for FieldValue {
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

impl From<f32> for FieldValue {
    fn from(v: f32) -> Self {
        Self::F64(f64::from(v))
    }
}

impl From<bool> for FieldValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

pub fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn latest_slot() -> &'static Mutex<LatestUiAction> {
    LATEST_UI.get_or_init(|| {
        Mutex::new(LatestUiAction {
            id: 0,
            at: Instant::now() - Duration::from_secs(60),
            kind: "init",
            target: String::new(),
            slider_active: None,
        })
    })
}

/// Record a discrete UI trigger (button click, tab switch, toggle, photo switch, shortcut, modal action)
/// and return `(trace_id, t_ui)`.
pub fn ui_trigger(kind: &'static str, target: impl Into<String>, detail: impl Into<String>) -> (u64, Instant) {
    let id = next_id();
    let now = Instant::now();
    let target = target.into();
    let detail = detail.into();
    {
        let mut guard = latest_slot().lock().unwrap_or_else(|e| e.into_inner());
        guard.id = id;
        guard.at = now;
        guard.kind = kind;
        guard.target = target.clone();
        guard.slider_active = None;
    }
    let mut fields = vec![
        ("kind", FieldValue::StaticStr(kind)),
        ("target", FieldValue::Str(target)),
    ];
    if !detail.is_empty() {
        fields.push(("detail", FieldValue::Str(detail)));
    }
    emit(id, "ui_trigger", fields);
    (id, now)
}

/// Record a slider value change, coalescing continuous drags of the same slider onto a single
/// `trace_id` while refreshing the `t_ui` timestamp for accurate frame-to-glass latency.
pub fn ui_slider(label: &str, value: f32, reset: bool) -> (u64, Instant) {
    let now = Instant::now();
    let (id, is_new) = {
        let mut guard = latest_slot().lock().unwrap_or_else(|e| e.into_inner());
        let reuse = !reset
            && guard
                .slider_active
                .as_ref()
                .is_some_and(|(name, at)| name == label && at.elapsed() < Duration::from_millis(250));
        if reuse {
            guard.at = now;
            if let Some((_, at)) = &mut guard.slider_active {
                *at = now;
            }
            (guard.id, false)
        } else {
            let id = next_id();
            guard.id = id;
            guard.at = now;
            guard.kind = if reset { "slider_reset" } else { "slider" };
            guard.target = label.to_owned();
            guard.slider_active = (!reset).then(|| (label.to_owned(), now));
            (id, true)
        }
    };
    if is_new || reset {
        emit(
            id,
            "ui_trigger",
            vec![
                (
                    "kind",
                    FieldValue::StaticStr(if reset { "slider_reset" } else { "slider" }),
                ),
                ("target", FieldValue::Str(label.to_owned())),
                ("value", FieldValue::F64(f64::from(value))),
            ],
        );
    }
    (id, now)
}

/// Return the currently active UI action's `(trace_id, t_ui)` if triggered recently, otherwise
/// mint a fresh trace for background/implicit commands (e.g. initial load or viewport resize).
pub fn active_or_new(fallback_kind: &'static str, fallback_target: &str) -> (u64, Instant) {
    let guard = latest_slot().lock().unwrap_or_else(|e| e.into_inner());
    if guard.id != 0 && guard.at.elapsed() <= ACTION_REUSE_WINDOW {
        return (guard.id, guard.at);
    }
    drop(guard);
    ui_trigger(fallback_kind, fallback_target, "")
}

/// Emit a structured trace event on the asynchronous logger thread (never blocks caller).
pub fn emit(id: u64, phase: &'static str, fields: Vec<(&'static str, FieldValue)>) {
    if id == 0 {
        return;
    }
    let tx = sink();
    let _ = tx.try_send(TraceEvent {
        id,
        ts_ms: now_unix_ms(),
        phase,
        fields,
    });
}

fn sink() -> &'static mpsc::SyncSender<TraceEvent> {
    SINK.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<TraceEvent>(CHANNEL_CAP);
        let stderr_enabled = env::var("PM_TRACE").map_or(true, |v| v.trim() != "0");
        let log_path = resolve_log_path();
        let _ = thread::Builder::new()
            .name("pm-trace-log".into())
            .spawn(move || writer_loop(rx, stderr_enabled, log_path));
        tx
    })
}

fn resolve_log_path() -> Option<PathBuf> {
    if let Some(override_path) = env::var_os("PM_TRACE_LOG").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(override_path));
    }
    if let Ok(cwd) = env::current_dir() {
        let repo_logs = cwd.join("ml/logs");
        if repo_logs.is_dir() {
            return Some(repo_logs.join("pm_trace.jsonl"));
        }
    }
    crate::models::cache_dir().map(|dir| dir.join("pm_trace.jsonl"))
}

fn open_rotating_log(path: &Path) -> Option<(BufWriter<fs::File>, u64)> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let current_len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if current_len >= MAX_LOG_BYTES {
        let rotated = rotated_path(path);
        let _ = fs::rename(path, rotated);
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()?;
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    Some((BufWriter::new(file), size))
}

fn rotated_path(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".1");
    PathBuf::from(os)
}

fn writer_loop(rx: mpsc::Receiver<TraceEvent>, stderr_enabled: bool, log_path: Option<PathBuf>) {
    let mut file_state = log_path.as_deref().and_then(open_rotating_log);
    let mut pending_flush = 0usize;
    for event in rx {
        let line = format_text_line(&event);
        if stderr_enabled {
            eprintln!("{line}");
        }
        if let Some(path) = log_path.as_deref() {
            if file_state.is_none() {
                file_state = open_rotating_log(path);
            }
            if let Some((writer, bytes)) = &mut file_state {
                let json = format_json_line(&event);
                if writeln!(writer, "{json}").is_ok() {
                    *bytes += json.len() as u64 + 1;
                    pending_flush += 1;
                    if *bytes >= MAX_LOG_BYTES {
                        let _ = writer.flush();
                        file_state = None;
                        let _ = fs::rename(path, rotated_path(path));
                        pending_flush = 0;
                    } else if pending_flush >= 8
                        || matches!(
                            event.phase,
                            "frame_presented" | "qa_rect" | "qa_filter" | "qa_value" | "sdk_exec" | "analysis_done" | "ai_remove_done"
                        )
                    {
                        let _ = writer.flush();
                        pending_flush = 0;
                    }
                }
            }
        }
    }
    if let Some((mut writer, _)) = file_state {
        let _ = writer.flush();
    }
}

fn format_text_line(ev: &TraceEvent) -> String {
    let mut out = format!(
        "[pm-trace] id={} ts_ms={} phase={}",
        ev.id, ev.ts_ms, ev.phase
    );
    for (k, v) in &ev.fields {
        out.push(' ');
        out.push_str(k);
        out.push('=');
        match v {
            FieldValue::StaticStr(s) => append_quoted_if_needed(&mut out, s),
            FieldValue::Str(s) => append_quoted_if_needed(&mut out, s),
            FieldValue::U64(n) => out.push_str(&n.to_string()),
            FieldValue::I64(n) => out.push_str(&n.to_string()),
            FieldValue::F64(x) => out.push_str(&format!("{x:.2}")),
            FieldValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        }
    }
    out
}

fn append_quoted_if_needed(out: &mut String, s: &str) {
    if s.is_empty() || s.contains([' ', '"', '\n', '\r', '\t']) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                _ => out.push(ch),
            }
        }
        out.push('"');
    } else {
        out.push_str(s);
    }
}

fn format_json_line(ev: &TraceEvent) -> String {
    let mut map = Map::with_capacity(ev.fields.len() + 3);
    map.insert("id".into(), Value::from(ev.id));
    map.insert("ts_ms".into(), Value::from(ev.ts_ms as u64));
    map.insert("phase".into(), Value::from(ev.phase));
    for (k, v) in &ev.fields {
        let val = match v {
            FieldValue::StaticStr(s) => Value::from(*s),
            FieldValue::Str(s) => Value::from(s.as_str()),
            FieldValue::U64(n) => Value::from(*n),
            FieldValue::I64(n) => Value::from(*n),
            FieldValue::F64(x) => serde_json::Number::from_f64((*x * 100.0).round() / 100.0)
                .map(Value::Number)
                .unwrap_or(Value::Null),
            FieldValue::Bool(b) => Value::from(*b),
        };
        map.insert((*k).into(), val);
    }
    Value::Object(map).to_string()
}

pub(crate) fn qa_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env::var("PM_QA_LAYOUT").as_deref() == Ok("1"))
}

// A filter change can replace controls without moving a single rectangle.
// Track its revision, never the text typed by the user.
static QA_VIEW: AtomicU64 = AtomicU64::new(0);
pub(crate) fn qa_filter_changed() {
    if qa_enabled() {
        let view = QA_VIEW.fetch_add(1, Ordering::Relaxed) + 1;
        emit(next_id(), "qa_filter", vec![("view", (view as i64).into())]);
    }
}

/// Report the bound value after a control writes to the active recipe.
pub(crate) fn qa_value(ui: &egui::Ui, id: egui::Id, field: &'static str, amount: f32) {
    if !qa_enabled() { return; }
    let view = QA_VIEW.load(Ordering::Relaxed);
    let state = (view, amount.to_bits());
    let key = id.with(("qa-value", field));
    if ui.data_mut(|d| {
        if d.get_temp(key) == Some(state) { return false; }
        d.insert_temp(key, state);
        true
    }) {
        emit(next_id(), "qa_value", vec![
            ("view", view.into()), ("field", field.into()), ("amount", amount.into()),
        ]);
    }
}

/// Opt-in observation for the X11 acceptance driver. It still has to operate
/// the real window through OS input. No commands or image data are accepted.
pub(crate) fn qa_rect(ui: &egui::Ui, id: egui::Id, label: &str, rect: egui::Rect) {
    if !qa_enabled()
        || !ui.clip_rect().contains(rect.center())
    {
        return;
    }
    let scale = ui.ctx().pixels_per_point();
    let bounds = [rect.left(), rect.top(), rect.right(), rect.bottom()]
        .map(|v| (v * scale).round() as i64);
    let view = QA_VIEW.load(Ordering::Relaxed);
    let state = (view, bounds);
    let key = id.with(("qa-rect", label));
    if ui.data_mut(|d| {
        if d.get_temp(key) == Some(state) {
            return false;
        }
        d.insert_temp(key, state);
        true
    }) {
        let [x0, y0, x1, y1] = bounds;
        emit(next_id(), "qa_rect", vec![
            ("view", (view as i64).into()),
            ("label", label.to_owned().into()), ("x0", x0.into()), ("y0", y0.into()),
            ("x1", x1.into()), ("y1", y1.into()),
        ]);
    }
}
