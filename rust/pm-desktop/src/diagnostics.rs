//! Whitelist-sanitized local diagnostic log collector and modal UI.
//!
//! Privacy guarantee by construction:
//! - Only explicitly whitelisted telemetry fields are ever captured or serialized:
//!   app/SDK versions, OS/arch, GPU adapter/driver summary, ORT execution provider summary,
//!   model availability counts/keys (no paths), numeric stage timings, and fixed error codes.
//! - File paths, filenames, user home directories, GPS coordinates, and raw error strings
//!   are NEVER stored or exported. A defense-in-depth sanitizer also scrubs dynamic driver
//!   strings before serialization.

use crate::{
    i18n::{is_en, tr},
    library::widgets::Palette,
    models::{self, Availability},
};
use serde::Serialize;
use std::{
    collections::VecDeque,
    path::Path,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_TIMINGS: usize = 40;
const MAX_ERRORS: usize = 32;
const DIAGNOSTICS_SCHEMA: &str = "pm-diagnostics-v1";

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuDiagnosticInfo {
    pub adapter_name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_total_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_free_mib: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StageTimingEntry {
    pub utc: String,
    pub stage: &'static str,
    pub duration_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    pub outcome: &'static str,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ErrorCodeEntry {
    pub utc: String,
    pub subsystem: &'static str,
    pub code: &'static str,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelAvailabilitySummary {
    pub ort_ep: String,
    pub ort_library_present: bool,
    pub models_dir_configured: bool,
    pub beauty_available: usize,
    pub beauty_missing: usize,
    pub beauty_unverified: usize,
    pub ai_remove_lama: &'static str,
    pub ai_remove_sam2: &'static str,
    pub ai_remove_depth: &'static str,
    pub ai_remove_person_detector: &'static str,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppEnvironmentInfo {
    pub name: &'static str,
    pub version: &'static str,
    pub sdk_version: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticReport {
    pub schema: &'static str,
    pub generated_utc: String,
    pub privacy_policy: &'static str,
    pub app: AppEnvironmentInfo,
    pub gpu: GpuDiagnosticInfo,
    pub models: ModelAvailabilitySummary,
    pub recent_timings: Vec<StageTimingEntry>,
    pub recent_errors: Vec<ErrorCodeEntry>,
}

#[derive(Default)]
struct DiagnosticsStore {
    gpu: GpuDiagnosticInfo,
    last_viewport_providers: Vec<&'static str>,
    timings: VecDeque<StageTimingEntry>,
    errors: VecDeque<ErrorCodeEntry>,
}

static STORE: OnceLock<Mutex<DiagnosticsStore>> = OnceLock::new();

fn store() -> &'static Mutex<DiagnosticsStore> {
    STORE.get_or_init(|| Mutex::new(DiagnosticsStore::default()))
}

/// Format current wall clock as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) without extra crates.
fn utc_timestamp_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_unix_utc(secs)
}

fn format_unix_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Defense-in-depth sanitizer for driver/adapter strings: strips path-like segments,
/// home directory markers, photo extensions, and control characters.
pub fn sanitize_identifier(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(128));
    for token in raw.split_whitespace() {
        let lower = token.to_ascii_lowercase();
        let looks_like_path = token.starts_with('/')
            || token.starts_with("~/")
            || token.contains(":\\")
            || lower.contains("/home/")
            || lower.contains("/users/")
            || lower.contains("\\users\\")
            || lower.contains("c:/")
            || lower.ends_with(".cr3")
            || lower.ends_with(".arw")
            || lower.ends_with(".nef")
            || lower.ends_with(".dng")
            || lower.ends_with(".jpg")
            || lower.ends_with(".jpeg")
            || lower.ends_with(".png")
            || lower.ends_with(".tif")
            || lower.ends_with(".tiff")
            || lower.ends_with(".pmn");
        if looks_like_path {
            continue;
        }
        if !cleaned.is_empty() {
            cleaned.push(' ');
        }
        for ch in token.chars() {
            if !ch.is_control() && cleaned.len() < 120 {
                cleaned.push(ch);
            }
        }
    }
    if cleaned.is_empty() {
        "unknown".into()
    } else {
        cleaned
    }
}

/// Record the active `wgpu` adapter info once when `Desktop` initializes.
pub fn record_gpu_adapter(adapter: &wgpu::Adapter) {
    let info = adapter.get_info();
    let vram = pm_gpu_engine::device_identity::query_adapter_vram(adapter);
    let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
    guard.gpu = GpuDiagnosticInfo {
        adapter_name: sanitize_identifier(&info.name),
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        driver: sanitize_identifier(&info.driver),
        driver_info: sanitize_identifier(&info.driver_info),
        vram_total_mib: vram.map(|v| v.total_bytes / (1024 * 1024)),
        vram_free_mib: vram.map(|v| v.free_bytes / (1024 * 1024)),
    };
}

fn provider_label(name: &str) -> Option<&'static str> {
    match name {
        "CUDA" | "Cuda" | "cuda" | "CUDAExecutionProvider" => Some("CUDAExecutionProvider"),
        "CPU" | "Cpu" | "cpu" | "CPUExecutionProvider" => Some("CPUExecutionProvider"),
        "CoreML" | "CoreMl" | "coreml" | "CoreMLExecutionProvider" => Some("CoreMLExecutionProvider"),
        "DirectML" | "DirectMl" | "dml" | "DmlExecutionProvider" => Some("DmlExecutionProvider"),
        _ => None,
    }
}

/// Cached frames and platform preferences cannot establish which provider ran.
/// Keep only the last viewport's observed provider names, never raw stage details.
pub fn record_viewport_providers(contract: &pm_sdk::ExecutionContract) {
    let mut providers = Vec::new();
    for stage in &contract.stage_providers {
        let ran_ort = stage.cache_outcome == "miss_computed"
            && matches!(stage.hit_miss_reason.as_str(), "ort_executed" | "transient_cpu_fallback");
        let ran_raw = stage.stage_id == "RawNindDenoise" && stage.cache_outcome == "miss";
        if !ran_ort && !ran_raw {
            continue;
        }
        for provider in stage.execution_provider.split('+').filter_map(provider_label) {
            if !providers.contains(&provider) {
                providers.push(provider);
            }
        }
    }
    if !providers.is_empty() {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        guard.last_viewport_providers = providers;
    }
}

/// Record a sanitized numeric stage timing (zero paths, zero filenames).
pub fn record_timing(
    stage: &'static str,
    duration_ms: f64,
    dims: Option<(u32, u32)>,
    outcome: &'static str,
) {
    if !duration_ms.is_finite() || duration_ms < 0.0 {
        return;
    }
    let rounded = (duration_ms * 100.0).round() / 100.0;
    let entry = StageTimingEntry {
        utc: utc_timestamp_now(),
        stage,
        duration_ms: rounded,
        width: dims.map(|d| d.0),
        height: dims.map(|d| d.1),
        outcome,
    };
    let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
    if guard.timings.len() >= MAX_TIMINGS {
        guard.timings.pop_front();
    }
    guard.timings.push_back(entry);
}

/// Classify any internal error string into a strictly whitelisted static error code and discard
/// the original message so file paths/filenames can never enter the diagnostic log.
pub fn classify_error_code(raw: &str) -> &'static str {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("vram") || lower.contains("out of memory") || lower.contains("显存") {
        "LOW_VRAM"
    } else if lower.contains("cancel") || lower.contains("取消") {
        "OPERATION_CANCELLED"
    } else if lower.contains("permission") || lower.contains("read-only") || lower.contains("权限") {
        "IO_PERMISSION"
    } else if lower.contains("missing model") || lower.contains("缺少模型") || lower.contains("unavailable") {
        "MODEL_MISSING"
    } else if lower.contains("checksum") || lower.contains("sha256") || lower.contains("校验") || lower.contains("unreviewed") {
        "MODEL_VERIFY_FAILED"
    } else if lower.contains("hdr") || lower.contains("exr") {
        "HDR_UNSUPPORTED"
    } else if lower.contains("overwrite") || lower.contains("already exists") || lower.contains("覆盖") {
        "EXPORT_CONFLICT"
    } else if lower.contains("source changed") || lower.contains("modified") || lower.contains("原图已修改") {
        "SOURCE_MODIFIED"
    } else if lower.contains("decode") || lower.contains("解码") || lower.contains("corrupt") {
        "DECODE_FAILED"
    } else if lower.contains("export") || lower.contains("导出") {
        "EXPORT_FAILED"
    } else if lower.contains("analysis") || lower.contains("识别") {
        "ANALYSIS_FAILED"
    } else if lower.contains("render") || lower.contains("gpu") || lower.contains("渲染") {
        "RENDER_FAILED"
    } else {
        "INTERNAL_ERROR"
    }
}

/// Record a strictly whitelisted error code (never stores raw message or paths).
pub fn record_error(subsystem: &'static str, raw_error: &str) {
    let code = classify_error_code(raw_error);
    let entry = ErrorCodeEntry {
        utc: utc_timestamp_now(),
        subsystem,
        code,
    };
    let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
    if guard.errors.len() >= MAX_ERRORS {
        guard.errors.pop_front();
    }
    guard.errors.push_back(entry);
}

fn availability_code(state: &Availability) -> &'static str {
    match state {
        Availability::Available => "available",
        Availability::Missing => "missing",
        Availability::Unreviewed(_) => "unverified",
    }
}

fn ort_ep_summary(observed: &[&str], ort_lib_present: bool) -> String {
    if !observed.is_empty() {
        return format!("{} (last viewport with reported inference)", observed.join(" + "));
    }
    if std::env::var("PM_AI_CPU").is_ok_and(|v| v.trim() == "1") {
        return "Not observed (CPUExecutionProvider requested by PM_AI_CPU=1)".into();
    }
    if !ort_lib_present {
        return "Not observed (no configured ORT library found)".into();
    }
    let candidates = if cfg!(target_os = "macos") {
        "CoreMLExecutionProvider / CPUExecutionProvider"
    } else if cfg!(target_os = "windows") {
        "CUDAExecutionProvider / DmlExecutionProvider / CPUExecutionProvider"
    } else {
        "CUDAExecutionProvider / CPUExecutionProvider"
    };
    format!("Not observed (platform candidates include {candidates})")
}

/// Capture a fresh whitelist-sanitized diagnostic snapshot.
pub fn capture_report() -> DiagnosticReport {
    let cfg = models::config(pm_sdk::PipelineCacheSlotKind::Ui);
    let ort_library_present = cfg.ort_library.as_deref().is_some_and(Path::is_file);
    let models_dir_configured = cfg.models_dir.as_deref().is_some_and(Path::is_dir);

    let beauty = models::beauty_availability(cfg.retouch_models_dir.as_deref());
    let mut beauty_available = 0usize;
    let mut beauty_missing = 0usize;
    let mut beauty_unverified = 0usize;
    for state in beauty.values() {
        match state {
            Availability::Available => beauty_available += 1,
            Availability::Missing => beauty_missing += 1,
            Availability::Unreviewed(_) => beauty_unverified += 1,
        }
    }
    let ai_remove = models::ai_remove_availability(cfg.models_dir.as_deref());

    let (gpu, ort_observed, recent_timings, recent_errors) = {
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        (
            guard.gpu.clone(),
            guard.last_viewport_providers.clone(),
            guard.timings.iter().cloned().collect(),
            guard.errors.iter().cloned().collect(),
        )
    };

    let ort_ep = ort_ep_summary(&ort_observed, ort_library_present);

    DiagnosticReport {
        schema: DIAGNOSTICS_SCHEMA,
        generated_utc: utc_timestamp_now(),
        privacy_policy: "whitelist_only_no_paths_no_filenames_no_gps_no_home_dirs",
        app: AppEnvironmentInfo {
            name: "PixelMaster Studio",
            version: env!("CARGO_PKG_VERSION"),
            sdk_version: pm_sdk::SDK_VERSION,
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        },
        gpu,
        models: ModelAvailabilitySummary {
            ort_ep,
            ort_library_present,
            models_dir_configured,
            beauty_available,
            beauty_missing,
            beauty_unverified,
            ai_remove_lama: availability_code(&ai_remove.lama),
            ai_remove_sam2: availability_code(&ai_remove.sam2),
            ai_remove_depth: availability_code(&ai_remove.depth),
            ai_remove_person_detector: availability_code(&ai_remove.person_detector),
        },
        recent_timings,
        recent_errors,
    }
}

impl DiagnosticReport {
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn to_plain_text(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str(&format!(
            "PixelMaster Studio Diagnostic Log ({})\n",
            self.schema
        ));
        out.push_str(&format!("Generated UTC : {}\n", self.generated_utc));
        out.push_str(&format!("Privacy Policy: {}\n", self.privacy_policy));
        out.push_str("\n[Application]\n");
        out.push_str(&format!(
            "  App Version : {} (SDK {})\n",
            self.app.version, self.app.sdk_version
        ));
        out.push_str(&format!(
            "  Platform    : {} / {}\n",
            self.app.os, self.app.arch
        ));
        out.push_str("\n[GPU / Graphics]\n");
        out.push_str(&format!(
            "  Adapter     : {} ({})\n",
            self.gpu.adapter_name, self.gpu.device_type
        ));
        out.push_str(&format!("  Backend     : {}\n", self.gpu.backend));
        out.push_str(&format!(
            "  Driver      : {} ({})\n",
            self.gpu.driver, self.gpu.driver_info
        ));
        if let Some(total) = self.gpu.vram_total_mib {
            let free = self.gpu.vram_free_mib.unwrap_or(0);
            out.push_str(&format!("  VRAM        : {total} MiB total ({free} MiB free)\n"));
        }
        out.push_str("\n[AI Runtime & Models]\n");
        out.push_str(&format!("  ORT EP      : {}\n", self.models.ort_ep));
        out.push_str(&format!(
            "  ORT Library : {}\n",
            if self.models.ort_library_present {
                "present"
            } else {
                "default"
            }
        ));
        out.push_str(&format!(
            "  Beauty Pack : available={}, missing={}, unverified={}\n",
            self.models.beauty_available,
            self.models.beauty_missing,
            self.models.beauty_unverified
        ));
        out.push_str(&format!(
            "  AI Remove   : lama={}, sam2={}, depth={}, person_detector={}\n",
            self.models.ai_remove_lama,
            self.models.ai_remove_sam2,
            self.models.ai_remove_depth,
            self.models.ai_remove_person_detector
        ));
        out.push_str(&format!(
            "\n[Recent Stage Timings ({})]\n",
            self.recent_timings.len()
        ));
        if self.recent_timings.is_empty() {
            out.push_str("  (none recorded yet)\n");
        } else {
            for t in &self.recent_timings {
                let dims = match (t.width, t.height) {
                    (Some(w), Some(h)) => format!(" {w}x{h}"),
                    _ => String::new(),
                };
                out.push_str(&format!(
                    "  {}  {:<18} {:>7.2} ms  {}{}\n",
                    t.utc, t.stage, t.duration_ms, t.outcome, dims
                ));
            }
        }
        out.push_str(&format!(
            "\n[Recent Sanitized Error Codes ({})]\n",
            self.recent_errors.len()
        ));
        if self.recent_errors.is_empty() {
            out.push_str("  (none)\n");
        } else {
            for e in &self.recent_errors {
                out.push_str(&format!(
                    "  {}  [{}] {}\n",
                    e.utc, e.subsystem, e.code
                ));
            }
        }
        out
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum ViewFormat {
    #[default]
    Text,
    Json,
}

#[derive(Default)]
pub struct DiagnosticsModalState {
    pub open: bool,
    format: ViewFormat,
    cached_report: Option<DiagnosticReport>,
    cached_text: String,
    cached_json: String,
    pending_rx: Option<std::sync::mpsc::Receiver<DiagnosticReport>>,
    copied_at: Option<Instant>,
    status: Option<(String, bool)>,
}

impl DiagnosticsModalState {
    pub fn open_and_refresh(&mut self) {
        self.open = true;
        self.refresh();
        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!("[diagnostics] modal_opened");
        }
        crate::trace::ui_trigger("diagnostics", "open", "");
    }

    pub fn refresh(&mut self) {
        let (tx, rx) = std::sync::mpsc::channel();
        self.pending_rx = Some(rx);
        self.status = None;
        std::thread::Builder::new()
            .name("pm-diagnostics".into())
            .spawn(move || {
                let _ = tx.send(capture_report());
            })
            .ok();
    }

    pub fn show(&mut self, ctx: &egui::Context, p: Palette) {
        if !self.open {
            return;
        }
        if let Some(rx) = &self.pending_rx {
            match rx.try_recv() {
                Ok(report) => {
                    self.cached_text = report.to_plain_text();
                    self.cached_json = report.to_json_pretty();
                    self.cached_report = Some(report);
                    self.pending_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(50));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.pending_rx = None;
                }
            }
        } else if self.cached_report.is_none() {
            self.refresh();
        }
        if let Some(at) = self.copied_at {
            let rem = Duration::from_secs(2).saturating_sub(at.elapsed());
            if rem.is_zero() {
                self.copied_at = None;
            } else {
                ctx.request_repaint_after(rem);
            }
        }

        let mut close_clicked = false;
        let modal = p.dialog(egui::Id::new("diagnostics-log")).show(ctx, |ui| {
            ui.set_width(if is_en() { 640. } else { 600. });
            ui.spacing_mut().item_spacing = egui::vec2(8., 8.);

            ui.horizontal(|ui| {
                ui.heading(tr("诊断日志"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .selectable_label(self.format == ViewFormat::Json, "JSON")
                        .clicked()
                    {
                        self.format = ViewFormat::Json;
                        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                            eprintln!("[diagnostics] format=json");
                        }
                    }
                    if ui
                        .selectable_label(self.format == ViewFormat::Text, tr("摘要文本"))
                        .clicked()
                    {
                        self.format = ViewFormat::Text;
                        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                            eprintln!("[diagnostics] format=text");
                        }
                    }
                });
            });

            // Explicit privacy badge.
            let banner_bg = p.base;
            egui::Frame::NONE
                .fill(banner_bg)
                .stroke(egui::Stroke::new(1.0_f32, p.line))
                .corner_radius(6)
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(
                            p.success,
                            egui::RichText::new(tr("隐私白名单脱敏")).strong().size(11.5),
                        );
                        ui.colored_label(
                            p.secondary,
                            egui::RichText::new(tr(
                                "仅记录版本、系统架构、GPU/驱动、ORT 后端、模型就绪汇总与耗时/错误码，严格不含任何文件路径、文件名、用户目录或 GPS 信息。",
                            ))
                            .size(11.),
                        );
                    });
                });

            let body = match self.format {
                ViewFormat::Text => &self.cached_text,
                ViewFormat::Json => &self.cached_json,
            };

            egui::Frame::NONE
                .fill(p.base)
                .stroke(egui::Stroke::new(1.0_f32, p.line))
                .corner_radius(6)
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("diagnostics-body-scroll")
                        .max_height(320.)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(body)
                                        .monospace()
                                        .size(11.5)
                                        .color(p.text),
                                )
                                .selectable(true),
                            );
                        });
                });

            if let Some((msg, is_err)) = &self.status {
                ui.colored_label(
                    if *is_err { p.danger } else { p.success },
                    egui::RichText::new(msg).size(11.5),
                );
            }

            ui.separator();
            ui.horizontal(|ui| {
                if ui.button(tr("刷新")).clicked() {
                    self.refresh();
                }
                let copy_label = if self.copied_at.is_some() {
                    tr("已复制 ✓")
                } else {
                    tr("复制日志")
                };
                if ui.button(copy_label).clicked() {
                    let payload = match self.format {
                        ViewFormat::Text => self.cached_text.clone(),
                        ViewFormat::Json => self.cached_json.clone(),
                    };
                    ctx.copy_text(payload);
                    self.copied_at = Some(Instant::now());
                    if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                        eprintln!(
                            "[diagnostics] copied format={}",
                            if self.format == ViewFormat::Json { "json" } else { "text" }
                        );
                    }
                    crate::trace::ui_trigger("diagnostics", "copy", "");
                }
                if ui.button(tr("保存 JSON…")).clicked() {
                    if let Some(dst) = rfd::FileDialog::new()
                        .set_file_name("pixelmaster-diagnostics.json")
                        .add_filter("JSON", &["json"])
                        .save_file()
                    {
                        match std::fs::write(&dst, &self.cached_json) {
                            Ok(()) => {
                                self.status = Some((tr("已保存脱敏诊断日志 (JSON)").into(), false));
                            }
                            Err(_) => {
                                self.status = Some((tr("保存诊断日志失败").into(), true));
                            }
                        }
                    }
                }
                if ui.button(tr("保存 TXT…")).clicked() {
                    if let Some(dst) = rfd::FileDialog::new()
                        .set_file_name("pixelmaster-diagnostics.txt")
                        .add_filter("Text", &["txt"])
                        .save_file()
                    {
                        match std::fs::write(&dst, &self.cached_text) {
                            Ok(()) => {
                                self.status = Some((tr("已保存脱敏诊断日志 (TXT)").into(), false));
                            }
                            Err(_) => {
                                self.status = Some((tr("保存诊断日志失败").into(), true));
                            }
                        }
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(tr("关闭")).clicked() {
                        close_clicked = true;
                    }
                });
            });
        });

        if close_clicked || modal.should_close() {
            self.open = false;
            if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                eprintln!("[diagnostics] modal_closed");
            }
        }
    }
}
