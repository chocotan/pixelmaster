//! Desktop Gallery & Filmstrip state, background batch runner, persistence, and UI helpers
//! for offline AI Smart Culling.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{mpsc, Arc},
    time::Duration,
};

use egui::{vec2, Align2, Color32, FontId, Pos2, Rect, StrokeKind, Ui};
use pm_sdk::culling::{
    spawn_culling_batch, CullingBatchRequest, CullingConfig, CullingJobHandle, CullingProgress,
    CullingReason, CullingStatus, PhotoCullingResult, VisualFingerprint,
};
use serde::{Deserialize, Serialize};

use super::{Action, Document, Filmstrip, Flag};
use crate::{
    i18n::{is_en, pick},
    icons::paint,
    library::widgets::{truncate, Palette},
    models,
    style,
    widgets::{at, button, Look},
};

/// Active AI Culling filter applied on top of gallery/filmstrip view.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) enum AiCullingFilter {
    #[default]
    All,
    BestPicks,
    ClosedEyes,
    Blurry,
    Rejects,
}

impl AiCullingFilter {
    pub(super) const PILLS: [Self; 4] = [
        Self::All,
        Self::BestPicks,
        Self::ClosedEyes,
        Self::Blurry,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::All => pick("全部", "All"),
            Self::BestPicks => pick("最佳精选", "Best Picks"),
            Self::ClosedEyes => pick("闭眼", "Closed Eyes"),
            Self::Blurry => pick("模糊", "Blurry"),
            Self::Rejects => pick("瑕疵图", "Rejects"),
        }
    }

    pub(super) fn trace_name(self) -> &'static str {
        match self {
            Self::All => "filter_all",
            Self::BestPicks => "filter_best_picks",
            Self::ClosedEyes => "filter_closed_eyes",
            Self::Blurry => "filter_blurry",
            Self::Rejects => "filter_rejects",
        }
    }
}

/// Compact per-photo culling summary persisted inside `project.meta[path]["culling"]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SavedCullingMeta {
    status: CullingStatus,
    #[serde(default)]
    reasons: Vec<CullingReason>,
    overall_score: f32,
    focus_score: f32,
    is_blurry: bool,
    eyes_closed: bool,
    min_ear: f32,
    face_count: u32,
    smile_score: f32,
    mouth_open: bool,
    exposure_score: f32,
    used_eye_focus: bool,
    #[serde(default)]
    capture_timestamp_ms: Option<i64>,
    #[serde(default)]
    group_id: Option<u32>,
    #[serde(default)]
    group_rank: Option<u32>,
    #[serde(default)]
    group_size: Option<u32>,
    #[serde(default)]
    is_group_best: bool,
}

impl From<&PhotoCullingResult> for SavedCullingMeta {
    fn from(r: &PhotoCullingResult) -> Self {
        Self {
            status: r.status,
            reasons: r.reasons.clone(),
            overall_score: r.overall_score,
            focus_score: r.focus_score,
            is_blurry: r.is_blurry,
            eyes_closed: r.eyes_closed,
            min_ear: r.min_ear,
            face_count: r.face_count,
            smile_score: r.smile_score,
            mouth_open: r.mouth_open,
            exposure_score: r.exposure_score,
            used_eye_focus: r.used_eye_focus,
            capture_timestamp_ms: r.capture_timestamp_ms,
            group_id: r.group_id,
            group_rank: r.group_rank,
            group_size: r.group_size,
            is_group_best: r.is_group_best,
        }
    }
}

impl From<SavedCullingMeta> for PhotoCullingResult {
    fn from(s: SavedCullingMeta) -> Self {
        Self {
            status: s.status,
            reasons: s.reasons,
            overall_score: s.overall_score,
            focus_score: s.focus_score,
            is_blurry: s.is_blurry,
            eyes_closed: s.eyes_closed,
            min_ear: s.min_ear,
            face_count: s.face_count,
            smile_score: s.smile_score,
            mouth_open: s.mouth_open,
            exposure_score: s.exposure_score,
            used_eye_focus: s.used_eye_focus,
            faces: Vec::new(),
            fingerprint: VisualFingerprint::default(),
            capture_timestamp_ms: s.capture_timestamp_ms,
            group_id: s.group_id,
            group_rank: s.group_rank,
            group_size: s.group_size,
            is_group_best: s.is_group_best,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CullingCounts {
    pub analyzed: usize,
    pub best_picks: usize,
    pub closed_eyes: usize,
    pub blurry: usize,
    pub rejects: usize,
    pub groups: u32,
}

#[derive(Default)]
pub(super) struct CullingState {
    results: HashMap<PathBuf, PhotoCullingResult>,
    companion_jpegs_by_raw: HashMap<PathBuf, Vec<PathBuf>>,
    hydrated: bool,
    job: Option<CullingJobHandle>,
    progress: Option<CullingProgress>,
    last_error: Option<String>,
    cached_counts: std::cell::Cell<Option<(u64, usize, CullingCounts)>>,
    pub(super) filter: AiCullingFilter,
    pub(super) group_bursts: bool,
    pub(super) collapse_bursts: bool,
    pub(super) expanded_bursts: std::collections::HashSet<u32>,
    pub(super) revision: u64,
}

impl CullingState {
    pub(super) fn is_running(&self) -> bool {
        self.job.is_some()
    }

    pub(super) fn has_results(&self) -> bool {
        !self.results.is_empty()
    }

    pub(super) fn has_bar(&self) -> bool {
        self.is_running() || self.has_results() || self.last_error.is_some()
    }

    pub(super) fn get(&self, path: &Path) -> Option<&PhotoCullingResult> {
        self.results.get(path)
    }

    pub(super) fn set_filter(&mut self, next: AiCullingFilter) {
        if self.filter != next {
            self.filter = next;
            self.revision = self.revision.wrapping_add(1);
            crate::trace::ui_trigger("ai_culling", next.trace_name(), "");
        }
    }

    pub(super) fn toggle_group_bursts(&mut self) {
        self.group_bursts = !self.group_bursts;
        if !self.group_bursts {
            self.collapse_bursts = false;
        }
        self.revision = self.revision.wrapping_add(1);
        crate::trace::ui_trigger(
            "ai_culling",
            "toggle_group_bursts",
            if self.group_bursts { "on" } else { "off" },
        );
    }

    pub(super) fn toggle_collapse_bursts(&mut self) {
        self.collapse_bursts = !self.collapse_bursts;
        if self.collapse_bursts {
            self.group_bursts = true;
        }
        self.revision = self.revision.wrapping_add(1);
    }

    pub(super) fn toggle_burst_group_expanded(&mut self, gid: u32) {
        if !self.expanded_bursts.remove(&gid) {
            self.expanded_bursts.insert(gid);
        }
        self.revision = self.revision.wrapping_add(1);
    }

    pub(super) fn hydrate_from_doc(&mut self, doc: &Document) {
        if self.hydrated {
            return;
        }
        self.hydrated = true;
        let mut loaded = 0usize;
        for photo in &doc.project.photos {
            let Some(key) = photo.path.to_str() else {
                continue;
            };
            let Some(val) = doc.project.meta.get(key).and_then(|m| m.get("culling")) else {
                continue;
            };
            if let Ok(saved) = serde_json::from_value::<SavedCullingMeta>(val.clone()) {
                self.results.insert(photo.path.clone(), saved.into());
                loaded += 1;
            }
        }
        if loaded > 0 {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    pub(super) fn start(&mut self, ctx: &egui::Context, doc: &Document) {
        if self.job.is_some() {
            self.cancel();
            return;
        }
        let all_paths: Vec<PathBuf> = doc.project.photos.iter().map(|p| p.path.clone()).collect();
        if all_paths.is_empty() {
            return;
        }
        let companions = super::index::raw_jpeg_companion_map(&all_paths);
        let skip_jpegs: std::collections::HashSet<&PathBuf> = companions
            .values()
            .flat_map(|v| v.iter())
            .collect();
        let paths: Vec<PathBuf> = all_paths
            .iter()
            .filter(|p| !skip_jpegs.contains(p))
            .cloned()
            .collect();
        self.companion_jpegs_by_raw = companions;
        let cfg = models::config(pm_sdk::PipelineCacheSlotKind::Worker);
        let Some(models_dir) = cfg.models_dir else {
            self.last_error = Some(
                pick("未找到本地 AI 模型目录", "Local AI models directory not found").into(),
            );
            return;
        };
        let total = paths.len();
        let req = CullingBatchRequest::new(paths, models_dir)
            .with_cache_dir(cfg.cache_dir)
            .with_ort_library(cfg.ort_library)
            .with_config(CullingConfig::default());
        let wake_ctx = ctx.clone();
        let wake = Arc::new(move || wake_ctx.request_repaint());
        match spawn_culling_batch(req, Some(wake)) {
            Ok(handle) => {
                self.job = Some(handle);
                self.last_error = None;
                self.progress = Some(CullingProgress {
                    completed: 0,
                    total,
                    cached_hits: 0,
                    failed: 0,
                    current_file: None,
                });
                crate::trace::ui_trigger("ai_culling", "start", format!("total={total}"));
                ctx.request_repaint();
            }
            Err(err) => {
                self.last_error = Some(format!("{err:#}"));
                crate::trace::ui_trigger("ai_culling", "start_error", format!("{err:#}"));
            }
        }
    }

    pub(super) fn cancel(&mut self) {
        if let Some(job) = self.job.take() {
            job.cancel.cancel();
            self.progress = None;
            crate::trace::ui_trigger("ai_culling", "cancel", "");
        }
    }

    pub(super) fn poll(&mut self, ctx: &egui::Context, doc: &mut Document) -> Option<Action> {
        self.hydrate_from_doc(doc);
        let Some(job) = &self.job else {
            return None;
        };
        while let Ok(prog) = job.progress_rx.try_recv() {
            self.progress = Some(prog);
        }
        match job.result_rx.try_recv() {
            Ok(Ok(report)) => {
                self.job = None;
                self.progress = None;
                self.last_error = None;
                let mut ok_count = 0usize;
                for item in report.items {
                    if let Ok(res) = item.result {
                        let companion_jpegs = self
                            .companion_jpegs_by_raw
                            .get(&item.path)
                            .cloned()
                            .unwrap_or_default();
                        let save_meta = |target_path: &Path, r: &PhotoCullingResult, doc: &mut Document| {
                            if let Some(key) = target_path.to_str() {
                                if let Ok(val) = serde_json::to_value(SavedCullingMeta::from(r)) {
                                    let entry = doc
                                        .project
                                        .meta
                                        .entry(key.to_owned())
                                        .or_insert_with(|| serde_json::json!({}));
                                    if let Some(obj) = entry.as_object_mut() {
                                        obj.insert("culling".into(), val);
                                    }
                                }
                            }
                        };
                        save_meta(&item.path, &res, doc);
                        for jpg_path in companion_jpegs {
                            save_meta(&jpg_path, &res, doc);
                            self.results.insert(jpg_path, res.clone());
                        }
                        self.results.insert(item.path, res);
                        ok_count += 1;
                    }
                }
                self.revision = self.revision.wrapping_add(1);
                crate::trace::ui_trigger(
                    "ai_culling",
                    "completed",
                    format!(
                        "ok={ok_count} picks={} closed={} blurry={} groups={} cached={} ms={}",
                        report.pick_count,
                        report.closed_eye_count,
                        report.blurry_count,
                        report.group_count,
                        report.cached_hits,
                        report.elapsed_ms,
                    ),
                );
                ctx.request_repaint();
                let notice = if report.cancelled {
                    pick("已取消 AI 选片", "AI Culling cancelled").to_owned()
                } else if is_en() {
                    format!(
                        "AI Cull complete ({ok_count} photos · {} Best Picks · {} Closed Eyes · {} Blurry · {} Burst Groups)",
                        report.pick_count,
                        report.closed_eye_count,
                        report.blurry_count,
                        report.group_count,
                    )
                } else {
                    format!(
                        "AI 选片完成（共 {ok_count} 张 · 精选 {} · 闭眼 {} · 模糊 {} · 连拍组 {}）",
                        report.pick_count,
                        report.closed_eye_count,
                        report.blurry_count,
                        report.group_count,
                    )
                };
                Some(Action::ChangedNotice(notice))
            }
            Ok(Err(err)) => {
                self.job = None;
                self.progress = None;
                let msg = format!("{err:#}");
                self.last_error = Some(msg.clone());
                crate::trace::ui_trigger("ai_culling", "failed", msg);
                ctx.request_repaint();
                None
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(32));
                None
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.job = None;
                self.progress = None;
                None
            }
        }
    }

    pub(super) fn counts(&self, doc: &Document) -> CullingCounts {
        let len = doc.project.photos.len();
        if let Some((rev, cached_len, counts)) = self.cached_counts.get() {
            if rev == self.revision && cached_len == len {
                return counts;
            }
        }
        let mut c = CullingCounts::default();
        for photo in &doc.project.photos {
            let Some(r) = self.results.get(&photo.path) else {
                continue;
            };
            c.analyzed += 1;
            if is_best_pick(r) {
                c.best_picks += 1;
            }
            if r.eyes_closed {
                c.closed_eyes += 1;
            }
            if r.is_blurry {
                c.blurry += 1;
            }
            if r.eyes_closed || r.is_blurry {
                c.rejects += 1;
            }
            if let Some(gid) = r.group_id {
                c.groups = c.groups.max(gid);
            }
        }
        self.cached_counts.set(Some((self.revision, len, c)));
        c
    }

    pub(super) fn matches_photo(&self, path: &Path) -> bool {
        if self.filter == AiCullingFilter::All {
            return true;
        }
        let Some(r) = self.results.get(path) else {
            return false;
        };
        match self.filter {
            AiCullingFilter::All => true,
            AiCullingFilter::BestPicks => is_best_pick(r),
            AiCullingFilter::ClosedEyes => r.eyes_closed,
            AiCullingFilter::Blurry => r.is_blurry,
            AiCullingFilter::Rejects => r.eyes_closed || r.is_blurry,
        }
    }

    /// Sort key placing burst group members adjacent in `(group_id, group_rank)` order,
    /// followed by ungrouped singletons.
    pub(super) fn burst_sort_key(&self, path: &Path) -> (u8, u32, u32) {
        if let Some(r) = self.results.get(path) {
            if let Some(gid) = r.group_id {
                return (0, gid, r.group_rank.unwrap_or(u32::MAX));
            }
        }
        (1, u32::MAX, u32::MAX)
    }

    pub(super) fn best_pick_indices(&self, doc: &Document) -> Vec<usize> {
        doc.project
            .photos
            .iter()
            .enumerate()
            .filter_map(|(idx, photo)| {
                self.results
                    .get(&photo.path)
                    .filter(|r| is_best_pick(r))
                    .map(|_| idx)
            })
            .collect()
    }
}

#[inline]
pub(super) fn is_best_pick(r: &PhotoCullingResult) -> bool {
    r.is_group_best && !r.eyes_closed && !r.is_blurry
}

impl Filmstrip {
    /// Render the compact AI Smart Culling sub-toolbar inside Gallery View.
    pub(super) fn ai_culling_bar(
        &mut self,
        ui: &mut Ui,
        bar: Rect,
        p: Palette,
        doc: &mut Document,
    ) -> Option<Action> {
        let mut action = None;
        let running = self.culling.is_running();
        let border = if running { p.accent } else { p.line_subtle };
        ui.painter()
            .rect(bar, 8, p.panel, (1., border), StrokeKind::Inside);

        if running {
            let prog = self.culling.progress.as_ref();
            let (done, total, file) = match prog {
                Some(pr) => (pr.completed, pr.total.max(1), pr.current_file.as_deref()),
                None => (0, doc.project.photos.len().max(1), None),
            };
            let frac = (done as f32 / total as f32).clamp(0.0, 1.0);
            egui::Spinner::new()
                .size(14.)
                .color(p.accent)
                .paint_at(ui, at(bar, 12., (bar.height() - 14.) * 0.5, 14., 14.));

            let status_text = if is_en() {
                if let Some(f) = file {
                    format!("AI Culling {done} / {total}  ·  {f}")
                } else {
                    format!("AI Culling {done} / {total}…")
                }
            } else if let Some(f) = file {
                format!("正在 AI 选片 {done} / {total}  ·  {f}")
            } else {
                format!("正在 AI 选片 {done} / {total}…")
            };
            let cancel_w = if is_en() { 72. } else { 64. };
            let text_rect = Rect::from_min_max(
                Pos2::new(bar.left() + 34., bar.top() + 4.),
                Pos2::new(bar.right() - cancel_w - 14., bar.bottom() - 6.),
            );
            truncate(ui, text_rect, &status_text, FontId::proportional(12.5), p.text);

            let cancel_rect = Rect::from_min_size(
                Pos2::new(bar.right() - cancel_w - 8., bar.top() + 6.),
                vec2(cancel_w, 24.),
            );
            if button(
                ui,
                cancel_rect,
                "x",
                pick("取消", "Cancel"),
                pick("停止当前 AI 选片任务", "Stop AI Culling"),
                Look::Box,
            )
            .clicked()
            {
                self.culling.cancel();
            }

            // Sleek bottom 2px Crimson progress line.
            let track = Rect::from_min_size(
                Pos2::new(bar.left() + 6., bar.bottom() - 3.),
                vec2((bar.width() - 12.).max(0.), 2.),
            );
            ui.painter().rect_filled(track, 1, p.inset);
            let fill = Rect::from_min_size(track.min, vec2(track.width() * frac, 2.));
            ui.painter().rect_filled(fill, 1, p.accent);
            return None;
        }

        if let Some(err) = self.culling.last_error.clone() {
            paint(
                ui.painter(),
                at(bar, 12., (bar.height() - 14.) * 0.5, 14., 14.),
                "circle-alert",
                p.danger,
            );
            let close_w = 56.;
            let msg_rect = Rect::from_min_max(
                Pos2::new(bar.left() + 32., bar.top() + 4.),
                Pos2::new(bar.right() - close_w - 12., bar.bottom() - 4.),
            );
            let label = if is_en() {
                format!("AI Cull error: {err}")
            } else {
                format!("AI 选片失败：{err}")
            };
            truncate(ui, msg_rect, &label, FontId::proportional(12.), p.danger);
            let close_rect = Rect::from_min_size(
                Pos2::new(bar.right() - close_w - 8., bar.top() + 6.),
                vec2(close_w, 24.),
            );
            if button(ui, close_rect, "x", pick("关闭", "Dismiss"), "", Look::Flat).clicked() {
                self.culling.last_error = None;
            }
            return None;
        }

        let counts = self.culling.counts(doc);
        let pill_y = bar.top() + 6.;
        let pill_h = 24.;
        let mut x = bar.left() + 10.;

        // Left: Filter pills (All / Best Picks / Closed Eyes / Blurry).
        paint(
            ui.painter(),
            Rect::from_min_size(Pos2::new(x, bar.center().y - 7.), vec2(14., 14.)),
            "sparkles",
            p.accent,
        );
        x += 20.;

        for f in AiCullingFilter::PILLS {
            let count = match f {
                AiCullingFilter::All => counts.analyzed,
                AiCullingFilter::BestPicks => counts.best_picks,
                AiCullingFilter::ClosedEyes => counts.closed_eyes,
                AiCullingFilter::Blurry => counts.blurry,
                AiCullingFilter::Rejects => counts.rejects,
            };
            let text_label = format!("{} ({count})", f.label());
            let font = FontId::proportional(12.);
            let text_w = ui
                .painter()
                .layout_no_wrap(text_label.clone(), font.clone(), p.text)
                .size()
                .x
                .ceil();
            let pw = (text_w + 20.).max(56.);
            let r = Rect::from_min_size(Pos2::new(x, pill_y), vec2(pw, pill_h));
            let active = self.culling.filter == f;
            let resp = p.option_pill(ui, r, &text_label, active, true);
            if resp.clicked() {
                self.culling.set_filter(f);
                self.reveal = true;
            }
            x += pw + 6.;
        }

        // Divider
        ui.painter().vline(
            x + 2.,
            (bar.top() + 8.)..=(bar.bottom() - 8.),
            (1., p.line_subtle),
        );
        x += 10.;

        // Burst Grouping toggle pill.
        let burst_label = if counts.groups > 0 {
            if is_en() {
                format!("Group Bursts ({})", counts.groups)
            } else {
                format!("按连拍分组 ({})", counts.groups)
            }
        } else {
            pick("按连拍分组", "Group Bursts").to_owned()
        };
        let burst_w = ui
            .painter()
            .layout_no_wrap(burst_label.clone(), FontId::proportional(12.), p.text)
            .size()
            .x
            .ceil()
            + 30.;
        let burst_rect = Rect::from_min_size(Pos2::new(x, pill_y), vec2(burst_w, pill_h));
        if button(
            ui,
            burst_rect,
            "layers",
            &burst_label,
            pick(
                "将相似连拍照片归组并按推荐排序",
                "Cluster similar burst frames together ranked by quality",
            ),
            if self.culling.group_bursts {
                Look::Active
            } else {
                Look::Box
            },
        )
        .clicked()
        {
            self.culling.toggle_group_bursts();
            self.reveal = true;
        }

        if counts.groups > 0 {
            let collapse_label = pick("折叠连拍", "Collapse Bursts");
            let collapse_w = ui
                .painter()
                .layout_no_wrap(collapse_label.to_owned(), FontId::proportional(12.), p.text)
                .size()
                .x
                .ceil()
                + 28.;
            let collapse_rect = Rect::from_min_size(
                Pos2::new(burst_rect.right() + 6., pill_y),
                vec2(collapse_w, pill_h),
            );
            if button(
                ui,
                collapse_rect,
                "combine",
                collapse_label,
                pick(
                    "每组只显示当前筛选中排名最高的照片，点击连拍徽标展开",
                    "Show the highest-ranked matching photo in each burst. Click its badge to expand.",
                ),
                if self.culling.collapse_bursts {
                    Look::Active
                } else {
                    Look::Box
                },
            )
            .clicked()
            {
                self.culling.toggle_collapse_bursts();
                self.reveal = true;
            }
        }

        // Right-aligned quick actions: [Flag Best Picks] & [Filter Rejects].
        let reject_label = pick("一键筛选瑕疵图", "Filter Rejects");
        let reject_w = ui
            .painter()
            .layout_no_wrap(reject_label.to_owned(), FontId::proportional(12.), p.text)
            .size()
            .x
            .ceil()
            + 28.;
        let reject_rect = Rect::from_min_size(
            Pos2::new(bar.right() - reject_w - 8., pill_y),
            vec2(reject_w, pill_h),
        );
        let rejects_active = self.culling.filter == AiCullingFilter::Rejects;
        if button(
            ui,
            reject_rect,
            "eye-off",
            reject_label,
            pick(
                "仅显示闭眼或模糊的瑕疵照片",
                "Show only closed-eye and blurry photos",
            ),
            if rejects_active {
                Look::Active
            } else {
                Look::Box
            },
        )
        .clicked()
        {
            let next = if rejects_active {
                AiCullingFilter::All
            } else {
                AiCullingFilter::Rejects
            };
            self.culling.set_filter(next);
            self.reveal = true;
        }

        let flag_label = pick("一键标记精选", "Flag Best Picks");
        let flag_w = ui
            .painter()
            .layout_no_wrap(flag_label.to_owned(), FontId::proportional(12.), p.text)
            .size()
            .x
            .ceil()
            + 28.;
        let flag_rect = Rect::from_min_size(
            Pos2::new(reject_rect.left() - flag_w - 8., pill_y),
            vec2(flag_w, pill_h),
        );
        if button(
            ui,
            flag_rect,
            "star",
            flag_label,
            pick(
                "将全部 AI 最佳精选照片一键标记为「入选」",
                "Mark all AI Best Picks as Picked",
            ),
            Look::Box,
        )
        .clicked()
        {
            let picks = self.culling.best_pick_indices(doc);
            let total_picks = picks.len();
            let changed = self.set_flag_many(doc, &picks, Flag::Picked);
            crate::trace::ui_trigger(
                "ai_culling",
                "flag_best_picks",
                format!("picks={total_picks} changed={changed}"),
            );
            let msg = if total_picks == 0 {
                pick("当前没有可标记的最佳精选照片", "No AI Best Picks to flag").to_owned()
            } else if is_en() {
                format!("Flagged {total_picks} Best Pick(s) as Picked ({changed} updated)")
            } else {
                format!("已将 {total_picks} 张最佳精选标记为「入选」（新增 {changed} 张）")
            };
            action = Some(Action::ChangedNotice(msg));
            ui.ctx().request_repaint();
        }

        action
    }
}

/// Paint subtle, high-contrast Neutral Charcoal AI Culling overlay badges on a Gallery thumbnail.
pub(super) fn paint_grid_culling_badges(
    ui: &Ui,
    image: Rect,
    _p: Palette,
    res: &PhotoCullingResult,
    selected: bool,
) {
    let painter = ui.painter();
    let glass_bg = Color32::from_rgba_unmultiplied(16, 16, 20, 192);
    let glass_border = Color32::from_white_alpha(28);
    let badge_h = 18.;
    let badge_y = image.bottom() - badge_h - 6.;

    // Bottom-left: quality verdict badge (Best Pick / Closed Eye / Blurry).
    let mut left_x = image.left() + if selected { 28. } else { 6. };
    let mut draw_left_pill = |label: &str, fg: Color32| {
        let font = FontId::proportional(10.);
        let tw = painter
            .layout_no_wrap(label.to_owned(), font.clone(), fg)
            .size()
            .x
            .ceil();
        let w = tw + 10.;
        if left_x + w > image.right() - 48. {
            return;
        }
        let r = Rect::from_min_size(Pos2::new(left_x, badge_y), vec2(w, badge_h));
        painter.rect(
            r,
            style::R_XS,
            glass_bg,
            (1., glass_border),
            StrokeKind::Inside,
        );
        painter.text(r.center(), Align2::CENTER_CENTER, label, font, fg);
        left_x = r.right() + 4.;
    };

    if is_best_pick(res) {
        draw_left_pill(pick("★ 精选", "★ Pick"), Color32::from_rgb(228, 196, 128));
    }
    if res.eyes_closed {
        draw_left_pill(pick("闭眼", "Closed Eye"), Color32::from_rgb(252, 165, 165));
    }
    if res.is_blurry {
        draw_left_pill(pick("模糊", "Blurry"), Color32::from_rgb(252, 211, 77));
    }

    // Bottom-right: Burst group tag (`G1 · 1/4`) + Focus sharpness score (`F88`).
    let mut right_x = image.right() - 6.;

    let focus_label = format!("F{:02}", res.focus_score.round().clamp(0.0, 99.0) as u32);
    let focus_fg = if res.is_blurry {
        Color32::from_rgb(252, 211, 77)
    } else if res.focus_score >= 70.0 {
        Color32::from_rgb(167, 243, 208)
    } else {
        Color32::from_rgb(212, 212, 220)
    };
    let focus_font = FontId::monospace(10.);
    let fw = painter
        .layout_no_wrap(focus_label.clone(), focus_font.clone(), focus_fg)
        .size()
        .x
        .ceil()
        + 8.;
    let focus_r = Rect::from_min_size(Pos2::new(right_x - fw, badge_y), vec2(fw, badge_h));
    if focus_r.left() > left_x + 2. {
        painter.rect(
            focus_r,
            style::R_XS,
            glass_bg,
            (1., glass_border),
            StrokeKind::Inside,
        );
        painter.text(
            focus_r.center(),
            Align2::CENTER_CENTER,
            focus_label,
            focus_font,
            focus_fg,
        );
        right_x = focus_r.left() - 4.;
    }

    if let (Some(gid), Some(rank), Some(size)) = (res.group_id, res.group_rank, res.group_size) {
        let g_label = format!("G{gid} · {rank}/{size}");
        let g_font = FontId::monospace(10.);
        let g_fg = if rank == 1 {
            Color32::WHITE
        } else {
            Color32::from_rgb(200, 200, 208)
        };
        let gw = painter
            .layout_no_wrap(g_label.clone(), g_font.clone(), g_fg)
            .size()
            .x
            .ceil()
            + 9.;
        let gr = Rect::from_min_size(Pos2::new(right_x - gw, badge_y), vec2(gw, badge_h));
        if gr.left() > left_x + 2. {
            painter.rect(
                gr,
                style::R_XS,
                glass_bg,
                (1., glass_border),
                StrokeKind::Inside,
            );
            painter.text(gr.center(), Align2::CENTER_CENTER, g_label, g_font, g_fg);
        }
    }
}

/// Format rich multi-metric tooltip details for an AI-culled photo.
pub(super) fn culling_tooltip_summary(res: &PhotoCullingResult) -> String {
    let score = res.overall_score.round() as u32;
    let focus = res.focus_score.round() as u32;
    let mut parts = Vec::new();
    if is_en() {
        parts.push(format!("AI Score {score}"));
        parts.push(if res.used_eye_focus {
            format!("Eye Focus {focus}")
        } else {
            format!("Focus {focus}")
        });
        if res.eyes_closed {
            parts.push(format!("Closed Eye (EAR {:.2})", res.min_ear));
        } else if res.face_count > 0 && res.min_ear > 0.0 {
            parts.push(format!("Eyes Open (EAR {:.2})", res.min_ear));
        }
        if res.is_blurry {
            parts.push("Blurry".into());
        }
        if let (Some(g), Some(r), Some(s)) = (res.group_id, res.group_rank, res.group_size) {
            parts.push(format!("Burst G{g} ({r}/{s})"));
        }
    } else {
        parts.push(format!("AI 综合 {score}"));
        parts.push(if res.used_eye_focus {
            format!("眼部对焦 {focus}")
        } else {
            format!("主体对焦 {focus}")
        });
        if res.eyes_closed {
            parts.push(format!("检测到闭眼 (EAR {:.2})", res.min_ear));
        } else if res.face_count > 0 && res.min_ear > 0.0 {
            parts.push(format!("睁眼正常 (EAR {:.2})", res.min_ear));
        }
        if res.is_blurry {
            parts.push("画面偏模糊".into());
        }
        if let (Some(g), Some(r), Some(s)) = (res.group_id, res.group_rank, res.group_size) {
            parts.push(format!("连拍组 G{g} ({r}/{s})"));
        }
    }
    parts.join(" · ")
}

/// Paint subtle indicator dot on compact horizontal bottom filmstrip tiles.
pub(super) fn paint_strip_culling_indicator(
    ui: &Ui,
    image: Rect,
    p: Palette,
    res: &PhotoCullingResult,
) {
    let color = if res.eyes_closed {
        p.danger
    } else if res.is_blurry {
        p.warning
    } else if is_best_pick(res) {
        p.accent
    } else {
        return;
    };
    let center = Pos2::new(image.right() - 7., image.top() + 7.);
    ui.painter().circle_filled(center, 3.6, color);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filmstrip::View;
    use pm_engine::project::PhotoEntry;

    #[test]
    fn collapsed_burst_keeps_filtered_matches_and_expands_only_those_frames() {
        let mut culling = CullingState::default();
        let photos = ["best.jpg", "blink.jpg", "blur.jpg"].map(|name| PhotoEntry::new(name.into()));
        for (i, photo) in photos.iter().enumerate() {
            let saved = SavedCullingMeta {
                status: if i == 0 { CullingStatus::Pick } else { CullingStatus::Reject },
                reasons: Vec::new(),
                overall_score: 90.0,
                focus_score: if i == 2 { 10.0 } else { 90.0 },
                is_blurry: i == 2,
                eyes_closed: i == 1,
                min_ear: 0.3,
                face_count: 1,
                smile_score: 0.0,
                mouth_open: false,
                exposure_score: 96.0,
                used_eye_focus: true,
                capture_timestamp_ms: None,
                group_id: Some(7),
                group_rank: Some(i as u32 + 1),
                group_size: Some(3),
                is_group_best: i == 0,
            };
            culling.results.insert(photo.path.clone(), saved.into());
        }
        let mut view = View::default();
        let refresh = |view: &mut View, state: &CullingState| {
            view.visible = (0..photos.len())
                .filter(|&i| state.matches_photo(&photos[i].path))
                .collect();
            view.collapse_matching_bursts(&photos, state);
        };
        culling.toggle_collapse_bursts();
        refresh(&mut view, &culling);
        assert_eq!(view.visible, [0]);
        assert_eq!(view.burst_stacks.get(&0), Some(&(7, 3, false)));

        culling.set_filter(AiCullingFilter::Blurry);
        refresh(&mut view, &culling);
        assert_eq!(view.visible, [2]);
        assert!(view.burst_stacks.is_empty());

        culling.set_filter(AiCullingFilter::Rejects);
        refresh(&mut view, &culling);
        assert_eq!(view.visible, [1]);
        assert_eq!(view.burst_stacks.get(&1), Some(&(7, 2, false)));
        culling.toggle_burst_group_expanded(7);
        refresh(&mut view, &culling);
        assert_eq!(view.visible, [1, 2]);
        assert_eq!(view.burst_stacks.get(&1), Some(&(7, 2, true)));

        culling.toggle_burst_group_expanded(7);
        culling.set_filter(AiCullingFilter::All);
        refresh(&mut view, &culling);
        assert_eq!(view.visible, [0]);
        assert_eq!(view.burst_stacks.get(&0), Some(&(7, 3, false)));
        culling.toggle_collapse_bursts();
        refresh(&mut view, &culling);
        assert_eq!(view.visible, [0, 1, 2]);
        assert!(view.burst_stacks.is_empty());
    }
}
