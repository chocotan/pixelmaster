mod dialog;
mod options;
mod queue;

use crate::{
    beauty,
    filmstrip::{BatchScope, BatchView, Filmstrip},
    i18n::{is_en, tr},
    library::{widgets::Palette, Document},
    render, tools,
};
use options::Preferences;
use pm_engine::project::{PhotoEntry, Project};
use pm_sdk::BackgroundCacheHandle;
use queue::{Batch, Event, FailedItem, ProjectOriginals, Run};
use std::{
    collections::{BTreeSet, HashSet},
    path::{Path, PathBuf},
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};

pub struct ActiveExport {
    pub total: usize,
    pub finished: usize,
    pub name: String,
    pub stage: &'static str,
    pub overall: f32,
    pub cancelling: bool,
}

pub struct ExportFinished {
    pub succeeded: usize,
    pub failed: usize,
    pub cancelled: bool,
    pub message: String,
    pub output_dirs: Vec<PathBuf>,
}

#[derive(Default)]
pub struct Export {
    pub open: bool,
    pub message: String,
    pub exported_sources: HashSet<PathBuf>,
    prefs: Preferences,
    prefs_error: Option<String>,
    scope: BatchScope,
    include_hidden: bool,
    run: Option<Run>,
    submitted: Option<Instant>,
    visible: bool,
    output_dirs: BTreeSet<PathBuf>,
    failed_items: Vec<FailedItem>,
    project_originals: ProjectOriginals,
    project_photo_count: usize,
    last_succeeded: usize,
    last_cancelled: bool,
    copied_errors_at: Option<Instant>,
    dir_exists_cache: Option<(String, Instant, bool)>,
    shared_cache: Option<BackgroundCacheHandle>,
}

impl Export {
    pub fn busy(&self) -> bool {
        self.run.is_some()
    }

    pub fn progress_label(&self) -> Option<(String, f32)> {
        let run = self.run.as_ref()?;
        Some((
            format!("{}/{}", run.finished, run.total),
            run.overall_progress(),
        ))
    }

    pub fn last_failed_count(&self) -> usize {
        self.run
            .as_ref()
            .map_or(self.failed_items.len(), |r| r.failed)
    }

    pub fn active_export(&self) -> Option<ActiveExport> {
        let run = self.run.as_ref()?;
        Some(ActiveExport {
            total: run.total,
            finished: run.finished,
            name: run.name.clone(),
            stage: run.stage,
            overall: run.overall_progress(),
            cancelling: run.cancel.is_cancelled(),
        })
    }

    pub fn cancel_active(&self) {
        if let Some(run) = &self.run {
            run.cancel.cancel();
        }
    }

    pub fn retry_failed_now(&mut self, ctx: &egui::Context) -> anyhow::Result<()> {
        self.retry_failed(ctx)
    }

    pub fn last_finished(&self) -> ExportFinished {
        ExportFinished {
            succeeded: self.last_succeeded,
            failed: self.failed_items.len(),
            cancelled: self.last_cancelled,
            message: self.message.clone(),
            output_dirs: self.output_dirs.iter().cloned().collect(),
        }
    }

    pub fn poll(&mut self) {
        self.drain_events();
    }

    fn drain_events(&mut self) -> Option<Run> {
        let run = self.run.as_mut()?;
        loop {
            let event = match run.events.try_recv() {
                Ok(event) => event,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.message = if is_en() {
                        format!("Export worker stopped unexpectedly · {}", run.summary())
                    } else {
                        format!("导出线程意外退出 · {}", run.summary())
                    };
                    self.failed_items = std::mem::take(&mut run.failed_items);
                    self.last_succeeded = run.finished - run.failed;
                    self.last_cancelled = false;
                    break;
                }
            };
            match event {
                Event::Started(name) => {
                    run.name = name;
                    run.stage = "读取原图";
                    run.progress = 0.;
                    self.message = if is_en() {
                        format!("Exporting {}/{}   {}", run.finished + 1, run.total, run.name)
                    } else {
                        format!("正在导出 {}/{}   {}", run.finished + 1, run.total, run.name)
                    };
                }
                Event::Progress(stage, fraction) => {
                    run.stage = stage;
                    run.progress = fraction.clamp(0., 1.);
                }
                Event::Done {
                    cancelled: true, ..
                } => {
                    self.message = if is_en() {
                        format!(
                            "Cancelled {} photo(s) · {}",
                            run.total - run.finished,
                            run.summary()
                        )
                    } else {
                        format!("已取消 {} 张 · {}", run.total - run.finished, run.summary())
                    };
                    self.failed_items = std::mem::take(&mut run.failed_items);
                    self.last_succeeded = run.finished - run.failed;
                    self.last_cancelled = true;
                    break;
                }
                Event::Done {
                    source,
                    name,
                    photo,
                    result,
                    ..
                } => {
                    run.finished += 1;
                    run.progress = 0.;
                    match result {
                        Ok(path) => {
                            // Keep the last successful queue available until a new one writes a file.
                            if run.finished - run.failed == 1 {
                                self.output_dirs.clear();
                            }
                            if let Some(directory) = path.parent() {
                                self.output_dirs.insert(directory.to_owned());
                            }
                            self.exported_sources.insert(source);
                            self.message = if is_en() {
                                format!(
                                    "Exported {}/{}   {}",
                                    run.finished - run.failed,
                                    run.total,
                                    path.display()
                                )
                            } else {
                                format!(
                                    "已导出 {}/{}   {}",
                                    run.finished - run.failed,
                                    run.total,
                                    path.display()
                                )
                            }
                        }
                        Err(e) => {
                            let detail = format!("{e:#}");
                            crate::diagnostics::record_error("export", &detail);
                            run.failed += 1;
                            run.first_error.get_or_insert_with(|| detail.clone());
                            run.failed_items.push(FailedItem {
                                name,
                                path: source,
                                photo: *photo,
                                error: detail,
                            });
                            self.message = run.summary();
                        }
                    }
                    if run.finished == run.total {
                        self.failed_items = std::mem::take(&mut run.failed_items);
                        self.last_succeeded = run.finished - run.failed;
                        self.last_cancelled = false;
                        if run.failed > 0 {
                            self.message = run.summary();
                        } else {
                            self.message = if is_en() {
                                format!(
                                    "Export complete · {} photo(s) to {} folder(s)",
                                    run.finished,
                                    self.output_dirs.len()
                                )
                            } else {
                                format!(
                                    "导出完成 · {} 张，写入 {} 个目录",
                                    run.finished,
                                    self.output_dirs.len()
                                )
                            };
                        }
                        break;
                    }
                }
            }
        }
        self.run.take()
    }

    pub fn show(
        &mut self,
        ctx: &egui::Context,
        strip: &mut Filmstrip,
        document: &Document,
        index: usize,
        enabled: bool,
    ) {
        let project = &document.project;
        // Imports and removals can finish while the export dialog is closed.
        if self.project_photo_count != project.photos.len()
            && (self.busy() || !self.failed_items.is_empty())
        {
            self.refresh_originals(project, true);
        }
        if let Some(cache) = &strip.cache {
            self.shared_cache = Some(cache.clone());
        }
        if !self.open || index >= project.photos.len() {
            self.open = false;
            self.visible = false;
            return;
        }
        let batch = strip.batch(document, index);
        if !self.visible {
            let (scope, include_hidden) = batch.smart_export_scope();
            self.scope = scope;
            self.include_hidden = include_hidden;
        }
        if let Some(time) = self.submitted {
            let delay = Duration::from_millis(600).saturating_sub(time.elapsed());
            if delay.is_zero() {
                self.submitted = None;
            } else {
                ctx.request_repaint_after(delay);
            }
        }
        if let Some(time) = self.copied_errors_at {
            let delay = Duration::from_secs(2).saturating_sub(time.elapsed());
            if delay.is_zero() {
                self.copied_errors_at = None;
            } else {
                ctx.request_repaint_after(delay);
            }
        }
        let p = Palette::get(ctx);
        let modal = p.modal(egui::Id::new("batch-export")).show(ctx, |ui| {
            self.dialog(ui, p, project, index, enabled, &batch)
        });
        self.open = !modal.inner && !modal.should_close();
        self.visible = self.open;
        if !self.open {
            self.submitted = None;
            self.save_preferences();
        }
    }

    pub fn quick_start(
        &mut self,
        ctx: &egui::Context,
        strip: &mut Filmstrip,
        document: &Document,
        index: usize,
    ) -> anyhow::Result<usize> {
        anyhow::ensure!(
            index < document.project.photos.len(),
            "{}",
            tr("当前没有可导出的照片")
        );
        anyhow::ensure!(
            self.prefs.valid_directory() && self.prefs.valid_suffix(),
            "{}",
            tr("导出设置无效，请先在导出窗口中确认保存位置与文件名后缀")
        );
        if let Some(cache) = &strip.cache {
            self.shared_cache = Some(cache.clone());
        }
        let batch = strip.batch(document, index);
        let (scope, include_hidden) = batch.smart_export_scope();
        self.scope = scope;
        self.include_hidden = include_hidden;
        if self.prefs.format == "exr" {
            if let Some(reason) = batch
                .indices(self.scope, self.include_hidden)
                .find_map(|i| hdr_export_blocker(&document.project.photos[i]))
            {
                anyhow::bail!("{reason}");
            }
        }
        let count = batch.targets(self.scope, self.include_hidden).len();
        self.start(ctx, &document.project, &batch)?;
        Ok(count)
    }

    fn save_preferences(&mut self) {
        if self.prefs.valid_directory() && self.prefs.valid_suffix() {
            self.prefs_error = self.prefs.save().err().map(|error| {
                if is_en() {
                    format!("Failed to save export settings · {error:#}")
                } else {
                    format!("未能记住导出设置 · {error:#}")
                }
            });
        }
    }

    pub fn output_button(&mut self, ui: &mut egui::Ui) {
        let Some(first) = self.output_dirs.first() else {
            return;
        };
        let mut chosen = None;
        if self.output_dirs.len() == 1 {
            if ui
                .button(tr("打开输出目录"))
                .on_hover_text(first.display().to_string())
                .clicked()
            {
                chosen = Some(first);
            }
        } else {
            let menu_label = if is_en() {
                format!("Open Output ({})", self.output_dirs.len())
            } else {
                format!("打开输出目录 ({})", self.output_dirs.len())
            };
            ui.menu_button(menu_label, |ui| {
                ui.set_max_width(380.);
                egui::ScrollArea::vertical()
                    .max_height(180.)
                    .show(ui, |ui| {
                        for path in &self.output_dirs {
                            let label = path.display().to_string();
                            if ui
                                .add(egui::Button::new(&label).truncate())
                                .on_hover_text(&label)
                                .clicked()
                            {
                                chosen = Some(path);
                                ui.close_menu();
                            }
                        }
                    });
            });
        }
        if let Some(path) = chosen {
            if let Err(error) = dialog::open_folder(path) {
                self.message = if is_en() {
                    format!("Failed to open output folder · {error}")
                } else {
                    format!("无法打开输出目录 · {error}")
                };
            }
        }
    }

    fn refresh_originals(&mut self, project: &Project, append: bool) {
        self.project_photo_count = project.photos.len();
        let mut paths = if append {
            let known = self
                .project_originals
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            // A removal must not unprotect an original already known to the queue.
            if project.photos.iter().all(|p| known.contains(&p.path)) {
                return;
            }
            (*known).clone()
        } else {
            HashSet::new()
        };
        paths.extend(project.photos.iter().map(|p| p.path.clone()));
        let mut originals = self
            .project_originals
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *originals = Arc::new(paths);
    }

    fn start(
        &mut self,
        ctx: &egui::Context,
        project: &Project,
        selection: &BatchView<'_>,
    ) -> anyhow::Result<()> {
        self.refresh_originals(project, self.busy());
        let photos: Vec<PhotoEntry> = selection
            .targets(self.scope, self.include_hidden)
            .into_iter()
            .map(|i| render::snapshot(&project.photos[i], true))
            .collect();
        self.submit_photos(ctx, photos)
    }

    pub(super) fn retry_failed(&mut self, ctx: &egui::Context) -> anyhow::Result<()> {
        let items = std::mem::take(&mut self.failed_items);
        let photos: Vec<PhotoEntry> = items.into_iter().map(|item| item.photo).collect();
        self.submit_photos(ctx, photos)
    }

    fn submit_photos(&mut self, ctx: &egui::Context, photos: Vec<PhotoEntry>) -> anyhow::Result<()> {
        let count = photos.len();
        anyhow::ensure!(count > 0, "{}", tr("未选择导出照片"));
        if self.run.as_ref().is_none_or(|run| !run.reserve_batch()) {
            let mut next = Run::new(ctx.clone(), self.shared_cache.clone())?;
            // An append can outlive the worker, but still belongs to the same queue.
            if let Some(mut previous) = self.drain_events() {
                debug_assert_eq!(previous.finished, previous.total);
                next.total = previous.total;
                next.finished = previous.finished;
                next.failed = previous.failed;
                next.first_error = previous.first_error.take();
                next.failed_items = std::mem::take(&mut previous.failed_items);
            }
            self.run = Some(next);
            self.failed_items.clear();
            self.last_cancelled = false;
        }
        let run = self.run.as_mut().unwrap();
        let batch = Batch {
            photos,
            project_originals: self.project_originals.clone(),
            prefs: self.prefs.clone(),
        };
        run.submit(batch)?;
        run.total += count;
        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!("[export] queued count={count} total={}", run.total);
        }
        self.message = if is_en() {
            format!("Exporting {}/{}", run.finished, run.total)
        } else {
            format!("正在导出 {}/{}", run.finished, run.total)
        };
        self.submitted = Some(Instant::now());
        self.save_preferences();
        ctx.request_repaint();
        Ok(())
    }
}

pub(super) fn hdr_export_blocker(photo: &PhotoEntry) -> Option<&'static str> {
    if !(photo.params.hdr_enabled && (0.0..=5.0).contains(&photo.params.hdr_max_ev)) {
        return Some(tr("EXR 要求所选照片均已启用 HDR，且最大曝光范围为 0–5 EV。请选择 JPEG / PNG / TIFF。"));
    }
    if beauty::is_active(&photo.params) || pm_sdk::overlays::has_active_overlays(&photo.params) {
        return Some(tr("EXR 暂不支持已启用 AI 人像美颜或妆容叠加的照片。请选择 JPEG / PNG / TIFF。"));
    }
    let has_manual = photo
        .tool_state
        .get("manualLiquify")
        .is_some_and(|v| v.as_str().is_some_and(|s| !s.is_empty()))
        || photo
            .tool_state
            .get(tools::REPAIR_KEY)
            .is_some_and(|v| v.as_str().is_some_and(|s| !s.is_empty()));
    if has_manual {
        return Some(tr("EXR 暂不支持已应用液化、图章修复或 AI 消除的照片。请选择 JPEG / PNG / TIFF。"));
    }
    None
}

pub(crate) fn open_folder_path(path: &Path) -> std::io::Result<()> {
    dialog::open_folder(path)
}
