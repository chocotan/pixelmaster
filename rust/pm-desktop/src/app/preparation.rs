use super::Desktop;
use crate::{beauty, filmstrip::THUMB_EDGE, models};
use pm_sdk::{BackgroundCacheHandle, CancellationToken, PipelineCacheSlotKind, Session};
use std::{path::PathBuf, sync::mpsc, thread};

#[derive(Default)]
pub(super) struct Preparation {
    run: Option<Run>,
    total: usize,
    done: usize,
    cached: usize,
    failed: usize,
    error: Option<String>,
    cancelled: bool,
}

struct Photo {
    path: PathBuf,
    effects: anyhow::Result<Vec<beauty::Effect>>,
}

struct Run {
    cancel: CancellationToken,
    events: mpsc::Receiver<Event>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Drop for Run {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Debug)]
enum Event {
    Photo(Result<bool, String>),
    InitFailed(String),
    Cancelled,
    Finished,
}

impl Desktop {
    pub(super) fn prepare_project(&mut self, ctx: &egui::Context) {
        if let Some(run) = &self.workspace.preparation.run {
            run.cancel.cancel();
            return;
        }
        if !self.finish_exclusive_activity(true) {
            return;
        }
        let Some(doc) = self.doc.as_ref() else { return };
        let photos = doc
            .project
            .photos
            .iter()
            .map(|photo| Photo {
                path: photo.path.clone(),
                effects: pm_sdk::validate_retouch_availability(&photo.params)
                    .map(|()| beauty::active_models(&photo.params).collect()),
            })
            .collect();
        let cache = self
            .strip
            .cache
            .clone()
            .or_else(|| self.worker.cache_handle());
        match Preparation::start(ctx.clone(), photos, cache) {
            Ok(preparation) => {
                self.workspace.preparation = preparation;
                self.workspace.progress = true;
            }
            Err(error) => self.error = Some(format!("无法开始准备项目 · {error}")),
        }
    }
}

impl Preparation {
    fn start(
        ctx: egui::Context,
        photos: Vec<Photo>,
        cache: Option<BackgroundCacheHandle>,
    ) -> std::io::Result<Self> {
        let (tx, events) = mpsc::channel();
        let total = photos.len();
        let cancel = CancellationToken::default();
        let token = cancel.clone();
        let worker = thread::Builder::new()
            .name("pm-project-prep".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let trace = std::env::var_os("PM_DESKTOP_TRACE").is_some();
                let finish = |event| {
                    if trace {
                        eprintln!("[project-prep] result={event:?} total={total}");
                    }
                    let _ = tx.send(event);
                    ctx.request_repaint();
                };
                // Gallery preparation can acquire the compute device without a display session.
                let config = models::config(PipelineCacheSlotKind::Worker);
                let retouch_dir = config.retouch_models_dir.clone();
                let cache = match cache {
                    Some(cache) => cache,
                    None => match Session::new(config) {
                        Ok(session) => session.background_cache_handle(),
                        Err(e) => {
                            return finish(Event::InitFailed(format!("初始化缓存失败 · {e:#}")));
                        }
                    },
                };
                // Submit even during export: the SDK can join an in-flight analysis.
                for (index, Photo { path, effects }) in photos.into_iter().enumerate() {
                    if cancel.is_cancelled() {
                        return finish(Event::Cancelled);
                    }
                    if trace {
                        eprintln!("[project-prep] request={index} scope=Base total={total}");
                    }
                    // A late cancellation must not discard a completed photo.
                    let prepare = || {
                        // Join the existing Base job. Preflight the photo's releases without
                        // launching a second renderer or speculatively running retouch stages.
                        let effects = effects?;
                        let catalog = pm_sdk::ModelCatalogSnapshot::capture()?;
                        let _guard = catalog.enter();
                        models::verify_beauty(&catalog, retouch_dir.as_deref(), effects)?;
                        cache.prepare_local_photo(&path, THUMB_EDGE, &cancel)
                    };
                    let result = match prepare() {
                        Err(e) if e.is::<pm_sdk::SdkCancellation>() || cancel.is_cancelled() => {
                            return finish(Event::Cancelled);
                        }
                        Err(e) => Err(format!("{} · {e:#}", path.display())),
                        Ok(hit) => Ok(hit),
                    };
                    if trace {
                        eprintln!(
                            "[project-prep] scope=Base cached={result:?} file={} request={index}",
                            path.file_name().unwrap_or_default().to_string_lossy()
                        );
                    }
                    if tx.send(Event::Photo(result)).is_err() {
                        return;
                    }
                    ctx.request_repaint();
                }
                finish(Event::Finished);
            })?;
        Ok(Self {
            total,
            run: Some(Run {
                cancel: token,
                events,
                worker: Some(worker),
            }),
            ..Default::default()
        })
    }

    pub fn running(&self) -> bool {
        self.run.is_some()
    }

    pub fn can_retry(&self) -> bool {
        !self.running() && (self.cancelled || self.error.is_some())
    }

    pub fn label(&self) -> String {
        let Some(run) = &self.run else {
            return "准备整个项目".into();
        };
        if run.cancel.is_cancelled() {
            return "正在取消…".into();
        }
        if self.total >= 100 {
            let percent = self.done as u128 * 100 / self.total as u128;
            return format!("{percent}% · 取消");
        }
        format!("{}/{} · 取消", self.done, self.total)
    }

    pub fn poll(&mut self) -> Option<String> {
        let run = self.run.as_ref()?;
        loop {
            match run.events.try_recv() {
                Ok(Event::Photo(result)) => {
                    self.done += 1;
                    match result {
                        Ok(hit) => self.cached += usize::from(hit),
                        Err(error) => {
                            self.failed += 1;
                            self.error.get_or_insert(error);
                        }
                    }
                }
                Ok(Event::InitFailed(error)) => {
                    self.error = Some(error);
                    break;
                }
                Ok(Event::Cancelled) => {
                    self.cancelled = true;
                    break;
                }
                Ok(Event::Finished) => break,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some("项目准备意外中断".into());
                    break;
                }
            }
        }
        self.run = None;
        let prepared = self.done - self.failed;
        Some(if self.cancelled {
            format!("已取消准备 · 成功 {prepared}/{} 张", self.total)
        } else if self.error.is_some() {
            format!("准备未完成 · 成功 {prepared}/{} 张，详见进度", self.total)
        } else {
            format!("项目准备完成 · 成功 {prepared} 张")
        })
    }

    pub fn progress(&mut self, ui: &mut egui::Ui) {
        if self.total == 0 {
            return;
        }
        let title = if let Some(run) = &self.run {
            if run.cancel.is_cancelled() {
                "正在取消"
            } else {
                "正在准备"
            }
        } else if self.cancelled {
            "已取消"
        } else if self.error.is_some() {
            "未全部完成"
        } else {
            "准备完成"
        };
        ui.horizontal(|ui| {
            ui.label(format!("{title}  {}/{}", self.done, self.total));
            if let Some(run) = &self.run {
                if !run.cancel.is_cancelled() && ui.button("取消准备").clicked() {
                    run.cancel.cancel();
                }
            }
        });
        ui.add(egui::ProgressBar::new(self.done as f32 / self.total as f32));
        ui.weak(format!(
            "已准备 {} 张 · 复用识别 {} 张 · 失败 {} 张",
            self.done - self.failed,
            self.cached,
            self.failed
        ));
        if let Some(error) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
        ui.separator();
    }
}
