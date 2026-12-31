use super::options::Preferences;
use crate::{
    beauty,
    i18n::{is_en, tr},
    library::FileStamp,
    masks, models, render, tools,
};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_sdk::{
    AnalysisRevisions, BackgroundCacheHandle, CancellationToken, ExportOptions,
    ModelCatalogSnapshot, PipelineCacheSlotKind, Session,
};
use std::{
    collections::HashSet,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
};

// Clone a snapshot under the lock, never hold it while walking files on disk.
pub(super) type ProjectOriginals = Arc<Mutex<Arc<HashSet<PathBuf>>>>;

pub(super) struct Batch {
    pub photos: Vec<PhotoEntry>,
    pub project_originals: ProjectOriginals,
    pub prefs: Preferences,
}

#[derive(Default)]
pub(super) struct ExportCancel {
    cancelled: AtomicBool,
    token: Mutex<Option<CancellationToken>>,
}

impl ExportCancel {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(token) = self
            .token
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            token.cancel();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
            || self
                .token
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
    }

    fn bind(&self, token: CancellationToken) {
        if self.cancelled.load(Ordering::Acquire) {
            token.cancel();
        }
        *self.token.lock().unwrap_or_else(|e| e.into_inner()) = Some(token);
    }
}

pub(super) struct FailedItem {
    pub name: String,
    pub path: PathBuf,
    pub photo: PhotoEntry,
    pub error: String,
}

pub(super) struct Inputs {
    source: FileStamp,
    document: pm_render_contract::CustomMaskDocument,
    pub(super) needs_analysis: bool,
    catalog: Option<ModelCatalogSnapshot>,
}

impl Inputs {
    pub fn capture(
        photo: &PhotoEntry,
        batch: &mut Option<Result<ModelCatalogSnapshot>>,
    ) -> Result<Self> {
        pm_sdk::validate_retouch_availability(&photo.params)?;
        let source = source_stamp(&photo.path)?;
        let document = masks::document(photo)?;
        // Pin once per submission. A broken catalog must not reject unrelated photos.
        let geometry = Session::geometry_analysis_scope(&photo.params);
        let needs_analysis = models::required(photo, &document) || geometry.is_some();
        let catalog = if needs_analysis || photo.params.ai_denoise_amount > 0. {
            let snapshot = batch
                .get_or_insert_with(ModelCatalogSnapshot::capture_runtime)
                .as_ref()
                .map_err(|e| {
                    anyhow::anyhow!(
                        "{}",
                        if is_en() {
                            format!("Failed to lock export models · {e:#}")
                        } else {
                            format!("无法锁定导出模型 · {e:#}")
                        }
                    )
                })?;
            if let Some(scope) = geometry {
                snapshot
                    .validate_analysis(scope)
                    .with_context(|| tr("无法锁定几何识别模型"))?;
            } else if needs_analysis {
                snapshot
                    .validate_base()
                    .with_context(|| tr("无法锁定人像识别模型"))?;
            }
            Some(snapshot.clone())
        } else {
            None
        };
        Ok(Self {
            source,
            document,
            needs_analysis,
            catalog,
        })
    }
}

fn source_stamp(path: &Path) -> Result<FileStamp> {
    let meta = fs::metadata(path).with_context(|| tr("无法读取原图"))?;
    ensure!(
        meta.is_file() && meta.len() > 0,
        "{}",
        tr("原图不是有效的普通文件")
    );
    Ok(FileStamp::new(&meta)?)
}

pub(super) enum Event {
    Started(String),
    Progress(&'static str, f32),
    Done {
        source: PathBuf,
        name: String,
        photo: Box<PhotoEntry>,
        cancelled: bool,
        result: Result<PathBuf>,
    },
}

pub(super) struct Run {
    send: Option<mpsc::Sender<Batch>>,
    worker: Option<thread::JoinHandle<()>>,
    pending: Arc<AtomicUsize>,
    pub events: mpsc::Receiver<Event>,
    pub cancel: Arc<ExportCancel>,
    pub total: usize,
    pub finished: usize,
    pub failed: usize,
    pub first_error: Option<String>,
    pub failed_items: Vec<FailedItem>,
    pub name: String,
    pub stage: &'static str,
    pub progress: f32,
}

impl Drop for Run {
    fn drop(&mut self) {
        self.cancel.cancel();
        // Disconnect a receiver waiting on a reserved but never submitted batch.
        self.send.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Run {
    pub fn submit(&self, batch: Batch) -> Result<()> {
        self.send
            .as_ref()
            .with_context(|| tr("导出线程已关闭"))?
            .send(batch)
            .map_err(|_| anyhow::anyhow!("{}", tr("导出线程已关闭")))
    }

    // Zero is terminal: the worker has sent its last result and won't receive again.
    pub fn reserve_batch(&self) -> bool {
        self.pending
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n != 0).then_some(n + 1)
            })
            .is_ok()
    }

    pub fn overall_progress(&self) -> f32 {
        if self.total == 0 {
            return 0.;
        }
        ((self.finished as f32 + self.progress.clamp(0., 1.)) / self.total as f32).clamp(0., 1.)
    }

    pub fn summary(&self) -> String {
        let mut text = if is_en() {
            format!(
                "Exported {}, failed {}",
                self.finished - self.failed,
                self.failed
            )
        } else {
            format!(
                "已导出 {} 张，失败 {} 张",
                self.finished - self.failed,
                self.failed
            )
        };
        if let Some(error) = &self.first_error {
            text.push_str(if is_en() { " · First error: " } else { " · 首个错误：" });
            text.push_str(error);
        }
        text
    }

    pub fn new(ctx: egui::Context, shared_cache: Option<BackgroundCacheHandle>) -> Result<Self> {
        let (send, batches) = mpsc::channel::<Batch>();
        let (tx, events) = mpsc::channel();
        let pending = Arc::new(AtomicUsize::new(1));
        let remaining = pending.clone();
        let cancel = Arc::new(ExportCancel::default());
        let worker_cancel = cancel.clone();
        let report = tx.clone();
        let repaint = ctx.clone();
        // Initialize the export session and capture per-photo metadata inside the worker
        // thread so submitting a 100-photo batch never stalls the UI thread.
        let worker = thread::Builder::new()
            .name("pm-export".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let trace = std::env::var_os("PM_DESKTOP_TRACE").is_some();
                let mut session: Option<Session> = None;
                let mut exit_reason = false;
                for (batch_id, batch) in batches.into_iter().enumerate() {
                    if worker_cancel.is_cancelled() {
                        break;
                    }
                    let mut catalog = None;
                    let items: Vec<_> = batch
                        .photos
                        .into_iter()
                        .map(|photo| {
                            let input = Inputs::capture(&photo, &mut catalog);
                            (photo, input)
                        })
                        .collect();
                    if trace {
                        eprintln!(
                            "[export] prepared batch={batch_id} count={} catalog={catalog:?}",
                            items.len()
                        );
                    }
                    let needs_revisions = items
                        .iter()
                        .any(|(_, input)| input.as_ref().is_ok_and(|i| i.needs_analysis));
                    let mut session_init_err: Option<String> = None;
                    if session.is_none() {
                        let config = models::config(PipelineCacheSlotKind::Worker);
                        let created = match shared_cache.as_ref() {
                            Some(cache) => Session::with_shared_cache(config, cache),
                            None => Session::new(config),
                        };
                        match created {
                            Ok(mut created) => {
                                worker_cancel.bind(created.cancellation_token());
                                let progress_tx = report.clone();
                                let progress_ctx = repaint.clone();
                                created.set_progress_handler(Some(Arc::new(move |progress| {
                                    if progress.operation != "export" {
                                        return;
                                    }
                                    let stage = match progress.stage.as_str() {
                                        "prepare" => "准备中",
                                        "render" => "渲染中",
                                        "finish" => "完成渲染",
                                        "encode" => "编码中",
                                        "ready" => "写入文件",
                                        _ => "处理中",
                                    };
                                    let _ = progress_tx
                                        .send(Event::Progress(stage, progress.fraction));
                                    progress_ctx.request_repaint();
                                })));
                                session = Some(created);
                            }
                            Err(err) => {
                                session_init_err = Some(if is_en() {
                                    format!("Failed to initialize export engine · {err:#}")
                                } else {
                                    format!("无法初始化导出引擎 · {err:#}")
                                });
                            }
                        }
                    }
                    let revisions = if needs_revisions {
                        shared_cache
                            .as_ref()
                            .map(BackgroundCacheHandle::analysis_revisions)
                            .or_else(|| {
                                session
                                    .as_ref()
                                    .map(|s| s.background_cache_handle().analysis_revisions())
                            })
                    } else {
                        None
                    };
                    for (index, (item, inputs)) in items.into_iter().enumerate() {
                        let source = item.path.clone();
                        let name = source
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned();
                        if trace {
                            eprintln!("[export] request batch={batch_id} item={index} file={name}");
                        }
                        if tx.send(Event::Started(name.clone())).is_err() {
                            exit_reason = true;
                            break;
                        }
                        ctx.request_repaint();
                        let result = if let Some(err) = &session_init_err {
                            Err(anyhow::anyhow!("{err}"))
                        } else if let Some(active) = session.as_mut() {
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                export_one(
                                    active,
                                    &item,
                                    inputs,
                                    &batch.prefs,
                                    &batch.project_originals,
                                    revisions.as_ref(),
                                )
                            })) {
                                Ok(res) => res,
                                Err(_) => Err(anyhow::anyhow!(
                                    "{}",
                                    tr("导出该照片时发生内部异常（已跳过并继续其余任务）")
                                )),
                            }
                        } else {
                            Err(anyhow::anyhow!("{}", tr("导出引擎未就绪")))
                        };
                        let cancelled = result
                            .as_ref()
                            .is_err_and(|e| e.is::<pm_sdk::SdkCancellation>())
                            || worker_cancel.is_cancelled();
                        if trace {
                            let output = result.as_deref().map(Path::file_name);
                            eprintln!("[export] batch={batch_id} item={index} cancelled={cancelled} result={output:?}");
                        }
                        let result = result.with_context(|| source.display().to_string());
                        if tx
                            .send(Event::Done {
                                source,
                                name,
                                photo: Box::new(item),
                                cancelled,
                                result,
                            })
                            .is_err()
                        {
                            exit_reason = true;
                            break;
                        }
                        ctx.request_repaint();
                        if cancelled {
                            exit_reason = true;
                            break;
                        }
                    }
                    if exit_reason || remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        break;
                    }
                }
                if let Some(mut active) = session {
                    active.close();
                }
            })?;
        Ok(Self {
            send: Some(send),
            worker: Some(worker),
            pending,
            events,
            cancel,
            total: 0,
            finished: 0,
            failed: 0,
            first_error: None,
            failed_items: Vec::new(),
            name: String::new(),
            stage: "处理中",
            progress: 0.,
        })
    }
}

struct StagingDir(PathBuf);

impl StagingDir {
    fn new(parent: &Path) -> io::Result<Self> {
        let mut builder = tempfile::Builder::new();
        builder.prefix(".pm-export-").rand_bytes(16);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o700));
        }
        Ok(Self(builder.tempdir_in(parent)?.keep()))
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        // SDK 和 TempPath 各自清理文件；只删除空目录，不递归清理未知内容。
        let _ = fs::remove_dir(&self.0);
    }
}

fn format_export_error(err: anyhow::Error) -> anyhow::Error {
    if let Some(low) = err
        .chain()
        .find_map(|cause| cause.downcast_ref::<pm_sdk::LowVramExhaustion>())
    {
        let free_mib = low
            .physical_free_bytes
            .map(|b| format!("{:.0} MiB", b as f64 / (1024.0 * 1024.0)))
            .unwrap_or_else(|| "unknown".into());
        let min_floor_mib = low.min_floor_bytes / (1024 * 1024);
        let msg = if is_en() {
            format!(
                "Insufficient GPU VRAM on {} ({free_mib} free; minimum safety floor {min_floor_mib} MiB even after cache eviction and {}px tile backoff). Close other GPU workloads and retry.",
                low.device_name, low.tile_edge
            )
        } else {
            format!(
                "显存不足（{} 剩余 {free_mib}，已自动清理缓存并缩小至 {}px 分块仍低于 {min_floor_mib} MiB 安全底线）；请关闭其他占用显存的程序后重试。",
                low.device_name, low.tile_edge
            )
        };
        return err.context(msg);
    }
    err
}

fn export_one(
    session: &mut Session,
    photo: &PhotoEntry,
    inputs: Result<Inputs>,
    prefs: &Preferences,
    project_originals: &ProjectOriginals,
    revisions: Option<&Result<AnalysisRevisions>>,
) -> Result<PathBuf> {
    let _export_vram = session.enter_export_vram_scope();
    let cancel = session.cancellation_token();
    let operation = cancel.capture();
    cancel.check_stamp(&operation)?;
    let Inputs {
        source,
        document,
        needs_analysis,
        catalog,
    } = inputs?;
    let _guard = catalog.as_ref().map(ModelCatalogSnapshot::enter);
    // The batch pins the release selection at submission. Fast file presence stays off the UI thread.
    if beauty::is_active(&photo.params) {
        models::verify_beauty(
            catalog.as_ref().with_context(|| tr("缺少导出美颜模型快照"))?,
            session.config().retouch_models_dir.as_deref(),
            beauty::active_models(&photo.params),
        )?;
    }
    if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
        eprintln!("[export] restore catalog={catalog:?}");
    }
    let check_source = || -> Result<()> {
        ensure!(
            source_stamp(&photo.path)? == source,
            "{}",
            tr("原图已修改或被替换，请重新加载后再导出")
        );
        Ok(())
    };
    check_source()?;
    let dir = prefs.directory(&photo.path);
    let format = &prefs.format;
    fs::create_dir_all(&dir).with_context(|| {
        if is_en() {
            format!("Failed to create export folder {}", dir.display())
        } else {
            format!("无法创建导出目录 {}", dir.display())
        }
    })?;
    session.open_for_export(&photo.path)?;
    if needs_analysis {
        let revisions = revisions
            .with_context(|| tr("缺少导出识别快照"))?
            .as_ref()
            .map_err(|e| {
                anyhow::anyhow!(
                    "{}",
                    if is_en() {
                        format!("Failed to lock export analysis revision · {e:#}")
                    } else {
                        format!("无法锁定导出识别版本 · {e:#}")
                    }
                )
            })?;
        session.pin_export_analysis(revisions)?;
    }
    cancel.check_stamp(&operation)?;
    check_source()?;
    tools::restore(session, photo)?;
    let restored_summary = models::restore(session, photo, &document, None)?;
    masks::apply(session, photo, &document)?;
    cancel.check_stamp(&operation)?;
    // SDK 在目标的父目录中暂存编码结果，无需预先创建占位文件。
    let staging = StagingDir::new(&dir).with_context(|| {
        if is_en() {
            format!("Failed to create export staging folder {}", dir.display())
        } else {
            format!("无法创建导出暂存目录 {}", dir.display())
        }
    })?;
    let staged = staging.0.join(".pm-pending");
    let mut export_recipe = render::recipe(photo);
    beauty::sanitize_active_face(&mut export_recipe.params, restored_summary.as_ref());
    let export_started = std::time::Instant::now();
    let max_long_edge = prefs.resize.max_long_edge();
    let result = session
        .export_with_max_edge(
            &export_recipe,
            ExportOptions {
                path: staged.clone(),
                format: format.clone(),
                quality: prefs.quality,
                include_metadata: prefs.include_metadata,
                strip_gps: prefs.strip_gps,
                overwrite: true,
            },
            max_long_edge,
        )
        .map_err(format_export_error)?;
    let pending = tempfile::TempPath::try_from_path(staged)?;
    cancel.check_stamp(&operation)?;
    check_source()?;
    let output = fs::symlink_metadata(&pending).with_context(|| tr("无法核对导出文件"))?;
    ensure!(
        output.is_file() && output.len() > 0 && output.len() == result.bytes_written,
        "{}",
        tr("导出文件为空或不完整")
    );
    if let Some(scope) = Session::geometry_analysis_scope(&photo.params) {
        session.verify_export_analysis(scope, models::required(photo, &document))?;
    } else if needs_analysis {
        let job = session.prepare_local_masks(false)?;
        ensure!(
            session
                .installed_analysis_for(&job)?
                .is_some_and(|s| s.has_masks),
            "{}",
            tr("人像识别模型已变更或不可用，请重新导出")
        );
    }
    let stem = photo
        .path
        .file_stem()
        .with_context(|| tr("照片缺少文件名"))?
        .to_string_lossy();
    let base = format!("{stem}{}", prefs.suffix.trim());
    let target_path = dir.join(format!("{base}.{format}"));
    let originals = project_originals
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let publish = pm_sdk::PendingExport::prepare_publication(
        &target_path,
        pending,
        std::iter::once(photo.path.as_path()).chain(
            originals
                .iter()
                .filter(|path| *path != &photo.path)
                .map(PathBuf::as_path),
        ),
        prefs.overwrite,
    )?;
    let published = cancel.with_current_operation_commit(&operation, || {
        let current = project_originals.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            !prefs.overwrite || Arc::ptr_eq(&originals, &current),
            "{}",
            tr("原图已修改或被替换，请重新加载后再导出")
        );
        let result = publish();
        drop(current);
        result
    })?;
    crate::diagnostics::record_timing(
        "export_item",
        export_started.elapsed().as_secs_f64() * 1000.0,
        Some((result.width, result.height)),
        "ok",
    );
    Ok(published)
}
