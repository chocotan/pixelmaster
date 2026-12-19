use super::options::Preferences;
use crate::{beauty, library::FileStamp, masks, models, render, tools};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_sdk::{
    AnalysisRevisions, BackgroundCacheHandle, CancellationToken, ExportOptions,
    ModelCatalogSnapshot, PipelineCacheSlotKind, Session,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    thread,
};

pub(super) struct Batch {
    pub items: Vec<(PhotoEntry, Result<Inputs>)>,
    pub prefs: Preferences,
    pub revisions: Option<Result<AnalysisRevisions>>,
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
                .map_err(|e| anyhow::anyhow!("无法锁定导出模型 · {e:#}"))?;
            if let Some(scope) = geometry {
                snapshot
                    .validate_analysis(scope)
                    .context("无法锁定几何识别模型")?;
            } else if needs_analysis {
                snapshot.validate_base().context("无法锁定人像识别模型")?;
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
    let meta = fs::metadata(path).context("无法读取原图")?;
    ensure!(meta.is_file() && meta.len() > 0, "原图不是有效的普通文件");
    Ok(FileStamp::new(&meta)?)
}

pub(super) enum Event {
    Started(String),
    Progress(&'static str, f32),
    Done(Result<PathBuf>),
}

pub(super) struct Run {
    send: Option<mpsc::Sender<Batch>>,
    worker: Option<thread::JoinHandle<()>>,
    pub cache: BackgroundCacheHandle,
    pending: Arc<AtomicUsize>,
    pub events: mpsc::Receiver<Event>,
    pub cancel: CancellationToken,
    pub total: usize,
    pub finished: usize,
    pub failed: usize,
    pub first_error: Option<String>,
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
            .context("导出线程已关闭")?
            .send(batch)
            .map_err(|_| anyhow::anyhow!("导出线程已关闭"))
    }

    // Zero is terminal: the worker has sent its last result and won't receive again.
    pub fn reserve_batch(&self) -> bool {
        self.pending
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n != 0).then_some(n + 1)
            })
            .is_ok()
    }

    pub fn summary(&self) -> String {
        let mut text = format!(
            "已导出 {} 张，失败 {} 张",
            self.finished - self.failed,
            self.failed
        );
        if let Some(error) = &self.first_error {
            text.push_str(" · 首个错误：");
            text.push_str(error);
        }
        text
    }

    pub fn new(ctx: egui::Context) -> Result<Self> {
        let (send, batches) = mpsc::channel::<Batch>();
        let (tx, events) = mpsc::channel();
        let pending = Arc::new(AtomicUsize::new(1));
        let remaining = pending.clone();
        let mut session = Session::new(models::config(PipelineCacheSlotKind::Worker))?;
        let cache = session.background_cache_handle();
        let cancel = session.cancellation_token();
        let report = tx.clone();
        let repaint = ctx.clone();
        session.set_progress_handler(Some(Arc::new(move |progress| {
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
            let _ = report.send(Event::Progress(stage, progress.fraction));
            repaint.request_repaint();
        })));
        // The worker releases the session when drained, even if the window never repaints.
        let worker = thread::Builder::new()
            .name("pm-export".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let trace = std::env::var_os("PM_DESKTOP_TRACE").is_some();
                for (batch_id, batch) in batches.into_iter().enumerate() {
                    for (index, (item, inputs)) in batch.items.into_iter().enumerate() {
                        let name = item
                            .path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned();
                        if trace {
                            eprintln!("[export] request batch={batch_id} item={index} file={name}");
                        }
                        if tx.send(Event::Started(name)).is_err() {
                            return;
                        }
                        ctx.request_repaint();
                        let result = export_one(
                            &mut session, &item, inputs, &batch.prefs, batch.revisions.as_ref(),
                        );
                        let cancelled = result
                            .as_ref()
                            .is_err_and(|e| e.is::<pm_sdk::SdkCancellation>());
                        if trace {
                            let output = result.as_deref().map(Path::file_name);
                            eprintln!("[export] batch={batch_id} item={index} cancelled={cancelled} result={output:?}");
                        }
                        let result = result.with_context(|| item.path.display().to_string());
                        if tx.send(Event::Done(result)).is_err() {
                            return;
                        }
                        ctx.request_repaint();
                        if cancelled {
                            return;
                        }
                    }
                    if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        return;
                    }
                }
            })?;
        Ok(Self {
            send: Some(send),
            worker: Some(worker),
            cache,
            pending,
            events,
            cancel,
            total: 0,
            finished: 0,
            failed: 0,
            first_error: None,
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

fn export_one(
    session: &mut Session,
    photo: &PhotoEntry,
    inputs: Result<Inputs>,
    prefs: &Preferences,
    revisions: Option<&Result<AnalysisRevisions>>,
) -> Result<PathBuf> {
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
            catalog.as_ref().context("缺少导出美颜模型快照")?,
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
            "原图已修改或被替换，请重新加载后再导出"
        );
        Ok(())
    };
    check_source()?;
    let dir = prefs.directory(&photo.path);
    let format = &prefs.format;
    fs::create_dir_all(&dir).with_context(|| format!("无法创建导出目录 {}", dir.display()))?;
    session.open_for_preview(&photo.path)?;
    if needs_analysis {
        let revisions = revisions
            .context("缺少导出识别快照")?
            .as_ref()
            .map_err(|e| anyhow::anyhow!("无法锁定导出识别版本 · {e:#}"))?;
        session.pin_export_analysis(revisions)?;
    }
    cancel.check_stamp(&operation)?;
    check_source()?;
    tools::restore(session, photo)?;
    let restored_summary = models::restore(session, photo, &document, None)?;
    masks::apply(session, photo, &document)?;
    cancel.check_stamp(&operation)?;
    // SDK 在目标的父目录中暂存编码结果，无需预先创建占位文件。
    let staging =
        StagingDir::new(&dir).with_context(|| format!("无法创建导出暂存目录 {}", dir.display()))?;
    let staged = staging.0.join(".pm-pending");
    let mut export_recipe = render::recipe(photo);
    beauty::sanitize_active_face(&mut export_recipe.params, restored_summary.as_ref());
    let result = session.export(
        &export_recipe,
        ExportOptions {
            path: staged.clone(),
            format: format.clone(),
            quality: prefs.quality,
        },
    )?;
    let mut pending = tempfile::TempPath::try_from_path(staged)?;
    cancel.check_stamp(&operation)?;
    check_source()?;
    let output = fs::symlink_metadata(&pending).context("无法核对导出文件")?;
    ensure!(
        output.is_file() && output.len() > 0 && output.len() == result.bytes_written,
        "导出文件为空或不完整"
    );
    if let Some(scope) = Session::geometry_analysis_scope(&photo.params) {
        session.verify_export_analysis(scope, models::required(photo, &document))?;
    } else if needs_analysis {
        let job = session.prepare_local_masks(false)?;
        ensure!(
            session
                .installed_analysis_for(&job)?
                .is_some_and(|s| s.has_masks),
            "人像识别模型已变更或不可用，请重新导出"
        );
    }
    let stem = photo
        .path
        .file_stem()
        .context("照片缺少文件名")?
        .to_string_lossy();
    for i in 0..10_000 {
        let name = if i == 0 {
            format!("{stem}.{format}")
        } else {
            format!("{stem}-{i}.{format}")
        };
        let path = dir.join(name);
        // Share the SDK cancellation lock only for the final no-clobber publication.
        match cancel
            .with_current_operation_commit(&operation, || Ok(pending.persist_noclobber(&path)))?
        {
            Ok(()) => return Ok(path),
            Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => pending = e.path,
            Err(e) => {
                return Err(e.error).with_context(|| format!("写入导出文件失败 {}", path.display()))
            }
        }
    }
    anyhow::bail!("无法分配导出文件名")
}
