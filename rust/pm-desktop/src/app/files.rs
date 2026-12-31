use super::*;
use crate::i18n::{is_en, tr};
use anyhow::Context;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex, OnceLock,
};

const AUTOSAVE_IDLE: Duration = Duration::from_secs(10);
const AUTOSAVE_MAX_WAIT: Duration = Duration::from_secs(45);

const DEFERRED_LEAVE_KEY: &str = "pm-deferred-leave";
const PENDING_SAVE_KEY: &str = "pm-pending-manual-save";

static LAST_OP_REPORT: OnceLock<Mutex<Option<OpReport>>> = OnceLock::new();
static PREFETCH_STATE: OnceLock<Mutex<PrefetchState>> = OnceLock::new();

enum OpReport {
    Import(library::ImportReport),
    Message(String),
}

#[derive(Default)]
struct PrefetchState {
    source: u64,
    cancel: Option<Arc<AtomicBool>>,
    foreground: Option<Arc<AtomicUsize>>,
}

fn set_op_report(report: OpReport) {
    let slot = LAST_OP_REPORT.get_or_init(|| Mutex::new(None));
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(report);
}

fn take_op_report() -> Option<OpReport> {
    LAST_OP_REPORT
        .get()
        .and_then(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take())
}

fn cancel_neighbor_prefetch() {
    if let Some(lock) = PREFETCH_STATE.get() {
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(flag) = state.cancel.take() {
            flag.store(true, Ordering::Release);
        }
        state.source = 0;
    }
}

fn file_task<T: Send + 'static>(
    ctx: &egui::Context,
    task: impl FnOnce() -> Result<T> + Send + 'static,
) -> std::io::Result<mpsc::Receiver<Result<T>>> {
    let ctx = ctx.clone();
    let (tx, rx) = mpsc::channel();
    thread::Builder::new()
        .name("pm-files".into())
        .stack_size(8 << 20)
        .spawn(move || {
            let _ = tx.send(task());
            ctx.request_repaint();
        })?;
    Ok(rx)
}

fn poll<T>(op: &mut Option<mpsc::Receiver<Result<T>>>) -> Option<Result<T>> {
    let result = match op.as_ref()?.try_recv() {
        Ok(r) => r,
        Err(mpsc::TryRecvError::Empty) => return None,
        Err(_) => Err(anyhow::anyhow!(tr("文件处理线程已关闭"))),
    };
    *op = None;
    Some(result)
}

fn import_on_worker(paths: Vec<PathBuf>, append: bool) -> Result<FileResult> {
    let report = library::scan_import(paths).context(tr("导入失败"))?;
    if append {
        let photos = report.photos.clone();
        set_op_report(OpReport::Import(report));
        Ok(FileResult::Append(photos))
    } else {
        let name = report.project_name.clone();
        let photos = report.photos.clone();
        if let Some(notes) = report.skipped_notes(0) {
            set_op_report(OpReport::Message(if is_en() {
                format!("Imported {} photo(s) ({notes})", photos.len())
            } else {
                format!("已导入 {} 张（{notes}）", photos.len())
            }));
        }
        Ok(FileResult::Open(Box::new(
            Document::create(&name, photos).context(tr("导入并创建项目失败"))?,
        )))
    }
}

impl Desktop {
    pub(super) fn open_paths(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        if paths
            .iter()
            .any(|p| p.extension().is_some_and(|v| v.eq_ignore_ascii_case("pmp")) && !p.is_dir())
        {
            if self.doc.is_none() {
                self.library.refresh();
            }
            self.error = Some(tr("原生版只打开 .pmn 工程，旧工程请使用原桌面版。").into());
            return;
        }
        if paths
            .iter()
            .any(|p| p.extension().is_some_and(|s| s.eq_ignore_ascii_case("pmn")) && !p.is_dir())
        {
            if paths.len() != 1 {
                if self.doc.is_none() {
                    self.library.refresh();
                }
                self.error =
                    Some(tr("请单独打开一个 .pmn 工程，不能与其他文件一起导入").into());
                return;
            }
            if let Some(doc) = &self.doc {
                if doc.project.path.as_ref() != Some(&paths[0]) {
                    self.request_leave(ctx, Leave::Project(paths[0].clone()));
                }
            } else {
                self.command(ctx, Command::Open(paths[0].clone()));
            }
        } else if !paths.is_empty() {
            self.command(ctx, Command::Import(paths));
        }
    }

    pub(super) fn command(&mut self, ctx: &egui::Context, cmd: Command) {
        if self.file_op.is_some() {
            self.error = Some(tr("请等待当前文件操作完成").into());
            return;
        }
        self.error = None;
        let _ = take_op_report();
        let cmd_label = match &cmd {
            Command::Create(name) => format!("create:{name}"),
            Command::Open(path) => format!(
                "open:{}",
                path.file_name().unwrap_or_default().to_string_lossy()
            ),
            Command::Import(paths) => format!("import:{} items", paths.len()),
            Command::PickFiles => "pick_files".into(),
            Command::PickFolder => "pick_folder".into(),
            Command::RescanFolders(dirs) => format!("rescan:{} dirs", dirs.len()),
            Command::PickProject => "pick_project".into(),
            Command::Relink(..) => "relink".into(),
            Command::Rename(..) => "rename".into(),
            Command::Delete(..) => "delete".into(),
        };
        let quiet = matches!(cmd, Command::Delete(..) | Command::Rename(..));
        let (trace_id, started_at) = crate::trace::ui_trigger("file_cmd", cmd_label, "");
        let append = self.doc.is_some();
        match file_task(ctx, move || {
            let res: Result<FileResult> = Ok(match cmd {
                Command::Create(name) => FileResult::Open(Box::new(
                    Document::create(&name, Vec::new()).context(tr("新建项目失败"))?,
                )),
                Command::Open(path) => FileResult::Open(Box::new(
                    Document::open(&path).with_context(|| {
                        if is_en() {
                            format!("Failed to open project {}", path.display())
                        } else {
                            format!("打开项目失败 {}", path.display())
                        }
                    })?,
                )),
                Command::Import(paths) => import_on_worker(paths, append)?,
                Command::PickFiles => {
                    let paths = library::pick_files();
                    if paths.is_empty() {
                        FileResult::Refresh
                    } else {
                        import_on_worker(paths, append)?
                    }
                }
                Command::PickFolder => {
                    let paths = library::pick_folder();
                    if paths.is_empty() {
                        FileResult::Refresh
                    } else {
                        import_on_worker(paths, append)?
                    }
                }
                Command::RescanFolders(dirs) => import_on_worker(dirs, true)?,
                Command::PickProject => {
                    if let Some(path) = library::pick_project() {
                        FileResult::Open(Box::new(
                            Document::open(&path).with_context(|| {
                                if is_en() {
                                    format!("Failed to open project {}", path.display())
                                } else {
                                    format!("打开项目失败 {}", path.display())
                                }
                            })?,
                        ))
                    } else {
                        FileResult::Refresh
                    }
                }
                Command::Relink(path, hint_dir, stamp) => {
                    let Some(chosen_dir) = library::pick_relink_folder(hint_dir.as_deref()) else {
                        return Ok(FileResult::Refresh);
                    };
                    stamp.check_project(&path)?;
                    let mut doc = Document::open(&path).with_context(|| {
                        if is_en() {
                            format!("Failed to open project {}", path.display())
                        } else {
                            format!("打开项目失败 {}", path.display())
                        }
                    })?;
                    let relinked = doc.relink_folder(&chosen_dir).with_context(|| {
                        if is_en() {
                            format!("Failed to relink source folder {}", chosen_dir.display())
                        } else {
                            format!("重新定位原片失败 {}", chosen_dir.display())
                        }
                    })?;
                    anyhow::ensure!(
                        relinked > 0,
                        "{}",
                        if is_en() {
                            format!("No matching missing source photos found in {}", chosen_dir.display())
                        } else {
                            format!("所选目录中未找到匹配的缺失原片 {}", chosen_dir.display())
                        }
                    );
                    doc.clone().save().with_context(|| {
                        if is_en() {
                            format!("Failed to save relinked project {}", path.display())
                        } else {
                            format!("保存重新关联结果失败 {}", path.display())
                        }
                    })?;
                    set_op_report(OpReport::Message(if is_en() {
                        format!("Relinked {relinked} source photo(s)")
                    } else {
                        format!("已重新关联 {relinked} 张原片")
                    }));
                    if append {
                        FileResult::Open(Box::new(doc))
                    } else {
                        FileResult::Refresh
                    }
                }
                Command::Rename(path, name, stamp) => {
                    stamp.check_project(&path)?;
                    let renamed = project::rename_project(&path, &name).with_context(|| {
                        if is_en() {
                            format!("Failed to rename project {}", path.display())
                        } else {
                            format!("重命名项目失败 {}", path.display())
                        }
                    })?;
                    library::rename_autosave_for(&path, &renamed);
                    let new_stamp = std::fs::symlink_metadata(&renamed)
                        .ok()
                        .and_then(|meta| library::FileStamp::new(&meta).ok());
                    FileResult::Renamed(path, renamed, new_stamp)
                }
                Command::Delete(path, stamp) => {
                    stamp.check_project(&path)?;
                    project::remove_project(&path).with_context(|| {
                        if is_en() {
                            format!("Failed to delete project {}", path.display())
                        } else {
                            format!("删除项目失败 {}", path.display())
                        }
                    })?;
                    if let Err(err) = library::remove_autosave_for(&path) {
                        set_op_report(OpReport::Message(format!("{err:#}")));
                    }
                    FileResult::Deleted(path)
                }
            });
            crate::trace::emit(
                trace_id,
                "file_cmd_done",
                vec![
                    ("ok", res.is_ok().into()),
                    ("elapsed_ms", crate::trace::ms(started_at).into()),
                ],
            );
            res
        }) {
            Ok(rx) => {
                self.file_op = Some(rx);
                self.file_op_quiet = quiet;
            }
            Err(e) => {
                self.file_op_quiet = false;
                self.leave = None;
                self.error = Some(if is_en() {
                    format!("Failed to start file operation · {e}")
                } else {
                    format!("无法启动文件操作 · {e}")
                });
            }
        }
    }

    pub(crate) fn poll_save(&mut self, ctx: &egui::Context) -> bool {
        if let Some(result) = poll(&mut self.save_op) {
            match result {
                Ok(version) => {
                    self.saved = version;
                    if let Some(doc) = &self.doc {
                        let mut tracker = doc.autosave.lock().unwrap_or_else(|e| e.into_inner());
                        tracker.autosaved_version = tracker.autosaved_version.max(version);
                        tracker.dirty_window = None;
                    }
                    if let Some((doc, version)) = self.queued_save.take() {
                        self.write_snapshot(ctx, doc, version);
                    } else if self.leave.is_none() {
                        let composing_draft = self.photo().is_some_and(|photo| {
                            matches!(&self.editor.activity, Activity::Compose(draft) if draft.changed(&photo.params))
                        });
                        let ai_selection = self.editor.activity.is_ai_removing()
                            && self.editor.ai_remove.has_selection();
                        self.notify(if composing_draft {
                            tr("项目已保存（未应用的构图草稿将在应用后写入）")
                        } else if ai_selection {
                            tr("项目已保存（当前未消除选区未写入）")
                        } else {
                            tr("项目已保存")
                        });
                    }
                }
                Err(e) => {
                    self.queued_save = None;
                    self.leave = None;
                    self.save_error = Some(if is_en() {
                        format!("Could not complete project save (edits preserved, please retry) · {e:#}")
                    } else {
                        format!("项目保存流程未完成，当前编辑仍保留，请重试 · {e:#}")
                    });
                    // A disconnected worker may have exited before requesting a repaint.
                    ctx.request_repaint();
                }
            }
        }
        let autosaving = self.poll_autosave(ctx);
        self.save_op.is_some() || autosaving
    }

    fn poll_autosave(&mut self, ctx: &egui::Context) -> bool {
        let Some(doc) = &self.doc else {
            return false;
        };
        if doc.project.path.is_none() {
            return false;
        }
        let mut launch_snapshot = false;
        let mut in_flight_now;
        {
            let mut tracker = doc.autosave.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(result) = poll(&mut tracker.in_flight) {
                match result {
                    Ok(None) => {} // Superseded before publication.
                    Ok(Some(ver)) => {
                        tracker.autosaved_version = tracker.autosaved_version.max(ver);
                        if self.modified <= tracker.autosaved_version {
                            tracker.dirty_window = None;
                        }
                    }
                    Err(err) => {
                        eprintln!("[autosave] {err:#}");
                        // 等待下一次编辑或最大间隔后再重试，避免刷屏。
                        let now = Instant::now();
                        tracker.dirty_window = Some((self.modified, now, now));
                    }
                }
            }
            in_flight_now = tracker.in_flight.is_some();

            if self.modified == self.saved {
                tracker.autosaved_version = tracker.autosaved_version.max(self.saved);
                tracker.dirty_window = None;
            } else if self.modified > tracker.autosaved_version {
                let now = Instant::now();
                let (first_dirty, last_change) = match tracker.dirty_window {
                    Some((ver, first, last)) if ver == self.modified => (first, last),
                    Some((_, first, _)) => {
                        tracker.dirty_window = Some((self.modified, first, now));
                        (first, now)
                    }
                    None => {
                        tracker.dirty_window = Some((self.modified, now, now));
                        (now, now)
                    }
                };
                let idle_elapsed = now.saturating_duration_since(last_change);
                let total_elapsed = now.saturating_duration_since(first_dirty);
                let ready_by_time =
                    idle_elapsed >= AUTOSAVE_IDLE || total_elapsed >= AUTOSAVE_MAX_WAIT;
                let busy = self.tool_in_progress()
                    || self.editor.gesture
                    || self.editor.masks.dragging()
                    || self.workspace.hover_preview_active
                    || self.save_op.is_some()
                    || self.leave.is_some()
                    || in_flight_now;
                if ready_by_time && !busy {
                    launch_snapshot = true;
                } else if !in_flight_now {
                    let wait_idle = AUTOSAVE_IDLE.saturating_sub(idle_elapsed);
                    let wait_max = AUTOSAVE_MAX_WAIT.saturating_sub(total_elapsed);
                    let wake = wait_idle.min(wait_max).max(Duration::from_millis(250));
                    ctx.request_repaint_after(wake);
                }
            }
        }
        if launch_snapshot {
            let version = self.modified;
            let generation = doc.next_autosave_generation();
            let snapshot = doc.clone();
            match file_task(ctx, move || {
                snapshot
                    .save_autosave(generation)
                    .map(|saved| saved.then_some(version))
            }) {
                Ok(rx) => {
                    let mut tracker = doc.autosave.lock().unwrap_or_else(|e| e.into_inner());
                    tracker.in_flight = Some(rx);
                    in_flight_now = true;
                }
                Err(err) => {
                    eprintln!("[autosave] spawn failed: {err}");
                }
            }
        }
        in_flight_now
    }

    /// 进程遭遇致命错误（如交换链 OOM / 窗口异常销毁）时紧急刷盘 `.pmn.autosave`，避免数小时修图丢失。
    pub(crate) fn emergency_autosave(&mut self) {
        self.commit(None);
        let Some(doc) = self.doc.as_ref() else {
            return;
        };
        if self.modified == self.saved || doc.project.path.is_none() {
            return;
        }
        let already = doc
            .autosave
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .autosaved_version;
        if already >= self.modified {
            return;
        }
        // A pending main save must finish cleanup before a newer emergency snapshot lands.
        if let Some(save) = self.save_op.take() {
            if matches!(save.recv(), Ok(Ok(version)) if version >= self.modified) {
                return;
            }
        }
        let generation = doc.next_autosave_generation();
        match doc.clone().save_autosave(generation) {
            Err(err) => eprintln!("[autosave] emergency flush failed: {err:#}"),
            Ok(false) => {}
            Ok(true) => eprintln!(
                "[autosave] emergency recovery backup saved for {}",
                doc.project
                    .path
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default()
            ),
        }
    }

    fn poll_deferred_actions(&mut self, ctx: &egui::Context) {
        let pending_save = ctx.data_mut(|d| {
            d.get_temp::<bool>(egui::Id::new(PENDING_SAVE_KEY))
                .unwrap_or(false)
        });
        if pending_save
            && !self.tool_in_progress()
            && !self.editor.gesture
            && !self.editor.masks.dragging()
        {
            ctx.data_mut(|d| d.remove::<bool>(egui::Id::new(PENDING_SAVE_KEY)));
            self.save(ctx);
        }

        let deferred = ctx.data(|d| d.get_temp::<Leave>(egui::Id::new(DEFERRED_LEAVE_KEY)));
        if let Some(leave) = deferred {
            if self.editor.activity.is_adjust() && !self.tool_in_progress() {
                ctx.data_mut(|d| d.remove::<Leave>(egui::Id::new(DEFERRED_LEAVE_KEY)));
                self.request_leave(ctx, leave);
            } else if !self.workspace.tool_exit {
                // 用户点击了「继续编辑」取消退出流程，释放挂起的离开意图。
                ctx.data_mut(|d| d.remove::<Leave>(egui::Id::new(DEFERRED_LEAVE_KEY)));
            }
        }
    }

    fn steer_background_work(&mut self) {
        let fg_busy = self.editor.requested.is_some()
            || self.editor.tool_pending
            || self.editor.ai_remove.is_busy();
        self.workspace
            .preparation
            .steer(self.editor.index, fg_busy);

        let lock = PREFETCH_STATE.get_or_init(|| Mutex::new(PrefetchState::default()));
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(fg) = &state.foreground {
            fg.store(usize::from(fg_busy), Ordering::Release);
        }
        let Some(doc) = self.doc.as_ref() else {
            if let Some(flag) = state.cancel.take() {
                flag.store(true, Ordering::Release);
            }
            state.source = 0;
            return;
        };
        if self.editor.source == 0
            || self.editor.source == state.source
            || self.editor.info.is_none()
            || fg_busy
            || self.workspace.preparation.running()
            || self.export.busy()
            || doc.project.photos.len() <= 1
        {
            return;
        }
        let Some(cache) = self
            .strip
            .cache
            .clone()
            .or_else(|| self.worker.cache_handle())
        else {
            return;
        };
        if let Some(prev) = state.cancel.take() {
            prev.store(true, Ordering::Release);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let fg = state
            .foreground
            .get_or_insert_with(|| Arc::new(AtomicUsize::new(0)))
            .clone();
        fg.store(0, Ordering::Release);
        let start = self.editor.index.saturating_sub(15);
        let end = (self.editor.index + 16).min(doc.project.photos.len());
        let paths: Vec<PathBuf> = doc.project.photos[start..end]
            .iter()
            .map(|p| p.path.clone())
            .collect();
        let local_index = self.editor.index - start;
        state.source = self.editor.source;
        state.cancel = Some(Arc::clone(&cancel));
        drop(state);
        cache.schedule_raw_window(paths, local_index, fg, cancel);
    }

    pub(super) fn poll_files(&mut self, ctx: &egui::Context) {
        self.library.poll(ctx);
        self.poll_save(ctx);
        self.poll_deferred_actions(ctx);
        self.steer_background_work();

        let Some(result) = poll(&mut self.file_op) else {
            return;
        };
        let was_quiet = std::mem::take(&mut self.file_op_quiet);
        let report = take_op_report();
        match result {
            Err(err) => {
                if self.doc.is_none() && !was_quiet {
                    self.library.refresh();
                }
                self.error = Some(format!("{err:#}"));
                self.leave = None;
            }
            Ok(FileResult::Deleted(path)) => {
                self.library.remove_item(&path);
                if let Some(OpReport::Message(msg)) = report {
                    self.error = Some(msg);
                }
            }
            Ok(FileResult::Renamed(old_path, new_path, new_stamp)) => {
                self.library.rename_item(&old_path, new_path.clone(), new_stamp);
                if self
                    .doc
                    .as_ref()
                    .and_then(|d| d.project.path.as_ref())
                    == Some(&old_path)
                {
                    if let Some(doc) = self.doc.as_mut() {
                        doc.project.path = Some(new_path.clone());
                    }
                    let _ = library::record_recent_project(&new_path);
                    self.notify(tr("项目已重命名"));
                }
            }
            Ok(FileResult::Refresh) => {
                self.library.refresh();
                if let Some(OpReport::Message(msg)) = report {
                    self.notify(msg);
                }
            }
            Ok(FileResult::Open(mut doc)) => {
                cancel_neighbor_prefetch();
                let recovered = doc.recovered_from_autosave;
                let warnings = std::mem::take(&mut doc.recovered_warnings);
                let (missing_count, _) = doc.initial_missing;
                let index = (doc.project.current.max(0) as usize)
                    .min(doc.project.photos.len().saturating_sub(1));
                self.doc = Some(*doc);
                self.workspace = workspace::Workspace::default();
                // 从崩溃自动备份恢复时标记为未正式保存，让用户可 Ctrl+S 覆盖或「不保存」回退到原 .pmn。
                self.modified = u64::from(recovered);
                self.saved = 0;
                if recovered {
                    if let Some(d) = &self.doc {
                        d.autosave
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .autosaved_version = 1;
                    }
                }
                self.strip = Filmstrip::default();
                self.notice.clear();
                self.select(index);

                if recovered {
                    self.notify(tr("已从异常退出前的自动备份恢复修图进度，按 Ctrl+S 正式保存"));
                } else if let Some(OpReport::Message(msg)) = report {
                    self.notify(msg);
                }
                if !warnings.is_empty() {
                    self.error = Some(if is_en() {
                        format!(
                            "Auto-repaired {} issue(s) when opening project: {}",
                            warnings.len(),
                            warnings[0]
                        )
                    } else {
                        format!(
                            "打开项目时已自动修复 {} 项异常：{}",
                            warnings.len(),
                            warnings[0]
                        )
                    });
                } else if missing_count > 0 {
                    self.error = Some(if is_en() {
                        format!(
                            "{missing_count} source photo(s) missing (drive disconnected or folder moved — click the Relink icon in Projects)"
                        )
                    } else {
                        format!(
                            "项目中有 {missing_count} 张原片未找到（移动硬盘未连接或目录已移动，可在项目库点击链接图标重新定位目录）"
                        )
                    });
                }
            }
            Ok(FileResult::Append(paths)) => {
                let Some(doc) = &mut self.doc else { return };
                let photos = &mut doc.project.photos;
                let mut seen: HashSet<_> = photos.iter().map(|p| p.path.clone()).collect();
                let first = photos.len();
                let total_incoming = paths.len();
                photos.extend(
                    paths
                        .into_iter()
                        .filter(|p| seen.insert(p.clone()))
                        .map(PhotoEntry::new),
                );
                let added = photos.len() - first;
                let skipped_duplicates = total_incoming.saturating_sub(added);
                if added > 0 {
                    self.workspace.preparation = Default::default();
                    self.modified += 1;
                    if first == 0 {
                        self.select(0);
                    }
                }
                let extra = match report {
                    Some(OpReport::Import(r)) => r.skipped_notes(skipped_duplicates),
                    _ if skipped_duplicates > 0 => Some(if is_en() {
                        format!("skipped {skipped_duplicates} duplicate(s)")
                    } else {
                        format!("跳过 {skipped_duplicates} 张重复照片")
                    }),
                    _ => None,
                };
                let msg = match (added > 0, extra) {
                    (true, Some(notes)) => {
                        if is_en() {
                            format!("Added {added} photo(s) · {notes}")
                        } else {
                            format!("新增 {added} 张 · {notes}")
                        }
                    }
                    (true, None) => {
                        if is_en() {
                            format!("Added {added} photo(s)")
                        } else {
                            format!("新增 {added} 张照片")
                        }
                    }
                    (false, Some(notes)) => {
                        if is_en() {
                            format!("None added · {notes}")
                        } else {
                            format!("未新增 · {notes}")
                        }
                    }
                    (false, None) => tr("所选照片已在项目中").into(),
                };
                self.workspace.tasks.push_import(msg.clone());
                self.notify(msg);
            }
        }
    }

    pub(super) fn save(&mut self, ctx: &egui::Context) {
        crate::trace::ui_trigger("file_save", "save_project", "");
        if self.tool_in_progress() || self.editor.gesture || self.editor.masks.dragging() {
            // 不再静默丢弃或用红条拒绝 Ctrl+S：排队等待当前笔触/拖拽结束后立即保存。
            ctx.data_mut(|d| d.insert_temp(egui::Id::new(PENDING_SAVE_KEY), true));
            self.save_error = None;
            self.notify(tr("正在完成当前操作并保存…"));
            return;
        }
        ctx.data_mut(|d| d.remove::<bool>(egui::Id::new(PENDING_SAVE_KEY)));
        let Some(doc) = self.doc.clone() else { return };
        self.save_error = None;
        // Keep the last explicitly requested snapshot, never edits made after that request.
        if self.save_op.is_some() {
            self.queued_save = Some((doc, self.modified));
        } else {
            self.write_snapshot(ctx, doc, self.modified);
        }
    }

    fn write_snapshot(&mut self, ctx: &egui::Context, doc: Document, version: u64) {
        match file_task(ctx, move || doc.save().map(|()| version)) {
            Ok(rx) => self.save_op = Some(rx),
            Err(e) => {
                self.leave = None;
                self.save_error = Some(if is_en() {
                    format!("Failed to start project save · {e}")
                } else {
                    format!("无法启动项目保存 · {e}")
                });
            }
        }
    }

    pub(super) fn request_leave(&mut self, ctx: &egui::Context, leave: Leave) {
        if self.file_op.is_some() || self.editor.is_modal_busy() {
            self.error = Some(tr("请等待当前任务完成后再关闭或切换").into());
            return;
        }
        if !self.finish_exclusive_activity(true) {
            if self.workspace.tool_exit {
                ctx.data_mut(|d| d.insert_temp(egui::Id::new(DEFERRED_LEAVE_KEY), leave));
                ctx.request_repaint();
            }
            return;
        }
        ctx.data_mut(|d| d.remove::<Leave>(egui::Id::new(DEFERRED_LEAVE_KEY)));
        if self.export.busy() {
            self.export.open = true;
            self.error = Some(tr("导出正在进行，请等待完成或取消导出").into());
            return;
        }
        self.commit(None);
        if self.dirty() || self.save_op.is_some() {
            self.leave = Some(leave);
        } else {
            self.finish_leave(ctx, leave);
        }
    }

    pub(super) fn finish_leave(&mut self, ctx: &egui::Context, leave: Leave) {
        ctx.data_mut(|d| d.remove::<Leave>(egui::Id::new(DEFERRED_LEAVE_KEY)));
        ctx.data_mut(|d| d.remove::<bool>(egui::Id::new(PENDING_SAVE_KEY)));
        // A completed main save has already fenced its sidecar under the commit lock.
        if let Some(doc) = self.doc.as_ref().filter(|_| self.modified != self.saved) {
            if let Err(err) = doc.discard_autosave() {
                self.leave = None;
                self.error = Some(format!("{err:#}"));
                return;
            }
        }
        cancel_neighbor_prefetch();
        self.leave = None;
        self.doc = None;
        self.save_error = None;
        self.modified = 0;
        self.saved = 0;
        self.editor.ai_remove.cancel_active_silent();
        self.worker.unload_ai_remove_models();
        self.editor = PhotoSession::empty(self.editor.source + 1);
        self.display.clear_live_liquify();
        if leave == Leave::Quit {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        self.presented = None;
        self.strip = Filmstrip::default();
        self.export = Export::default();
        self.workspace = workspace::Workspace::default();
        self.notice.clear();
        self.error = None;
        if let Err(e) = self.worker.submit(render::Command::Close) {
            self.error = Some(e.to_string());
        }
        self.library.refresh();
        if let Leave::Project(path) = leave {
            self.command(ctx, Command::Open(path));
        }
    }
}
