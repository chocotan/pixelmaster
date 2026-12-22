use super::*;
use anyhow::Context;

impl Desktop {
    fn file_task(
        &mut self,
        ctx: &egui::Context,
        task: impl FnOnce() -> Result<FileResult> + Send + 'static,
    ) {
        if self.file_op.is_some() {
            self.error = Some("请等待当前文件操作完成".into());
            return;
        }
        let ctx = ctx.clone();
        let (tx, rx) = mpsc::channel();
        self.error = None;
        match thread::Builder::new()
            .name("pm-files".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let _ = tx.send(task());
                ctx.request_repaint();
            }) {
            Ok(_) => self.file_op = Some(rx),
            Err(e) => {
                self.leave = None;
                self.error = Some(format!("无法启动文件操作 · {e}"));
            }
        }
    }

    pub(super) fn open_paths(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        if paths
            .iter()
            .any(|p| p.extension().is_some_and(|v| v.eq_ignore_ascii_case("pmp")) && !p.is_dir())
        {
            if self.doc.is_none() {
                self.library.refresh();
            }
            self.error = Some("原生版只打开 .pmn 工程，旧工程请使用原桌面版。".into());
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
                self.error = Some("请单独打开一个 .pmn 工程，不能与其他文件一起导入".into());
                return;
            }
            if let Some(doc) = &self.doc {
                if doc.project.path.as_ref() != Some(&paths[0]) {
                    self.request_leave(ctx, Leave::Project(paths[0].clone()));
                }
            } else {
                self.command(ctx, Command::Open(paths[0].clone()));
            }
        } else if !paths.is_empty() && (self.doc.is_none() || self.finish_exclusive_activity(true))
        {
            self.command(ctx, Command::Import(paths));
        }
    }

    pub(super) fn command(&mut self, ctx: &egui::Context, cmd: Command) {
        let append = self.doc.is_some();
        self.file_task(ctx, move || {
            Ok(match cmd {
                Command::Create(name) => FileResult::Open(Box::new(
                    Document::create(&name, Vec::new()).context("新建项目失败")?,
                )),
                Command::Open(path) => FileResult::Open(Box::new(
                    Document::open(&path)
                        .with_context(|| format!("打开项目失败 {}", path.display()))?,
                )),
                Command::Import(paths) => {
                    let paths = library::files(paths).context("导入失败")?;
                    if append {
                        FileResult::Append(paths)
                    } else {
                        let name = paths[0]
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("新项目");
                        let name = format!(
                            "照片 · {}",
                            name.replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_")
                                .chars()
                                .take(48)
                                .collect::<String>()
                        );
                        FileResult::Open(Box::new(
                            Document::create(&name, paths).context("导入并创建项目失败")?,
                        ))
                    }
                }
                Command::Rename(path, name, stamp) => {
                    stamp.check_project(&path)?;
                    project::rename_project(&path, &name)
                        .with_context(|| format!("重命名项目失败 {}", path.display()))?;
                    FileResult::Refresh
                }
                Command::Delete(path, stamp) => {
                    stamp.check_project(&path)?;
                    project::remove_project(&path)
                        .with_context(|| format!("删除项目失败 {}", path.display()))?;
                    FileResult::Refresh
                }
            })
        })
    }

    pub(super) fn poll_files(&mut self) {
        let Some(rx) = &self.file_op else { return };
        let result = match rx.try_recv() {
            Ok(r) => r,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(_) => Err(anyhow::anyhow!("文件处理线程已关闭")),
        };
        self.file_op = None;
        match result {
            Err(err) => {
                if self.doc.is_none() {
                    self.library.refresh();
                }
                self.error = Some(format!("{err:#}"));
                self.leave = None;
            }
            Ok(FileResult::Refresh) => self.library.refresh(),
            Ok(FileResult::Saved { version, photos }) => {
                self.saved = version;
                self.notify(if self.dirty() {
                    format!("已保存 {photos} 张的编辑，仍有后续更改未保存")
                } else {
                    format!("项目已保存 · {photos} 张照片")
                });
            }
            Ok(FileResult::Open(doc)) => {
                let index = (doc.project.current.max(0) as usize)
                    .min(doc.project.photos.len().saturating_sub(1));
                self.doc = Some(*doc);
                self.workspace = workspace::Workspace::default();
                self.modified = 0;
                self.saved = 0;
                self.strip = Filmstrip::default();
                self.notice.clear();
                self.select(index);
            }
            Ok(FileResult::Append(paths)) => {
                let Some(doc) = &mut self.doc else { return };
                let photos = &mut doc.project.photos;
                let mut seen: HashSet<_> = photos.iter().map(|p| p.path.clone()).collect();
                let first = photos.len();
                photos.extend(
                    paths
                        .into_iter()
                        .filter(|p| seen.insert(p.clone()))
                        .map(PhotoEntry::new),
                );
                let added = photos.len() - first;
                if added > 0 {
                    self.workspace.preparation = Default::default();
                    self.modified += 1;
                    if first == 0 {
                        self.select(0);
                    }
                }
                self.notify(if added > 0 {
                    format!("已导入 {added} 张")
                } else {
                    "所选照片已在项目中".into()
                });
            }
        }
    }

    pub(super) fn save(&mut self, ctx: &egui::Context) {
        if self.editor.is_modal_busy() || self.file_op.is_some() {
            self.error = Some("暂未保存，请等待当前操作完成后重试".into());
            return;
        }
        if !self.finish_exclusive_activity(true) {
            if !self.workspace.tool_exit {
                self.error = Some("暂未保存，请等待当前操作完成".into());
            }
            return;
        }
        self.commit(None);
        let Some(doc) = self.doc.clone() else {
            return;
        };
        let version = self.modified;
        self.notice.clear();
        self.file_task(ctx, move || {
            let photos = doc.project.photos.len();
            doc.save()
                .context("项目保存失败，当前编辑仍保留，请处理后重试")?;
            Ok(FileResult::Saved { version, photos })
        });
    }

    pub(super) fn request_leave(&mut self, ctx: &egui::Context, leave: Leave) {
        if self.file_op.is_some() || self.editor.is_modal_busy() {
            self.error = Some("请等待当前任务完成后再关闭或切换".into());
            return;
        }
        if !self.finish_exclusive_activity(true) {
            return;
        }
        if self.export.busy() {
            self.export.open = true;
            self.error = Some("导出正在进行，请等待完成或取消导出".into());
            return;
        }
        self.commit(None);
        if self.dirty() {
            self.leave = Some(leave);
        } else {
            self.finish_leave(ctx, leave);
        }
    }

    pub(super) fn finish_leave(&mut self, ctx: &egui::Context, leave: Leave) {
        self.leave = None;
        self.doc = None;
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
