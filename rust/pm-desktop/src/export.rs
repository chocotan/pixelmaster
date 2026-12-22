mod dialog;
mod options;
mod queue;

use crate::{
    filmstrip::{BatchScope, BatchView, Filmstrip},
    library::{widgets::Palette, Document},
    render,
};
use options::Preferences;
use pm_engine::project::Project;
use queue::{Batch, Event, Run};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

#[derive(Default)]
pub struct Export {
    pub open: bool,
    pub message: String,
    prefs: Preferences,
    prefs_error: Option<String>,
    scope: BatchScope,
    include_hidden: bool,
    run: Option<Run>,
    submitted: Option<Instant>,
    visible: bool,
    output_dirs: std::collections::BTreeSet<std::path::PathBuf>,
}

impl Export {
    pub fn busy(&self) -> bool {
        self.run.is_some()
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
                    self.message = format!("导出线程意外退出 · {}", run.summary());
                    self.open = true;
                    break;
                }
            };
            match event {
                Event::Started(name) => {
                    run.name = name;
                    run.stage = "读取原图";
                    run.progress = 0.;
                    self.message =
                        format!("正在导出 {}/{}   {}", run.finished + 1, run.total, run.name);
                }
                Event::Progress(stage, fraction) => {
                    run.stage = stage;
                    run.progress = fraction.clamp(0., 1.);
                }
                Event::Done(Err(e)) if e.is::<pm_sdk::SdkCancellation>() => {
                    self.message =
                        format!("已取消 {} 张 · {}", run.total - run.finished, run.summary());
                    self.open = true;
                    break;
                }
                Event::Done(result) => {
                    run.finished += 1;
                    match result {
                        Ok(path) => {
                            // Keep the last successful queue available until a new one writes a file.
                            if run.finished - run.failed == 1 {
                                self.output_dirs.clear();
                            }
                            if let Some(directory) = path.parent() {
                                self.output_dirs.insert(directory.to_owned());
                            }
                            self.message = format!(
                                "已导出 {}/{}   {}",
                                run.finished - run.failed,
                                run.total,
                                path.display()
                            )
                        }
                        Err(e) => {
                            run.failed += 1;
                            run.first_error.get_or_insert_with(|| format!("{e:#}"));
                            self.message = run.summary();
                        }
                    }
                    if run.finished == run.total {
                        if run.failed > 0 {
                            self.message = run.summary();
                            self.open = true;
                        } else {
                            self.message = format!(
                                "导出完成 · {} 张，写入 {} 个目录",
                                run.finished,
                                self.output_dirs.len()
                            );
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
        if !self.open || index >= project.photos.len() {
            self.open = false;
            self.visible = false;
            return;
        }
        if !self.visible {
            self.scope = BatchScope::Current;
            self.include_hidden = false;
        }
        if let Some(time) = self.submitted {
            let delay = Duration::from_millis(600).saturating_sub(time.elapsed());
            if delay.is_zero() {
                self.submitted = None;
            } else {
                ctx.request_repaint_after(delay);
            }
        }
        let p = Palette::get(ctx);
        let batch = strip.batch(document, index);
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

    fn save_preferences(&mut self) {
        if self.prefs.valid_directory() {
            self.prefs_error = self
                .prefs
                .save()
                .err()
                .map(|error| format!("未能记住导出设置 · {error:#}"));
        }
    }

    pub fn output_button(&mut self, ui: &mut egui::Ui) {
        let Some(first) = self.output_dirs.first() else {
            return;
        };
        let mut chosen = None;
        if self.output_dirs.len() == 1 {
            if ui
                .button("打开输出目录")
                .on_hover_text(first.display().to_string())
                .clicked()
            {
                chosen = Some(first);
            }
        } else {
            ui.menu_button(
                format!("打开输出目录 ({})", self.output_dirs.len()),
                |ui| {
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
                },
            );
        }
        if let Some(path) = chosen {
            if let Err(error) = dialog::open_folder(path) {
                self.message = format!("无法打开输出目录 · {error}");
            }
        }
    }

    fn start(
        &mut self,
        ctx: &egui::Context,
        project: &Project,
        selection: &BatchView<'_>,
    ) -> anyhow::Result<()> {
        let mut catalog = None;
        let items: Vec<_> = selection
            .targets(self.scope, self.include_hidden)
            .into_iter()
            .map(|i| {
                let photo = &project.photos[i];
                (
                    render::snapshot(photo, true),
                    queue::Inputs::capture(photo, &mut catalog),
                )
            })
            .collect();
        let count = items.len();
        anyhow::ensure!(count > 0, "未选择导出照片");
        if self.run.as_ref().is_none_or(|run| !run.reserve_batch()) {
            let mut next = Run::new(ctx.clone())?;
            // An append can outlive the worker, but still belongs to the same queue.
            if let Some(mut previous) = self.drain_events() {
                debug_assert_eq!(previous.finished, previous.total);
                next.total = previous.total;
                next.finished = previous.finished;
                next.failed = previous.failed;
                next.first_error = previous.first_error.take();
            }
            self.run = Some(next);
        }
        let run = self.run.as_mut().unwrap();
        let revisions = items
            .iter()
            .any(|(_, input)| input.as_ref().is_ok_and(|i| i.needs_analysis))
            .then(|| run.cache.analysis_revisions());
        let batch = Batch {
            items,
            prefs: self.prefs.clone(),
            revisions,
        };
        run.submit(batch)?;
        run.total += count;
        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!(
                "[export] queued count={count} total={} catalog={catalog:?}",
                run.total
            );
        }
        self.message = format!("正在导出 {}/{}", run.finished, run.total);
        self.submitted = Some(Instant::now());
        self.save_preferences();
        ctx.request_repaint();
        Ok(())
    }
}
