mod dialog;
mod options;
mod queue;

use crate::{library::widgets::Palette, render};
use options::{Preferences, Scope};
use pm_engine::project::Project;
use queue::{Batch, Event, Run};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

#[derive(Default)]
pub struct Export {
    pub open: bool,
    /// 由工作区在打开弹窗时同步，索引相对于 Project::photos。
    selected: Vec<usize>,
    pub message: String,
    prefs: Preferences,
    prefs_error: Option<String>,
    scope: Scope,
    run: Option<Run>,
    submitted: Option<Instant>,
    visible: bool,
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
        project: &Project,
        index: usize,
        selected: &[usize],
        enabled: bool,
    ) {
        if !self.open || index >= project.photos.len() {
            self.open = false;
            self.visible = false;
            return;
        }
        if !self.visible {
            self.selected.clear();
            self.selected.extend(
                selected
                    .iter()
                    .copied()
                    .filter(|i| *i < project.photos.len()),
            );
            self.selected.sort_unstable();
            self.selected.dedup();
        }
        if self.scope == Scope::Selected && self.selected.is_empty()
            || self.scope == Scope::All && project.photos.len() < 2
        {
            self.scope = Scope::Current;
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
        let modal = p
            .modal(egui::Id::new("batch-export"))
            .show(ctx, |ui| self.dialog(ui, p, project, index, enabled));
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

    fn selection<'a>(
        &'a self,
        project: &'a Project,
        index: usize,
    ) -> impl Iterator<Item = &'a pm_engine::project::PhotoEntry> + 'a {
        let count = self.scope.count(self.selected.len(), project.photos.len());
        (0..count).map(move |i| {
            &project.photos[match self.scope {
                Scope::Current => index,
                Scope::All => i,
                Scope::Selected => self.selected[i],
            }]
        })
    }

    fn start(
        &mut self,
        ctx: &egui::Context,
        project: &Project,
        index: usize,
    ) -> anyhow::Result<()> {
        let mut catalog = None;
        let items: Vec<_> = self
            .selection(project, index)
            .map(|photo| {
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
