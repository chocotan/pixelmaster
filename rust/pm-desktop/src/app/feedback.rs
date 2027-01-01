use super::{Desktop, Instant};
use crate::{
    export::{ExportEnd, ExportFinished},
    i18n::{is_en, tr},
    icons,
    library::widgets::{truncate, Palette},
};
use egui::{pos2, vec2, Align2, Color32, FontId, Id, Key, Order, Rect, Sense, StrokeKind, Ui};
use std::path::PathBuf;

const MAX_TASK_HISTORY: usize = 30;
const POPOVER_W: f32 = 344.;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TaskStatus {
    Done,
    Warning,
    Error,
    Undone,
}

#[derive(Clone)]
pub(super) enum TaskAction {
    None,
    UndoSync(u64),
    OpenDirs(Vec<PathBuf>),
    RetryExport,
    RetryPrepare,
}

#[derive(Clone)]
pub(super) struct TaskEntry {
    pub id: u64,
    pub title: String,
    pub detail: String,
    pub status: TaskStatus,
    pub action: TaskAction,
    pub finished_at: Instant,
}

#[derive(Default)]
pub(super) struct TaskCenter {
    pub open: bool,
    pub anchor: Option<Rect>,
    next_id: u64,
    unread: usize,
    entries: Vec<TaskEntry>,
}

impl TaskCenter {
    fn alloc_id(&mut self) -> u64 {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.next_id
    }

    fn push(&mut self, entry: TaskEntry) {
        self.entries.insert(0, entry);
        if self.entries.len() > MAX_TASK_HISTORY {
            self.entries.truncate(MAX_TASK_HISTORY);
        }
        if !self.open {
            self.unread = self.unread.saturating_add(1);
        }
    }

    pub fn unread_count(&self) -> usize {
        self.unread
    }

    pub fn toggle(&mut self) {
        self.open = !self.open;
        if self.open {
            self.unread = 0;
        }
    }

    pub fn close(&mut self) {
        self.open = false;
    }

    pub fn clear_finished(&mut self) {
        self.entries.clear();
        self.unread = 0;
    }

    pub fn push_sync(
        &mut self,
        title: String,
        detail: String,
        undo_id: Option<u64>,
    ) {
        let id = self.alloc_id();
        self.push(TaskEntry {
            id,
            title,
            detail,
            status: TaskStatus::Done,
            action: undo_id.map_or(TaskAction::None, TaskAction::UndoSync),
            finished_at: Instant::now(),
        });
    }

    pub fn next_undo_id(&mut self) -> u64 {
        self.alloc_id()
    }

    pub fn mark_sync_undone(&mut self, undo_id: u64, detail: String) {
        for entry in &mut self.entries {
            if matches!(entry.action, TaskAction::UndoSync(id) if id == undo_id) {
                entry.status = TaskStatus::Undone;
                entry.detail = detail.clone();
                entry.action = TaskAction::None;
                entry.finished_at = Instant::now();
                return;
            }
        }
    }

    pub fn push_export(&mut self, finished: ExportFinished) {
        // Each task family can retry only its latest result. Earlier rows
        // retain their messages but no longer own the current queue's inputs.
        for row in &mut self.entries {
            if matches!(row.action, TaskAction::RetryExport) {
                row.action = TaskAction::None;
            }
        }
        let id = self.alloc_id();
        let (title, status) = match finished.end {
            ExportEnd::Interrupted => (tr("导出线程意外退出").into(), TaskStatus::Error),
            ExportEnd::Cancelled => (tr("导出已取消").into(), TaskStatus::Warning),
            ExportEnd::Completed if finished.failed > 0 => (
                if is_en() {
                    format!("Export · {} failed", finished.failed)
                } else {
                    format!("导出照片 · 失败 {} 张", finished.failed)
                },
                TaskStatus::Error,
            ),
            ExportEnd::Completed => (
                if is_en() {
                    format!("Exported {} photo(s)", finished.succeeded)
                } else {
                    format!("导出 {} 张照片", finished.succeeded)
                },
                TaskStatus::Done,
            ),
        };
        let action = if finished.failed > 0 {
            TaskAction::RetryExport
        } else if finished.output_dirs.is_empty() {
            TaskAction::None
        } else {
            TaskAction::OpenDirs(finished.output_dirs)
        };
        self.push(TaskEntry {
            id,
            title,
            detail: finished.message,
            status,
            action,
            finished_at: Instant::now(),
        });
    }

    pub fn push_prepare(&mut self, message: String, can_retry: bool) {
        for row in &mut self.entries {
            if matches!(row.action, TaskAction::RetryPrepare) {
                row.action = TaskAction::None;
            }
        }
        let id = self.alloc_id();
        self.push(TaskEntry {
            id,
            title: tr("项目预处理").into(),
            detail: message,
            status: if can_retry {
                TaskStatus::Warning
            } else {
                TaskStatus::Done
            },
            action: if can_retry {
                TaskAction::RetryPrepare
            } else {
                TaskAction::None
            },
            finished_at: Instant::now(),
        });
    }

    pub fn push_import(&mut self, detail: String) {
        let id = self.alloc_id();
        self.push(TaskEntry {
            id,
            title: tr("导入照片").into(),
            detail,
            status: TaskStatus::Done,
            action: TaskAction::None,
            finished_at: Instant::now(),
        });
    }
}

fn format_age(at: Instant) -> String {
    let secs = at.elapsed().as_secs();
    if secs < 15 {
        tr("刚刚").into()
    } else {
        let (amount, suffix) = match secs {
            0..60 => (secs, tr(" 秒前")),
            60..3600 => (secs / 60, tr(" 分钟前")),
            _ => (secs / 3600, tr(" 小时前")),
        };
        format!("{amount}{suffix}")
    }
}

enum PopoverCommand {
    CancelExport,
    OpenExport,
    RetryExport,
    CancelPrepare,
    RetryPrepare,
    UndoSync,
    OpenDir(PathBuf),
    ClearFinished,
}

impl Desktop {
    pub(super) fn notify(&mut self, message: impl Into<String>) {
        self.notice = message.into();
        self.notice_until = Some(Instant::now() + std::time::Duration::from_millis(3200));
    }

    pub(super) fn running_task_count(&self) -> usize {
        usize::from(self.export.busy())
            + usize::from(self.workspace.preparation.running())
            + usize::from(self.file_op.is_some() && !self.file_op_quiet)
    }

    pub(super) fn task_center_popover(&mut self, ctx: &egui::Context) {
        if !self.workspace.tasks.open {
            return;
        }
        let p = Palette::get(ctx);
        let screen = ctx.screen_rect();
        let anchor = self.workspace.tasks.anchor.unwrap_or(Rect::from_min_size(
            pos2(screen.right() - 280., 46.),
            vec2(36., 30.),
        ));
        let pos = pos2(
            (anchor.right() - POPOVER_W).clamp(screen.left() + 8., (screen.right() - POPOVER_W - 8.).max(8.)),
            anchor.bottom() + 6.,
        );

        let running_export = self.export.active_export();
        let running_prep = self.workspace.preparation.active_status();
        let running_file = self.file_op.is_some() && !self.file_op_quiet;
        let running_count = self.running_task_count();
        let active_undo_id = self.workspace.last_batch_undo.as_ref().map(|u| u.id);
        let mut entries = self.workspace.tasks.entries.clone();
        for row in &mut entries {
            // A stale RetryPrepare must never call the menu's cancel toggle on a new run.
            let retryable = match row.action {
                TaskAction::RetryPrepare => self.workspace.preparation.can_retry(),
                TaskAction::RetryExport => !self.export.busy() && self.export.last_failed_count() > 0,
                _ => true,
            };
            if !retryable {
                row.action = TaskAction::None;
            }
        }

        let mut command: Option<PopoverCommand> = None;
        let mut close = false;
        let area_resp = egui::Area::new(Id::new("task-center-popover"))
            .order(Order::Foreground)
            .fixed_pos(pos)
            .movable(false)
            .show(ctx, |ui| {
                let frame = egui::Frame::new()
                    .fill(p.panel)
                    .stroke((1., p.line))
                    .corner_radius(10)
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 6],
                        blur: 20,
                        spread: 0,
                        color: Color32::from_black_alpha(if p.light { 36 } else { 110 }),
                    })
                    .inner_margin(egui::Margin::same(12));
                frame.show(ui, |ui| {
                    ui.set_width(POPOVER_W - 24.);
                    ui.spacing_mut().item_spacing = vec2(8., 8.);

                    // Header row
                    let (head_r, _) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 24.), Sense::hover());
                    ui.painter().text(
                        head_r.left_center(),
                        Align2::LEFT_CENTER,
                        tr("任务中心"),
                        FontId::proportional(14.),
                        p.text,
                    );
                    if running_count > 0 {
                        let badge_txt = if is_en() {
                            format!("{running_count} running")
                        } else {
                            format!("{running_count} 项进行中")
                        };
                        let g = ui.painter().layout_no_wrap(
                            badge_txt,
                            FontId::proportional(11.),
                            p.accent,
                        );
                        let br = Rect::from_min_size(
                            pos2(head_r.left() + 66., head_r.center().y - 10.),
                            vec2(g.size().x + 12., 20.),
                        );
                        ui.painter().rect_filled(br, 6, p.selected);
                        ui.painter()
                            .galley(br.center() - g.size() * 0.5, g, p.accent);
                    }
                    let close_r = Rect::from_min_size(
                        pos2(head_r.right() - 22., head_r.center().y - 11.),
                        vec2(22., 22.),
                    );
                    if p.icon_button(ui, close_r, "x", "关闭").clicked() {
                        close = true;
                    }
                    ui.separator();

                    // Active + recent task rows
                    if running_count == 0 && entries.is_empty() {
                        ui.add_space(18.);
                        ui.vertical_centered(|ui| {
                            ui.colored_label(p.subtle, tr("暂无任务"));
                        });
                        ui.add_space(18.);
                    } else {
                        egui::ScrollArea::vertical()
                            .id_salt("task-center-scroll")
                            .max_height(360.)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.set_width(POPOVER_W - 24.);
                                if let Some(exp) = &running_export {
                                    let subtitle = if exp.name.is_empty() {
                                        format!("{} · {}/{}", tr("准备中"), exp.finished, exp.total)
                                    } else {
                                        format!(
                                            "{}/{} · {} · {}",
                                            (exp.finished + 1).min(exp.total),
                                            exp.total,
                                            exp.name,
                                            crate::i18n::tr_str(&exp.stage)
                                        )
                                    };
                                    let exp_title = if is_en() {
                                        format!("Exporting {} photo(s)", exp.total)
                                    } else {
                                        format!("导出 {} 张照片", exp.total)
                                    };
                                    let (cancel_hit, detail_hit) = ui.push_id("running-export", |ui| {
                                        render_running_row(
                                            ui,
                                            p,
                                            &exp_title,
                                            &subtitle,
                                            Some(exp.overall),
                                            if exp.cancelling { "取消中" } else { "取消" },
                                            !exp.cancelling,
                                            Some("详情"),
                                        )
                                    }).inner;
                                    if cancel_hit {
                                        command = Some(PopoverCommand::CancelExport);
                                    } else if detail_hit {
                                        command = Some(PopoverCommand::OpenExport);
                                    }
                                    ui.add_space(6.);
                                }
                                if let Some((done, total, cancelling)) = running_prep {
                                    let frac = if total > 0 {
                                        done as f32 / total as f32
                                    } else {
                                        0.
                                    };
                                    let prep_sub = if is_en() {
                                        format!("{done}/{total} photos")
                                    } else {
                                        format!("{done}/{total} 张")
                                    };
                                    let (cancel_hit, _) = ui.push_id("running-prepare", |ui| {
                                        render_running_row(
                                            ui,
                                            p,
                                            tr("项目预处理"),
                                            &prep_sub,
                                            Some(frac),
                                            if cancelling { "取消中" } else { "取消" },
                                            !cancelling,
                                            None,
                                        )
                                    }).inner;
                                    if cancel_hit {
                                        command = Some(PopoverCommand::CancelPrepare);
                                    }
                                    ui.add_space(6.);
                                }
                                if running_file {
                                    render_running_row(
                                        ui,
                                        p,
                                        tr("导入项目文件"),
                                        tr("正在扫描与载入…"),
                                        None,
                                        "",
                                        false,
                                        None,
                                    );
                                    ui.add_space(6.);
                                }
                                for entry in &entries {
                                    let row = ui.push_id(("task-history", entry.id), |ui| {
                                        render_history_row(ui, p, entry, active_undo_id)
                                    });
                                    if let Some(cmd) = row.inner {
                                        command = Some(cmd);
                                    }
                                    ui.add_space(6.);
                                }
                            });
                    }

                    // Footer
                    if !entries.is_empty() {
                        ui.separator();
                        let (foot_r, _) = ui
                            .allocate_exact_size(vec2(ui.available_width(), 24.), Sense::hover());
                        ui.painter().text(
                            foot_r.left_center(),
                            Align2::LEFT_CENTER,
                            if is_en() {
                                format!("{} recent", entries.len())
                            } else {
                                format!("最近 {} 项", entries.len())
                            },
                            FontId::proportional(11.),
                            p.subtle,
                        );
                        let clear_w = if is_en() { 94. } else { 78. };
                        let clear_r = Rect::from_min_size(
                            pos2(foot_r.right() - clear_w, foot_r.top()),
                            vec2(clear_w, 24.),
                        );
                        if p.button(ui, clear_r, "清空已完成", false, 5, true).clicked() {
                            command = Some(PopoverCommand::ClearFinished);
                        }
                    }
                });
            });

        // Close on Escape or outside click (excluding the anchor button itself, which toggles).
        let clicked_outside = ctx.input(|i| {
            i.pointer.primary_pressed()
                && i.pointer.interact_pos().is_some_and(|pt| {
                    !area_resp.response.rect.contains(pt) && !anchor.contains(pt)
                })
        });
        let esc = !crate::widgets::editing_text(ctx)
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Escape));
        if close || clicked_outside || esc {
            self.workspace.tasks.close();
        }
        if running_count > 0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }

        if let Some(cmd) = command {
            match cmd {
                PopoverCommand::CancelExport => self.export.cancel_active(),
                PopoverCommand::OpenExport => {
                    self.workspace.tasks.close();
                    self.export.open = true;
                }
                PopoverCommand::RetryExport => {
                    if let Err(e) = self.export.retry_failed_now(ctx) {
                        self.error = Some(format!("{} · {e:#}", tr("重试导出失败")));
                    }
                }
                PopoverCommand::CancelPrepare => self.workspace.preparation.cancel(),
                PopoverCommand::RetryPrepare => self.prepare_project(ctx),
                PopoverCommand::UndoSync => self.undo_last_batch_sync(),
                PopoverCommand::OpenDir(dir) => {
                    if let Err(e) = crate::export::open_folder_path(&dir) {
                        self.error = Some(format!("{} · {e}", tr("无法打开输出目录")));
                    }
                }
                PopoverCommand::ClearFinished => self.workspace.tasks.clear_finished(),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_running_row(
    ui: &mut Ui,
    p: Palette,
    title: &str,
    subtitle: &str,
    progress: Option<f32>,
    cancel_label: &str,
    can_cancel: bool,
    secondary_label: Option<&str>,
) -> (bool, bool) {
    let mut cancel_clicked = false;
    let mut secondary_clicked = false;
    let w = ui.available_width();
    let h = 60.;
    let (rect, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    ui.painter()
        .rect(rect, 7, p.inset, (1., p.accent.gamma_multiply(0.45)), StrokeKind::Inside);
    icons::paint(
        ui.painter(),
        Rect::from_min_size(pos2(rect.left() + 10., rect.top() + 10.), vec2(14., 14.)),
        "loader",
        p.accent,
    );
    let mut right_x = rect.right() - 8.;
    if !cancel_label.is_empty() {
        let cw = if is_en() { 64. } else { 48. };
        let cr = Rect::from_min_size(pos2(right_x - cw, rect.top() + 7.), vec2(cw, 20.));
        if p.button(ui, cr, cancel_label, false, 4, can_cancel).clicked() && can_cancel {
            cancel_clicked = true;
        }
        right_x -= cw + 4.;
    }
    if let Some(sec) = secondary_label {
        let sw = if is_en() { 54. } else { 44. };
        let sr = Rect::from_min_size(pos2(right_x - sw, rect.top() + 7.), vec2(sw, 20.));
        if p.button(ui, sr, sec, false, 4, true).clicked() {
            secondary_clicked = true;
        }
        right_x -= sw + 4.;
    }
    truncate(
        ui,
        Rect::from_min_max(
            pos2(rect.left() + 30., rect.top() + 8.),
            pos2(right_x - 4., rect.top() + 26.),
        ),
        title,
        FontId::proportional(12.5),
        p.text,
    );
    truncate(
        ui,
        Rect::from_min_max(
            pos2(rect.left() + 30., rect.top() + 26.),
            pos2(rect.right() - 10., rect.top() + 42.),
        ),
        subtitle,
        FontId::proportional(11.),
        p.subtle,
    );
    let bar = Rect::from_min_max(
        pos2(rect.left() + 10., rect.bottom() - 11.),
        pos2(rect.right() - 10., rect.bottom() - 6.),
    );
    ui.painter().rect_filled(bar, 2.5, p.raised);
    if let Some(frac) = progress {
        let fill_w = (bar.width() * frac.clamp(0.04, 1.)).min(bar.width());
        ui.painter().rect_filled(
            Rect::from_min_size(bar.min, vec2(fill_w, bar.height())),
            2.5,
            p.accent,
        );
    } else {
        let t = (ui.input(|i| i.time) as f32 * 0.9).fract();
        let seg = bar.width() * 0.35;
        let x0 = bar.left() + (bar.width() - seg) * t;
        ui.painter().rect_filled(
            Rect::from_min_size(pos2(x0, bar.top()), vec2(seg, bar.height())),
            2.5,
            p.accent,
        );
    }
    (cancel_clicked, secondary_clicked)
}

fn render_history_row(
    ui: &mut Ui,
    p: Palette,
    entry: &TaskEntry,
    active_undo_id: Option<u64>,
) -> Option<PopoverCommand> {
    let mut cmd = None;
    let w = ui.available_width();
    let has_action = match &entry.action {
        TaskAction::UndoSync(id) => active_undo_id == Some(*id),
        TaskAction::OpenDirs(dirs) => !dirs.is_empty(),
        TaskAction::RetryExport | TaskAction::RetryPrepare => true,
        TaskAction::None => false,
    };
    let h = if has_action { 54. } else { 48. };
    let (rect, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    ui.painter()
        .rect(rect, 7, p.inset, (1., p.line), StrokeKind::Inside);

    let (glyph, tint) = match entry.status {
        TaskStatus::Done => ("check", p.success),
        TaskStatus::Warning => ("circle-alert", p.warning),
        TaskStatus::Error => ("circle-alert", p.danger),
        TaskStatus::Undone => ("undo-2", p.subtle),
    };
    icons::paint(
        ui.painter(),
        Rect::from_min_size(pos2(rect.left() + 10., rect.top() + 10.), vec2(14., 14.)),
        glyph,
        tint,
    );

    let age = format_age(entry.finished_at);
    let age_g = ui
        .painter()
        .layout_no_wrap(age, FontId::proportional(10.5), p.muted);
    let age_pos = pos2(rect.right() - 10. - age_g.size().x, rect.top() + 10.);
    ui.painter().galley(age_pos, age_g, p.muted);

    truncate(
        ui,
        Rect::from_min_max(
            pos2(rect.left() + 30., rect.top() + 8.),
            pos2((age_pos.x - 6.).max(rect.left() + 40.), rect.top() + 25.),
        ),
        &entry.title,
        FontId::proportional(12.5),
        p.text,
    );

    let mut detail_right = rect.right() - 10.;
    if has_action {
        match &entry.action {
            TaskAction::UndoSync(_) => {
                let bw = if is_en() { 74. } else { 64. };
                let br = Rect::from_min_size(
                    pos2(rect.right() - 8. - bw, rect.bottom() - 26.),
                    vec2(bw, 20.),
                );
                if p.button(ui, br, "撤销同步", false, 4, true).clicked() {
                    cmd = Some(PopoverCommand::UndoSync);
                }
                detail_right = br.left() - 6.;
            }
            TaskAction::OpenDirs(dirs) => {
                if let Some(first) = dirs.first() {
                    let bw = if is_en() { 84. } else { 68. };
                    let br = Rect::from_min_size(
                        pos2(rect.right() - 8. - bw, rect.bottom() - 26.),
                        vec2(bw, 20.),
                    );
                    if p.button(ui, br, "打开文件夹", false, 4, true)
                        .on_hover_text(first.display().to_string())
                        .clicked()
                    {
                        cmd = Some(PopoverCommand::OpenDir(first.clone()));
                    }
                    detail_right = br.left() - 6.;
                }
            }
            TaskAction::RetryExport => {
                let bw = if is_en() { 82. } else { 60. };
                let br = Rect::from_min_size(
                    pos2(rect.right() - 8. - bw, rect.bottom() - 26.),
                    vec2(bw, 20.),
                );
                if p.button(ui, br, "重试失败", true, 4, true).clicked() {
                    cmd = Some(PopoverCommand::RetryExport);
                }
                detail_right = br.left() - 6.;
            }
            TaskAction::RetryPrepare => {
                let bw = 48.;
                let br = Rect::from_min_size(
                    pos2(rect.right() - 8. - bw, rect.bottom() - 26.),
                    vec2(bw, 20.),
                );
                if p.button(ui, br, "重试", false, 4, true).clicked() {
                    cmd = Some(PopoverCommand::RetryPrepare);
                }
                detail_right = br.left() - 6.;
            }
            TaskAction::None => (),
        }
    }

    let detail_rect = Rect::from_min_max(
        pos2(rect.left() + 30., rect.top() + 26.),
        pos2(detail_right.max(rect.left() + 40.), rect.bottom() - 6.),
    );
    truncate(
        ui,
        detail_rect,
        &entry.detail,
        FontId::proportional(11.),
        p.subtle,
    );
    ui.interact(
        detail_rect,
        ui.id().with(("task-detail", entry.id)),
        Sense::hover(),
    )
    .on_hover_text(&entry.detail);
    cmd
}
