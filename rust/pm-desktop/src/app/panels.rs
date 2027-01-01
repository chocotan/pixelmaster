use crate::shortcuts::CommandId as Cmd;
use super::{workspace::InspectorTab, *};
use crate::{
    adjust, beauty,
    i18n::{is_en, tr, tr_str},
    layout::{INSET, INSPECTOR, INSPECTOR_CONTENT, PANEL_FOOTER},
    library::widgets::Palette,
    masks::PanelAction,
    style,
    widgets::{at, line, Btn, Look},
};
use egui::{vec2, Align2, FontId, Rect, Ui};

impl Desktop {
    pub(super) fn inspector(&mut self, ctx: &egui::Context) {
        self.inspector_rail(ctx);
        if self.workspace.folded {
            self.folded_local_mask_shortcuts(ctx);
            return;
        }
        let p = Palette::get(ctx);
        egui::SidePanel::right("inspector")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_width(INSPECTOR)
            .resizable(false)
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(ui, r.left_top(), r.left_bottom());
                if !self.editor.activity.is_adjust() {
                    if !self.tool_panel_enabled() {
                        ui.disable();
                    }
                    self.tool_shortcuts(ui);
                    if let Some(tool) = self.editor.activity.manual() {
                        self.manual_panel(ui, tool);
                    } else if self.editor.activity.is_composing() {
                        self.composition_panel(ui);
                    } else if self.editor.activity.is_ai_removing() {
                        self.ai_remove_panel(ui);
                    }
                    if self.editor.activity.is_adjust() {
                        ctx.request_repaint();
                    }
                    return;
                }
                let tab = self.workspace.inspector;
                let force_flush = self.dialog_open()
                    || !self.editor.activity.is_adjust()
                    || matches!(tab, InspectorTab::History | InspectorTab::Presets);
                let active_path = self.photo().map(|p| p.path.clone());
                adjust::flush_orphaned_bypass(
                    ctx,
                    self.doc.as_mut().map(|d| d.project.photos.as_mut_slice()),
                    active_path.as_deref(),
                    force_flush,
                    &mut self.editor.edit,
                );
                if matches!(tab, InspectorTab::History | InspectorTab::Presets) {
                    self.editor.select_adjustment(Adjustment::Global, ctx);
                }
                let head = match tab {
                    InspectorTab::Adjust if self.editor.adjustment == Adjustment::Local => {
                        "蒙版与局部调色"
                    }
                    InspectorTab::Adjust => "图像调整",
                    InspectorTab::Beauty => "人像美颜",
                    InspectorTab::History => "历史记录",
                    InspectorTab::Presets => "预设",
                };
                ui.painter().text(
                    r.min + vec2(INSET, 24.),
                    Align2::LEFT_CENTER,
                    tr(head),
                    style::medium_font(ui.ctx(), 14.5),
                    p.text,
                );
                let photo_count = self
                    .doc
                    .as_ref()
                    .map_or(0, |doc| doc.project.photos.len());
                if tab != InspectorTab::History && self.editor.history_hover.take().is_some() {
                    self.editor.edit += 1;
                    self.editor.changed_at = Some(Instant::now());
                    self.workspace.hover_preview_active = false;
                }
                if tab == InspectorTab::History {
                    let prev_hover_key = self.editor.history_hover.as_ref().map(|(id, _)| *id);
                    let mut snap_name = std::mem::take(&mut self.editor.history_snapshot_name);
                    let ui_res = history(ui, r, self.photo().unwrap(), p, &mut snap_name);
                    self.editor.history_snapshot_name = snap_name;
                    let next_hover_key = ui_res.hover.as_ref().map(|(id, _)| *id);
                    if next_hover_key != prev_hover_key {
                        self.editor.history_hover = ui_res.hover;
                        self.workspace.hover_preview_active = self.editor.history_hover.is_some();
                        self.editor.edit += 1;
                        self.editor.changed_at = Some(Instant::now());
                        ctx.request_repaint();
                    }
                    if let Some(name) = ui_res.save_snapshot {
                        self.commit(None);
                        if let Some(photo) = self
                            .doc
                            .as_mut()
                            .and_then(|d| d.project.photos.get_mut(self.editor.index))
                        {
                            let snap = photo.editor_snapshot();
                            photo.history.save_named_snapshot(name, snap);
                            self.modified += 1;
                            self.notify(tr("已保存命名快照"));
                        }
                    } else if let Some(id) = ui_res.delete_snapshot {
                        if let Some(photo) = self
                            .doc
                            .as_mut()
                            .and_then(|d| d.project.photos.get_mut(self.editor.index))
                        {
                            if photo.history.delete_named_snapshot(id) {
                                self.modified += 1;
                            }
                        }
                    } else if let Some(id) = ui_res.apply_snapshot {
                        self.commit(None);
                        self.editor.history_hover = None;
                        self.workspace.hover_preview_active = false;
                        if let Some(photo) = self
                            .doc
                            .as_mut()
                            .and_then(|d| d.project.photos.get_mut(self.editor.index))
                        {
                            let before = photo.editor_snapshot();
                            if let Some(after) = photo.history.apply_named_snapshot(id) {
                                let label = photo
                                    .history
                                    .named_snapshots()
                                    .iter()
                                    .find(|s| s.id == id)
                                    .map(|s| format!("应用快照：{}", s.name));
                                photo.restore_snapshot(&after);
                                self.editor.masks.restore_edit_state(photo);
                                let _ = photo.history.record(before, after.clone(), label.as_deref());
                                self.editor.committed = Some(after);
                                self.editor.edit += 1;
                                self.editor.restore_tools = true;
                                self.editor.sync_tools = true;
                                self.modified += 1;
                                self.notify(tr("已应用命名快照"));
                            }
                        }
                    } else if let Some(action) = ui_res.action {
                        self.workspace.hover_preview_active = false;
                        self.history(action);
                    }
                    return;
                }
                if tab == InspectorTab::Presets {
                    self.preset_panel(ui, p);
                    return;
                }
                let reset_rect = at(r, r.width() - INSET - 28., 10., 28., 28.);
                let is_local = tab == InspectorTab::Adjust && self.editor.adjustment == Adjustment::Local;
                if tab == InspectorTab::Adjust && self.editor.adjustment == Adjustment::Global {
                    let modified = self
                        .photo()
                        .is_some_and(|photo| adjust::is_modified(photo, self.editor.info.as_ref()));
                    let enabled = self.editor.info.is_some() && modified;
                    if Btn::icon("rotate-ccw", "重置全局调整")
                        .hint(if modified {
                            "重置全局调整"
                        } else {
                            "暂无已修改的全局调整"
                        })
                        .show(
                            ui,
                            reset_rect,
                            if enabled { Look::Flat } else { Look::FlatOff },
                        )
                        .clicked()
                    {
                        self.reset_global();
                    }
                } else if is_local {
                    let count = self.photo().map_or(0, Masks::layer_count);
                    let layers_rect = at(r, reset_rect.left() - r.left() - 34., 10., 28., 28.);
                    let layers_open = self.editor.masks.layers_open();
                    let layers_clicked = Btn::icon("layers", "蒙版列表")
                        .show(
                            ui,
                            layers_rect,
                            if layers_open {
                                Look::Active
                            } else {
                                Look::Flat
                            },
                        )
                        .clicked();
                    if count > 0 {
                        let text = ui.painter().layout_no_wrap(
                            count.to_string(),
                            FontId::proportional(9.),
                            p.on_accent,
                        );
                        let center = layers_rect.right_top() + vec2(-2., 2.);
                        let badge = Rect::from_center_size(
                            center,
                            vec2((text.size().x + 4.).max(14.), 14.),
                        );
                        ui.painter().rect_filled(badge, 7, p.accent);
                        ui.painter()
                            .galley(center - text.size() * 0.5, text, p.on_accent);
                    }
                    if layers_clicked && !self.editor.tool_pending {
                        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
                        self.editor.masks.toggle_layers(photo);
                    }

                    let modified = count > 0;
                    let enabled = self.editor.info.is_some() && modified && !self.editor.tool_pending;
                    if Btn::icon("rotate-ccw", "重置全部局部蒙版")
                        .hint(if modified {
                            "重置全部局部蒙版"
                        } else {
                            "暂无局部蒙版或局部调整"
                        })
                        .show(
                            ui,
                            reset_rect,
                            if enabled { Look::Flat } else { Look::FlatOff },
                        )
                    .clicked()
                        && enabled
                    {
                        self.reset_local_masks();
                    }
                } else if tab == InspectorTab::Beauty {
                    let modified = self
                        .photo()
                        .is_some_and(|photo| beauty::Panel::is_modified(&photo.params));
                    let enabled = self.editor.info.is_some() && modified && !self.editor.tool_pending;
                    if Btn::icon("rotate-ccw", "重置人像美颜")
                        .hint(if modified {
                            "重置全部人像美颜"
                        } else {
                            "暂无已修改的人像美颜"
                        })
                        .show(
                            ui,
                            reset_rect,
                            if enabled { Look::Flat } else { Look::FlatOff },
                        )
                        .clicked()
                    {
                        self.reset_beauty();
                    }
                }
                let e = &mut self.editor;
                let photo = &mut self.doc.as_mut().unwrap().project.photos[e.index];
                let show_beauty = tab == InspectorTab::Beauty;
                // Histogram ONLY in Adjust (Global/Local); Beauty tab is 100% histogram-free!
                summary(
                    ui,
                    r,
                    e,
                    p,
                    show_beauty || tab == InspectorTab::Adjust,
                    is_local,
                    !show_beauty,
                );
                // Clean bottom hairline below the 44 px inspector header.
                line(ui, r.min + vec2(0., 44.), r.min + vec2(r.width(), 44.));
                let mut beauty_toolbar_changed = false;
                let content_top = if show_beauty {
                    if e.beauty.is_none() || e.adjustment == Adjustment::Local {
                        e.masks.hide_local_controls();
                        e.adjustment = Adjustment::Global;
                        e.picking_color = false;
                        e.color_sample = None;
                    }
                    let panel = e
                        .beauty
                        .get_or_insert_with(|| beauty::Panel::new(&self.worker));
                    let banner_shown = panel.status(
                        ui,
                        at(r, INSET, 50., INSPECTOR_CONTENT, 38.),
                        &mut e.masks,
                        e.info.is_some(),
                        e.failed.is_some(),
                        &self.worker,
                    );
                    let toolbar_y = if banner_shown { 94. } else { 50. };
                    let tb_max_h = (r.height() - PANEL_FOOTER - toolbar_y - 24.).max(140.);
                    let tb_rect = at(r, INSET, toolbar_y, INSPECTOR_CONTENT, tb_max_h);
                    let mut tb_ui = ui.new_child(egui::UiBuilder::new().max_rect(tb_rect));
                    tb_ui.set_clip_rect(
                        at(r, 0., toolbar_y - 2., r.width(), tb_max_h + 4.)
                            .intersect(ui.clip_rect()),
                    );
                    if let Some(label) = panel.sticky_toolbar(&mut tb_ui, photo, e.tool_pending) {
                        e.beauty_edit = Some(label);
                        e.changed_at = Some(Instant::now());
                        e.edit += 1;
                        e.gesture = true;
                        beauty_toolbar_changed = true;
                        ctx.request_repaint();
                    }
                    let bottom = (tb_ui.min_rect().bottom() - r.top())
                        .ceil()
                        .max(toolbar_y + 68.);
                    line(
                        ui,
                        r.min + vec2(0., bottom - 0.5),
                        r.min + vec2(r.width(), bottom - 0.5),
                    );
                    bottom
                } else {
                    138.
                };
                let (changed, mask_label) =
                    adjustments(ui, r, e, photo, show_beauty, content_top, &self.worker);
                let changed = changed || beauty_toolbar_changed;
                let tool_pending = self.editor.tool_pending;
                let has_info = self.editor.info.is_some();
                let has_copied = self.workspace.copied.is_some();
                if changed {
                    self.error = None;
                    if let Some(label) = mask_label.filter(|_| !ctx.input(|i| i.pointer.any_down()))
                    {
                        self.workspace.deferred_commit_at = None;
                        self.commit(Some(label));
                    }
                }
                match footer(ui, r, has_info, tool_pending, has_copied, photo_count > 1) {
                    Some(FooterAction::Copy) => self.copy_settings(),
                    Some(FooterAction::Paste) => self.paste_settings(),
                    Some(FooterAction::Sync) => self.workspace.open_sync(),
                    None => {}
                }
            });
    }

    fn reset_local_masks(&mut self) {
        if self.editor.is_modal_busy()
            || self.photo().is_none()
            || self.editor.activity.is_composing()
        {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
        if !self.editor.masks.reset_local_all(photo) {
            return;
        }
        let _ = self.editor.masks.take_last_edit_label();
        self.editor.changed_at = Some(Instant::now());
        self.editor.edit += 1;
        self.editor.gesture = true;
        self.editor.failed = None;
        self.commit(Some("重置全部局部蒙版"));
        if self.error.is_none() {
            self.notify(Cmd::Undo.hint(tr("已重置局部蒙版")));
        }
    }

    fn folded_local_mask_shortcuts(&mut self, ctx: &egui::Context) {
        if self.workspace.gallery
            || self.dialog_open()
            || self.workspace.inspector != InspectorTab::Adjust
            || self.editor.adjustment != Adjustment::Local
            || !matches!(self.editor.activity, Activity::Adjust)
            || self.editor.before
            || self.editor.canvas.original
            || self.editor.canvas.split
            || self.editor.masks.dragging()
            || self.editor.tool_pending
            || self.editor.is_modal_busy()
        {
            return;
        }
        self.commit(None);
        let index = self.editor.index;
        let Some(photo) = self
            .doc
            .as_mut()
            .and_then(|doc| doc.project.photos.get_mut(index))
        else {
            return;
        };
        if let Some(label) = self.editor.masks.handle_shortcuts(ctx, photo) {
            self.editor.changed_at = Some(Instant::now());
            self.editor.edit += 1;
            self.editor.gesture = true;
            self.editor.failed = None;
            self.error = None;
            self.workspace.deferred_commit_at = None;
            self.commit(Some(label));
            ctx.request_repaint();
        }
    }
}

impl PhotoSession {
    pub(super) fn close_beauty(&mut self, ctx: &egui::Context) {
        if self.beauty.take().is_some() {
            self.leave_portrait(ctx);
        }
    }

    pub(super) fn select_adjustment(&mut self, mode: Adjustment, ctx: &egui::Context) {
        if self.adjustment == mode {
            return;
        }
        if mode == Adjustment::Local {
            self.local_opened = Some(Instant::now());
            self.local_first_frame = true;
            render::mask_timing(self.source, "enter");
        } else {
            self.leave_portrait(ctx);
        }
        self.adjustment = mode;
    }
}

#[derive(Default)]
struct HistoryUiResult {
    action: Option<HistoryAction>,
    hover: Option<(u64, std::sync::Arc<pm_engine::project::history::EditorSnapshot>)>,
    save_snapshot: Option<String>,
    apply_snapshot: Option<u64>,
    delete_snapshot: Option<u64>,
}

fn history(
    ui: &mut Ui,
    r: Rect,
    photo: &PhotoEntry,
    p: Palette,
    snapshot_name: &mut String,
) -> HistoryUiResult {
    let mut out = HistoryUiResult::default();
    let steps = photo.history.steps();
    let cursor = photo.history.cursor();
    let total = steps.len();
    if total > 0 {
        let count_rect = at(r, r.width() - INSET - 126., 14., 56., 30.);
        ui.painter().text(
            count_rect.right_center(),
            Align2::RIGHT_CENTER,
            format!("{}/{}", cursor + 1, total),
            FontId::monospace(11.),
            p.subtle,
        );
    }
    if total > 1
        && Btn::new("清空")
            .leading("trash-2")
            .hint("清空历史记录（保留当前画面状态）")
            .show(
                ui,
                at(r, r.width() - INSET - 64., 14., 64., 30.),
                Look::Flat,
            )
        .clicked()
    {
        out.action = Some(HistoryAction::Clear);
        return out;
    }

    // Named Snapshots save bar (#26)
    let snap_bar = at(r, INSET, 50., INSPECTOR_CONTENT, 28.);
    let mut bar_ui = ui.new_child(egui::UiBuilder::new().max_rect(snap_bar));
    bar_ui.horizontal(|ui| {
        let btn_w = if is_en() { 82. } else { 72. };
        let edit_w = (snap_bar.width() - btn_w - 8.).max(80.);
        let edit_resp = ui.add_sized(
            [edit_w, 24.],
            egui::TextEdit::singleline(snapshot_name).hint_text(tr("快照名称…")),
        );
        let save_clicked = ui
            .add_sized([btn_w, 24.], egui::Button::new(tr("保存快照")))
            .clicked()
            || (edit_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
        if save_clicked {
            out.save_snapshot = Some(std::mem::take(snapshot_name));
        }
    });

    let mut history = ui.new_child(egui::UiBuilder::new().max_rect(at(
        r,
        INSET,
        84.,
        INSPECTOR_CONTENT,
        (r.height() - 92.).max(80.),
    )));
    egui::ScrollArea::vertical().show(&mut history, |ui| {
        let named = photo.history.named_snapshots();
        if !named.is_empty() {
            ui.label(egui::RichText::new(tr("命名快照")).size(11.5).color(p.subtle));
            ui.spacing_mut().item_spacing.y = 2.;
            for snap in named.iter().rev() {
                let row_w = ui.available_width();
                let (row_rect, row_resp) =
                    ui.allocate_exact_size(vec2(row_w, 26.), egui::Sense::click());
                let del_r = Rect::from_min_size(
                    egui::pos2(row_rect.right() - 24., row_rect.top() + 3.),
                    vec2(20., 20.),
                );
                let del_resp = ui.interact(
                    del_r,
                    ui.id().with(("del-snap", snap.id)),
                    egui::Sense::click(),
                );
                if row_resp.hovered() || del_resp.hovered() {
                    ui.painter().rect_filled(row_rect, 5, p.hover);
                }
                if row_resp.hovered() {
                    out.hover = Some((u64::MAX - snap.id, snap.snapshot.clone()));
                }
                crate::icons::paint(
                    ui.painter(),
                    at(row_rect, 8., 6., 13., 13.),
                    "star",
                    p.gold,
                );
                crate::library::widgets::truncate(
                    ui,
                    row_rect.with_min_x(row_rect.left() + 26.).with_max_x(del_r.left() - 4.),
                    &snap.name,
                    FontId::proportional(12.5),
                    p.text,
                );
                crate::icons::paint(
                    ui.painter(),
                    del_r.shrink(4.),
                    "x",
                    if del_resp.hovered() { p.danger } else { p.subtle },
                );
                if del_resp.clicked() {
                    out.delete_snapshot = Some(snap.id);
                } else if row_resp.clicked() {
                    out.apply_snapshot = Some(snap.id);
                }
            }
            ui.add_space(6.);
            ui.separator();
            ui.add_space(4.);
        }

        if steps.is_empty() {
            ui.weak(tr("暂无编辑记录"));
            return;
        }
        ui.spacing_mut().item_spacing.y = 2.;
        for (i, step) in steps.iter().enumerate().rev() {
            let current = i == cursor;
            let future = i > cursor;
            let (row_rect, resp) = ui.allocate_exact_size(
                vec2(ui.available_width(), 28.),
                egui::Sense::click(),
            );
            resp.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::WidgetType::Button,
                    true,
                    current,
                    format!("{i:02} {}", tr_str(&step.label)),
                )
            });
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            if current {
                ui.painter().rect_filled(row_rect, 5, p.selected);
                ui.painter().rect_filled(
                    Rect::from_center_size(row_rect.left_center() + vec2(2., 0.), vec2(3., 16.)),
                    2,
                    p.accent,
                );
            } else if resp.hovered() {
                ui.painter().rect_filled(row_rect, 5, p.hover);
                out.hover = Some((i as u64, step.snapshot.clone()));
            }
            let num_color = if current {
                p.accent
            } else if future {
                p.muted.gamma_multiply(0.5)
            } else {
                p.subtle
            };
            let label_color = if current {
                p.accent
            } else if future {
                p.muted.gamma_multiply(0.55)
            } else {
                p.text
            };
            ui.painter().text(
                row_rect.left_center() + vec2(10., 0.),
                Align2::LEFT_CENTER,
                format!("{i:02}"),
                FontId::monospace(11.),
                num_color,
            );
            crate::library::widgets::truncate(
                ui,
                row_rect.with_min_x(row_rect.left() + 34.).with_max_x(row_rect.right() - 8.),
                tr_str(&step.label).as_ref(),
                FontId::proportional(13.),
                label_color,
            );
            if resp.clicked() && !current {
                out.action = Some(HistoryAction::Jump(i));
            }
        }
    });
    out
}

fn summary(
    ui: &mut Ui,
    r: Rect,
    e: &mut PhotoSession,
    p: Palette,
    has_reset: bool,
    has_layers_btn: bool,
    show_histogram: bool,
) {
    let elapsed = e.requested.as_ref().map(|task| task.elapsed());
    let show_processing = e.ai_preview_pending()
        || (e.adjustment != Adjustment::Local
            && elapsed.is_some_and(|age| age >= Duration::from_millis(180)));
    let right_margin = if has_layers_btn {
        68.
    } else if has_reset {
        34.
    } else {
        0.
    };
    let status_w = 96.;
    let status_rect = at(r, r.width() - INSET - right_margin - status_w, 10., status_w, 28.);
    if e.failed.is_some() {
        ui.painter().text(
            status_rect.right_center(),
            Align2::RIGHT_CENTER,
            tr("预览失败"),
            FontId::proportional(12.),
            p.danger,
        );
    } else if show_processing {
        let elapsed_s = elapsed.map_or(0.0, |age| age.as_secs_f64());
        let label = if e.ai_preview_pending() {
            if is_en() {
                format!("AI {elapsed_s:.1}s")
            } else {
                format!("AI 分析 {elapsed_s:.1}s")
            }
        } else if is_en() {
            format!("Busy {elapsed_s:.1}s")
        } else {
            format!("处理中 {elapsed_s:.1}s")
        };
        let galley = ui
            .painter()
            .layout_no_wrap(label, FontId::monospace(11.5), p.subtle);
        let text_left = status_rect.right() - galley.size().x;
        let spinner_cx = (text_left - 11.).max(status_rect.left() + 7.);
        egui::Spinner::new().size(11.).paint_at(
            ui,
            Rect::from_center_size(egui::pos2(spinner_cx, status_rect.center().y), vec2(12., 12.)),
        );
        ui.painter().galley(
            egui::pos2(text_left, status_rect.center().y - galley.size().y * 0.5),
            galley,
            p.subtle,
        );
        ui.ctx().request_repaint_after(Duration::from_millis(100));
    }
    if show_histogram {
        e.canvas
            .histogram
            .show(ui, at(r, INSET, 46., INSPECTOR_CONTENT, 86.), p, e.source, e.edit);
    }
}

fn adjustments(
    ui: &mut Ui,
    r: Rect,
    e: &mut PhotoSession,
    photo: &mut PhotoEntry,
    show_beauty: bool,
    content_top: f32,
    worker: &crate::render::Worker,
) -> (bool, Option<&'static str>) {
    let ctx = ui.ctx().clone();
    let mut changed_photo = false;
    let mut mask_label = None;
    let y = r.height() - PANEL_FOOTER;
    line(ui, r.min + vec2(0., y), r.min + vec2(r.width(), y));
    let scroll_top = if show_beauty {
        content_top + 1.
    } else {
        content_top
    };
    let mut area = ui.new_child(egui::UiBuilder::new().max_rect(at(
        r,
        INSET,
        scroll_top,
        r.width() - INSET - 1.,
        (y - scroll_top - 1.).max(1.),
    )));
    // Strictly clip scrolled content below the sticky header/toolbar while allowing slider halos
    // to extend into the left panel gutter.
    area.set_clip_rect(
        area.max_rect()
            .with_min_x(r.left() + 1.)
            .intersect(ui.clip_rect()),
    );
    if e.info.is_some() || show_beauty {
        let local = e.adjustment == Adjustment::Local;
        let histogram = e.canvas.histogram.bins(e.source, e.edit);
        let change_start = Instant::now();
        let action = egui::ScrollArea::vertical()
            .id_salt(("adjust", show_beauty, local, local && e.masks.layers_open()))
            .auto_shrink([false, false])
            .show(&mut area, |ui| {
                ui.set_width(INSPECTOR_CONTENT);
                if let Some(panel) = e.beauty.as_mut().filter(|_| show_beauty) {
                    if let Some(label) = panel.controls(ui, photo, e.tool_pending) {
                        e.beauty_edit = Some(label);
                        return PanelAction::Changed;
                    }
                } else if local {
                    ui.add_space(2.);
                    return e.masks.panel(ui, photo, worker, histogram);
                } else if let Some(info) = &e.info {
                    if adjust::panel_with_histogram(ui, photo, info, &mut e.picking_color, histogram) {
                        return PanelAction::Changed;
                    }
                }
                PanelAction::None
            })
            .inner;
        let bypass_delta = adjust::take_bypass_preview_delta(&ctx);
        if matches!(action, PanelAction::Global) {
            e.select_adjustment(Adjustment::Global, &ctx);
            ctx.request_repaint();
        } else if matches!(action, PanelAction::Changed) {
            if local {
                mask_label = e.masks.take_last_edit_label();
            }
            let marker = ctx.data_mut(|d| d.get_temp::<Instant>(egui::Id::new("parameter-change")));
            e.changed_at = Some(
                marker
                    .filter(|t| *t >= change_start)
                    .unwrap_or(change_start),
            );
            e.edit += 1;
            e.gesture = true;
            changed_photo = true;
            ctx.request_repaint();
        } else if bypass_delta {
            e.edit += 1;
            ctx.request_repaint();
        }
    } else if e.failed.is_some() {
        area.label(tr("预览失败，请重试或切换照片。"));
    }
    (changed_photo, mask_label)
}

enum FooterAction {
    Copy,
    Paste,
    Sync,
}

pub(super) fn footer_buttons(r: Rect) -> [Rect; 3] {
    let h = 30.;
    let y = r.height() - (PANEL_FOOTER + h) / 2.;
    let gap = 8.;
    let w = (INSPECTOR_CONTENT - 2. * gap) / 3.;
    [
        at(r, INSET, y, w, h),
        at(r, INSET + w + gap, y, w, h),
        at(r, INSET + (w + gap) * 2., y, w, h),
    ]
}

fn footer(
    ui: &mut Ui,
    r: Rect,
    enabled: bool,
    busy: bool,
    has_copied: bool,
    multi_photo: bool,
) -> Option<FooterAction> {
    let [copy_r, paste_r, sync_r] = footer_buttons(r);
    let en = is_en();
    let copy_enabled = enabled && !busy;
    let copy_look = if copy_enabled { Look::Box } else { Look::Off };
    if Btn::new(if en { "Copy" } else { "复制" })
        .leading("copy")
        .hint(&Cmd::CopySettings.hint_if(tr("复制参数"), copy_enabled))
        .show(ui, copy_r, copy_look)
    .clicked()
        && copy_enabled
    {
        return Some(FooterAction::Copy);
    }

    let paste_enabled = enabled && !busy && has_copied;
    let paste_look = if paste_enabled { Look::Box } else { Look::Off };
    if Btn::new(if en { "Paste" } else { "粘贴" })
        .leading("check")
        .hint(&if has_copied {
            Cmd::PasteSettings.hint_if(tr("粘贴参数"), paste_enabled)
        } else {
            Cmd::CopySettings.hint_if(tr("剪贴板暂无参数"), copy_enabled)
        })
        .show(ui, paste_r, paste_look)
    .clicked()
        && paste_enabled
    {
        return Some(FooterAction::Paste);
    }

    let sync_enabled = enabled && !busy && multi_photo;
    let sync_look = if sync_enabled { Look::Box } else { Look::Off };
    if Btn::new(if en { "Sync…" } else { "同步…" })
        .leading("copy-check")
        .hint(&if multi_photo {
            Cmd::SyncSettings.hint_if(tr("同步设置"), sync_enabled)
        } else {
            tr("项目中至少需要 2 张照片才能同步设置").to_owned()
        })
        .show(ui, sync_r, sync_look)
    .clicked()
        && sync_enabled
    {
        return Some(FooterAction::Sync);
    }
    None
}
