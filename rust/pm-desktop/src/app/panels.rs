use super::{workspace::InspectorTab, *};
use crate::{
    adjust, beauty,
    i18n::{is_en, tr, tr_str},
    layout::{INSET, INSPECTOR, INSPECTOR_CONTENT, PANEL_FOOTER},
    library::widgets::Palette,
    masks::PanelAction,
    widgets::{at, button, line, Look},
};
use egui::{vec2, Align2, FontId, Rect, StrokeKind, Ui};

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
                    FontId::proportional(15.),
                    p.text,
                );
                let photo_count = self
                    .doc
                    .as_ref()
                    .map_or(0, |doc| doc.project.photos.len());
                if tab == InspectorTab::History {
                    if let Some(action) = history(ui, r, self.photo().unwrap(), p) {
                        self.history(action);
                    }
                    return;
                }
                if tab == InspectorTab::Presets {
                    self.preset_panel(ui, p);
                    footer(
                        ui,
                        r,
                        &mut self.workspace,
                        self.editor.info.is_some(),
                        self.editor.tool_pending,
                        photo_count > 1,
                    );
                    return;
                }
                let reset_rect = at(r, r.width() - INSET - 28., 10., 28., 28.);
                if tab == InspectorTab::Adjust && self.editor.adjustment == Adjustment::Global {
                    let modified = self
                        .photo()
                        .is_some_and(|photo| adjust::is_modified(photo, self.editor.info.as_ref()));
                    let enabled = self.editor.info.is_some() && modified;
                    if button(
                        ui,
                        reset_rect,
                        "rotate-ccw",
                        "",
                        if modified {
                            "重置全局调整（Ctrl+Z 可撤销）"
                        } else {
                            "暂无已修改的全局调整"
                        },
                        if enabled { Look::Flat } else { Look::FlatOff },
                    )
                    .clicked()
                    {
                        self.reset_global();
                    }
                } else if tab == InspectorTab::Adjust && self.editor.adjustment == Adjustment::Local {
                    let modified = self
                        .photo()
                        .is_some_and(|photo| Masks::layer_count(photo) > 0);
                    let enabled = self.editor.info.is_some() && modified && !self.editor.tool_pending;
                    if button(
                        ui,
                        reset_rect,
                        "rotate-ccw",
                        "",
                        if modified {
                            "重置全部局部蒙版（Ctrl+Z 可撤销）"
                        } else {
                            "暂无局部蒙版或局部调整"
                        },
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
                    if button(
                        ui,
                        reset_rect,
                        "rotate-ccw",
                        "",
                        if modified {
                            "重置全部人像美颜（Ctrl+Z 可撤销）"
                        } else {
                            "暂无已修改的人像美颜"
                        },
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
                    tabs(ui, r, e, photo, p);
                    188.
                };
                let (changed, mask_label) =
                    adjustments(ui, r, e, photo, show_beauty, content_top, &self.worker);
                let changed = changed || beauty_toolbar_changed;
                let photo_count = self
                    .doc
                    .as_ref()
                    .map_or(0, |doc| doc.project.photos.len());
                let tool_pending = self.editor.tool_pending;
                let has_info = self.editor.info.is_some();
                if changed {
                    self.error = None;
                    if let Some(label) = mask_label.filter(|_| !ctx.input(|i| i.pointer.any_down()))
                    {
                        self.workspace.deferred_commit_at = None;
                        self.commit(Some(label));
                    }
                }
                footer(
                    ui,
                    r,
                    &mut self.workspace,
                    has_info,
                    tool_pending,
                    photo_count > 1,
                );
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
            self.notify(tr("已重置局部蒙版 · Ctrl+Z 可撤销"));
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

fn history(ui: &mut Ui, r: Rect, photo: &PhotoEntry, p: Palette) -> Option<HistoryAction> {
    let mut jump = None;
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
        && button(
            ui,
            at(r, r.width() - INSET - 64., 14., 64., 30.),
            "trash-2",
            "清空",
            "清空历史记录（保留当前画面状态）",
            Look::Flat,
        )
        .clicked()
    {
        return Some(HistoryAction::Clear);
    }
    let mut history = ui.new_child(egui::UiBuilder::new().max_rect(at(
        r,
        INSET,
        54.,
        INSPECTOR_CONTENT,
        r.height() - 62.,
    )));
    egui::ScrollArea::vertical().show(&mut history, |ui| {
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
                jump = Some(HistoryAction::Jump(i));
            }
        }
    });
    jump
}

fn summary(
    ui: &mut Ui,
    r: Rect,
    e: &mut PhotoSession,
    p: Palette,
    has_reset: bool,
    show_histogram: bool,
) {
    let show_processing = e.ai_preview_pending
        || (e.adjustment != Adjustment::Local
            && e.requested.is_some()
            && e.requested_at
                .is_some_and(|at| at.elapsed() >= Duration::from_millis(180)));
    let right_margin = if has_reset { 34. } else { 0. };
    let status_w = 104.;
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
        let elapsed_s = e
            .requested_at
            .map_or(0.0, |at| at.elapsed().as_secs_f64());
        let label = if e.ai_preview_pending {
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
    } else if e.info.is_some() {
        let shown_ms = e.sdk_ms.max(0.0);
        let label = if shown_ms >= 1000.0 {
            format!("{:.2} s", shown_ms / 1000.0)
        } else {
            format!("{shown_ms:.1} ms")
        };
        let galley = ui
            .painter()
            .layout_no_wrap(label, FontId::monospace(11.5), p.subtle);
        let hit_rect = Rect::from_min_size(
            egui::pos2(
                status_rect.right() - galley.size().x - 4.,
                status_rect.center().y - 11.,
            ),
            vec2(galley.size().x + 4., 22.),
        );
        ui.painter().galley(
            egui::pos2(
                status_rect.right() - galley.size().x,
                status_rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            p.subtle,
        );
        let tip = if e.last_e2e_ms > 0.0 {
            if is_en() {
                format!(
                    "Last Render Timing\nSDK inference/render: {:.1} ms\nEnd-to-end display: {:.1} ms",
                    shown_ms, e.last_e2e_ms
                )
            } else {
                format!(
                    "最近一次渲染耗时\nSDK 推理/渲染：{:.1} ms\n端到端到屏：{:.1} ms",
                    shown_ms, e.last_e2e_ms
                )
            }
        } else if is_en() {
            format!("Last SDK render: {:.1} ms", shown_ms)
        } else {
            format!("最近一次 SDK 渲染耗时：{:.1} ms", shown_ms)
        };
        ui.interact(hit_rect, ui.id().with("render-latency"), egui::Sense::hover())
            .on_hover_text(tip);
    }
    if show_histogram {
        e.canvas
            .histogram
            .show(ui, at(r, INSET, 46., INSPECTOR_CONTENT, 86.), p);
    }
}

fn tabs(ui: &mut Ui, r: Rect, e: &mut PhotoSession, photo: &mut PhotoEntry, p: Palette) {
    let tabs = at(r, INSET, 144., INSPECTOR_CONTENT - 40., 34.);
    ui.painter().rect_filled(tabs, 7, p.inset);
    let w = (tabs.width() - 6.) / 2.;
    for (idx, mode) in [Adjustment::Global, Adjustment::Local]
        .into_iter()
        .enumerate()
    {
        let name = if idx == 0 {
            "全局调色"
        } else {
            "局部调色"
        };
        if button(
            ui,
            at(tabs, 3. + w * idx as f32, 3., w, 28.),
            "",
            name,
            name,
            if e.adjustment == mode {
                Look::Segment
            } else {
                Look::Flat
            },
        )
        .clicked()
            && !e.tool_pending
        {
            e.select_adjustment(mode, ui.ctx());
        }
    }
    let layers = at(tabs, tabs.width() + 6., 0., 34., 34.);
    if button(ui, layers, "layers", "", "蒙版列表", Look::Box).clicked() && !e.tool_pending {
        e.select_adjustment(Adjustment::Local, ui.ctx());
        e.masks.toggle_layers(photo);
    }
    if e.adjustment == Adjustment::Local && e.masks.layers_open() {
        ui.painter()
            .rect_stroke(layers, 6, (1., p.accent), StrokeKind::Inside);
    }
    let count = Masks::layer_count(photo);
    if count > 0 {
        let text =
            ui.painter()
                .layout_no_wrap(count.to_string(), FontId::proportional(9.), p.on_accent);
        let center = layers.right_top() + vec2(-1., 1.);
        let badge = Rect::from_center_size(center, vec2((text.size().x + 4.).max(14.), 14.));
        ui.painter().rect_filled(badge, 7, p.accent);
        ui.painter()
            .galley(center - text.size() * 0.5, text, p.on_accent);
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
                    ui.add_space(12.);
                    return e.masks.panel(ui, photo, worker);
                } else if let Some(info) = &e.info {
                    if adjust::panel(ui, photo, info, &mut e.picking_color) {
                        return PanelAction::Changed;
                    }
                }
                PanelAction::None
            })
            .inner;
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
        }
    } else if e.failed.is_some() {
        area.label(tr("预览失败，请重试或切换照片。"));
    }
    (changed_photo, mask_label)
}

pub(super) fn footer_buttons(r: Rect) -> [Rect; 2] {
    let h = 30.;
    let y = r.height() - (PANEL_FOOTER + h) / 2.;
    let w = (INSPECTOR_CONTENT - 10.) / 2.;
    [at(r, INSET, y, w, h), at(r, INSET + w + 10., y, w, h)]
}

fn footer(
    ui: &mut Ui,
    r: Rect,
    ws: &mut workspace::Workspace,
    enabled: bool,
    busy: bool,
    multi_photo: bool,
) {
    let [save, sync] = footer_buttons(r);
    let save_look = if enabled && !busy {
        Look::Box
    } else {
        Look::Off
    };
    if button(ui, save, "save", "保存预设", "保存当前全局调整", save_look).clicked() && !busy {
        ws.preset_name = Some(String::new());
    }
    let sync_enabled = enabled && !busy && multi_photo;
    let sync_look = if sync_enabled { Look::Box } else { Look::Off };
    if button(
        ui,
        sync,
        "copy-check",
        "同步设置",
        if multi_photo {
            "打开同步选项，将当前参数同步到选中照片 (Ctrl + Shift + S)"
        } else {
            "项目中至少需要 2 张照片才能同步设置"
        },
        sync_look,
    )
    .clicked()
        && sync_enabled
    {
        ws.open_sync();
    }
}
