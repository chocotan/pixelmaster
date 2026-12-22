use super::{workspace::InspectorTab, *};
use crate::{
    adjust, beauty,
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
                    r.min + vec2(INSET, 29.),
                    Align2::LEFT_CENTER,
                    head,
                    FontId::proportional(16.),
                    p.text,
                );
                if tab == InspectorTab::History {
                    if let Some(action) = history(ui, r, self.photo().unwrap()) {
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
                        self.editor.tool_pending || !self.editor.can_adjust(),
                    );
                    return;
                }
                if tab == InspectorTab::Adjust {
                    let enabled = self.editor.info.is_some() && self.editor.can_adjust();
                    if button(
                        ui,
                        at(r, r.width() - INSET - 64., 14., 64., 30.),
                        "rotate-ccw",
                        "重置",
                        "重置全局调整",
                        if enabled { Look::Flat } else { Look::Off },
                    )
                    .clicked()
                    {
                        self.reset_global();
                    }
                }
                let e = &mut self.editor;
                let photo = &mut self.doc.as_mut().unwrap().project.photos[e.index];
                let show_beauty = tab == InspectorTab::Beauty;
                summary(ui, r, e, p, show_beauty);
                if show_beauty {
                    if e.beauty.is_none() || e.adjustment == Adjustment::Local {
                        e.masks.hide_local_controls();
                        e.adjustment = Adjustment::Global;
                        e.picking_color = false;
                        e.color_sample = None;
                    }
                    e.beauty
                        .get_or_insert_with(|| beauty::Panel::new(&self.worker))
                        .status(
                            ui,
                            at(r, INSET, 141., INSPECTOR_CONTENT, 50.),
                            &mut e.masks,
                            e.info.is_some(),
                            e.failed.is_some(),
                            &self.worker,
                        );
                } else {
                    tabs(ui, r, e, photo, p);
                }
                if adjustments(ui, r, e, photo, show_beauty) {
                    self.error = None;
                }
                footer(
                    ui,
                    r,
                    &mut self.workspace,
                    e.info.is_some(),
                    e.tool_pending || !e.can_adjust(),
                );
            });
    }
}

impl PhotoSession {
    fn can_adjust(&self) -> bool {
        !self.before && !self.canvas.original
    }

    pub(super) fn close_beauty(&mut self, ctx: &egui::Context) {
        if self.beauty.take().is_some() {
            self.leave_portrait(ctx);
        }
    }

    pub(super) fn select_adjustment(&mut self, mode: Adjustment, ctx: &egui::Context) {
        if self.adjustment == Adjustment::Local && mode == Adjustment::Global {
            self.leave_portrait(ctx);
        }
        self.adjustment = mode;
    }
}

fn history(ui: &mut Ui, r: Rect, photo: &PhotoEntry) -> Option<HistoryAction> {
    let mut jump = None;
    let mut history = ui.new_child(egui::UiBuilder::new().max_rect(at(
        r,
        INSET,
        54.,
        INSPECTOR_CONTENT,
        r.height() - 62.,
    )));
    egui::ScrollArea::vertical().show(&mut history, |ui| {
        if photo.history.steps().is_empty() {
            ui.weak("暂无编辑记录");
        }
        for (i, step) in photo.history.steps().iter().enumerate().rev() {
            if ui
                .selectable_label(
                    i == photo.history.cursor(),
                    format!("{i:02}    {}", step.label),
                )
                .clicked()
            {
                jump = Some(HistoryAction::Jump(i));
            }
        }
    });
    jump
}

fn summary(ui: &Ui, r: Rect, e: &mut PhotoSession, p: Palette, show_beauty: bool) {
    let show_processing = e.requested.is_some()
        && e.requested_at
            .is_some_and(|at| at.elapsed() >= Duration::from_millis(250));
    let timing = if e.failed.is_some() {
        "预览失败".into()
    } else if show_processing {
        "处理中…".into()
    } else {
        format!("{:.1} ms", e.sdk_ms)
    };
    let timing_rect = at(
        r,
        r.width() - INSET - if show_beauty { 90. } else { 162. },
        14.,
        90.,
        30.,
    );
    ui.painter().text(
        timing_rect.right_center(),
        Align2::RIGHT_CENTER,
        timing,
        FontId::monospace(11.),
        if e.failed.is_some() {
            p.danger
        } else {
            p.muted
        },
    );
    ui.interact(timing_rect, ui.id().with("timing"), egui::Sense::hover())
        .on_hover_text("SDK 视口耗时，不含窗口上传与显示等待");
    e.canvas
        .histogram
        .show(ui, at(r, INSET, 53., INSPECTOR_CONTENT, 86.), p);
}

fn tabs(ui: &mut Ui, r: Rect, e: &mut PhotoSession, photo: &mut PhotoEntry, p: Palette) {
    let tabs = at(r, INSET, 153., INSPECTOR_CONTENT - 42., 36.);
    ui.painter().rect_filled(tabs, 7, p.raised);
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
            at(tabs, 3. + w * idx as f32, 3., w, 30.),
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
    let layers = at(tabs, tabs.width() + 6., 0., 36., 36.);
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
) -> bool {
    let ctx = ui.ctx().clone();
    let mut changed_photo = false;
    let y = r.height() - PANEL_FOOTER;
    line(ui, r.min + vec2(0., y), r.min + vec2(r.width(), y));
    let mut area = ui.new_child(egui::UiBuilder::new().max_rect(at(
        r,
        INSET,
        198.,
        r.width() - INSET - 1.,
        (y - 199.).max(1.),
    )));
    area.set_clip_rect(area.max_rect());
    if e.info.is_some() || show_beauty {
        let local = e.adjustment == Adjustment::Local;
        let comparing = !e.can_adjust();
        let change_start = Instant::now();
        let action = egui::ScrollArea::vertical()
            .id_salt(("adjust", show_beauty, local, local && e.masks.layers_open()))
            .auto_shrink([false, false])
            .show(&mut area, |ui| {
                ui.set_width(INSPECTOR_CONTENT);
                let tool_pending_visual = e.tool_pending_visual();
                if let Some(panel) = e.beauty.as_mut().filter(|_| show_beauty) {
                    if tool_pending_visual {
                        ui.disable();
                    }
                    if let Some(label) = panel.controls(ui, photo, comparing || e.tool_pending) {
                        e.beauty_edit = Some(label);
                        return PanelAction::Changed;
                    }
                } else if local {
                    ui.add_space(12.);
                    return e.masks.panel(ui, photo);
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
        area.label("预览失败，请重试或切换照片。");
    }
    changed_photo
}

pub(super) fn footer_buttons(r: Rect) -> [Rect; 2] {
    let y = r.height() - (PANEL_FOOTER + 34.) / 2.;
    let w = (INSPECTOR_CONTENT - 12.) / 2.;
    [at(r, INSET, y, w, 34.), at(r, INSET + w + 12., y, w, 34.)]
}

fn footer(ui: &mut Ui, r: Rect, ws: &mut workspace::Workspace, enabled: bool, busy: bool) {
    let [save, sync] = footer_buttons(r);
    let look = if enabled && !busy {
        Look::Box
    } else {
        Look::Off
    };
    if button(ui, save, "save", "保存预设", "保存当前全局调整", look).clicked() && !busy
    {
        ws.preset_name = Some(String::new());
    }
    if button(
        ui,
        sync,
        "copy-check",
        "同步设置",
        "打开同步选项，将当前参数同步到选中照片",
        look,
    )
    .clicked()
        && !busy
    {
        ws.open_sync();
    }
}
