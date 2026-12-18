use super::{workspace::InspectorTab, *};
use crate::{
    adjust, beauty,
    layout::{INSET, INSPECTOR, INSPECTOR_CONTENT, PANEL_FOOTER},
    library::widgets::Palette,
    masks::PanelAction,
    style::ACCENT,
    widgets::{at, button, card, line, Look},
};
use egui::{vec2, Align2, Color32, FontId, Rect, StrokeKind, Ui};

impl Desktop {
    pub(super) fn inspector(&mut self, ctx: &egui::Context) {
        self.rail(ctx);
        let tab = self.workspace.inspector;
        if tab != InspectorTab::Beauty
            || self.workspace.folded
            || self.editor.activity.is_composing()
            || self.editor.activity.is_ai_removing()
        {
            self.editor.close_beauty(ctx);
        }
        if self.workspace.folded {
            return;
        }
        if self.editor.activity.is_composing() {
            self.composition_panel(ctx);
            return;
        }
        if self.editor.activity.is_ai_removing() {
            self.ai_remove_panel(ctx);
            return;
        }
        let p = Palette::get(ctx);
        let mut jump = None;
        let e = &mut self.editor;
        let doc = self.doc.as_mut().unwrap();
        let photo = &mut doc.project.photos[e.index];
        egui::SidePanel::right("inspector")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_width(INSPECTOR)
            .resizable(false)
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(ui, r.left_top(), r.left_bottom());
                let head = match tab {
                    InspectorTab::Adjust => "图像调整",
                    InspectorTab::Beauty => "人像美颜",
                    InspectorTab::History => "历史记录",
                };
                ui.painter().text(
                    r.min + vec2(INSET, 21.),
                    Align2::LEFT_CENTER,
                    head,
                    FontId::proportional(12.),
                    p.text,
                );
                if tab == InspectorTab::History {
                    jump = history(ui, r, photo);
                    return;
                }
                summary(ui, r, e, p);
                if tab == InspectorTab::Beauty {
                    if e.beauty.is_none() {
                        e.masks.hide_local_controls();
                        e.adjustment = Adjustment::Global;
                        e.picking_color = false;
                        e.color_sample = None;
                    }
                    e.beauty
                        .get_or_insert_with(|| beauty::Panel::new(&self.worker))
                        .status(
                            ui,
                            at(r, INSET, 118., INSPECTOR_CONTENT, 50.),
                            &mut e.masks,
                            e.info.is_some(),
                            e.failed.is_some(),
                            &self.worker,
                        );
                } else {
                    tabs(ui, r, e, photo, p);
                }
                if adjustments(ui, r, e, photo) {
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
        if let Some(action) = jump {
            self.history(action);
        }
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

    fn select_adjustment(&mut self, mode: Adjustment, ctx: &egui::Context) {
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
        42.,
        INSPECTOR_CONTENT,
        r.height() - 50.,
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

fn summary(ui: &Ui, r: Rect, e: &mut PhotoSession, p: Palette) {
    let liquify_live = e.activity.manual() == Some(Tool::Liquify)
        && (e.tools.liquify_dragging() || e.liquify_commit_until_edit.is_some());
    let show_processing = if liquify_live {
        e.tool_pending_visual()
    } else {
        e.tool_pending_visual()
            || (e.requested.is_some()
                && e.requested_at
                    .is_some_and(|at| at.elapsed() >= Duration::from_millis(250)))
    };
    let timing = if e.failed.is_some() {
        "预览失败".into()
    } else if show_processing {
        "处理中…".into()
    } else {
        format!("{:.1} ms", e.sdk_ms)
    };
    ui.painter().text(
        r.min + vec2(INSET + INSPECTOR_CONTENT, 21.),
        Align2::RIGHT_CENTER,
        timing,
        FontId::monospace(10.),
        p.muted,
    );
    ui.interact(
        at(r, 210., 6., 90., 26.),
        ui.id().with("timing"),
        egui::Sense::hover(),
    )
    .on_hover_text("SDK 视口耗时，不含窗口上传与显示等待");
    e.canvas
        .histogram
        .show(ui, at(r, INSET, 38., INSPECTOR_CONTENT, 78.), p);
}

fn tabs(ui: &mut Ui, r: Rect, e: &mut PhotoSession, photo: &mut PhotoEntry, p: Palette) {
    let tabs = at(r, INSET, 126., 253., 31.);
    card(ui, tabs, p.base, 4);
    for (idx, mode) in [Adjustment::Global, Adjustment::Local]
        .into_iter()
        .enumerate()
    {
        let name = if idx == 0 {
            "全图调色"
        } else {
            "局部调色"
        };
        if button(
            ui,
            at(tabs, 3. + 124. * idx as f32, 3., 123., 25.),
            "",
            name,
            name,
            if e.adjustment == mode {
                Look::Active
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
    let layers = at(r, 272., 127., 28., 28.);
    if button(ui, layers, "layers", "", "蒙版列表", Look::Box).clicked() && !e.tool_pending {
        e.select_adjustment(Adjustment::Local, ui.ctx());
        e.masks.toggle_layers(photo);
    }
    if e.adjustment == Adjustment::Local && e.masks.layers_open() {
        ui.painter()
            .rect_stroke(layers, 4, (1., ACCENT), StrokeKind::Inside);
    }
    let count = Masks::layer_count(photo);
    if count > 0 {
        let text = ui.painter().layout_no_wrap(
            count.to_string(),
            FontId::proportional(9.),
            Color32::WHITE,
        );
        let center = layers.right_top() + vec2(-1., 1.);
        let badge = Rect::from_center_size(center, vec2((text.size().x + 4.).max(14.), 14.));
        ui.painter().rect_filled(badge, 7, ACCENT);
        ui.painter()
            .galley(center - text.size() * 0.5, text, Color32::WHITE);
    }
}

fn adjustments(ui: &mut Ui, r: Rect, e: &mut PhotoSession, photo: &mut PhotoEntry) -> bool {
    let ctx = ui.ctx().clone();
    let mut changed_photo = false;
    let y = r.height() - PANEL_FOOTER;
    for dy in [169., y] {
        line(ui, r.min + vec2(0., dy), r.min + vec2(r.width(), dy));
    }
    let mut area = ui.new_child(egui::UiBuilder::new().max_rect(at(
        r,
        INSET,
        170.,
        r.width() - INSET - 1.,
        (y - 171.).max(1.),
    )));
    area.set_clip_rect(area.max_rect());
    if e.info.is_some() || e.beauty.is_some() {
        let local = e.adjustment == Adjustment::Local;
        let comparing = !e.can_adjust();
        let change_start = Instant::now();
        let action = egui::ScrollArea::vertical()
            .id_salt((
                "adjust",
                e.beauty.is_some(),
                local,
                local && e.masks.layers_open(),
            ))
            .auto_shrink([false, false])
            .show(&mut area, |ui| {
                ui.set_width(INSPECTOR_CONTENT);
                let tool_pending_visual = e.tool_pending_visual();
                if let Some(panel) = &mut e.beauty {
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

fn footer(ui: &mut Ui, r: Rect, ws: &mut workspace::Workspace, enabled: bool, busy: bool) {
    let y = r.height() - PANEL_FOOTER;
    let look = if enabled { Look::Box } else { Look::Off };
    if button(
        ui,
        at(r, INSET, y + 9., 70., 28.),
        "",
        "保存预设",
        "保存当前全局调整",
        look,
    )
    .clicked()
        && !busy
    {
        ws.preset_name = Some(String::new());
    }
    let sync = button(
        ui,
        at(r, 89., y + 9., 181., 28.),
        "",
        "同步到选中照片",
        "同步当前参数到同项目照片",
        look,
    );
    let options = button(
        ui,
        at(r, 276., y + 9., 28., 28.),
        "settings",
        "",
        "同步选项",
        look,
    );
    if (sync.clicked() || options.clicked()) && !busy {
        ws.sync_scope = workspace::SyncScope::Selected;
        ws.sync = true;
    }
}
