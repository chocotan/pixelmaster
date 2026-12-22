use super::{workspace::InspectorTab, Activity, Adjustment, Desktop, Tool};
use crate::{
    icons,
    layout::{RAIL, TOOLBAR},
    library::widgets::Palette,
    widgets::{at, button, line, Look},
};
use egui::{vec2, Align2, FontId, Rect, Sense, StrokeKind, Ui};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Panel(InspectorTab),
    Masks,
    Crop,
    Ai,
    Manual(Tool),
    Pointer,
    Fold,
}

impl Desktop {
    fn current_page(&self) -> Page {
        match &self.editor.activity {
            Activity::Compose(_) => Page::Crop,
            Activity::AiRemove { .. } => Page::Ai,
            Activity::Manual { tool, .. } => Page::Manual(*tool),
            Activity::Adjust
                if self.workspace.inspector == InspectorTab::Adjust
                    && self.editor.adjustment == Adjustment::Local =>
            {
                Page::Masks
            }
            Activity::Adjust => Page::Panel(self.workspace.inspector),
        }
    }

    fn navigate(&mut self, ctx: &egui::Context, page: Page) {
        ctx.request_repaint();
        if page == Page::Fold {
            if self.workspace.tool_exit {
                return;
            }
            self.workspace.folded = !self.workspace.folded;
            if self.workspace.folded {
                ctx.memory_mut(|m| m.close_popup());
            }
            return;
        }
        // The tool entry points toggle on a second click. Navigation only reveals the page.
        if page == self.current_page() {
            self.workspace.folded = false;
            if page == Page::Panel(InspectorTab::Presets) && self.workspace.presets.is_none() {
                self.reload_presets();
            }
            return;
        }
        if self.editor.is_modal_busy() {
            return;
        }
        match page {
            Page::Crop => self.toggle_crop(),
            Page::Ai => self.toggle_ai_remove(),
            Page::Manual(tool) => self.activate_tool(tool),
            Page::Pointer => {
                if self.finish_exclusive_activity(true) {
                    self.editor.picking_color = false;
                }
            }
            Page::Panel(_) | Page::Masks => {
                if !self.finish_exclusive_activity(true) {
                    return;
                }
                self.workspace.folded = false;
                let tab = if let Page::Panel(tab) = page {
                    tab
                } else {
                    InspectorTab::Adjust
                };
                self.workspace.inspector = tab;
                self.editor.picking_color = false;
                self.editor.color_sample = None;
                if tab == InspectorTab::Adjust {
                    let mode = if page == Page::Masks {
                        Adjustment::Local
                    } else {
                        Adjustment::Global
                    };
                    self.editor.select_adjustment(mode, ctx);
                } else if tab == InspectorTab::Presets {
                    self.reload_presets();
                }
            }
            Page::Fold => unreachable!(),
        }
    }

    pub(super) fn inspector_rail(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        let current = self.current_page();
        let fold = if self.workspace.folded {
            (Page::Fold, "chevrons-left", "展开", "展开属性栏")
        } else {
            (
                Page::Fold,
                "chevrons-right",
                "收起",
                "收起属性栏，保留工具状态",
            )
        };
        let items = [
            (
                Page::Panel(InspectorTab::Adjust),
                "sliders-horizontal",
                "调色",
                "全局调色与曲线",
            ),
            (
                Page::Panel(InspectorTab::Beauty),
                "smile",
                "人像",
                "人像美颜与精修",
            ),
            (Page::Crop, "crop", "构图", "构图调整 (C)"),
            (Page::Ai, "sparkles", "AI 工具", "AI 消除 · 去杂物 / 祛路人"),
            (Page::Masks, "layers", "蒙版", "局部调色与蒙版图层"),
            (
                Page::Panel(InspectorTab::Presets),
                "palette",
                "预设",
                "应用和管理预设",
            ),
            (
                Page::Panel(InspectorTab::History),
                "history",
                "历史",
                "查看和恢复编辑记录",
            ),
            fold,
        ];
        egui::SidePanel::right("inspector-rail")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_width(RAIL)
            .resizable(false)
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(ui, r.left_top(), r.left_bottom());
                let step = ((r.height() - 16.) / items.len() as f32).min(60.);
                for (i, (page, icon, label, hint)) in items.into_iter().enumerate() {
                    let y = if page == Page::Fold {
                        r.height() - 8. - step
                    } else {
                        8. + step * i as f32
                    };
                    let rect = at(r, 4., y + 3., RAIL - 8., step - 6.);
                    let active = current == page;
                    let enabled = if page == Page::Fold {
                        !self.workspace.tool_exit
                    } else {
                        active
                            || (!self.editor.is_visual_modal_busy()
                                && (!matches!(page, Page::Crop | Page::Ai)
                                    || (self.editor.info.is_some() && !self.editor.restore_tools)))
                    };
                    let response = ui.interact(
                        rect,
                        ui.id().with(i),
                        if enabled {
                            Sense::click()
                        } else {
                            Sense::hover()
                        },
                    );
                    response.widget_info(|| {
                        egui::WidgetInfo::selected(egui::WidgetType::Button, enabled, active, label)
                    });
                    let painter = ui.painter();
                    let color = if active {
                        painter.rect_filled(rect, 7, p.selected);
                        painter.rect_filled(
                            Rect::from_center_size(rect.left_center(), vec2(3., 22.)),
                            2,
                            p.accent,
                        );
                        p.accent
                    } else if !enabled {
                        p.muted
                    } else if response.hovered() {
                        painter.rect_filled(rect, 7, p.hover);
                        p.text
                    } else {
                        p.secondary
                    };
                    if response.has_focus() {
                        painter.rect_stroke(rect, 7, (1.5, p.accent), StrokeKind::Inside);
                    }
                    icons::paint(
                        painter,
                        Rect::from_center_size(rect.center() - vec2(0., 9.), vec2(20., 20.)),
                        icon,
                        color,
                    );
                    painter.text(
                        rect.center() + vec2(0., 12.),
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(12.),
                        color,
                    );
                    if enabled {
                        if response
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(hint)
                            .clicked()
                        {
                            self.navigate(ctx, page);
                        }
                    } else {
                        response.on_hover_text(if self.workspace.tool_exit {
                            "请先处理当前工具的修改"
                        } else {
                            "请等待当前操作完成"
                        });
                    }
                }
            });
    }

    pub(super) fn editor_toolbar(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        egui::TopBottomPanel::top("editor-toolbar")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_height(TOOLBAR)
            .show(ctx, |ui| {
                if self.workspace.folded {
                    self.tool_shortcuts(ui);
                }
                let r = ui.max_rect();
                line(ui, r.left_bottom(), r.right_bottom());
                let compact = r.width() < 800.;
                let w = if compact { 64. } else { 70. };
                let tools_end = self.editing_tools(ui, r, w);
                let focus = at(r, r.width() - 12. - w, 8., w, 32.);
                let can_focus = self.tool_panel_enabled()
                    && !self.workspace.tool_exit
                    && !self.workspace.details
                    && !self.workspace.progress;
                if button(
                    ui,
                    focus,
                    "maximize-2",
                    "专注",
                    "专注模式 · Tab 切换",
                    if can_focus { Look::Flat } else { Look::Off },
                )
                .clicked()
                {
                    ctx.memory_mut(|m| {
                        m.stop_text_input();
                        m.close_popup();
                    });
                    self.workspace.focus_mode = true;
                    ctx.request_repaint();
                }
                let e = &mut self.editor;
                let view_rect = r.with_min_x(tools_end).with_max_x(focus.left() - 8.);
                let mut view = ui.new_child(egui::UiBuilder::new().max_rect(view_rect));
                if e.activity.is_composing() || e.info.is_none() {
                    view.disable();
                }
                e.canvas.toolbar(&mut view, compact, e.before);
            });
    }

    fn editing_tools(&mut self, ui: &mut Ui, r: Rect, w: f32) -> f32 {
        let disabled = self.editor.is_visual_modal_busy() || self.editor.info.is_none();
        let look = |active| {
            if active {
                Look::Active
            } else if disabled {
                Look::Off
            } else {
                Look::Flat
            }
        };
        let pointer = at(r, 12., 8., 34., 32.);
        let divider = pointer.right_center() + vec2(8., 0.);
        line(ui, divider - vec2(0., 9.), divider + vec2(0., 9.));
        if button(
            ui,
            pointer,
            "mouse-pointer-2",
            "",
            "指针 · 返回普通精修，有未完成的修改时先确认",
            look(self.editor.activity.is_adjust()),
        )
        .clicked()
        {
            self.navigate(ui.ctx(), Page::Pointer);
        }
        let mut x = divider.x + 8.;
        for tool in Tool::ALL {
            let hint = match tool {
                Tool::Liquify => "手动液化 · [ / ] 调大小，Shift+[ / ] 调压力，Alt 反向",
                Tool::Stamp => "仿制图章 · Alt 点击取样，[ / ] 调大小，空格平移",
                Tool::Repair => "污点修复 / 修补画笔 · [ / ] 调大小，空格平移",
            };
            let rect = at(r, x - r.left(), 8., w, 32.);
            if button(
                ui,
                rect,
                tool.icon(),
                tool.label(),
                hint,
                look(self.editor.activity.manual() == Some(tool)),
            )
            .clicked()
            {
                self.navigate(ui.ctx(), Page::Manual(tool));
            }
            x = rect.right() + 4.;
        }
        x
    }
}
