use super::{workspace::InspectorTab, Activity, Adjustment, Desktop, Tool};
use crate::{
    icons,
    layout::RAIL,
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

    pub(super) fn canvas_controls(&mut self, ui: &Ui) {
        let (bounds, zoomed) = self.editor.canvas.control_bounds(ui);
        let enabled = self.tool_panel_enabled();
        let group = |id: &str, corner: Align2, width: f32, show: &mut dyn FnMut(&mut Ui, Rect)| {
            let rect = corner.align_size_within_rect(vec2(width, 38.), bounds);
            egui::Area::new(ui.id().with(id))
                .fixed_pos(rect.min)
                .default_size(rect.size())
                .constrain_to(ui.max_rect())
                .fade_in(false)
                .sense(Sense::click_and_drag() - Sense::focusable_noninteractive())
                .show(ui.ctx(), |ui| {
                    ui.set_min_size(rect.size());
                    let rect = ui.max_rect();
                    if zoomed && !ui.rect_contains_pointer(rect) {
                        ui.multiply_opacity(0.78);
                    }
                    let p = Palette::get(ui.ctx());
                    let shadow = egui::epaint::Shadow {
                        offset: [0, 2],
                        blur: 12,
                        spread: 0,
                        color: egui::Color32::from_black_alpha(if p.light { 32 } else { 64 }),
                    };
                    ui.painter().add(shadow.as_shape(rect, 9));
                    ui.painter()
                        .rect(rect, 9, p.panel, (1., p.line), StrokeKind::Inside);
                    if !enabled {
                        ui.disable();
                    }
                    show(ui, rect.shrink(4.));
                });
        };
        group("canvas-tools", Align2::LEFT_TOP, 250., &mut |ui, r| {
            self.editing_tools(ui, r)
        });
        group("canvas-presets", Align2::RIGHT_TOP, 94., &mut |ui, r| {
            let page = Page::Panel(InspectorTab::Presets);
            let look = if self.current_page() == page && !self.workspace.folded {
                Look::Active
            } else if self.editor.is_visual_modal_busy() {
                Look::Off
            } else {
                Look::Flat
            };
            if button(ui, r, "palette", "预设", "展开预设面板", look).clicked() {
                self.navigate(ui.ctx(), page);
            }
        });
        let e = &mut self.editor;
        group("canvas-zoom", Align2::LEFT_BOTTOM, 120., &mut |ui, r| {
            e.canvas.zoom_controls(ui, r)
        });
        group(
            "canvas-compare",
            Align2::RIGHT_BOTTOM,
            194.,
            &mut |ui, r| e.canvas.compare_controls(ui, r, e.before),
        );
    }

    fn editing_tools(&mut self, ui: &mut Ui, r: Rect) {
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
        let pointer = at(r, 0., 0., 32., r.height());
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
            let rect = at(r, x - r.left(), 0., 62., r.height());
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
    }
}
