use super::{workspace::InspectorTab, Activity, Adjustment, Desktop, Tool};
use crate::{
    i18n::{is_en, tr},
    icons,
    layout::RAIL,
    library::widgets::Palette,
    widgets::{at, button, line, Look},
};
use egui::{vec2, Align2, Rect, Sense, StrokeKind, Ui};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Panel(InspectorTab),
    Masks,
    Crop,
    Ai,
    Manual(Tool),
    Pointer,
    Shortcuts,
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
        if page == Page::Shortcuts {
            self.workspace.shortcuts_help = !self.workspace.shortcuts_help;
            return;
        }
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
        // The tool entry points toggle on a second click when the panel is open.
        if page == self.current_page() {
            if let Page::Manual(tool) = page {
                if !self.workspace.folded {
                    self.activate_tool(tool);
                    return;
                }
            }
            self.workspace.folded = false;
            if page == Page::Panel(InspectorTab::Presets) && self.workspace.presets.is_none() {
                self.reload_presets();
            }
            return;
        }
        if self.editor.is_visual_modal_busy() {
            self.notify(tr("请先完成当前工具操作再切换工具"));
            return;
        }
        if self.editor.tool_pending {
            match page {
                Page::Manual(tool) => {
                    self.activate_tool(tool);
                    return;
                }
                Page::Pointer if self.editor.activity.manual().is_some() => {
                    self.close_tool(true);
                    self.editor.picking_color = false;
                    return;
                }
                _ => {
                    self.notify(tr("正在提交上一笔，请稍候"));
                    return;
                }
            }
        }
        match page {
            Page::Crop => self.toggle_crop(),
            Page::Ai => self.toggle_ai_remove(),
            Page::Manual(tool) => self.activate_tool(tool),
            Page::Pointer => {
                if self.editor.activity.manual().is_some() {
                    self.close_tool(true);
                    self.editor.picking_color = false;
                } else if self.finish_exclusive_activity(true) {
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
                if tab == InspectorTab::Presets && self.workspace.inspector != InspectorTab::Presets
                {
                    self.workspace.prev_tab_before_presets = Some(self.workspace.inspector);
                }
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
            Page::Shortcuts | Page::Fold => unreachable!(),
        }
    }

    pub(super) fn inspector_rail(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        let current = self.current_page();
        let fold = if self.workspace.folded {
            (Page::Fold, "chevrons-left", "展开", "展开属性栏 (Tab)")
        } else {
            (
                Page::Fold,
                "chevrons-right",
                "收起",
                "收起属性栏，保留工具状态 (Tab)",
            )
        };
        let (mod_adjust, mod_beauty, mod_crop, mod_ai, mod_masks) =
            if let Some(photo) = self.photo() {
                (
                    crate::adjust::is_modified(photo, self.editor.info.as_ref()),
                    crate::beauty::Panel::is_modified(&photo.params),
                    photo.params.crop != Default::default()
                        || photo.params.keystone_v.abs() > 1e-3
                        || photo.params.keystone_h.abs() > 1e-3,
                    !photo.tool_state[crate::tools::REPAIR_KEY].is_null()
                        || !photo.tool_state["manualLiquify"].is_null(),
                    crate::masks::Masks::layer_count(photo) > 0,
                )
            } else {
                (false, false, false, false, false)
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
            (Page::Shortcuts, "circle-help", "快捷键", "快捷键速查 (?)"),
            fold,
        ];
        egui::SidePanel::right("inspector-rail")
            .frame(egui::Frame::NONE.fill(p.base))
            .exact_width(RAIL)
            .resizable(false)
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(ui, r.left_top(), r.left_bottom());
                let step = ((r.height() - 16.) / items.len() as f32).min(42.);
                for (i, (page, icon, label, hint)) in items.into_iter().enumerate() {
                    let y = if page == Page::Fold {
                        r.height() - 8. - step
                    } else if page == Page::Shortcuts {
                        r.height() - 8. - step * 2.
                    } else {
                        8. + step * i as f32
                    };
                    let btn_size = (RAIL - 10.).min(step - 6.);
                    let rect = Rect::from_center_size(
                        egui::pos2(r.center().x, r.top() + y + step * 0.5),
                        vec2(btn_size, btn_size),
                    );
                    let active =
                        current == page || (page == Page::Shortcuts && self.workspace.shortcuts_help);
                    let enabled = if page == Page::Fold {
                        !self.workspace.tool_exit
                    } else if page == Page::Shortcuts {
                        true
                    } else {
                        active
                            || !matches!(page, Page::Crop | Page::Ai)
                            || (self.editor.info.is_some()
                                && (page == Page::Crop || !self.editor.restore_tools))
                    };
                    let modified = match page {
                        Page::Panel(InspectorTab::Adjust) => mod_adjust,
                        Page::Panel(InspectorTab::Beauty) => mod_beauty,
                        Page::Crop => mod_crop,
                        Page::Ai => mod_ai,
                        Page::Masks => mod_masks,
                        _ => false,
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
                    let label_t = tr(label);
                    let hint_t = tr(hint);
                    response.widget_info(|| {
                        egui::WidgetInfo::selected(egui::WidgetType::Button, enabled, active, label_t)
                    });
                    let painter = ui.painter();
                    let color = if active {
                        painter.rect_filled(rect, 7, p.selected);
                        painter.rect_filled(
                            Rect::from_center_size(
                                egui::pos2(r.right() - 1.5, rect.center().y),
                                vec2(3., 18.),
                            ),
                            2,
                            p.accent,
                        );
                        if p.light { p.accent } else { p.text }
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
                        Rect::from_center_size(rect.center(), vec2(18., 18.)),
                        icon,
                        color,
                    );
                    if modified {
                        painter.circle_filled(rect.right_top() + vec2(-5., 5.), 2.5, p.accent);
                    }
                    let tip = format!("{label_t} · {hint_t}");
                    if enabled {
                        if response
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(tip)
                            .clicked()
                        {
                            crate::trace::ui_trigger("rail_tab", label, hint);
                            self.navigate(ctx, page);
                        }
                    } else {
                        response.on_hover_text(if self.workspace.tool_exit {
                            tr("请先处理当前工具的修改")
                        } else {
                            tr("请等待当前操作完成")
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
                        color: egui::Color32::from_black_alpha(if p.light { 18 } else { 56 }),
                    };
                    ui.painter().add(shadow.as_shape(rect, 8));
                    ui.painter().rect(
                        rect,
                        8,
                        p.overlay_bg,
                        (1., p.overlay_border),
                        StrokeKind::Inside,
                    );
                    if !enabled {
                        ui.disable();
                    }
                    show(ui, rect.shrink(4.));
                });
        };
        let tools_w = if is_en() { 268. } else { 250. };
        group("canvas-tools", Align2::LEFT_TOP, tools_w, &mut |ui, r| {
            self.editing_tools(ui, r)
        });
        let presets_w = if is_en() { 102. } else { 94. };
        group("canvas-presets", Align2::RIGHT_TOP, presets_w, &mut |ui, r| {
            let page = Page::Panel(InspectorTab::Presets);
            let open = self.current_page() == page && !self.workspace.folded;
            let look = if open { Look::Segment } else { Look::Flat };
            let hint = if open {
                "返回上一个面板"
            } else {
                "展开预设面板"
            };
            if button(ui, r, "palette", "预设", hint, look).clicked() {
                if open {
                    let prev = self
                        .workspace
                        .prev_tab_before_presets
                        .take()
                        .unwrap_or(InspectorTab::Adjust);
                    self.navigate(ui.ctx(), Page::Panel(prev));
                } else {
                    self.navigate(ui.ctx(), page);
                }
            }
        });
        let e = &mut self.editor;
        group("canvas-zoom", Align2::LEFT_BOTTOM, 168., &mut |ui, r| {
            e.canvas.zoom_controls(ui, r)
        });
        let (prev_orig, prev_split) = (e.canvas.original, e.canvas.split);
        let compare_w = if is_en() { 222. } else { 194. };
        group(
            "canvas-compare",
            Align2::RIGHT_BOTTOM,
            compare_w,
            &mut |ui, r| e.canvas.compare_controls(ui, r, e.before),
        );
        if e.canvas.original != prev_orig {
            e.changed_at = Some(std::time::Instant::now());
            crate::trace::ui_trigger(
                "compare",
                if e.canvas.original {
                    "original_on"
                } else {
                    "original_off"
                },
                format!("edit={}", e.edit),
            );
        } else if e.canvas.split != prev_split {
            e.changed_at = Some(std::time::Instant::now());
            crate::trace::ui_trigger(
                "compare",
                if e.canvas.split { "split_on" } else { "split_off" },
                format!("edit={}", e.edit),
            );
        }
    }

    fn editing_tools(&mut self, ui: &mut Ui, r: Rect) {
        let look = |active| {
            if active {
                Look::Segment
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
            "指针 · 完成当前工具并返回普通精修",
            look(self.editor.activity.is_adjust()),
        )
        .clicked()
        {
            self.navigate(ui.ctx(), Page::Pointer);
        }
        let mut x = divider.x + 8.;
        let tool_w = if is_en() { 68. } else { 62. };
        for tool in Tool::ALL {
            let hint = match tool {
                Tool::Liquify => "手动液化 · [ / ] 调大小，Shift+[ / ] 调压力，Alt 反向",
                Tool::Stamp => "仿制图章 · Alt 点击取样，[ / ] 调大小，空格平移",
                Tool::Repair => "污点修复 / 修补画笔 · [ / ] 调大小，空格平移",
            };
            let rect = at(r, x - r.left(), 0., tool_w, r.height());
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
