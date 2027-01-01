use super::{workspace::InspectorTab, Activity, Adjustment, Desktop, Tool};
use crate::{
    i18n::{is_en, tr},
    icons,
    layout::RAIL,
    library::widgets::Palette,
    style,
    widgets::line,
};
use egui::{vec2, Align2, Color32, Rect, Sense, Stroke, StrokeKind};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Panel(InspectorTab),
    Masks,
    Crop,
    Ai,
    Manual(Tool),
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
            if let Page::Manual(tool) = page {
                self.activate_tool(tool);
                return;
            }
            self.notify(tr("正在提交上一笔，请稍候"));
            return;
        }
        match page {
            Page::Crop => self.toggle_crop(),
            Page::Ai => self.toggle_ai_remove(),
            Page::Manual(tool) => self.activate_tool(tool),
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
        let (mod_adjust, mod_beauty, mod_crop, mod_ai, mod_manual, mod_masks) =
            if let Some(photo) = self.photo() {
                (
                    crate::adjust::is_modified(photo, self.editor.info.as_ref()),
                    crate::beauty::Panel::is_modified(&photo.params),
                    photo.params.crop != Default::default()
                        || photo.params.distortion.abs() > 1e-3
                        || photo.params.keystone_v.abs() > 1e-3
                        || photo.params.keystone_h.abs() > 1e-3,
                    self.editor.ai_remove.ai_patch_count > 0,
                    !photo.tool_state[crate::tools::REPAIR_KEY].is_null()
                        || !photo.tool_state["manualLiquify"].is_null(),
                    crate::masks::Masks::layer_count(photo) > 0,
                )
            } else {
                (false, false, false, false, false, false)
            };
        let last_manual = self.workspace.last_manual_tool;
        let groups: [&[(Page, &str, &str, &str)]; 3] = [
            &[
                (
                    Page::Panel(InspectorTab::Adjust),
                    "sliders-horizontal",
                    "调色",
                    "全局调色与曲线",
                ),
                (Page::Masks, "layers", "蒙版", "局部调色与蒙版图层"),
                (
                    Page::Panel(InspectorTab::Beauty),
                    "smile",
                    "人像",
                    "人像美颜与精修",
                ),
            ],
            &[
                (Page::Crop, "crop", "构图", "构图调整 (C)"),
                (
                    Page::Ai,
                    "sparkles",
                    if is_en() { "Remove" } else { "消除" },
                    if is_en() {
                        "AI Remove · Object / Passerby"
                    } else {
                        "智能消除 · 去杂物 / 祛路人"
                    },
                ),
                (
                    Page::Manual(last_manual),
                    "paintbrush",
                    if is_en() { "Retouch" } else { "修饰" },
                    if is_en() {
                        "Manual Retouch · Liquify / Repair / Stamp"
                    } else {
                        "手动修饰 · 液化 / 修复 / 图章"
                    },
                ),
            ],
            &[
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
            ],
        ];
        egui::SidePanel::right("inspector-rail")
            .frame(egui::Frame::NONE.fill(p.base))
            .exact_width(RAIL)
            .resizable(false)
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(ui, r.left_top(), r.left_bottom());

                let bottom_pad = 8.;
                let utility_size = 32.;
                let utility_gap = 4.;
                let utility_top = r.bottom() - bottom_pad - utility_size * 2. - utility_gap;

                let top_pad = 8.;
                let group_count = groups.len();
                let item_count: usize = groups.iter().map(|g| g.len()).sum();
                let avail_main = (utility_top - top_pad - 12.).max(220.);
                let nominal_h = 42.;
                let nominal_gap = 4.;
                let divider_space = 11.;
                let nominal_total = item_count as f32 * nominal_h
                    + (item_count - group_count) as f32 * nominal_gap
                    + (group_count - 1) as f32 * divider_space;
                let scale = (avail_main / nominal_total).min(1.);
                let item_h = (nominal_h * scale).max(28.);
                let item_gap = nominal_gap * scale;
                let div_gap = 5. * scale;

                let mut y = r.top() + top_pad;
                let mut idx = 0usize;
                for (gi, group) in groups.iter().enumerate() {
                    if gi > 0 {
                        y += div_gap;
                        ui.painter().line_segment(
                            [egui::pos2(r.left() + 11., y), egui::pos2(r.right() - 11., y)],
                            (1.0, p.line_subtle),
                        );
                        y += 1. + div_gap;
                    }
                    for &(page, icon, label, hint) in *group {
                        let rect = Rect::from_center_size(
                            egui::pos2(r.center().x, y + item_h * 0.5),
                            vec2(48., item_h),
                        );
                        let active = match (current, page) {
                            (Page::Manual(_), Page::Manual(_)) => true,
                            _ => current == page,
                        };
                        let enabled = active
                            || !matches!(page, Page::Crop | Page::Ai | Page::Manual(_))
                            || (self.editor.info.is_some()
                                && (page == Page::Crop || !self.editor.restore_tools));
                        let modified = match page {
                            Page::Panel(InspectorTab::Adjust) => mod_adjust,
                            Page::Panel(InspectorTab::Beauty) => mod_beauty,
                            Page::Crop => mod_crop,
                            Page::Ai => mod_ai,
                            Page::Manual(_) => mod_manual,
                            Page::Masks => mod_masks,
                            _ => false,
                        };
                        let response = ui.interact(
                            rect,
                            ui.id().with(("rail", idx)),
                            if enabled {
                                Sense::click()
                            } else {
                                Sense::hover()
                            },
                        );
                        crate::trace::qa_rect(ui, response.id, icon, rect);
                        let label_t = tr(label);
                        let hint_t = tr(hint);
                        response.widget_info(|| {
                            egui::WidgetInfo::selected(
                                egui::WidgetType::Button,
                                enabled,
                                active,
                                label_t,
                            )
                        });
                        let painter = ui.painter();
                        let fg = if active {
                            if p.light {
                                painter.rect(
                                    rect,
                                    style::R_SM,
                                    Color32::WHITE,
                                    Stroke::new(1_f32, p.line_subtle),
                                    StrokeKind::Inside,
                                );
                                p.accent
                            } else {
                                painter.rect_filled(rect, style::R_SM, p.selected);
                                p.text
                            }
                        } else if !enabled {
                            p.muted
                        } else if response.hovered() {
                            painter.rect_filled(rect, style::R_SM, p.hover);
                            p.text
                        } else {
                            p.secondary
                        };
                        if response.has_focus() {
                            painter.rect_stroke(
                                rect,
                                style::R_SM,
                                (1.5, p.accent),
                                StrokeKind::Inside,
                            );
                        }
                        let icon_y = rect.top() + (item_h * 0.34).max(11.);
                        icons::paint(
                            painter,
                            Rect::from_center_size(
                                egui::pos2(rect.center().x, icon_y),
                                vec2(18., 18.),
                            ),
                            icon,
                            fg,
                        );
                        painter.text(
                            egui::pos2(rect.center().x, rect.bottom() - 8.5),
                            Align2::CENTER_CENTER,
                            label_t,
                            style::medium_font(ctx, 10.),
                            fg,
                        );
                        if modified {
                            painter.circle_filled(
                                rect.right_top() + vec2(-6., 6.),
                                2.5,
                                p.accent,
                            );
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
                        y += item_h + item_gap;
                        idx += 1;
                    }
                }

                // Bottom pinned utility buttons: ? (shortcuts) and »/« (fold)
                for (ui_idx, (page, icon, label, hint)) in [
                    (Page::Shortcuts, "circle-help", "快捷键", "快捷键速查 (?)"),
                    fold,
                ]
                .into_iter()
                .enumerate()
                {
                    let btn_y = utility_top + ui_idx as f32 * (utility_size + utility_gap);
                    let rect = Rect::from_center_size(
                        egui::pos2(r.center().x, btn_y + utility_size * 0.5),
                        vec2(utility_size, utility_size),
                    );
                    let active =
                        page == Page::Shortcuts && self.workspace.shortcuts_help;
                    let enabled = page != Page::Fold || !self.workspace.tool_exit;
                    let response = ui.interact(
                        rect,
                        ui.id().with(("rail-util", ui_idx)),
                        if enabled {
                            Sense::click()
                        } else {
                            Sense::hover()
                        },
                    );
                    let label_t = tr(label);
                    let hint_t = tr(hint);
                    response.widget_info(|| {
                        egui::WidgetInfo::selected(
                            egui::WidgetType::Button,
                            enabled,
                            active,
                            label_t,
                        )
                    });
                    let painter = ui.painter();
                    let fg = if active {
                        if p.light {
                            painter.rect(
                                rect,
                                style::R_SM,
                                Color32::WHITE,
                                Stroke::new(1_f32, p.line_subtle),
                                StrokeKind::Inside,
                            );
                            p.accent
                        } else {
                            painter.rect_filled(rect, style::R_SM, p.selected);
                            p.text
                        }
                    } else if !enabled {
                        p.muted
                    } else if response.hovered() {
                        painter.rect_filled(rect, style::R_SM, p.hover);
                        p.text
                    } else {
                        p.secondary
                    };
                    if response.has_focus() {
                        painter.rect_stroke(
                            rect,
                            style::R_SM,
                            (1.5, p.accent),
                            StrokeKind::Inside,
                        );
                    }
                    icons::paint(
                        painter,
                        Rect::from_center_size(rect.center(), vec2(17., 17.)),
                        icon,
                        fg,
                    );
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
                        response.on_hover_text(tr("请先处理当前工具的修改"));
                    }
                }
            });
    }
}
