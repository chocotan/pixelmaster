use super::*;
use crate::{
    i18n::{is_en, tr},
    layout::{INSET, INSPECTOR_CONTENT},
    library::widgets::Palette,
    style,
    widgets::{at, button, line, Look},
};
use egui::{vec2, Align2, FontId, Ui};

impl Desktop {
    pub(super) fn manual_panel(&mut self, ui: &mut Ui, tool: Tool) {
        let p = Palette::get(ui.ctx());
        let r = ui.max_rect();
        let footer_h = self.tool_footer_height();
        let mut next_tool = None;
        let close = {
            let e = &mut self.editor;
            let head_h = 40.;
            let head = at(r, INSET, 0., INSPECTOR_CONTENT, head_h);
            let title = if is_en() { "Manual Retouch" } else { "手动修饰" };
            ui.painter().text(
                head.left_center(),
                Align2::LEFT_CENTER,
                title,
                style::medium_font(ui.ctx(), 14.5),
                p.text,
            );
            let pending_status = e.tools.pending_status(e.tool_pending);
            if e.tool_pending && pending_status.is_none() {
                ui.ctx().request_repaint_after(Duration::from_millis(190));
            }
            let status = if let Some(msg) = pending_status {
                msg
            } else if e.failed.is_some() {
                "预览失败"
            } else if e.canvas.split {
                "分屏对比中"
            } else if tool == Tool::Stamp {
                e.tools.stamp_status()
            } else {
                ""
            };
            if !status.is_empty() {
                let label = ui.painter().text(
                    head.right_center() - vec2(34., 0.),
                    Align2::RIGHT_CENTER,
                    tr(status),
                    FontId::proportional(12.5),
                    p.secondary,
                );
                ui.painter().circle_filled(
                    label.left_center() - vec2(9., 0.),
                    2.5,
                    if e.failed.is_some() {
                        p.danger
                    } else {
                        p.accent
                    },
                );
            }
            let close = button(
                ui,
                at(head, head.width() - 28., (head_h - 28.) * 0.5, 28., 28.),
                "x",
                "",
                "取消并关闭工具 (Esc)，有改动时 Ctrl+Z 可恢复",
                Look::Flat,
            )
            .clicked();
            let tools = [Tool::Liquify, Tool::Repair, Tool::Stamp];
            let mut active_idx = tools.iter().position(|&t| t == tool).unwrap_or(0);
            let labels = [
                Tool::Liquify.label(),
                Tool::Repair.label(),
                Tool::Stamp.label(),
            ];
            let seg_rect = at(r, INSET, head_h + 2., INSPECTOR_CONTENT, 30.);
            if p.segmented(
                ui,
                seg_rect,
                ui.id().with("manual-tool-switch"),
                &labels,
                &mut active_idx,
            ) {
                next_tool = Some(tools[active_idx]);
            }
            let top_line_y = 80.;
            let footer = r.height() - footer_h;
            for y in [top_line_y, footer] {
                line(ui, r.min + vec2(0., y), r.min + vec2(r.width(), y));
            }
            let work = at(
                r,
                INSET,
                top_line_y + 1.,
                r.width() - INSET - 1.,
                (footer - top_line_y - 2.).max(1.),
            );
            let mut panel = ui.new_child(egui::UiBuilder::new().max_rect(work));
            panel.set_clip_rect(work.with_min_x(r.left() + 1.));
            let busy = e.tool_pending || e.restore_tools;
            let tool_pending = e.tool_pending;
            let action = egui::ScrollArea::vertical()
                .id_salt(tool)
                .auto_shrink([false, false])
                .show(&mut panel, |ui| {
                    ui.set_width(INSPECTOR_CONTENT);
                    ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
                    ui.add_space(12.);
                    let action = e.tools.panel(ui, tool, busy, tool_pending);
                    if matches!(tool, Tool::Stamp | Tool::Repair) {
                        ui.add_space(12.);
                        ui.label(
                            egui::RichText::new(if is_en() {
                                format!("{} repair stroke(s)", e.tools.repair_count)
                            } else {
                                format!("修复记录共 {} 笔", e.tools.repair_count)
                            })
                            .size(13.)
                            .color(p.secondary),
                        );
                    }
                    ui.add_space(16.);
                    action
                })
                .inner;
            if let Some(action) = action {
                self.tool(action);
            }
            close
        };
        if let Some(next) = next_tool {
            self.activate_tool(next);
            ui.ctx().request_repaint();
            return;
        }
        if close {
            self.close_tool(false);
            ui.ctx().request_repaint();
        }
        if self.editor.activity.manual().is_some() {
            self.tool_footer(ui);
        }
    }
}
