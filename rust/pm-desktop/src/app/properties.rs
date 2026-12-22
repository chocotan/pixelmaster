use super::*;
use crate::{
    icons,
    layout::{INSET, INSPECTOR_CONTENT, TOOLBAR},
    library::widgets::Palette,
    widgets::{at, button, line, Look},
};
use egui::{vec2, Align2, FontId, Ui};

impl Desktop {
    pub(super) fn manual_panel(&mut self, ui: &mut Ui, tool: Tool) {
        let p = Palette::get(ui.ctx());
        let r = ui.max_rect();
        let e = &mut self.editor;
        let title = match tool {
            Tool::Liquify => "液化属性",
            Tool::Stamp => "仿制图章",
            Tool::Repair => "修复",
        };
        let head = at(r, INSET, 0., INSPECTOR_CONTENT, TOOLBAR);
        icons::paint(
            ui.painter(),
            at(head, 0., 15., 18., 18.),
            tool.icon(),
            p.accent,
        );
        ui.painter().text(
            head.left_center() + vec2(30., 0.),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(16.),
            p.text,
        );
        let status = if e.failed.is_some() {
            "预览失败"
        } else if e.tool_pending_visual() {
            "处理中…"
        } else if e.canvas.split {
            "分屏对比中"
        } else if tool == Tool::Stamp {
            e.tools.stamp_status()
        } else {
            ""
        };
        if !status.is_empty() {
            let label = ui.painter().text(
                head.right_center() - vec2(36., 0.),
                Align2::RIGHT_CENTER,
                status,
                FontId::proportional(13.),
                p.secondary,
            );
            ui.painter().circle_filled(
                label.left_center() - vec2(10., 0.),
                3.,
                if e.failed.is_some() {
                    p.danger
                } else {
                    p.accent
                },
            );
        }
        let close = button(
            ui,
            at(head, head.width() - 26., 10., 28., 28.),
            "x",
            "",
            "关闭工具，有改动时选择应用或放弃",
            if e.tool_pending {
                Look::Off
            } else {
                Look::Flat
            },
        )
        .clicked();
        let footer = r.height() - Self::TOOL_FOOTER;
        for y in [TOOLBAR, footer] {
            line(ui, r.min + vec2(0., y), r.min + vec2(r.width(), y));
        }
        let work = at(
            r,
            INSET,
            TOOLBAR + 1.,
            r.width() - INSET - 1.,
            (footer - TOOLBAR - 2.).max(1.),
        );
        let mut panel = ui.new_child(egui::UiBuilder::new().max_rect(work));
        panel.set_clip_rect(work);
        let action = egui::ScrollArea::vertical()
            .id_salt(tool)
            .auto_shrink([false, false])
            .show(&mut panel, |ui| {
                ui.set_width(INSPECTOR_CONTENT);
                ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
                ui.add_space(20.);
                let action = e.tools.panel(ui, tool);
                if matches!(tool, Tool::Stamp | Tool::Repair) {
                    ui.add_space(12.);
                    ui.label(
                        egui::RichText::new(format!("修复记录共 {} 笔", e.tools.repair_count))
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
        if close {
            self.request_tool_exit();
        }
        if self.editor.activity.manual().is_some() {
            self.tool_footer(ui);
        }
    }
}
