use super::*;
use crate::{
    layout,
    library::widgets::Palette,
    widgets::{at, button, card, line, Look},
};
use egui::{vec2, Align2, FontId, Rect, Ui};

impl Desktop {
    pub(super) fn manual_panel(&mut self, ctx: &egui::Context, tool: Tool) {
        let p = Palette::get(ctx);
        let mut action = None;
        let mut switch = None;
        let mut close = None;
        let e = &mut self.editor;
        let photo = &self.doc.as_ref().unwrap().project.photos[e.index];
        e.tools.can_undo = photo.history.can_undo();
        e.tools.can_redo = photo.history.can_redo();
        let repair = tool != Tool::Liquify;
        let modal = self.leave.is_some()
            || self.export.open
            || self.workspace.sync
            || self.workspace.remove.is_some()
            || self.workspace.preset_name.is_some();
        egui::SidePanel::left("properties")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_width(layout::PROPERTIES)
            .resizable(false)
            .show(ctx, |ui| {
                if e.info.is_none() || modal {
                    ui.disable();
                }
                if !e.tool_pending {
                    close = e.tools.shortcuts(ui, tool);
                }
                let r = ui.max_rect();
                line(ui, r.right_top(), r.right_bottom());
                switch = tool_switch(ui, at(r, 8., 8., r.width() - 17., 40.), Some(tool));
                for dy in [56., 94., r.height() - layout::PANEL_FOOTER] {
                    line(ui, r.min + vec2(0., dy), r.min + vec2(r.width() - 1., dy));
                }
                let mut title = match tool {
                    Tool::Liquify => "液化属性",
                    Tool::Stamp => "仿制图章",
                    Tool::Repair => "修复",
                }
                .to_owned();
                if repair && e.tools.repair_count > 0 {
                    title.push_str(&format!(" ({})", e.tools.repair_count));
                }
                if e.canvas.split {
                    title.push_str(" · 分屏对比中");
                }
                ui.painter().text(
                    r.min + vec2(12., 75.),
                    Align2::LEFT_CENTER,
                    title,
                    FontId::proportional(12.),
                    p.text,
                );
                if button(
                    ui,
                    at(r, 214., 62., 26., 26.),
                    "x",
                    "",
                    "应用当前修改并关闭",
                    Look::Flat,
                )
                .clicked()
                {
                    close = Some(true);
                }
                let footer = r.height() - layout::PANEL_FOOTER;
                let scroll_bottom = if repair { footer - 47. } else { footer };
                let work = at(r, 12., 95., r.width() - 13., (scroll_bottom - 95.).max(1.));
                let mut panel = ui.new_child(egui::UiBuilder::new().max_rect(work));
                panel.set_clip_rect(work);
                egui::ScrollArea::vertical()
                    .id_salt(tool)
                    .auto_shrink([false, false])
                    .show(&mut panel, |ui| {
                        ui.set_width(layout::PROPERTY_CONTENT);
                        ui.add_space(11.);
                        action = e.tools.panel(ui, tool);
                        ui.add_space(10.);
                    });
                if repair {
                    line(
                        ui,
                        r.min + vec2(0., scroll_bottom),
                        r.min + vec2(r.width() - 1., scroll_bottom),
                    );
                    let row = at(r, 10., scroll_bottom + 10., r.width() - 21., 27.);
                    let mut history = ui.new_child(egui::UiBuilder::new().max_rect(row));
                    if e.tools
                        .history_row(&mut history, tool, e.tools.repair_count > 0)
                    {
                        action = Some(tools::Action::ClearRepair);
                    }
                }
                if button(
                    ui,
                    at(r, 10., r.height() - 36., 112., 28.),
                    "",
                    "取消",
                    if repair {
                        "取消本次工具编辑"
                    } else {
                        "取消本次液化 (Esc)"
                    },
                    Look::Box,
                )
                .clicked()
                {
                    close = Some(false);
                }
                if button(
                    ui,
                    at(r, 129., r.height() - 36., 112., 28.),
                    "",
                    "确认",
                    if repair {
                        "应用本次工具编辑"
                    } else {
                        "应用本次液化 (Enter)"
                    },
                    Look::Primary,
                )
                .clicked()
                {
                    close = Some(true);
                }
            });
        if let Some(request) = e.tools.history_request.take() {
            self.history(request);
        }
        if let Some(action) = action {
            self.tool(action);
        }
        if let Some(next) = switch {
            self.activate_tool(next);
        }
        if let Some(accept) = close {
            self.close_tool(accept);
        }
    }
}

pub(super) fn tool_switch(ui: &mut Ui, r: Rect, selected: Option<Tool>) -> Option<Tool> {
    let p = Palette::get(ui.ctx());
    if selected.is_some() {
        ui.painter().rect_filled(r, 8, p.inset);
    } else {
        card(ui, r, p.panel, 8);
    }
    let w = (r.width() - 8.) / Tool::ALL.len() as f32;
    for (i, tool) in Tool::ALL.into_iter().enumerate() {
        let name = tool.label();
        if button(
            ui,
            at(r, 4. + i as f32 * w, (r.height() - 32.) / 2., w - 2., 32.),
            tool.icon(),
            name,
            match tool {
                Tool::Liquify => "手动液化 · [ / ] 调大小，Shift+[ / ] 调压力，Alt 反向",
                Tool::Stamp => "仿制图章 · Alt 点击取样，[ / ] 调大小，空格平移",
                Tool::Repair => "污点修复 / 修补画笔 · [ / ] 调大小，空格平移",
            },
            if selected == Some(tool) {
                Look::Primary
            } else {
                Look::Flat
            },
        )
        .clicked()
        {
            return Some(tool);
        }
    }
    None
}
