use super::{widgets::*, Action, Tool, Tools};
use crate::{adjust::slider, tools::Mode};
use egui::{Key, Ui};

impl Tools {
    pub(in crate::tools) fn liquify_panel(&mut self, ui: &mut Ui, tool: Tool) -> Option<Action> {
        let comparing = std::mem::take(&mut self.comparing);
        let mut action = None;
        for modes in [
            [
                (Mode::Push, "推挤"),
                (Mode::PushLeft, "左推"),
                (Mode::Reconstruct, "重建"),
            ],
            [
                (Mode::Smooth, "平滑"),
                (Mode::Twirl, "旋转"),
                (Mode::Pucker, "收缩"),
            ],
            [
                (Mode::Bloat, "膨胀"),
                (Mode::Freeze, "冻结"),
                (Mode::Thaw, "解冻"),
            ],
        ] {
            choices(ui, &mut self.mode, modes);
            ui.add_space(4.);
        }
        ui.add_space(2.);
        slider(ui, "画笔大小", &mut self.size, 5.0..=240.0, 32., 0);
        ui.add_space(6.);
        slider(ui, "压力", &mut self.pressure, 1.0..=100.0, 65., 0);
        ui.add_space(6.);
        slider(ui, "速率", &mut self.rate, 1.0..=100.0, 60., 0);
        ui.add_space(6.);
        if switch(ui, "固定边缘", &mut self.pin_edges) {
            action = Some(Action::SetPinEdges {
                pin_edges: self.pin_edges,
            });
        }
        ui.add_space(4.);
        switch(ui, "显示保护蒙版", &mut self.show_mask);
        ui.add_space(4.);
        switch(ui, "显示变形网格", &mut self.show_mesh);
        ui.add_space(8.);
        let label = if self.local_masks_pending {
            "正在识别人物与背景…"
        } else {
            "AI 一键保护 / 冻结蒙版"
        };
        caption(ui, label, MUTED, 14.67);
        ui.add_space(4.);
        let active = self.liquify.is_active();
        let frozen = self.mask.is_some();
        let [face, organs, person] = cells(ui, 24.67, 4.);
        ui.add_space(4.);
        let [background, invert, clear] = cells(ui, 24.67, 4.);
        for (rect, label, command) in [
            (face, "保护人脸", Action::FreezeFace),
            (organs, "保护五官", Action::FreezeOrgans),
            (person, "保护人物", Action::FreezePerson),
            (background, "保护背景", Action::FreezeBackground),
        ] {
            if button(ui, rect, label, Kind::Command, !self.local_masks_pending).clicked() {
                action = Some(command);
            }
        }
        if button(ui, invert, "反选冻结", Kind::Command, true).clicked() {
            action = Some(Action::InvertFreeze);
        }
        if button(ui, clear, "清除冻结", Kind::Command, frozen).clicked() {
            action = Some(Action::ClearFreeze);
        }
        ui.add_space(8.);
        let [restore, reduce, compare] = cells(ui, 24.67, 4.);
        if button(ui, restore, "还原变形", Kind::Command, active)
            .on_hover_text("仅还原变形，保留冻结区域和固定边缘")
            .clicked()
        {
            action = Some(Action::ScaleWarp { factor: 0. });
        }
        if button(ui, reduce, "全局减弱 50%", Kind::Command, active)
            .on_hover_text("将当前全部液化变形幅度等比减弱 50%")
            .clicked()
        {
            action = Some(Action::ScaleWarp { factor: 0.5 });
        }
        let held = button(ui, compare, "按住对比", Kind::Command, active)
            .on_hover_text("按住仅隐藏手工液化，保留调色、修复和图章");
        let down = held.is_pointer_button_down_on() || comparing;
        let focused = held.has_focus();
        self.comparing = active
            && ui.is_enabled()
            && ui.input(|i| {
                i.focused
                    && ((down
                        && i.pointer.primary_down()
                        && i.pointer
                            .interact_pos()
                            .is_some_and(|p| compare.contains(p)))
                        || (focused && (i.key_down(Key::Space) || i.key_down(Key::Enter))))
            });
        ui.add_space(8.);
        if self.history_row(ui, tool, active || frozen) {
            action = Some(Action::Reset);
        }
        action
    }
}
