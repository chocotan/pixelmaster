use super::{widgets::*, Action, Tool, Tools};
use crate::{
    adjust::{slider, switch},
    tools::Mode,
    widgets::{button, Look},
};
use egui::{Key, Ui};

impl Tools {
    pub(in crate::tools) fn liquify_panel(
        &mut self,
        ui: &mut Ui,
        _tool: Tool,
        busy: bool,
        tool_pending: bool,
    ) -> Option<Action> {
        let comparing = std::mem::take(&mut self.comparing);
        let visibly_busy = self.is_visibly_busy(tool_pending);
        let freeze_pending = self.is_freeze_pending(tool_pending);
        let mut action = None;
        let mut next_mode = self.mode;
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
            choices(ui, &mut next_mode, modes);
            ui.add_space(4.);
        }
        if next_mode != self.mode {
            self.set_liquify_mode(next_mode);
        }
        let max_size = self.liquify_max_size();
        let default_density = self.liquify_default_density();
        let default_pressure = self.liquify_default_pressure();
        let is_mask_mode = matches!(self.mode, Mode::Freeze | Mode::Thaw);
        let is_push_mode = matches!(self.mode, Mode::Push | Mode::PushLeft);
        group(ui, "画笔", |ui| {
            slider(ui, "画笔大小", &mut self.size, 10.0..=max_size, 200., 0);
            ui.add_space(6.);
            ui.add_enabled_ui(!is_mask_mode, |ui| {
                slider(ui, "密度", &mut self.density, 0.0..=100.0, default_density, 0);
            });
            ui.add_space(6.);
            slider(
                ui,
                "压力",
                &mut self.pressure,
                1.0..=100.0,
                default_pressure,
                0,
            );
            ui.add_space(6.);
            ui.add_enabled_ui(!is_push_mode && !is_mask_mode, |ui| {
                slider(ui, "速率", &mut self.rate, 1.0..=100.0, 80., 0);
            });
            ui.add_space(6.);
            let mut pin = self.pin_edges;
            if ui
                .add_enabled_ui(!visibly_busy, |ui| switch(ui, "固定边缘", &mut pin, None))
                .inner
                && !busy
            {
                self.pin_edges = pin;
                self.liquify.set_pin_edges(pin);
                action = Some(Action::SetPinEdges { pin_edges: pin });
            }
        });
        let active = self.liquify.is_active();
        let frozen = self.mask.is_some();
        let look = |enabled| if enabled { Look::Box } else { Look::Off };
        group(ui, "保护与预览", |ui| {
            switch(ui, "显示保护蒙版", &mut self.show_mask, None);
            ui.add_space(4.);
            switch(ui, "显示变形网格", &mut self.show_mesh, None);
            ui.add_space(8.);
            let freeze_busy = self.local_masks_pending || freeze_pending;
            let label = if freeze_pending {
                "正在识别并生成保护蒙版…"
            } else if self.local_masks_pending {
                "正在识别人物与背景…"
            } else {
                "AI 一键保护 / 冻结蒙版"
            };
            caption(ui, label);
            ui.add_space(6.);
            let [face, organs, person] = cells(ui, 34., 6.);
            ui.add_space(6.);
            let [background, invert, clear] = cells(ui, 34., 6.);
            for (rect, label, command) in [
                (face, "保护人脸", Action::FreezeFace),
                (organs, "保护五官", Action::FreezeOrgans),
                (person, "保护人物", Action::FreezePerson),
                (background, "保护背景", Action::FreezeBackground),
            ] {
                if button(ui, rect, "", label, "", look(!freeze_busy && !visibly_busy)).clicked()
                    && !busy
                {
                    action = Some(command);
                }
            }
            if button(ui, invert, "", "反选冻结", "", look(!visibly_busy)).clicked() && !busy {
                action = Some(Action::InvertFreeze);
            }
            if button(ui, clear, "", "清除冻结", "", look(frozen && !visibly_busy)).clicked()
                && !busy
            {
                action = Some(Action::ClearFreeze);
            }
        });
        ui.add_space(14.);
        let [restore, reduce, compare] = cells(ui, 30., 6.);
        if button(
            ui,
            restore,
            "",
            "还原变形",
            "仅还原变形，保留冻结区域和固定边缘",
            look(active && !visibly_busy),
        )
        .clicked()
            && !busy
        {
            action = Some(Action::ScaleWarp { factor: 0. });
        }
        if button(
            ui,
            reduce,
            "",
            "全局减弱 50%",
            "将当前全部液化变形幅度等比减弱 50%",
            look(active && !visibly_busy),
        )
        .clicked()
            && !busy
        {
            action = Some(Action::ScaleWarp { factor: 0.5 });
        }
        let held = button(
            ui,
            compare,
            "",
            "按住对比",
            "按住仅隐藏手工液化，保留调色、修复和图章",
            look(active),
        );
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
                        || (focused && i.key_down(Key::Space)))
            });
        action
    }
}
