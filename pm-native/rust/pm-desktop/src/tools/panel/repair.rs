use super::{widgets::*, Action, Tool, Tools};
use crate::{
    adjust::slider,
    tools::{Blend, RepairMode, Sample},
};
use egui::{Key, Ui};

impl Tools {
    pub(in crate::tools) fn repair_panel(&mut self, ui: &mut Ui, tool: Tool) -> Option<Action> {
        let stamp = tool == Tool::Stamp;
        if !stamp {
            if choices(
                ui,
                &mut self.repair,
                [
                    (RepairMode::Spot, "污点修复"),
                    (RepairMode::Patch, "修补画笔"),
                ],
            ) {
                self.patch.offset = None;
                self.picking = false;
                self.message = "";
            }
            ui.add_space(8.);
        }
        let sampling = stamp || self.repair == RepairMode::Patch;
        if sampling {
            self.sample_panel(ui, tool);
            ui.add_space(8.);
        }
        if stamp {
            caption(ui, "混合模式", LABEL, 14.67);
            ui.add_space(4.);
            choices(
                ui,
                &mut self.blend,
                [
                    (Blend::Normal, "正常"),
                    (Blend::Multiply, "叠底"),
                    (Blend::Screen, "滤色"),
                    (Blend::Darken, "变暗"),
                    (Blend::Lighten, "变亮"),
                ],
            );
            ui.add_space(8.);
        }
        slider(ui, "画笔大小", &mut self.repair_size, 1.0..=180.0, 16., 0);
        ui.add_space(4.);
        slider(ui, "硬度", &mut self.hardness, 0.0..=100.0, 65., 0);
        ui.add_space(4.);
        slider(ui, "不透明度", &mut self.opacity, 1.0..=100.0, 85., 0);
        ui.add_space(8.);
        if sampling {
            let divider = row(ui, 1.);
            ui.painter().rect_filled(divider, 0., BORDER);
            ui.add_space(8.);
            if switch(ui, "对齐取样", &mut self.aligned) {
                self.stamp.offset = None;
                self.patch.offset = None;
                self.message = "";
            }
            ui.add_space(4.);
            switch(ui, "显示取样参考线", &mut self.guides);
            ui.add_space(4.);
            switch(ui, "源纹理预览", &mut self.preview);
            if self.preview {
                ui.add_space(4.);
                let old = self.preview_opacity;
                let arrow = ui.input(|i| {
                    [
                        Key::ArrowLeft,
                        Key::ArrowRight,
                        Key::ArrowUp,
                        Key::ArrowDown,
                    ]
                    .into_iter()
                    .any(|k| i.key_pressed(k))
                });
                if slider(
                    ui,
                    "预览不透明度",
                    &mut self.preview_opacity,
                    15.0..=90.0,
                    55.,
                    0,
                ) {
                    let delta = self.preview_opacity - old;
                    self.preview_opacity = if arrow && delta.abs() == 1. {
                        (old + 5. * delta).clamp(15., 90.)
                    } else {
                        (self.preview_opacity / 5.).round() * 5.
                    };
                }
            }
        }
        None
    }

    fn sample_panel(&mut self, ui: &mut Ui, tool: Tool) {
        let stamp = tool == Tool::Stamp;
        let sample = if stamp {
            &mut self.stamp
        } else {
            &mut self.patch
        };
        let needed = stamp && sample.source.is_none();
        let mut main = row(ui, 28.);
        let mut right_button = |width: f32| {
            let mut r = main;
            r.min.x = r.max.x - width;
            main.max.x = r.min.x - 6.;
            r
        };
        if !self.picking
            && self.aligned
            && sample.offset.is_some()
            && button(ui, right_button(68.), "重置对齐", Kind::Align, true)
                .on_hover_text("重置对齐偏移，下一笔从原取样点开始")
                .clicked()
        {
            sample.offset = None;
            self.message = "";
        }
        if !stamp
            && sample.source.is_some()
            && button(ui, right_button(52.), "恢复自动", Kind::Auto, true).clicked()
        {
            *sample = Sample::default();
            self.picking = false;
            self.message = "";
        }
        let label = if needed {
            "在照片上取样"
        } else if self.picking {
            "取消取样"
        } else if sample.source.is_some() {
            "重新取样"
        } else {
            "手动取样"
        };
        let hint = if self.picking {
            "点击照片设置源点，按 Esc 取消取样。"
        } else if needed {
            "点击照片设置源点，再涂抹目标区域。"
        } else if sample.source.is_none() {
            "当前自动匹配纹理，按 Alt 点击可指定源点。"
        } else if stamp {
            "按 Alt 点击可重新取样，右键点击此按钮清除取样。"
        } else {
            "涂抹目标区域，按 Alt 点击可重新取样。"
        };
        let pick = button(
            ui,
            main,
            label,
            Kind::Sample(needed || self.picking),
            !needed,
        )
        .on_hover_text(hint);
        if pick.clicked() {
            self.picking = !self.picking;
            self.message = "";
        }
        if stamp && !needed && pick.secondary_clicked() {
            *sample = Sample::default();
            self.picking = false;
            self.message = "";
        }
        ui.add_space(6.);
        if !self.message.is_empty() {
            caption(ui, self.message, LABEL, 17.875);
        } else if needed || self.picking {
            caption(ui, "等待选择源点", LABEL, 17.875);
        } else if let Some(p) = sample.source {
            caption(
                ui,
                &format!("取样点  {:.1}% · {:.1}%", p.x * 100., p.y * 100.),
                LABEL,
                17.875,
            );
        } else {
            caption(ui, "当前自动匹配纹理。", LABEL, 17.875);
        }
    }
}
