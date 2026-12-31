use super::{widgets::*, Action, Tool, Tools};
use crate::{
    adjust::{slider, switch},
    i18n::is_en,
    tools::{Blend, RepairMode, Sample},
    widgets::{button, Look},
};
use egui::{Key, Ui};

impl Tools {
    pub(in crate::tools) fn repair_panel(
        &mut self,
        ui: &mut Ui,
        tool: Tool,
        _busy: bool,
        _tool_pending: bool,
    ) -> Option<Action> {
        let stamp = tool == Tool::Stamp;
        if !stamp {
            if segmented_choice(
                ui,
                "repair-mode",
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
        }
        group(ui, "画笔", |ui| {
            if stamp {
                caption(ui, "混合模式");
                ui.add_space(4.);
                pills(
                    ui,
                    &mut self.blend,
                    [
                        (Blend::Normal, "正常"),
                        (Blend::Multiply, "叠底"),
                        (Blend::Screen, "滤色"),
                    ],
                );
                ui.add_space(4.);
                pills(
                    ui,
                    &mut self.blend,
                    [
                        (Blend::Darken, "变暗"),
                        (Blend::Lighten, "变亮"),
                    ],
                );
                ui.add_space(10.);
            }
            slider(ui, "画笔大小", &mut self.repair_size, 1.0..=250.0, 24., 0);
            ui.add_space(12.);
            slider(ui, "硬度", &mut self.hardness, 0.0..=100.0, 65., 0);
            ui.add_space(12.);
            slider(ui, "不透明度", &mut self.opacity, 1.0..=100.0, 85., 0);
        });
        if sampling {
            group(ui, "取样与预览", |ui| {
                if switch(ui, "对齐取样", &mut self.aligned, None) {
                    self.stamp.offset = None;
                    self.patch.offset = None;
                    self.message = "";
                }
                ui.add_space(7.);
                switch(ui, "显示取样参考线", &mut self.guides, None);
                ui.add_space(7.);
                switch(ui, "源纹理预览", &mut self.preview, None);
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
            });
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
        let mut main = row(ui, 40.);
        let mut right_button = |width: f32| {
            let mut r = main;
            r.min.x = r.max.x - width;
            main.max.x = r.min.x - 6.;
            r
        };
        if !self.picking
            && self.aligned
            && sample.offset.is_some()
            && button(
                ui,
                right_button(if is_en() { 96. } else { 88. }),
                "rotate-ccw",
                "重置对齐",
                "重置对齐偏移，下一笔从原取样点开始",
                Look::Flat,
            )
            .clicked()
        {
            sample.offset = None;
            self.message = "";
        }
        if !stamp
            && sample.source.is_some()
            && button(
                ui,
                right_button(if is_en() { 72. } else { 68. }),
                "",
                "恢复自动",
                "",
                Look::Flat,
            )
            .clicked()
        {
            *sample = Sample::default();
            self.picking = false;
            self.message = "";
        }
        if needed {
            self.picking = false;
        }
        let label = if needed {
            "在照片上点击取样"
        } else if self.picking {
            "取消取样"
        } else if sample.source.is_some() {
            "重新取样"
        } else {
            "手动取样"
        };
        let hint = if needed {
            "直接点击照片设置源点，无需按 Alt，再涂抹目标区域。"
        } else if self.picking {
            "点击照片设置源点，按 Esc 取消取样。"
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
            "crosshair",
            label,
            hint,
            if needed || self.picking {
                Look::Active
            } else {
                Look::Box
            },
        );
        if pick.clicked() {
            if needed {
                self.message = "请直接点击照片设置取样源点。";
            } else {
                self.picking = !self.picking;
                self.message = "";
            }
        }
        if stamp && !needed && pick.secondary_clicked() {
            *sample = Sample::default();
            self.picking = false;
            self.message = "";
        }
        ui.add_space(6.);
        if !self.message.is_empty() {
            caption(ui, self.message);
        } else if needed || self.picking {
            caption(ui, "点击照片设置取样源点");
        } else if let Some(p) = sample.source {
            caption(
                ui,
                &if is_en() {
                    format!("Sample  {:.1}% · {:.1}%", p.x * 100., p.y * 100.)
                } else {
                    format!("取样点  {:.1}% · {:.1}%", p.x * 100., p.y * 100.)
                },
            );
        }
    }
}
