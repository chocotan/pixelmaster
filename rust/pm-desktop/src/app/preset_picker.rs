use super::{Desktop, PhotoEntry};
use crate::{
    layout::{INSET, INSPECTOR_CONTENT, PANEL_FOOTER},
    library::widgets::Palette,
    widgets::{at, button, line, Look},
};
use anyhow::{ensure, Result};
use pm_engine::presets::{self, EditPreset};
use std::{
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

impl Desktop {
    pub(super) fn reload_presets(&mut self) {
        self.workspace.delete_preset = None;
        self.workspace.presets = None;
        if self.photo().is_none() {
            return;
        }
        match presets::list() {
            Ok(list) => self.workspace.presets = Some(list),
            Err(err) => self.error = Some(format!("读取预设失败 · {err:#}")),
        }
    }

    pub(super) fn save_preset(&mut self, ctx: &egui::Context, p: Palette) {
        let Some(mut name) = self.workspace.preset_name.take() else {
            return;
        };
        let Some(photo) = self.photo() else { return };
        let mut cancel = false;
        let mut save = false;
        let modal = p.dialog(egui::Id::new("save-preset")).show(ctx, |ui| {
            ui.heading("保存预设");
            ui.add(egui::TextEdit::singleline(&mut name).hint_text("输入新预设名称…"));
            ui.horizontal(|ui| {
                cancel = ui.button("取消").clicked();
                save = ui
                    .add_enabled(!name.trim().is_empty(), egui::Button::new("保存"))
                    .clicked();
            });
        });
        if cancel || modal.should_close() {
            return;
        }
        if !save {
            self.workspace.preset_name = Some(name);
            return;
        }
        match write_preset(photo, name.trim()) {
            Ok(()) => {
                self.notify("预设已保存");
                if self.workspace.presets.is_some() {
                    self.reload_presets();
                }
            }
            Err(err) => self.error = Some(format!("保存预设失败 · {err:#}")),
        }
    }

    pub(super) fn preset_panel(&mut self, ui: &mut egui::Ui, p: Palette) {
        let r = ui.max_rect();
        let bottom = r.height() - PANEL_FOOTER;
        line(
            ui,
            r.min + egui::vec2(0., bottom),
            r.min + egui::vec2(r.width(), bottom),
        );
        if button(
            ui,
            at(r, r.width() - INSET - 64., 14., 64., 30.),
            "refresh-cw",
            "刷新",
            "重新读取预设目录",
            Look::Flat,
        )
        .clicked()
        {
            self.reload_presets();
        }
        let mut area = ui.new_child(egui::UiBuilder::new().max_rect(at(
            r,
            INSET,
            54.,
            INSPECTOR_CONTENT,
            (bottom - 55.).max(1.),
        )));
        area.set_clip_rect(area.max_rect());
        let Some(list) = &self.workspace.presets else {
            area.weak("预设未载入，请点击刷新。");
            return;
        };
        if list.is_empty() {
            area.weak("暂无预设，可保存当前全局调整。");
            return;
        }
        let mut apply = None;
        egui::ScrollArea::vertical()
            .id_salt("presets")
            .show(&mut area, |ui| {
                for (path, preset) in list {
                    ui.push_id(path, |ui| {
                        ui.horizontal(|ui| {
                            let width = ui.available_width() - ui.spacing().item_spacing.x - 32.;
                            let row = ui.add_sized(
                                [width, 32.],
                                egui::Button::new(&preset.name).truncate(),
                            );
                            if row.on_hover_text(&preset.name).clicked() {
                                apply = Some(preset.clone());
                            }
                            let (_, rect) = ui.allocate_space(egui::Vec2::splat(32.));
                            if p.icon_button(ui, rect, "trash-2", "删除预设").clicked() {
                                self.workspace.delete_preset = Some(path.clone());
                            }
                        });
                    });
                }
            });
        if let Some(preset) = apply {
            self.apply_preset(&preset, false);
        }
    }

    pub(super) fn preset_picker(&mut self, ctx: &egui::Context) {
        if self.photo().is_none() {
            self.workspace.presets = None;
        }
        let Some(list) = &self.workspace.presets else {
            self.workspace.delete_preset = None;
            return;
        };
        let Some(selected) = &self.workspace.delete_preset else {
            return;
        };
        let p = Palette::get(ctx);
        let Some((path, preset)) = list.iter().find(|(path, _)| path == selected) else {
            self.workspace.delete_preset = None;
            return;
        };
        let mut cancel = false;
        let mut delete = false;
        let modal = p.dialog(egui::Id::new("delete-preset")).show(ctx, |ui| {
            ui.set_width(300.);
            ui.heading("删除预设？");
            ui.label(format!("将永久删除预设「{}」。", preset.name));
            if let Some(file) = path.file_name() {
                ui.weak(file.to_string_lossy().as_ref());
            }
            ui.horizontal(|ui| {
                cancel = ui.button("取消").clicked();
                delete = ui.button("删除").clicked();
            });
        });
        if cancel || modal.should_close() {
            self.workspace.delete_preset = None;
        } else if delete {
            self.workspace.delete_preset = None;
            match remove_preset(path, preset) {
                Ok(()) => {
                    self.notify("预设已删除");
                    self.reload_presets();
                }
                Err(err) => self.error = Some(format!("删除预设失败 · {err:#}")),
            }
        }
    }
}

fn write_preset(photo: &PhotoEntry, name: &str) -> Result<()> {
    let preset = EditPreset::capture(name.into(), photo.params, photo.curves.clone())?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    preset.save(&presets::directory().join(format!("edit-{stamp}.pmpreset")))
}

fn remove_preset(path: &Path, selected: &EditPreset) -> Result<()> {
    let dir = presets::directory();
    ensure!(
        path.parent() == Some(dir.as_path())
            && path.extension().is_some_and(|ext| ext == "pmpreset")
            && dir.symlink_metadata()?.is_dir()
            && path.symlink_metadata()?.is_file()
            && path.canonicalize()?.parent() == Some(dir.canonicalize()?.as_path()),
        "只能删除原生预设目录中的普通 .pmpreset 文件"
    );
    let current = EditPreset::load(path)?;
    ensure!(
        current.version == selected.version
            && current.name == selected.name
            && current.adjustments == selected.adjustments
            && current.curves == selected.curves,
        "预设已在外部更改，请重新打开预设列表"
    );
    std::fs::remove_file(path)?;
    Ok(())
}
