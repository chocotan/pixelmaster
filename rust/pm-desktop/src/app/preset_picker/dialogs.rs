//! Frame-level hover restoration and rename/delete dialogs.
use super::{is_en, library::remove_preset, tr, tr_str, Desktop, PresetUiState, QUICK_CATEGORIES};
use crate::library::widgets::Palette;
use egui::{vec2, Id, Key, Sense};

const RENAME_NAME_INPUT_ID: &str = "pm-rename-preset-name-input";

impl Desktop {
    fn rename_preset_modal(&mut self, ctx: &egui::Context, p: Palette) {
        let handle = PresetUiState::handle(ctx);
        let Some(mut state) = handle.lock().ok().and_then(|mut st| st.rename_modal.take()) else {
            return;
        };
        let mut cancel = false;
        let mut confirm = false;
        let modal = p.dialog(Id::new("rename-preset")).show(ctx, |ui| {
            ui.set_width(360.);
            ui.spacing_mut().item_spacing = vec2(8., 8.);
            ui.heading(tr("重命名与分类"));
            let (name_rect, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let resp = p.input(
                ui,
                name_rect,
                Id::new(RENAME_NAME_INPUT_ID),
                &mut state.name,
                "预设名称…",
                false,
            );
            if !state.focus_requested {
                resp.request_focus();
                state.focus_requested = true;
            }
            let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(p.subtle, tr("分类"));
                for &cat in &QUICK_CATEGORIES {
                    if ui
                        .selectable_label(state.category.trim() == cat, tr(cat))
                        .clicked()
                    {
                        state.category = cat.into();
                    }
                }
            });
            let valid = !state.name.trim().is_empty();
            if enter && valid {
                confirm = true;
            }
            ui.add_space(4.);
            let (footer_rect, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let save_r = footer_rect.with_min_x(footer_rect.right() - 96.);
            let cancel_r = footer_rect
                .with_min_x(save_r.left() - 88.)
                .with_max_x(save_r.left() - 8.);
            if p.button(ui, cancel_r, "取消", false, 6, true).clicked() {
                cancel = true;
            }
            if p.button(ui, save_r, "确定", true, 6, valid).clicked() && valid {
                confirm = true;
            }
        });
        if cancel || modal.should_close() {
            return;
        }
        if !confirm {
            if let Ok(mut st) = handle.lock() {
                st.rename_modal = Some(state);
            }
            return;
        }
        let mut updated = state.original;
        updated.name = state.name.trim().to_owned();
        let cat = state.category.trim();
        updated.category = (!cat.is_empty()).then(|| cat.to_owned());
        match updated.save(&state.path) {
            Ok(()) => {
                self.notify(if is_en() {
                    format!("Preset updated to \"{}\"", updated.name)
                } else {
                    format!("预设已更新为「{}」", updated.name)
                });
                self.reload_presets_with_ctx(ctx);
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to rename preset · {err:#}")
                } else {
                    format!("重命名预设失败 · {err:#}")
                });
            }
        }
    }

    /// Runs every frame from `Desktop::dialogs(ctx)`: guarantees hover preview restores cleanly
    /// whenever the pointer leaves or switches panels, and renders Rename / Delete modals.
    pub(in crate::app) fn preset_picker(&mut self, ctx: &egui::Context) {
        self.restore_hover_preview_if_needed(ctx, false);

        let p = Palette::get(ctx);
        self.rename_preset_modal(ctx, p);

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
        let Some((path, preset)) = list.iter().find(|(path, _)| path == selected).cloned() else {
            self.workspace.delete_preset = None;
            return;
        };
        let mut cancel = false;
        let mut delete = false;
        let modal = p.dialog(Id::new("delete-preset")).show(ctx, |ui| {
            ui.set_width(320.);
            ui.spacing_mut().item_spacing = vec2(8., 8.);
            ui.heading(tr("删除预设？"));
            ui.label(if is_en() {
                format!("Permanently delete preset \"{}\"?", preset.name)
            } else {
                format!("将永久删除预设「{}」。", preset.name)
            });
            ui.colored_label(p.subtle, tr_str(&preset.scope_summary()).as_ref());
            if let Some(file) = path.file_name() {
                ui.weak(file.to_string_lossy().as_ref());
            }
            ui.add_space(4.);
            let (footer_rect, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let del_r = footer_rect.with_min_x(footer_rect.right() - 96.);
            let cancel_r = footer_rect
                .with_min_x(del_r.left() - 88.)
                .with_max_x(del_r.left() - 8.);
            if p.button(ui, cancel_r, "取消", false, 6, true).clicked() {
                cancel = true;
            }
            if p.button(ui, del_r, "确认删除", true, 6, true).clicked() {
                delete = true;
            }
        });
        if cancel || modal.should_close() {
            self.workspace.delete_preset = None;
        } else if delete {
            self.workspace.delete_preset = None;
            match remove_preset(&path, &preset) {
                Ok(()) => {
                    self.notify(if is_en() {
                        format!("Deleted preset \"{}\"", preset.name)
                    } else {
                        format!("已删除预设「{}」", preset.name)
                    });
                    self.reload_presets_with_ctx(ctx);
                }
                Err(err) => {
                    self.error = Some(if is_en() {
                        format!("Failed to delete preset · {err:#}")
                    } else {
                        format!("删除预设失败 · {err:#}")
                    });
                }
            }
        }
    }
}
