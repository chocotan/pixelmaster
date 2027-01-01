//! Save a modular preset, including group selection and overwrite confirmation.
use super::{
    is_en, library::write_modular_preset, tr, Desktop, InspectorTab, PresetGroups, PresetUiState,
    SaveModalState, QUICK_CATEGORIES,
};
use crate::library::widgets::Palette;
use egui::{vec2, Id, Key, Sense, Ui};
use pm_engine::presets;
use std::path::{Path, PathBuf};

const SAVE_NAME_INPUT_ID: &str = "pm-save-preset-name-input";

impl SaveModalState {
    fn for_selection(inspector: InspectorTab, modified_groups: PresetGroups) -> Self {
        let (eligible, fallback) = match inspector {
            InspectorTab::Beauty => (PresetGroups::ALL_BEAUTY, PresetGroups::ALL_BEAUTY),
            InspectorTab::Adjust => (PresetGroups::DEFAULT_COLOR, PresetGroups::DEFAULT_COLOR),
            _ => (PresetGroups::ALL_SAFE, PresetGroups::DEFAULT_COLOR),
        };
        let modified = intersect(modified_groups, eligible);
        let default_groups = if modified.is_empty() {
            fallback
        } else {
            modified
        };
        let default_category = if default_groups.has_beauty() && default_groups.has_color() {
            "商业全能"
        } else if default_groups.has_beauty() {
            "人像美颜"
        } else {
            "人像调色"
        };
        Self {
            initialized: true,
            groups: default_groups,
            category: default_category.into(),
            focus_requested: false,
        }
    }

    fn select_groups(&mut self, ui: &mut Ui, p: Palette, modified_groups: PresetGroups) {
        // The quick selection buttons below can also change the category.
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(p.subtle, tr("分类"));
            for &cat in &QUICK_CATEGORIES {
                let selected = self.category.trim() == cat;
                if ui.selectable_label(selected, tr(cat)).clicked() {
                    self.category = cat.into();
                }
            }
        });

        ui.separator();

        // Quick selection bar for modular groups.
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(p.subtle, tr("快捷勾选"));
            if ui.small_button(tr("仅已修改项")).clicked() {
                let m = intersect(modified_groups, PresetGroups::ALL_SAFE);
                self.groups = if m.is_empty() {
                    PresetGroups::DEFAULT_COLOR
                } else {
                    m
                };
            }
            if ui.small_button(tr("调色全选")).clicked() {
                self.groups = PresetGroups::DEFAULT_COLOR;
                self.category = "人像调色".into();
            }
            if ui.small_button(tr("美颜全选")).clicked() {
                self.groups = PresetGroups::ALL_BEAUTY;
                self.category = "人像美颜".into();
            }
            if ui.small_button(tr("调色+美颜全能")).clicked() {
                self.groups = PresetGroups::ALL_SAFE;
                self.category = "商业全能".into();
            }
        });

        // Two-column modular checkboxes (Color left | Portrait Beauty right).
        ui.columns(2, |cols| {
            cols[0].colored_label(p.accent, tr("全局调色参数"));
            self.checkboxes(&mut cols[0], modified_groups, PresetGroups::COLOR_ITEMS);
            cols[1].colored_label(p.accent, tr("人像美颜参数"));
            self.checkboxes(&mut cols[1], modified_groups, PresetGroups::BEAUTY_ITEMS);
        });

        if self.groups.contains(PresetGroups::LENS) {
            ui.colored_label(p.warning, tr("镜头光学矫正将覆盖目标的自动裁切与畸变设置"));
        }
    }

    fn checkboxes(
        &mut self,
        ui: &mut Ui,
        modified_groups: PresetGroups,
        entries: &[(PresetGroups, &'static str, &'static str)],
    ) {
        for &(group, label, tip) in entries {
            let mut checked = self.groups.contains(group);
            let modified = modified_groups.contains(group);
            let label_t = tr(label);
            let display = if modified {
                format!("{label_t}  ●")
            } else {
                label_t.into()
            };
            if ui
                .checkbox(&mut checked, display)
                .on_hover_text(tr(tip))
                .changed()
            {
                self.groups.set(group, checked);
            }
        }
    }
}

#[derive(Default)]
struct SaveActions {
    cancel: bool,
    save_new: bool,
    save_overwrite: Option<PathBuf>,
}

fn save_actions(
    ui: &mut Ui,
    p: Palette,
    name: &str,
    existing_same_name: Option<&Path>,
    groups: PresetGroups,
    enter_pressed: bool,
) -> SaveActions {
    let mut cancel = false;
    let mut save_new = false;
    let mut save_overwrite: Option<PathBuf> = None;

    if existing_same_name.is_some() {
        ui.colored_label(
            p.warning,
            if is_en() {
                format!(
                    "A preset named \"{}\" already exists. Overwrite it or save a new copy.",
                    name.trim()
                )
            } else {
                format!(
                    "已存在同名预设「{}」，可选择覆盖更新或另存为新副本。",
                    name.trim()
                )
            },
        );
    }
    if groups.is_empty() {
        ui.colored_label(p.warning, tr("请至少勾选一组要保存的参数。"));
    }

    let can_save = !name.trim().is_empty() && !groups.is_empty();
    if enter_pressed && can_save {
        if let Some(path) = existing_same_name {
            save_overwrite = Some(path.to_path_buf());
        } else {
            save_new = true;
        }
    }

    ui.add_space(4.);
    let (footer_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
    if let Some(dup_path) = existing_same_name {
        let overwrite_rect = footer_rect.with_min_x(footer_rect.right() - 114.);
        let copy_rect = footer_rect
            .with_min_x(overwrite_rect.left() - 108.)
            .with_max_x(overwrite_rect.left() - 8.);
        let cancel_rect = footer_rect
            .with_min_x(copy_rect.left() - 84.)
            .with_max_x(copy_rect.left() - 8.);
        if p.button(ui, cancel_rect, "取消", false, 6, true).clicked() {
            cancel = true;
        }
        if p.button(ui, copy_rect, "另存副本", false, 6, can_save)
            .clicked()
            && can_save
        {
            save_new = true;
        }
        if p.button(ui, overwrite_rect, "覆盖更新", true, 6, can_save)
            .clicked()
            && can_save
        {
            save_overwrite = Some(dup_path.to_path_buf());
        }
    } else {
        let save_rect = footer_rect.with_min_x(footer_rect.right() - 104.);
        let cancel_rect = footer_rect
            .with_min_x(save_rect.left() - 92.)
            .with_max_x(save_rect.left() - 8.);
        if p.button(ui, cancel_rect, "取消", false, 6, true).clicked() {
            cancel = true;
        }
        if p.button(ui, save_rect, "保存预设", true, 6, can_save)
            .clicked()
            && can_save
        {
            save_new = true;
        }
    }
    SaveActions {
        cancel,
        save_new,
        save_overwrite,
    }
}

impl Desktop {
    pub(in crate::app) fn save_preset(&mut self, ctx: &egui::Context, p: Palette) {
        let Some(mut name) = self.workspace.preset_name.take() else {
            let handle = PresetUiState::handle(ctx);
            if let Ok(mut st) = handle.lock() {
                st.save_modal.initialized = false;
            }
            return;
        };
        let Some(photo) = self.photo().cloned() else {
            return;
        };
        let is_raw = self.photo_is_raw();
        let modified_groups = PresetGroups::modified_on(&photo.params, &photo.curves, is_raw);

        let handle = PresetUiState::handle(ctx);
        let mut modal_state = handle
            .lock()
            .map(|mut st| {
                if !st.save_modal.initialized {
                    st.save_modal =
                        SaveModalState::for_selection(self.workspace.inspector, modified_groups);
                }
                st.save_modal.clone()
            })
            .unwrap_or_default();

        // Find any existing user preset with identical trimmed name for duplicate guard.
        let trimmed = name.trim().to_owned();
        let existing_same_name = self.workspace.presets.as_ref().and_then(|list| {
            list.iter()
                .find(|(_, pr)| !trimmed.is_empty() && pr.name.trim() == trimmed)
                .map(|(path, _)| path.clone())
        });

        let mut actions = SaveActions::default();
        let modal = p.dialog(Id::new("save-preset")).show(ctx, |ui| {
            ui.set_width(if is_en() { 510. } else { 470. });
            ui.spacing_mut().item_spacing = vec2(8., 8.);
            ui.heading(tr("保存预设"));

            // Name row with auto-focus + Enter submit (#188 dialog discipline).
            let (name_rect, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 34.), Sense::hover());
            let name_resp = p.input(
                ui,
                name_rect,
                Id::new(SAVE_NAME_INPUT_ID),
                &mut name,
                "预设名称",
                false,
            );
            if !modal_state.focus_requested {
                name_resp.request_focus();
                modal_state.focus_requested = true;
            }
            let enter_pressed = name_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));

            modal_state.select_groups(ui, p, modified_groups);
            actions = save_actions(
                ui,
                p,
                &name,
                existing_same_name.as_deref(),
                modal_state.groups,
                enter_pressed,
            );
        });
        let SaveActions {
            cancel,
            save_new,
            save_overwrite,
        } = actions;

        if cancel || modal.should_close() {
            if let Ok(mut st) = handle.lock() {
                st.save_modal.initialized = false;
            }
            return;
        }
        if let Ok(mut st) = handle.lock() {
            st.save_modal = modal_state.clone();
        }
        if !save_new && save_overwrite.is_none() {
            self.workspace.preset_name = Some(name);
            return;
        }
        if let Ok(mut st) = handle.lock() {
            st.save_modal.initialized = false;
        }

        let target_path = save_overwrite
            .clone()
            .unwrap_or_else(|| presets::directory().join(presets::suggested_filename(name.trim())));
        match write_modular_preset(
            &photo,
            is_raw,
            name.trim(),
            Some(modal_state.category.trim().to_owned()),
            modal_state.groups,
            &target_path,
        ) {
            Ok(()) => {
                if save_overwrite.is_some() {
                    self.notify(if is_en() {
                        format!("Updated preset \"{}\"", name.trim())
                    } else {
                        format!("已更新预设「{}」", name.trim())
                    });
                } else {
                    self.notify(if is_en() {
                        format!("Saved preset \"{}\"", name.trim())
                    } else {
                        format!("预设「{}」已保存", name.trim())
                    });
                }
                self.reload_presets_with_ctx(ctx);
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to save preset · {err:#}")
                } else {
                    format!("保存预设失败 · {err:#}")
                });
            }
        }
    }
}

fn intersect(a: PresetGroups, b: PresetGroups) -> PresetGroups {
    let mut out = PresetGroups::NONE;
    for &(g, _, _) in PresetGroups::COLOR_ITEMS
        .iter()
        .chain(PresetGroups::BEAUTY_ITEMS.iter())
    {
        if a.contains(g) && b.contains(g) {
            out.insert(g);
        }
    }
    out
}
