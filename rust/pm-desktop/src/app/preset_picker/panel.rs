//! Preset inspector, in display order. Dispatch clicks before hover previews.
use super::apply::BatchPreset;
use super::{
    cards::render_preset_card, is_en, tr, tr_str, ActivePreset, CardAction, Desktop, EditPreset,
    FilterTab, PresetEntry, PresetUiState, RenameModalState,
};
use crate::{
    layout::{INSET, INSPECTOR_CONTENT},
    library::widgets::Palette,
    style,
    widgets::{at, button_with_id, line, Look},
};
use egui::{pos2, vec2, Align2, FontId, Id, Key, Rect, Sense, Stroke, Ui};
use pm_engine::presets;
use std::{collections::BTreeSet, sync::Mutex};

const SEARCH_INPUT_ID: &str = "pm-preset-search-input";

impl Desktop {
    pub(in crate::app) fn preset_panel(&mut self, ui: &mut Ui, p: Palette) {
        let ctx = ui.ctx().clone();
        let r = ui.max_rect();
        let bottom = r.height() - 8.;
        line(ui, r.min + vec2(0., 44.), r.min + vec2(r.width(), 44.));
        let has_photo = self.preset_header(ui, &ctx, r);

        let mut area = ui.new_child(egui::UiBuilder::new().max_rect(at(
            r,
            INSET,
            52.,
            r.width() - INSET - 1.,
            (bottom - 52.).max(1.),
        )));
        area.set_clip_rect(area.max_rect());

        if !has_photo {
            area.weak(tr("请先打开一张照片。"));
            return;
        }
        if self.workspace.presets.is_none() {
            self.reload_presets_with_ctx(&ctx);
        }

        let handle = PresetUiState::handle(&ctx);
        let (filter, query, skipped, active_opt, builtin_favs) = {
            let Ok(mut st) = handle.lock() else { return };
            let favs = st.ensure_builtin_favorites().clone();
            let active = st.active.clone();
            (
                st.filter,
                st.query.clone(),
                st.skipped_corrupt,
                active,
                favs,
            )
        };

        let (filter, query) = search_filters(&mut area, p, filter, query);
        if let Ok(mut st) = handle.lock() {
            st.filter = filter;
            st.query = query.clone();
        }

        let Some(photo) = self.photo() else { return };
        let cur_photo_path = photo.path.clone();
        let selected_count = self.strip.selected.len();
        let active = active_opt
            .as_ref()
            .filter(|a| a.photo_path == cur_photo_path);
        if let Some(active) = active {
            self.active_card(&mut area, p, &ctx, active, selected_count);
        }

        if skipped > 0 {
            area.colored_label(
                p.subtle,
                if is_en() {
                    format!("Note: skipped {skipped} corrupted or oversized preset file(s)")
                } else {
                    format!("提示：预设目录中有 {skipped} 个损坏或超限文件已跳过")
                },
            );
            area.add_space(4.);
        }

        let query_lc = query.trim().to_lowercase();
        let sections = self.preset_sections(filter, &query_lc, &builtin_favs);
        let active_id = active.map(|a| a.id.as_str());
        let thumb_tex = self.strip.cached_thumbnail(&cur_photo_path);

        let mut hovered_entry: Option<(String, EditPreset)> = None;
        let mut action: Option<CardAction> = None;

        if sections.is_empty() {
            area.add_space(16.);
            area.vertical_centered(|ui| {
                let msg = if !query_lc.is_empty() {
                    tr("没有匹配的预设")
                } else if filter == FilterTab::Favorites {
                    tr("暂无收藏预设")
                } else {
                    tr("暂无自定义预设")
                };
                ui.colored_label(p.subtle, msg);
            });
        } else {
            egui::ScrollArea::vertical()
                .id_salt("presets-studio-list")
                .auto_shrink([false, false])
                .show(&mut area, |ui| {
                    ui.set_width(INSPECTOR_CONTENT);
                    for (sec_idx, (group_title, items)) in sections.iter().enumerate() {
                        if sec_idx > 0 {
                            ui.add_space(8.);
                        }
                        let (head_rect, _) =
                            ui.allocate_exact_size(vec2(ui.available_width(), 20.), Sense::hover());
                        ui.painter().text(
                            head_rect.left_center(),
                            Align2::LEFT_CENTER,
                            group_title,
                            FontId::proportional(11.5),
                            p.subtle,
                        );
                        ui.painter().text(
                            head_rect.right_center() - vec2(2., 0.),
                            Align2::RIGHT_CENTER,
                            format!("{}", items.len()),
                            FontId::monospace(10.5),
                            p.muted,
                        );
                        ui.add_space(3.);

                        for entry in items {
                            let id = entry.id();
                            let is_active = active_id == Some(id.as_str());
                            let is_fav = entry.is_favorite(&builtin_favs);
                            let (card_hovered, card_action) = render_preset_card(
                                ui,
                                p,
                                entry,
                                is_active,
                                is_fav,
                                thumb_tex,
                                selected_count,
                            );
                            if card_hovered {
                                hovered_entry = Some((id, entry.preset().clone()));
                            }
                            if card_action.is_some() {
                                action = card_action;
                            }
                            ui.add_space(4.);
                        }
                    }
                    ui.add_space(8.);
                });
        }

        if let Some(action) = action {
            self.dispatch_preset_action(&ctx, &handle, action);
        } else if let Some((id, preset)) = hovered_entry {
            self.preview_preset_hover(&ctx, &id, &preset);
        }
    }

    fn preset_header(&mut self, ui: &mut Ui, ctx: &egui::Context, r: Rect) -> bool {
        // Header actions: [+ 保存] + [导入] + [刷新]
        let has_photo = self.photo().is_some();
        let refresh_w = if is_en() { 64. } else { 54. };
        let import_w = if is_en() { 62. } else { 54. };
        let save_w = if is_en() { 56. } else { 54. };
        let refresh_rect = at(r, r.width() - INSET - refresh_w, 11., refresh_w, 26.);
        let import_rect = at(
            r,
            refresh_rect.left() - r.left() - import_w - 4.,
            11.,
            import_w,
            26.,
        );
        let save_rect = at(
            r,
            import_rect.left() - r.left() - save_w - 4.,
            11.,
            save_w,
            26.,
        );
        let save_look = if has_photo && !self.editor.tool_pending {
            Look::Box
        } else {
            Look::Off
        };
        if button_with_id(
            ui,
            ui.id().with("preset-save"),
            save_rect,
            "plus",
            if is_en() { "Save" } else { "保存" },
            "保存预设",
            save_look,
        )
        .clicked()
            && has_photo
            && !self.editor.tool_pending
        {
            self.workspace.preset_name = Some(String::new());
        }
        if button_with_id(
            ui,
            ui.id().with("preset-import"),
            import_rect,
            "file-up",
            "导入",
            "导入外部 .pmpreset 或 Lightroom .xmp 预设",
            Look::Flat,
        )
        .clicked()
        {
            self.import_presets_dialog(ctx);
        }
        if button_with_id(
            ui,
            ui.id().with("preset-refresh"),
            refresh_rect,
            "refresh-cw",
            "刷新",
            "重新扫描预设目录",
            Look::Flat,
        )
        .clicked()
        {
            self.reload_presets_with_ctx(ctx);
        }
        has_photo
    }

    fn active_card(
        &mut self,
        area: &mut Ui,
        p: Palette,
        ctx: &egui::Context,
        active: &ActivePreset,
        selected_count: usize,
    ) {
        let Some(photo) = self.photo() else { return };
        let tweaked = !active.matches(&photo.path, &photo.params, &photo.curves);
        let mut strength_change: Option<f32> = None;
        let mut revert_clicked = false;
        let mut batch_apply_active = false;

        let card_frame = egui::Frame::new()
            .fill(p.chip_selected_bg)
            .stroke(Stroke::new(1.0_f32, p.chip_selected_border))
            .corner_radius(style::R_MD)
            .inner_margin(egui::Margin::symmetric(10, 8));
        card_frame.show(area, |ui| {
            ui.set_width(INSPECTOR_CONTENT - 20.);
            ui.horizontal(|ui| {
                ui.colored_label(p.accent, "●");
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(tr_str(&active.name).as_ref())
                            .strong()
                            .color(p.text)
                            .size(12.5),
                    )
                    .truncate(),
                );
                if tweaked {
                    ui.colored_label(p.subtle, tr("· 已微调"));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (rev_r, _) = ui.allocate_exact_size(vec2(22., 22.), Sense::hover());
                    if p.icon_button(ui, rev_r, "rotate-ccw", "恢复应用此预设前的状态")
                        .clicked()
                    {
                        revert_clicked = true;
                    }
                    if selected_count > 1 {
                        let (batch_r, _) = ui.allocate_exact_size(vec2(22., 22.), Sense::hover());
                        let batch_tip = if is_en() {
                            format!("Apply at current strength to {selected_count} selected photos")
                        } else {
                            format!("按当前强度应用到已选 {selected_count} 张照片")
                        };
                        if p.icon_button(ui, batch_r, "copy-check", &batch_tip)
                            .clicked()
                        {
                            batch_apply_active = true;
                        }
                    }
                });
            });
            ui.add_space(4.);
            let mut strength = active.strength;
            if crate::adjust::slider(ui, "预设强度", &mut strength, 0.0..=150.0, 100.0, 0) {
                strength_change = Some(strength);
            }
        });
        area.add_space(6.);

        if let Some(next_strength) = strength_change {
            self.update_active_preset_strength(ctx, next_strength);
        }
        if revert_clicked {
            self.revert_active_preset(ctx);
        }
        if batch_apply_active {
            self.batch_apply_preset(
                ctx,
                BatchPreset::Current(active, strength_change.unwrap_or(active.strength)),
            );
        }
    }

    fn preset_sections(
        &self,
        filter: FilterTab,
        query_lc: &str,
        builtin_favs: &BTreeSet<String>,
    ) -> Vec<(String, Vec<PresetEntry>)> {
        let mut entries: Vec<PresetEntry> = Vec::new();
        if let Some(user_list) = &self.workspace.presets {
            for (path, preset) in user_list {
                entries.push(PresetEntry::User {
                    path: path.clone(),
                    preset: preset.clone(),
                });
            }
        }
        for b in presets::builtins() {
            entries.push(PresetEntry::Builtin(b));
        }

        entries.retain(|entry| {
            let pr = entry.preset();
            let tab_ok = match filter {
                FilterTab::All => true,
                FilterTab::Color => pr.has_color(),
                FilterTab::Beauty => pr.has_beauty(),
                FilterTab::Builtin => entry.is_builtin(),
                FilterTab::Favorites => entry.is_favorite(builtin_favs),
            };
            if !tab_ok {
                return false;
            }
            if query_lc.is_empty() {
                return true;
            }
            pr.name.to_lowercase().contains(query_lc)
                || tr_str(&pr.name).to_lowercase().contains(query_lc)
                || entry.category_label().to_lowercase().contains(query_lc)
                || entry.summary().to_lowercase().contains(query_lc)
        });

        // Preserve the catalog ordering within each section.
        let mut sections: Vec<(String, Vec<PresetEntry>)> = Vec::new();
        for entry in entries {
            let group = entry.category_label();
            if let Some((_, list)) = sections.iter_mut().find(|(g, _)| g == &group) {
                list.push(entry);
            } else {
                sections.push((group, vec![entry]));
            }
        }
        sections
    }

    fn dispatch_preset_action(
        &mut self,
        ctx: &egui::Context,
        handle: &Mutex<PresetUiState>,
        action: CardAction,
    ) {
        match action {
            CardAction::Apply { id, preset } => self.apply_studio_preset(ctx, id, preset),
            CardAction::BatchApply { preset } => {
                self.batch_apply_preset(ctx, BatchPreset::Library(&preset))
            }
            CardAction::ToggleFavorite(entry) => self.toggle_favorite(ctx, entry),
            CardAction::UpdateWithCurrent(path, preset) => {
                self.update_user_preset_from_current(ctx, &path, &preset);
            }
            CardAction::Rename(path, preset) => {
                self.restore_hover_preview_if_needed(ctx, true);
                if let Ok(mut st) = handle.lock() {
                    st.rename_modal = Some(RenameModalState {
                        path,
                        name: preset.name.clone(),
                        category: preset.category.clone().unwrap_or_else(|| "自定义".into()),
                        original: preset,
                        focus_requested: false,
                    });
                }
            }
            CardAction::DuplicateBuiltin(b) => self.duplicate_builtin(ctx, b),
            CardAction::Export(preset) => self.export_preset_dialog(&preset),
            CardAction::Delete(path) => {
                self.restore_hover_preview_if_needed(ctx, true);
                self.workspace.delete_preset = Some(path);
            }
        }
    }
}

fn search_filters(
    area: &mut Ui,
    p: Palette,
    mut filter: FilterTab,
    mut query: String,
) -> (FilterTab, String) {
    // 1. Search Box + Clear button
    let (search_rect, _) = area.allocate_exact_size(vec2(INSPECTOR_CONTENT, 28.), Sense::hover());
    let has_query = !query.is_empty();
    let input_rect = if has_query {
        search_rect.with_max_x(search_rect.right() - 26.)
    } else {
        search_rect
    };
    let search_resp = p.input(
        area,
        input_rect,
        Id::new(SEARCH_INPUT_ID),
        &mut query,
        "搜索调色或美颜预设…",
        false,
    );
    if search_resp.has_focus() && area.input(|i| i.key_pressed(Key::Escape)) {
        query.clear();
        search_resp.surrender_focus();
    }
    if has_query {
        let clear_rect = Rect::from_min_size(
            pos2(search_rect.right() - 24., search_rect.top() + 2.),
            vec2(24., 24.),
        );
        if p.icon_button(area, clear_rect, "x", "清空搜索").clicked() {
            query.clear();
        }
    }
    area.add_space(6.);

    // 2. Filter Tabs (全部 | 调色 | 美颜 | 内置 | 收藏)
    let (tab_strip, _) = area.allocate_exact_size(vec2(INSPECTOR_CONTENT, 28.), Sense::hover());
    let tab_labels: Vec<&str> = FilterTab::ALL.iter().map(|t| t.label()).collect();
    let mut filter_idx = FilterTab::ALL
        .iter()
        .position(|t| *t == filter)
        .unwrap_or(0);
    if p.segmented(
        area,
        tab_strip,
        area.id().with("preset-filter-tabs"),
        &tab_labels,
        &mut filter_idx,
    ) {
        filter = FilterTab::ALL[filter_idx];
    }
    area.add_space(6.);
    (filter, query)
}
