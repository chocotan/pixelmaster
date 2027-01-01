use super::{
    adjustments, controls, custom_record,
    edit::{limit_text, Edit},
    read_document,
    widgets::*,
    CustomMaskDocument, Masks, PanelAction, Scope, Tool, AI_RECORDS, SLOTS,
};
use crate::{
    canvas::HistogramBins,
    i18n::{is_en, tr},
    layout::INSPECTOR_CONTENT,
};
use anyhow::Result;
use egui::{self, Color32, Rect, Ui, UiBuilder, Vec2};
use pm_engine::project::PhotoEntry;

impl Masks {
    pub fn panel(
        &mut self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        worker: &crate::render::Worker,
        histogram: Option<&HistogramBins>,
    ) -> PanelAction {
        self.sync_selection(photo);
        self.panel_document = None;
        self.preview = None;
        self.last_edit_label = None;
        let ai_mask_changed = self.poll_ai_mask(ui.ctx(), photo);
        let shortcut_changed = if ui.is_enabled() {
            self.handle_shortcuts(ui.ctx(), photo).is_some()
        } else {
            false
        };
        ui.scope(|ui| {
            ui.set_width(ui.available_width().min(INSPECTOR_CONTENT));
            ui.spacing_mut().item_spacing = Vec2::ZERO;
            ui.spacing_mut().interact_size.y = 16.;
            let mut action = self.editor(ui, photo, worker, histogram).unwrap_or_else(|e| {
                self.error = Some(format!("{e:#}"));
                PanelAction::None
            });
            if (ai_mask_changed || shortcut_changed) && matches!(action, PanelAction::None) {
                action = PanelAction::Changed;
            }
            if let Some(e) = &self.error {
                ui.add_space(6.);
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            action
        })
        .inner
    }

    fn editor(
        &mut self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        worker: &crate::render::Worker,
        histogram: Option<&HistogramBins>,
    ) -> Result<PanelAction> {
        let mut indices = [0; SLOTS];
        let mut count = 0;
        let mut free = None;
        let mut doc = read_document(photo, |i, occupied| {
            if occupied {
                indices[count] = i;
                count += 1;
            } else if free.is_none() {
                free = Some(i);
            }
        })?;
        let active = &indices[..count];
        let mut edit = None;
        let mut changed = false;
        if self.layers {
            if self.layer_list(ui, photo, active, &mut doc, &mut edit) {
                return Ok(PanelAction::Global);
            }
        } else {
            let tab = tabs(ui, ["AI 选区", "智能主体", "自定义"], self.scope as usize);
            let scope = [Scope::AiSelect, Scope::Subjects, Scope::Custom][tab];
            if self.scope != scope {
                self.switch_scope(scope);
            }
            ui.add_space(12.);
            match self.scope {
                Scope::AiSelect => {
                    changed = self.ai_select_panel(ui, photo, &mut doc, free.is_some(), worker, &mut edit);
                }
                Scope::Subjects => {
                    self.subjects_panel(ui, photo, active, &doc, free.is_some(), worker, &mut edit);
                }
                Scope::Custom => changed = self.custom(ui, photo, active, &mut doc, &mut edit),
            }
            let active_record = self
                .active_record()
                .filter(|&r| !self.layers && (r >= AI_RECORDS || self.analysis.available(r)));
            if let Some(record) = active_record {
                ui.add_space(12.);
                let slider_changed = ui
                    .push_id(("adjustments", record), |ui| {
                        adjustments::panel(ui, photo, record, &mut self.open, &mut self.hsl_axis, histogram)
                    })
                    .inner;
                if slider_changed {
                    self.refresh_overlay_state(photo);
                    changed = true;
                }
            }
            self.active_bar(
                ui,
                photo,
                active,
                &doc,
                active_record.is_some(),
                &mut edit,
            );
        }
        if let Some(edit) = edit {
            self.apply_edit(photo, doc, free, edit)?;
            self.cancel();
            changed = true;
        } else if !changed && (self.drawable() || self.smart_selectable()) {
            // The canvas follows the inspector in this pass. Never reuse across passes or edits.
            self.panel_document = Some((ui.ctx().cumulative_pass_nr(), doc));
        }
        Ok(if changed {
            PanelAction::Changed
        } else {
            PanelAction::None
        })
    }

    fn custom(
        &mut self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        active: &[usize],
        doc: &mut CustomMaskDocument,
        edit: &mut Option<Edit>,
    ) -> bool {
        let palette = Palette::get(ui.ctx());
        let r = row(ui, if active.is_empty() { 16. } else { 28. });
        let custom_header = if is_en() {
            format!("Custom Masks ({}/{SLOTS})", active.len())
        } else {
            format!("自定义蒙版 ({}/{SLOTS})", active.len())
        };
        label(ui, r, &custom_header, 11., palette.secondary);
        ui.add_space(10.);
        if active.is_empty() {
            *edit = controls::empty(ui).map(Edit::Create);
            return false;
        }
        let free = active.len() < SLOTS;
        self.overlay_button(ui, r.with_max_x(r.right() - 62.));
        let mut child = ui.new_child(UiBuilder::new().max_rect(end(r, 56.)));
        if !free {
            child.disable();
        }
        if button(&mut child, end(r, 56.), "plus", "新建", Button::New)
            .on_hover_text(tr("新建自定义蒙版（保留当前所选绘制工具）"))
            .on_disabled_hover_text(limit_text())
            .clicked()
        {
            let next_tool = if matches!(self.tool, Tool::None | Tool::Semantic) {
                Tool::Brush
            } else {
                self.tool
            };
            *edit = Some(Edit::Create(next_tool));
        }
        if active.len() > 1 {
            if active.len() > 6 {
                egui::ScrollArea::vertical()
                    .id_salt("custom-mask-chips")
                    .max_height(104.)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let _ = self.chips(
                            ui,
                            photo,
                            active.iter().copied().map(custom_record),
                            doc,
                            false,
                        );
                    });
            } else {
                let _ = self.chips(
                    ui,
                    photo,
                    active.iter().copied().map(custom_record),
                    doc,
                    false,
                );
            }
            ui.add_space(10.);
        }
        let Some(i) = self.selected else { return false };
        ui.push_id(("card", i), |ui| {
            let stroke = if palette.light {
                (1., palette.line_subtle)
            } else {
                (0., Color32::TRANSPARENT)
            };
            egui::Frame::NONE
                .inner_margin(10)
                .corner_radius(crate::style::R_MD)
                .fill(if palette.light {
                    palette.raised
                } else {
                    palette.chip_bg
                })
                .stroke(stroke)
                .show(ui, |ui| {
                    self.card(ui, photo, i, &mut doc.slots[i], free, edit)
                })
        })
        .inner
        .inner
    }

    // Never replace the current drag's overlay with a different layer under the pointer.
    pub(super) fn can_preview_hover(&self, ui: &Ui) -> bool {
        ui.is_enabled() && !self.dragging() && !ui.input(|i| i.pointer.any_down())
    }

    pub(super) fn overlay_button(&mut self, ui: &mut Ui, r: Rect) {
        let shown = self.effective_overlay();
        let (width, text, style) = if shown {
            (if is_en() { 112. } else { 95. }, "红膜开 (O)", Button::Selected)
        } else {
            (if is_en() { 112. } else { 106. }, "显示红膜 (O)", Button::Layer)
        };
        if button(ui, end(r, width), "eye", text, style)
            .on_hover_text(tr("切换红色蒙版范围显示 (快捷键 O；新建未调参蒙版自动预览)"))
            .clicked()
        {
            self.toggle_overlay();
        }
    }
}
