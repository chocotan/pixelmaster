use super::{
    adjustments, controls, custom_record,
    edit::{Edit, LIMIT},
    read_document,
    widgets::*,
    CustomMaskDocument, Masks, PanelAction, Scope, Tool, AI_RECORDS, SLOTS,
};
use crate::layout::INSPECTOR_CONTENT;
use anyhow::Result;
use egui::{self, Key, Rect, Ui, UiBuilder, Vec2};
use pm_engine::project::PhotoEntry;

impl Masks {
    pub fn panel(&mut self, ui: &mut Ui, photo: &mut PhotoEntry) -> PanelAction {
        self.sync_selection(photo);
        self.panel_document = None;
        self.preview = None;
        if ui.is_enabled() && self.draft.is_none() && !ui.ctx().wants_keyboard_input() {
            ui.input_mut(|input| {
                if !input.modifiers.is_none() {
                    return;
                }
                if input.consume_key(egui::Modifiers::NONE, Key::O) {
                    self.overlay = !self.overlay;
                }
                if self.tool == Tool::Brush && self.drawable() {
                    for (key, d) in [(Key::OpenBracket, -0.005), (Key::CloseBracket, 0.005)] {
                        if input.consume_key(egui::Modifiers::NONE, key) {
                            self.radius = (self.radius + d).clamp(0.005, 0.15);
                        }
                    }
                }
            });
        }
        ui.scope(|ui| {
            ui.set_width(ui.available_width().min(INSPECTOR_CONTENT));
            ui.spacing_mut().item_spacing = Vec2::ZERO;
            ui.spacing_mut().interact_size.y = 16.;
            let action = self.editor(ui, photo).unwrap_or_else(|e| {
                self.error = Some(format!("{e:#}"));
                PanelAction::None
            });
            if let Some(e) = &self.error {
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            action
        })
        .inner
    }

    fn editor(&mut self, ui: &mut Ui, photo: &mut PhotoEntry) -> Result<PanelAction> {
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
            let tab = tabs(ui, ["主体", "其他", "自定义"], self.scope as usize);
            let scope = [Scope::People, Scope::Other, Scope::Custom][tab];
            if self.scope != scope {
                self.switch_scope(scope);
            }
            ui.add_space(12.);
            match self.scope {
                Scope::People => self.people(ui, photo, &mut edit),
                Scope::Other => self.regions(ui, photo, active, free.is_some(), &mut edit),
                Scope::Custom => changed = self.custom(ui, photo, active, &mut doc, &mut edit),
            }
            self.active_bar(ui, photo, active, &doc, &mut edit);
            if let Some(record) = self
                .active_record()
                .filter(|&r| !self.layers && (r >= AI_RECORDS || self.analysis.available(r)))
            {
                ui.add_space(12.);
                changed |= ui
                    .push_id(("adjustments", record), |ui| {
                        adjustments::panel(ui, photo, record, &mut self.open, &mut self.hsl_axis)
                    })
                    .inner;
            }
        }
        if let Some(edit) = edit {
            self.apply_edit(photo, doc, free, edit)?;
            self.cancel();
            changed = true;
        } else if !changed && self.drawable() {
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
        label(
            ui,
            r,
            &format!("自定义蒙版 ({}/{SLOTS})", active.len()),
            11.,
            palette.secondary,
        );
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
            .on_hover_text("新建自定义蒙版")
            .on_disabled_hover_text(LIMIT.as_str())
            .clicked()
        {
            *edit = Some(Edit::Create(Tool::Brush));
        }
        if active.len() > 1 {
            let _ = self.chips(
                ui,
                photo,
                active.iter().copied().map(custom_record),
                doc,
                false,
            );
            ui.add_space(10.);
        }
        let Some(i) = self.selected else { return false };
        ui.push_id(("card", i), |ui| {
            egui::Frame::NONE
                .inner_margin(10)
                .corner_radius(8)
                .fill(palette.inset)
                .stroke((1., palette.line))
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
        let (width, text, style) = if self.overlay {
            (95., "红膜开 (O)", Button::Selected)
        } else {
            (106., "显示红膜 (O)", Button::Layer)
        };
        if button(ui, end(r, width), "eye", text, style)
            .on_hover_text("切换红色蒙版范围显示 (快捷键 O)")
            .clicked()
        {
            self.overlay = !self.overlay;
        }
    }
}
