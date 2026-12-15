use super::{
    adjustments, custom_record, edit::Edit, key, name, targets, widgets::*, CustomMaskDocument,
    CustomMaskSlot, Masks, Scope, AI_RECORDS, SLOTS,
};
use crate::style::ACCENT;
use egui::{self, vec2, Align2, FontId, StrokeKind, Ui, UiBuilder};
use pm_engine::project::PhotoEntry;

fn semantics(photo: &PhotoEntry) -> impl Iterator<Item = usize> + '_ {
    (0..AI_RECORDS).filter(move |&r| adjustments::active(photo, r))
}

impl Masks {
    pub fn layer_count(photo: &PhotoEntry) -> usize {
        semantics(photo).count()
            + (0..SLOTS)
                .filter(|&i| photo.local_masks.get(key(i)).is_some())
                .count()
    }

    pub(super) fn active_bar(
        &mut self,
        ui: &mut Ui,
        photo: &PhotoEntry,
        active: &[usize],
        doc: &CustomMaskDocument,
        edit: &mut Option<Edit>,
    ) {
        let mut records: Vec<_> = semantics(photo).collect();
        if self.scope != Scope::Custom {
            records.extend(active.iter().copied().map(custom_record));
        }
        if records.is_empty() && active.is_empty() {
            return;
        }
        ui.add_space(10.);
        line(ui);
        ui.add_space(6.);
        let palette = Palette::get(ui.ctx());
        let header = row(ui, 26.);
        let title = if self.scope == Scope::Custom && !records.is_empty() {
            format!("已添加 AI 蒙版 ({})", records.len())
        } else {
            format!("已添加蒙版 ({})", records.len().max(active.len()))
        };
        label(ui, header, &title, 11., palette.secondary);
        if button(ui, end(header, 86.), "layers", "管理列表", Button::Plain).clicked() {
            self.toggle_layers(photo);
        }
        if records.is_empty() {
            return;
        }
        ui.add_space(6.);
        if let Some(record) = self.chips(ui, photo, records, doc, true) {
            *edit = Some(Edit::Remove(record));
        }
    }

    pub(super) fn chips(
        &mut self,
        ui: &mut Ui,
        photo: &PhotoEntry,
        records: impl IntoIterator<Item = usize>,
        doc: &CustomMaskDocument,
        removable: bool,
    ) -> Option<usize> {
        let mut r = row(ui, 28.);
        let mut x = r.left();
        let mut remove = None;
        let action_width = if removable { 22. } else { 0. };
        for record in records {
            let title = targets::title(photo, record);
            let visible = record < AI_RECORDS || doc.slots[record - AI_RECORDS].visible;
            let galley = button_text(ui, &title);
            let w =
                (galley.size().x + action_width + if visible { 18. } else { 34. }).min(r.width());
            if x + w > r.right() + 0.01 {
                ui.add_space(4.);
                r = row(ui, 28.);
                x = r.left();
            }
            let rect = r.with_min_x(x).with_max_x(x + w);
            let style = if self.active_record() == Some(record) {
                Button::Selected
            } else {
                Button::Layer
            };
            let resp = button_galley(
                ui,
                rect.with_max_x(rect.right() - action_width),
                if visible { "" } else { "eye-off" },
                galley,
                style,
            )
            .on_hover_text(title);
            let hovered = ui.rect_contains_pointer(rect) && self.can_preview_hover(ui);
            if resp.clicked() {
                self.select_record(record);
            }
            if hovered {
                self.preview_record(record);
            }
            if removable {
                let tip = if record < AI_RECORDS {
                    "移除该蒙版"
                } else {
                    "删除自定义蒙版"
                };
                if action(ui, end(rect, action_width), "minus", tip).clicked() {
                    remove = Some(record);
                }
            }
            x += w + 4.;
        }
        remove
    }

    fn preview_record(&mut self, record: usize) {
        self.preview = Some(record);
        if record < AI_RECORDS {
            self.analysis.request();
        }
    }

    /// Returns true only when the base layer was selected.
    pub(super) fn layer_list(
        &mut self,
        ui: &mut Ui,
        photo: &PhotoEntry,
        active: &[usize],
        doc: &mut CustomMaskDocument,
        edit: &mut Option<Edit>,
    ) -> bool {
        let palette = Palette::get(ui.ctx());
        let mut semantic = semantics(photo).peekable();
        let empty = active.is_empty() && semantic.peek().is_none();
        let current = self
            .active_record()
            .filter(|&r| adjustments::active(photo, r));
        let header = row(ui, 24.);
        if action(
            ui,
            header.with_max_x(header.left() + 24.),
            "arrow-left",
            "返回局部调色",
        )
        .clicked()
        {
            self.layers = false;
        }
        label(
            ui,
            header.with_min_x(header.left() + 32.),
            "蒙版列表",
            12.,
            palette.text,
        );
        let menu = action(ui, end(header, 24.), "ellipsis", "蒙版菜单");
        popup(ui, &menu, |ui| {
            if menu_item(
                ui,
                if self.overlay {
                    "隐藏红色叠加"
                } else {
                    "显示红色叠加 (O)"
                },
                true,
            ) {
                self.overlay = !self.overlay;
            }
            if menu_item(ui, "删除当前蒙版", current.is_some()) {
                *edit = current.map(Edit::Remove);
            }
            if menu_item(ui, "删除所有蒙版", !empty) {
                *edit = Some(Edit::RemoveAll);
            }
        });
        ui.add_space(6.);
        line(ui);
        ui.add_space(10.);
        let base = row(ui, 36.);
        let response = hit(ui, base).on_hover_text("返回全图调色");
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), "全图，基础图层")
        });
        ui.painter().rect(
            base,
            6,
            if response.hovered() || response.has_focus() {
                palette.raised
            } else {
                palette.inset
            },
            (1., palette.line),
            StrokeKind::Inside,
        );
        let content = base.shrink2(vec2(10., 0.));
        label(ui, content, "全图", 12., palette.text);
        ui.painter().text(
            content.right_center(),
            Align2::RIGHT_CENTER,
            "基础图层",
            FontId::proportional(10.),
            caption(palette),
        );
        if response.clicked() {
            return true;
        }
        if empty {
            let r = row(ui, 64.);
            ui.painter().text(
                r.center(),
                Align2::CENTER_CENTER,
                "暂无已激活的局部蒙版图层",
                FontId::proportional(11.),
                caption(palette),
            );
        }
        for record in semantic {
            let title = targets::title(photo, record);
            let content = self.layer_title(ui, record, &title, "AI", 24.);
            let menu = action(ui, end(content, 20.), "ellipsis", "AI 蒙版操作");
            popup(ui, &menu, |ui| {
                if menu_item(ui, "转为可编辑蒙版", active.len() < SLOTS) {
                    *edit = Some(Edit::Convert(record));
                }
                if menu_item(ui, "删除此 AI 蒙版", true) {
                    *edit = Some(Edit::Remove(record));
                }
            });
        }
        for &i in active {
            self.layer_row(
                ui,
                i,
                name(photo, i),
                &mut doc.slots[i],
                active.len() < SLOTS,
                edit,
            );
        }
        false
    }

    fn layer_title(
        &mut self,
        ui: &mut Ui,
        record: usize,
        name: &str,
        kind: &str,
        actions_width: f32,
    ) -> egui::Rect {
        ui.add_space(6.);
        let r = row(ui, 36.);
        let palette = Palette::get(ui.ctx());
        let sel = self.active_record() == Some(record);
        let hovered = ui.rect_contains_pointer(r) && self.can_preview_hover(ui);
        ui.painter().rect(
            r,
            6,
            if sel {
                ui.visuals().selection.bg_fill
            } else if hovered {
                palette.raised
            } else {
                palette.inset
            },
            (1., if sel { ACCENT } else { palette.line }),
            StrokeKind::Inside,
        );
        let content = r.shrink2(vec2(10., 6.));
        let title = content.with_max_x(content.right() - actions_width);
        let badge = title.with_max_x(title.left() + 38.).shrink2(vec2(0., 4.));
        ui.painter()
            .rect_stroke(badge, 3, (1., palette.strong), StrokeKind::Inside);
        ui.painter().text(
            badge.center(),
            Align2::CENTER_CENTER,
            kind,
            FontId::proportional(9.),
            palette.secondary,
        );
        label(
            ui,
            title.with_min_x(title.left() + 44.),
            name,
            12.,
            if sel {
                accent_text(palette)
            } else {
                palette.text
            },
        );
        if hit(ui, title).on_hover_text(name).clicked() {
            self.select_record(record);
        }
        if hovered {
            self.preview_record(record);
        }
        content
    }

    fn layer_row(
        &mut self,
        ui: &mut Ui,
        i: usize,
        name: &str,
        layer: &mut CustomMaskSlot,
        free: bool,
        edit: &mut Option<Edit>,
    ) {
        let content = self.layer_title(
            ui,
            custom_record(i),
            &format!("{name}  ({})", layer.components.len()),
            "自定义",
            72.,
        );
        let b = end(content, 20.);
        let (glyph, tip) = eye(layer.visible);
        if action(ui, b.translate(vec2(-48., 0.)), glyph, tip).clicked() {
            layer.visible = !layer.visible;
            *edit = Some(Edit::Save(i));
        }
        let mut rename = action(ui, b.translate(vec2(-24., 0.)), "pencil", "重命名蒙版").clicked();
        let menu = action(ui, b, "ellipsis", "图层操作菜单");
        popup(ui, &menu, |ui| {
            if menu_item(
                ui,
                if self.overlay {
                    "隐藏红色叠加"
                } else {
                    "显示红色叠加"
                },
                true,
            ) {
                self.overlay = !self.overlay;
            }
            if menu_item(ui, "复制蒙版图层", free) {
                *edit = Some(Edit::Copy(i, false));
            }
            if menu_item(ui, "复制并反相蒙版", free) {
                *edit = Some(Edit::Copy(i, true));
            }
            if menu_item(
                ui,
                if layer.invert {
                    "取消反相"
                } else {
                    "反相蒙版"
                },
                true,
            ) {
                layer.invert = !layer.invert;
                *edit = Some(Edit::Save(i));
            }
            rename |= menu_item(ui, "重命名", true);
            if menu_item(ui, "删除此蒙版", true) {
                *edit = Some(Edit::Remove(custom_record(i)));
            }
        });
        if rename {
            self.select_record(custom_record(i));
            self.draft = Some(name.to_owned());
        }
    }
}

fn popup(ui: &Ui, menu: &egui::Response, show: impl FnOnce(&mut Ui)) {
    let id = menu.id.with("layer-menu");
    if menu.clicked() {
        ui.memory_mut(|m| m.toggle_popup(id));
    }
    egui::popup_below_widget(ui, id, menu, egui::PopupCloseBehavior::CloseOnClick, |ui| {
        ui.set_width(144.);
        show(ui);
    });
}

fn menu_item(ui: &mut Ui, text: &str, enabled: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let r = row(ui, 28.);
    let mut child = ui.new_child(UiBuilder::new().max_rect(r));
    if !enabled {
        child.disable();
    }
    let resp = hit(&mut child, r);
    if resp.hovered() || resp.has_focus() {
        ui.painter().rect_filled(r, 4, palette.hover);
    }
    label(
        &child,
        r.shrink2(vec2(10., 0.)),
        text,
        11.,
        if text.starts_with("删除") {
            accent_text(palette)
        } else {
            palette.text
        },
    );
    resp.clicked()
}
