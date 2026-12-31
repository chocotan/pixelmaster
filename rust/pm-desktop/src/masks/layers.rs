use super::{
    adjustments, custom_record, edit::Edit, key, name, targets, widgets::*, CustomMaskDocument,
    CustomMaskSlot, Masks, Scope, AI_RECORDS, SLOTS,
};
use crate::i18n::{is_en, tr, tr_str};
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
        below_adjustments: bool,
        edit: &mut Option<Edit>,
    ) {
        let mut records: Vec<_> = semantics(photo).collect();
        if self.scope != Scope::Custom {
            records.extend(active.iter().copied().map(custom_record));
        }
        if !below_adjustments && records.is_empty() && active.is_empty() {
            return;
        }
        ui.add_space(10.);
        if !below_adjustments {
            line(ui);
            ui.add_space(6.);
        }
        let palette = Palette::get(ui.ctx());
        let header = row(ui, 26.);
        let total_count = if self.scope == Scope::Custom {
            records.len()
        } else {
            records.len().max(active.len())
        };
        let title = if self.scope == Scope::Custom {
            if is_en() {
                format!("AI Masks ({})", records.len())
            } else {
                format!("已添加 AI 蒙版 ({})", records.len())
            }
        } else if is_en() {
            format!("Active Masks ({total_count})")
        } else {
            format!("已添加蒙版 ({total_count})")
        };
        label(ui, header, &title, 11., palette.secondary);
        if button(
            ui,
            end(header, if is_en() { 94. } else { 86. }),
            "layers",
            "管理列表",
            Button::Plain,
        )
        .clicked()
        {
            self.toggle_layers(photo);
        }
        ui.add_space(6.);
        if records.is_empty() {
            // Keep a constant 28px slot matching one chip row so transitioning 0 <-> 1 active
            // mask produces 0.0 px total scroll height delta even at the bottom of the panel.
            let empty_row = row(ui, 28.);
            let msg = if self.scope == Scope::Custom {
                if is_en() {
                    "No AI masks added yet"
                } else {
                    "暂无已添加的 AI 蒙版"
                }
            } else if is_en() {
                "Adjusted masks appear here"
            } else {
                "调整上方参数后将自动记录到此处"
            };
            label(ui, empty_row, msg, 10.5, caption(palette));
            return;
        }
        let removed = if records.len() > 6 {
            egui::ScrollArea::vertical()
                .id_salt("active-mask-chips")
                .max_height(88.)
                .auto_shrink([false, true])
                .show(ui, |ui| self.chips(ui, photo, records, doc, true))
                .inner
        } else {
            self.chips(ui, photo, records, doc, true)
        };
        if let Some(record) = removed {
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
        let palette = Palette::get(ui.ctx());
        let action_width = if removable { 24. } else { 0. };
        for record in records {
            let title = targets::title(photo, record);
            let visible = record < AI_RECORDS || doc.slots[record - AI_RECORDS].visible;
            let modified = adjustments::has_adjustments(photo, record);
            let galley = button_text(ui, &title);
            let w =
                (galley.size().x + action_width + if visible { 22. } else { 36. }).min(r.width());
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
            let select_rect = rect.with_max_x(rect.right() - action_width - if removable { 2. } else { 0. });
            let resp = button_galley(
                ui,
                select_rect,
                if visible { "" } else { "eye-off" },
                galley,
                style,
            )
            .on_hover_text(tr_str(&title).as_ref());
            if modified {
                ui.painter().circle_filled(
                    select_rect.right_top() + vec2(-4., 5.),
                    2.1,
                    palette.accent,
                );
            }
            let hovered = ui.rect_contains_pointer(select_rect) && self.can_preview_hover(ui);
            if resp.clicked() {
                self.select_record(record);
            }
            if hovered {
                self.preview_record(record);
            }
            if removable {
                let tip = if record < AI_RECORDS {
                    "重置并移除该 AI 蒙版 (Ctrl+Z 可撤销)"
                } else {
                    "删除自定义蒙版 (Ctrl+Z 可撤销)"
                };
                if action(ui, end(rect, 22.), "minus", tip).clicked() {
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
                if self.effective_overlay() {
                    "隐藏红色叠加 (O)"
                } else {
                    "显示红色叠加 (O)"
                },
                true,
            ) {
                self.toggle_overlay();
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
        let response = hit(ui, base).on_hover_text(tr("返回全图调色"));
        response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Button,
                ui.is_enabled(),
                tr("全图，基础图层"),
            )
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
            tr("基础图层"),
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
                tr("暂无已激活的局部蒙版图层"),
                FontId::proportional(11.),
                caption(palette),
            );
        }
        for record in semantic {
            let title = targets::title(photo, record);
            let modified = adjustments::has_adjustments(photo, record);
            let content = self.layer_title(ui, record, &title, "AI", modified, 24.);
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
            let modified = adjustments::has_adjustments(photo, custom_record(i));
            self.layer_row(
                ui,
                i,
                name(photo, i),
                &mut doc.slots[i],
                modified,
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
        modified: bool,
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
                palette.selected
            } else if hovered {
                palette.raised
            } else {
                palette.inset
            },
            (1., if sel { palette.accent } else { palette.line }),
            StrokeKind::Inside,
        );
        let content = r.shrink2(vec2(10., 6.));
        let title = content.with_max_x(content.right() - actions_width);
        let kind_disp = tr_str(kind);
        let badge_w = if is_en() {
            if kind_disp.len() > 7 {
                64.
            } else if kind_disp.len() > 2 {
                48.
            } else {
                26.
            }
        } else if kind.len() > 6 {
            52.
        } else {
            38.
        };
        let badge = title.with_max_x(title.left() + badge_w).shrink2(vec2(0., 4.));
        ui.painter()
            .rect_stroke(badge, 3, (1., palette.strong), StrokeKind::Inside);
        ui.painter().text(
            badge.center(),
            Align2::CENTER_CENTER,
            kind_disp.as_ref(),
            FontId::proportional(9.),
            palette.secondary,
        );
        let text_rect = label(
            ui,
            title.with_min_x(title.left() + badge_w + 6.),
            name,
            12.,
            if sel { palette.accent } else { palette.text },
        );
        if modified {
            ui.painter().circle_filled(
                egui::pos2((text_rect.right() + 7.).min(title.right() - 4.), r.center().y),
                2.4,
                palette.accent,
            );
        }
        if hit(ui, title).on_hover_text(tr_str(name).as_ref()).clicked() {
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
        modified: bool,
        free: bool,
        edit: &mut Option<Edit>,
    ) {
        let has_smart = layer.components.iter().any(|c| {
            matches!(
                c.geometry,
                super::Geometry::Raster {
                    semantic_origin: Some(super::RasterMaskOrigin::SmartObject),
                    ..
                }
            )
        });
        let has_ai_raster = layer.components.iter().any(|c| {
            matches!(
                c.geometry,
                super::Geometry::Raster {
                    semantic_origin: Some(
                        super::RasterMaskOrigin::Subject
                            | super::RasterMaskOrigin::Background
                            | super::RasterMaskOrigin::Sky
                            | super::RasterMaskOrigin::SceneClasses(_)
                    ),
                    ..
                }
            )
        });
        let kind = match (has_smart, has_ai_raster, layer.invert) {
            (true, _, true) => "选区·反",
            (true, _, false) => "AI 选区",
            (_, true, true) => "AI·反",
            (_, true, false) => "AI 主体",
            (_, _, true) => "自定义·反",
            (_, _, false) => "自定义",
        };
        let content = self.layer_title(
            ui,
            custom_record(i),
            &format!("{}  ({})", tr_str(name), layer.components.len()),
            kind,
            modified,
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
                if self.effective_overlay() {
                    "隐藏红色叠加"
                } else {
                    "显示红色叠加"
                },
                true,
            ) {
                self.toggle_overlay();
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
        ui.set_width(if is_en() { 172. } else { 144. });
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
    let label_tr = tr_str(text).into_owned();
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, label_tr.clone())
    });
    if resp.hovered() || resp.has_focus() {
        ui.painter().rect_filled(r, 4, palette.hover);
    }
    label(
        &child,
        r.shrink2(vec2(10., 0.)),
        text,
        11.,
        if text.starts_with("删除") {
            palette.accent
        } else {
            palette.text
        },
    );
    resp.clicked()
}
