use super::{
    custom_record, default_name,
    edit::{Edit, LIMIT},
    key, name, targets,
    widgets::*,
    CustomMaskSlot, Geometry, Masks, Operation,
};
use egui::{self, vec2, FontId, Key, Rect, StrokeKind, Ui, UiBuilder, Vec2};
use pm_engine::project::PhotoEntry;

impl Masks {
    pub(super) fn card(
        &mut self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        i: usize,
        layer: &mut CustomMaskSlot,
        free: bool,
        edit: &mut Option<Edit>,
    ) -> bool {
        let r = row(ui, 26.);
        let renamed = self.rename(ui, r.with_max_x(r.right() - 94.), photo, i);
        let copy = end(r, 26.).translate(vec2(-60., 0.));
        let mut child = ui.new_child(UiBuilder::new().max_rect(copy));
        if !free {
            child.disable();
        }
        if action(
            &mut child,
            copy,
            "copy",
            if free {
                "复制蒙版图层"
            } else {
                LIMIT.as_str()
            },
        )
        .clicked()
        {
            *edit = Some(Edit::Copy(i, false));
        }
        let (glyph, tip) = eye(layer.visible);
        if action(ui, end(r, 26.).translate(vec2(-30., 0.)), glyph, tip).clicked() {
            layer.visible = !layer.visible;
            *edit = Some(Edit::Save(i));
        }
        if action(ui, end(r, 26.), "trash-2", "删除该蒙版").clicked() {
            *edit = Some(Edit::Remove(custom_record(i)));
        }
        ui.add_space(8.);
        if crate::adjust::switch(ui, "反相蒙版", &mut layer.invert, None) {
            *edit = Some(Edit::Save(i));
        }
        ui.add_space(8.);
        if percent(ui, "蒙版不透明度", &mut layer.amount, 0., 100.) {
            *edit = Some(Edit::Save(i));
        }
        ui.add_space(8.);
        if !layer.visible || layer.amount == 0. {
            hint(
                ui,
                if !layer.visible {
                    "此蒙版已隐藏，点击眼睛图标后可继续绘制。"
                } else {
                    "调高蒙版不透明度后可继续绘制。"
                },
            );
        } else {
            let (append, edited) = self.tools(ui, layer);
            if let Some(g) = append {
                *edit = Some(Edit::Append(g));
            } else if edited {
                *edit = Some(Edit::Save(i));
            }
        }
        if !layer.components.is_empty() {
            ui.add_space(8.);
            line(ui);
            ui.add_space(6.);
            let header = row(ui, 16.);
            label(
                ui,
                header,
                &format!("已包含蒙版组件 ({})", layer.components.len()),
                11.,
                caption(Palette::get(ui.ctx())),
            );
            if link(ui, end(header, 50.), "清空绘制") {
                layer.components.clear();
                layer.invert = false;
                self.operation = Operation::Add;
                self.active_component = None;
                *edit = Some(Edit::Save(i));
            }
            ui.add_space(4.);
            if self.components(ui, layer) {
                *edit = Some(Edit::Save(i));
            }
        }
        renamed
    }

    fn rename(&mut self, ui: &mut Ui, r: Rect, photo: &mut PhotoEntry, i: usize) -> bool {
        let palette = Palette::get(ui.ctx());
        let title = name(photo, i);
        if let Some(draft) = &mut self.draft {
            let rect = r.with_max_x(r.right() - 22.).shrink2(vec2(0., 2.));
            ui.painter().rect(
                rect,
                4,
                if palette.light {
                    palette.panel
                } else {
                    palette.stage
                },
                (1., palette.accent),
                StrokeKind::Inside,
            );
            let mut child = ui.new_child(UiBuilder::new().max_rect(rect));
            let resp = child.add(
                egui::TextEdit::singleline(draft)
                    .id(ui.make_persistent_id(("rename", i)))
                    .frame(false)
                    .text_color(palette.text)
                    .font(FontId::proportional(11.))
                    .margin(egui::Margin::symmetric(5, 2))
                    .desired_width(rect.width() - 10.),
            );
            let save = action(ui, end(r, 20.), "check", "保存名称").clicked();
            if ui.input(|i| i.key_pressed(Key::Escape)) {
                self.draft = None;
            } else if save || resp.lost_focus() || ui.input(|i| i.key_pressed(Key::Enter)) {
                let value = draft.trim();
                let value = if value.is_empty() {
                    default_name(i)
                } else {
                    value
                };
                let changed = value != title;
                if changed {
                    photo.local_masks[key(i)]["name"] = value.into();
                }
                self.draft = None;
                return changed;
            } else if !resp.has_focus() {
                resp.request_focus();
            }
        } else {
            let resp = hit(ui, r).on_hover_text(format!("重命名蒙版 · {title}"));
            let text = label(
                ui,
                r.with_max_x(r.right() - 14.),
                title,
                11.,
                if resp.hovered() || resp.has_focus() {
                    palette.accent
                } else {
                    palette.text
                },
            );
            icon(
                ui,
                Rect::from_center_size(
                    egui::pos2((text.right() + 9.).min(r.right() - 5.), r.center().y),
                    Vec2::splat(10.),
                ),
                "pencil",
                10.,
                palette.subtle,
            );
            if resp.clicked() {
                self.draft = Some(title.to_owned());
            }
        }
        false
    }
    fn components(&mut self, ui: &mut Ui, layer: &mut CustomMaskSlot) -> bool {
        const ROW_HEIGHT: f32 = 30.;
        let mut remove = None;
        let mut selected_idx = None;
        let mut changed = false;
        let palette = Palette::get(ui.ctx());
        let active = self
            .active_component
            .filter(|&i| i < layer.components.len());
        let last_id = ui.id().with("shown-component");
        let reveal = ui.data_mut(|d| {
            let last = d.get_temp_mut_or::<Option<usize>>(last_id, None);
            std::mem::replace(last, active) != active
        });
        let spacing = ui.spacing().item_spacing.y;
        ui.spacing_mut().item_spacing.y = 4.;
        let mut scroll = egui::ScrollArea::vertical()
            .max_height(144.)
            .auto_shrink([false, true]);
        // A selection made on the canvas can be outside the virtualized rows.
        if let Some(idx) = active.filter(|_| reveal) {
            let step = ROW_HEIGHT + ui.spacing().item_spacing.y;
            scroll = scroll.vertical_scroll_offset(idx.saturating_sub(1) as f32 * step);
        }
        scroll.show_rows(ui, ROW_HEIGHT, layer.components.len(), |ui, rows| {
            for idx in rows {
                ui.push_id(idx, |ui| {
                    let component = &mut layer.components[idx];
                    let r = row(ui, ROW_HEIGHT);
                    let is_active = active == Some(idx);
                    let inner = r.shrink2(vec2(9., 5.));
                    let actions_width = if matches!(component.geometry, Geometry::Linear { .. }) {
                        48.
                    } else {
                        24.
                    };
                    let label_rect = inner.with_max_x(inner.right() - actions_width);
                    let row_resp = hit(ui, r.with_max_x(label_rect.right()));
                    let fill = if is_active {
                        palette.selected
                    } else if row_resp.hovered() || row_resp.has_focus() {
                        palette.hover
                    } else {
                        palette.panel
                    };
                    ui.painter().rect(
                        r,
                        4,
                        fill,
                        (
                            1.,
                            if is_active {
                                palette.accent
                            } else {
                                palette.line
                            },
                        ),
                        StrokeKind::Inside,
                    );
                    let op = match component.operation {
                        Operation::Add => "+",
                        Operation::Subtract => "-",
                        Operation::Intersect => "∩",
                    };
                    let title = match &mut component.geometry {
                        Geometry::Brush { points, .. } => {
                            format!("{op} 画笔 ({}点)", points.len())
                        }
                        Geometry::Linear { start, end: to, .. } => {
                            if action(
                                ui,
                                end(inner, 20.).translate(vec2(-24., 0.)),
                                "arrow-left-right",
                                "反转渐变方向",
                            )
                            .clicked()
                            {
                                selected_idx = Some(idx);
                                std::mem::swap(start, to);
                                changed = true;
                            }
                            format!("{op} 线性渐变")
                        }
                        Geometry::Radial { .. } | Geometry::RotatedRadial { .. } => {
                            format!("{op} 径向渐变")
                        }
                        Geometry::LuminanceRange { lower, upper, .. } => {
                            format!(
                                "{op} 亮度范围 ({:.0}%-{:.0}%)",
                                *lower * 100.,
                                *upper * 100.
                            )
                        }
                        Geometry::ColorRange { .. } => format!("{op} 颜色范围"),
                        Geometry::InvertPrevious => format!("{op} 反相前置"),
                        Geometry::Semantic { mask, semantic } => format!(
                            "{op} AI · {}",
                            targets::semantic_title(*mask as usize, *semantic as usize)
                        ),
                    };
                    row_resp.widget_info(|| {
                        egui::WidgetInfo::selected(
                            egui::WidgetType::SelectableLabel,
                            ui.is_enabled(),
                            is_active,
                            &title,
                        )
                    });
                    label(
                        ui,
                        label_rect,
                        &title,
                        10.,
                        if is_active {
                            palette.accent
                        } else {
                            palette.text
                        },
                    );
                    if row_resp.clicked() {
                        selected_idx = Some(idx);
                    }
                    if action(ui, end(inner, 20.), "minus", "移除组件").clicked() {
                        remove = Some(idx);
                    }
                });
            }
        });
        ui.spacing_mut().item_spacing.y = spacing;
        if let Some(idx) = remove {
            changed |= self.remove_component(layer, idx);
        } else if let Some(idx) = selected_idx {
            self.select_component(layer, idx);
            // The clicked row is already visible. Leave the scroll position intact.
            ui.data_mut(|d| d.insert_temp(last_id, self.active_component));
            ui.ctx().request_repaint();
        }
        changed
    }
}
