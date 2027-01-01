use super::{widgets::*, CustomMaskSlot, Geometry, Masks, Operation, Tool};
use crate::i18n::{is_en, tr};
use egui::{self, vec2, Align2, FontId, Rect, StrokeKind, Ui, UiBuilder};

impl Masks {
    pub(super) fn tools(
        &mut self,
        ui: &mut Ui,
        layer: &mut CustomMaskSlot,
    ) -> (Option<Geometry>, bool) {
        ui.add_space(2.);
        let r = row(ui, 28.);
        for (idx, (op, text)) in [
            (Operation::Add, "+ 添加"),
            (Operation::Subtract, "- 减去"),
            (Operation::Intersect, "∩ 交集"),
        ]
        .into_iter()
        .enumerate()
        {
            let style = if self.operation == op {
                Button::Selected
            } else {
                Button::Plain
            };
            if button(ui, cell(r, idx, 3), "", text, style).clicked() {
                self.operation = op;
                self.cancel();
            }
        }
        ui.add_space(8.);
        let r = row(ui, 60.);
        if let Some(tool) = picker(ui, r, self.tool) {
            self.active_component = None;
            self.editing_stroke = false;
            self.tool = tool;
            self.cancel();
        }
        let selected_raster = self.active_component.filter(|&idx| {
            layer
                .components
                .get(idx)
                .is_some_and(|c| matches!(c.geometry, Geometry::Raster { .. }))
        });
        if self.tool == Tool::None {
            if let Some(idx) = selected_raster {
                ui.add_space(8.);
                line(ui);
                ui.add_space(4.);
                self.sync_from_geometry(&layer.components[idx].geometry);
                let mut edited = false;
                edited |= percent(ui, "羽化", &mut self.feather, 0., 0.);
                ui.add_space(2.);
                edited |= percent(ui, "密度", &mut self.density, 1., 100.);
                ui.add_space(2.);
                if edited {
                    edited = self.apply_params_to_geometry(&mut layer.components[idx].geometry);
                }
                return (None, edited);
            }
            return (None, false);
        }
        ui.add_space(8.);
        line(ui);
        ui.add_space(4.);
        if self.tool == Tool::Semantic {
            return (self.semantic_tool(ui), false);
        }
        let target = self.editable_component(layer);
        if let Some(idx) = target {
            self.sync_from_geometry(&layer.components[idx].geometry);
        }
        if self.tool == Tool::Brush && self.editing_stroke && target.is_some() {
            let palette = Palette::get(ui.ctx());
            let bar = row(ui, 20.);
            label(ui, bar, "正在调整选中笔迹", 10., palette.accent);
            if link(ui, end(bar, if is_en() { 68. } else { 58. }), "继续新绘") {
                self.editing_stroke = false;
                self.active_component = None;
            }
            ui.add_space(2.);
        }
        let range = matches!(self.tool, Tool::Luminance | Tool::Color);
        let mut param_changed = false;
        match self.tool {
            Tool::Brush => {
                let mut size = (self.radius * 1000.).round();
                if crate::adjust::slider(ui, "画笔大小", &mut size, 5.0..=150., 40., 0) {
                    self.radius = size / 1000.;
                    param_changed = self.editing_stroke;
                }
                ui.add_space(2.);
            }
            Tool::Luminance => {
                if percent(ui, "亮度下限", &mut self.lower, 0., 0.) {
                    self.lower = self.lower.min(self.upper);
                    param_changed = true;
                }
                ui.add_space(4.);
                if percent(ui, "亮度上限", &mut self.upper, 0., 35.) {
                    self.upper = self.upper.max(self.lower);
                    param_changed = true;
                }
                ui.add_space(4.);
            }
            Tool::Color => {
                let palette = Palette::get(ui.ctx());
                let sample = target.and_then(|idx| match layer.components[idx].geometry {
                    Geometry::ColorRange { rgb, .. } => Some(rgb),
                    _ => None,
                });
                if let Some([red, green, blue]) = sample {
                    let r = row(ui, 22.);
                    ui.painter()
                        .rect(r, 4, palette.panel, (1., palette.line), StrokeKind::Inside);
                    let inner = r.shrink2(vec2(5., 3.));
                    label(ui, inner, "已取样目标色", 10., palette.secondary);
                    let swatch = end(inner, 20.).translate(vec2(-135., 0.));
                    ui.painter().rect(
                        swatch,
                        3,
                        egui::Rgba::from_rgb(red, green, blue),
                        (1., palette.subtle),
                        StrokeKind::Inside,
                    );
                    label(
                        ui,
                        end(inner, 130.),
                        &format!("{red:.2}, {green:.2}, {blue:.2}"),
                        9.,
                        caption(palette),
                    );
                    ui.add_space(4.);
                }
                let inner = row(ui, 22.).shrink2(vec2(5., 3.));
                label(ui, inner, "手动选择目标颜色", 10., palette.secondary);
                let mut child = ui.new_child(UiBuilder::new().max_rect(end(inner, 22.)));
                child.spacing_mut().interact_size = vec2(22., 16.);
                child.color_edit_button_srgb(&mut self.color).widget_info(|| {
                    egui::WidgetInfo::labeled(
                        egui::WidgetType::Button,
                        child.is_enabled(),
                        tr("手动选择目标颜色"),
                    )
                });
                ui.add_space(4.);
                param_changed |= percent(ui, "颜色容差", &mut self.tolerance, 1., 25.);
                ui.add_space(4.);
            }
            _ => {}
        }
        param_changed |= percent(ui, "羽化", &mut self.feather, 0., 50.);
        ui.add_space(if range { 4. } else { 2. });
        param_changed |= percent(ui, "密度", &mut self.density, 1., 100.);
        ui.add_space(if range { 4. } else { 2. });
        let mut edited = false;
        if param_changed {
            if let Some(idx) = target {
                edited = self.apply_params_to_geometry(&mut layer.components[idx].geometry);
            }
        }
        if matches!(self.tool, Tool::None | Tool::Semantic) {
            return (None, edited);
        }
        if range {
            ui.add_space(4.);
            let r = row(ui, 28.);
            if button(ui, r, "", "添加到当前蒙版", Button::Solid).clicked() {
                let geometry = if self.tool == Tool::Color {
                    self.color_range(
                        self.color
                            .map(|v| pm_engine::srgb_to_linear(v as f32 / 255.)),
                    )
                } else {
                    self.luminance_range()
                };
                return (Some(geometry), edited);
            }
        }
        (None, edited)
    }
}

pub(super) fn empty(ui: &mut Ui) -> Option<Tool> {
    let palette = Palette::get(ui.ctx());
    let r = row(ui, 120.);
    ui.painter().rect_filled(r, 8, palette.inset);
    ui.painter().extend(egui::Shape::dashed_line(
        &[
            r.left_top(),
            r.right_top(),
            r.right_bottom(),
            r.left_bottom(),
            r.left_top(),
        ],
        (1., palette.strong),
        4.,
        3.,
    ));
    ui.painter().text(
        r.center_top() + vec2(0., 25.),
        Align2::CENTER_CENTER,
        tr("选择工具创建自定义蒙版"),
        FontId::proportional(12.),
        palette.secondary,
    );
    picker(ui, r.shrink(17.).with_min_y(r.top() + 43.), Tool::None)
}

fn picker(ui: &mut Ui, r: Rect, selected: Tool) -> Option<Tool> {
    let mut next = None;
    for (idx, (tool, glyph, text)) in [
        (Tool::Brush, "brush", "画笔"),
        (Tool::Linear, "square-split-horizontal", "线性"),
        (Tool::Radial, "circle", "径向"),
        (Tool::Luminance, "sliders-vertical", "亮度"),
        (Tool::Color, "pipette", "颜色"),
        (Tool::Semantic, "sparkles", "AI语义"),
    ]
    .into_iter()
    .enumerate()
    {
        let top = r.top() + 32. * (idx / 3) as f32;
        let rect = cell(r.with_min_y(top).with_max_y(top + 28.), idx % 3, 3);
        if button(
            ui,
            rect,
            glyph,
            text,
            if selected == tool {
                Button::Solid
            } else {
                Button::Plain
            },
        )
        .clicked()
        {
            next = Some(if selected == tool { Tool::None } else { tool });
        }
    }
    next
}
