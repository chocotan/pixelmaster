use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState, RenderState},
    theme,
    widgets::{
        curve::CurveEditor,
        hsl_grid::HslGrid,
        reset_slider::{ParamField, ResetSlider},
        section,
    },
};
use gpui_kit::*;
use std::sync::Arc;

/// Existing basic edits plus the explicitly requested upstream mixer/grading.
/// Hidden extension fields remain readable in old projects, without new UI.
pub struct AdjustmentPanel {
    tone_rows: Vec<Entity<ResetSlider>>,
    color_rows: Vec<Entity<ResetSlider>>,
    effect_rows: Vec<Entity<ResetSlider>>,
    curve: Entity<CurveEditor>,
    hsl: Entity<HslGrid>,
    grading_wheels: Vec<Entity<crate::widgets::grading_wheel::GradingWheel>>,
    grading_rows: Vec<Entity<ResetSlider>>,
    open: [bool; 6],
}
impl AdjustmentPanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        _render: Entity<RenderState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let curve =
            cx.new(|cx| CurveEditor::new(cx, project.clone(), editor.clone(), bridge.clone()));
        let hsl = cx.new(|cx| HslGrid::new(cx, project.clone(), editor.clone(), bridge.clone()));
        let mut rows = |fields: &[ParamField]| -> Vec<Entity<ResetSlider>> {
            fields
                .iter()
                .map(|&field| {
                    cx.new(|cx| {
                        ResetSlider::new(cx, project.clone(), editor.clone(), bridge.clone(), field)
                    })
                })
                .collect()
        };
        let tone_rows = rows(&[
            ParamField::Exposure,
            ParamField::Contrast,
            ParamField::Brightness,
            ParamField::Highlights,
            ParamField::Shadows,
            ParamField::Whites,
            ParamField::Blacks,
        ]);
        let color_rows = rows(&[
            ParamField::Kelvin,
            ParamField::Tint,
            ParamField::Vibrance,
            ParamField::Saturation,
        ]);
        let effect_rows = rows(&[ParamField::Texture, ParamField::Clarity, ParamField::Dehaze]);
        // LightCraft edit.rs::grading: three wheels and five sliders.
        let grading_rows = rows(&[
            ParamField::Grading {
                wheel: 0,
                component: 2,
            },
            ParamField::Grading {
                wheel: 1,
                component: 2,
            },
            ParamField::Grading {
                wheel: 2,
                component: 2,
            },
            ParamField::GradingBlending,
            ParamField::GradingBalance,
        ]);
        let grading_wheels = (0..3)
            .map(|wheel| {
                cx.new(|cx| {
                    crate::widgets::grading_wheel::GradingWheel::new(
                        wheel,
                        editor.clone(),
                        project.clone(),
                        bridge.clone(),
                        cx,
                    )
                })
            })
            .collect();
        Self {
            tone_rows,
            color_rows,
            effect_rows,
            curve,
            hsl,
            grading_wheels,
            grading_rows,
            open: [true, true, false, false, false, false],
        }
    }
}
impl Render for AdjustmentPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let grading = div()
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(250.0))
                    .relative()
                    .child(
                        div()
                            .absolute()
                            .top(px(10.0))
                            .left_0()
                            .w_full()
                            .flex()
                            .justify_center()
                            .child(self.grading_wheels[1].clone()),
                    )
                    .child(
                        div()
                            .absolute()
                            .top(px(126.0))
                            .left(relative(0.28))
                            .ml(px(-44.0))
                            .child(self.grading_wheels[0].clone()),
                    )
                    .child(
                        div()
                            .absolute()
                            .top(px(126.0))
                            .left(relative(0.72))
                            .ml(px(-44.0))
                            .child(self.grading_wheels[2].clone()),
                    ),
            )
            .children(self.grading_rows.iter().cloned())
            .into_any_element();
        let groups = [
            (
                "basic-section",
                "光影",
                div()
                    .flex()
                    .flex_col()
                    .children(self.tone_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "color-section",
                "颜色",
                div()
                    .flex()
                    .flex_col()
                    .children(self.color_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "curve-section",
                "色调曲线",
                self.curve.clone().into_any_element(),
            ),
            (
                "hsl-section",
                "颜色混合器",
                self.hsl.clone().into_any_element(),
            ),
            ("grading-section", "色彩分级", grading),
            (
                "effects-section",
                "效果",
                div()
                    .flex()
                    .flex_col()
                    .children(self.effect_rows.iter().cloned())
                    .into_any_element(),
            ),
        ];
        div()
            .id("adjust-scroll")
            .size_full()
            .min_h_0()
            .bg(theme::rgb(theme::PANEL_BG))
            .overflow_y_scroll()
            .child(div().px_2().py_2().text_sm().child("编辑"))
            .children(
                groups
                    .into_iter()
                    .enumerate()
                    .map(|(index, (id, title, content))| {
                        section(
                            id,
                            title,
                            self.open[index],
                            content,
                            cx.listener(move |panel, _, _, cx| {
                                panel.open[index] = !panel.open[index];
                                cx.notify();
                            }),
                        )
                    }),
            )
    }
}
