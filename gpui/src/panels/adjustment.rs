use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState, RenderState},
    theme,
    widgets::{
        curve::CurveEditor,
        hsl_grid::HslGrid,
        reset_slider::{ParamField, ResetSlider},
        section_with_actions,
    },
};
use gpui_kit::*;
use std::sync::Arc;

/// Existing basic edits plus the explicitly requested upstream mixer/grading.
/// Hidden extension fields remain readable in old projects, without new UI.
pub struct AdjustmentPanel {
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    tone_rows: Vec<Entity<ResetSlider>>,
    color_rows: Vec<Entity<ResetSlider>>,
    effect_rows: Vec<Entity<ResetSlider>>,
    curve: Entity<CurveEditor>,
    hsl: Entity<HslGrid>,
    grading_wheels: Vec<Entity<crate::widgets::grading_wheel::GradingWheel>>,
    grading_rows: Vec<Entity<ResetSlider>>,
    open: [bool; 6],
    _subscriptions: Vec<gpui_kit::Subscription>,
}

const TONE_FIELDS: &[ParamField] = &[
    ParamField::Exposure,
    ParamField::Contrast,
    ParamField::Brightness,
    ParamField::Highlights,
    ParamField::Shadows,
    ParamField::Whites,
    ParamField::Blacks,
];

const COLOR_FIELDS: &[ParamField] = &[
    ParamField::Kelvin,
    ParamField::Tint,
    ParamField::Vibrance,
    ParamField::Saturation,
];

const EFFECT_FIELDS: &[ParamField] = &[
    ParamField::Texture,
    ParamField::Clarity,
    ParamField::Dehaze,
];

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
        let tone_rows = rows(TONE_FIELDS);
        let color_rows = rows(COLOR_FIELDS);
        let effect_rows = rows(EFFECT_FIELDS);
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
        let subscriptions = vec![cx.observe(&editor, |_, _, cx| cx.notify())];
        Self {
            project,
            editor,
            bridge,
            tone_rows,
            color_rows,
            effect_rows,
            curve,
            hsl,
            grading_wheels,
            grading_rows,
            open: [true, true, false, false, false, false],
            _subscriptions: subscriptions,
        }
    }

    fn reset_section(&mut self, index: usize, cx: &mut Context<Self>) {
        self.editor.update(cx, |state, cx| {
            match index {
                0 => {
                    for &f in TONE_FIELDS {
                        f.set_ui(&mut state.params, f.default());
                    }
                }
                1 => {
                    for &f in COLOR_FIELDS {
                        f.set_ui(&mut state.params, f.default());
                    }
                }
                3 => {
                    state.params.hsl = [[0.0; 3]; 8];
                }
                4 => {
                    state.params.color_grading = [[0.0; 3]; 4];
                    state.params.grading_blending = ParamField::GradingBlending.default();
                    state.params.grading_balance = ParamField::GradingBalance.default();
                }
                5 => {
                    for &f in EFFECT_FIELDS {
                        f.set_ui(&mut state.params, f.default());
                    }
                }
                _ => {}
            }
            cx.notify();
        });
        let params = self.editor.read(cx).params;
        let _ = self.bridge.submit_render(params, 1536, 1024);
        let editor = self.editor.clone();
        self.project.update(cx, |state, cx| {
            if let Some(current) = state.current {
                state.sync_from_editor(current, &editor.read(cx));
                state.end_history_gesture();
                cx.notify();
            }
        });
        cx.notify();
    }
}

impl Render for AdjustmentPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let params = self.editor.read(cx).params;
        let tone_modified = TONE_FIELDS
            .iter()
            .any(|f| (f.get(&params) - f.default()).abs() > 0.005);
        let color_modified = COLOR_FIELDS
            .iter()
            .any(|f| (f.get(&params) - f.default()).abs() > 0.005);
        let hsl_modified = params
            .hsl
            .iter()
            .flatten()
            .any(|v| v.abs() > 0.005);
        let grading_modified = params
            .color_grading
            .iter()
            .flatten()
            .any(|v| v.abs() > 0.005)
            || (params.grading_blending - ParamField::GradingBlending.default()).abs() > 0.005
            || (params.grading_balance - ParamField::GradingBalance.default()).abs() > 0.005;
        let effects_modified = EFFECT_FIELDS
            .iter()
            .any(|f| (f.get(&params) - f.default()).abs() > 0.005);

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
        let groups: [(&'static str, &'static str, &'static str, bool, bool, AnyElement); 6] = [
            (
                "basic-section",
                "reset-basic-section",
                "光影",
                tone_modified,
                true,
                div()
                    .flex()
                    .flex_col()
                    .children(self.tone_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "color-section",
                "reset-color-section",
                "颜色",
                color_modified,
                true,
                div()
                    .flex()
                    .flex_col()
                    .children(self.color_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "curve-section",
                "reset-curve-section",
                "色调曲线",
                false,
                false,
                self.curve.clone().into_any_element(),
            ),
            (
                "hsl-section",
                "reset-hsl-section",
                "颜色混合器",
                hsl_modified,
                true,
                self.hsl.clone().into_any_element(),
            ),
            (
                "grading-section",
                "reset-grading-section",
                "色彩分级",
                grading_modified,
                true,
                grading,
            ),
            (
                "effects-section",
                "reset-effects-section",
                "效果",
                effects_modified,
                true,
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
            .child(
                div()
                    .px_3()
                    .py_2()
                    .bg(theme::rgb(theme::APP_BG))
                    .border_b_1()
                    .border_color(theme::rgb(theme::HAIRLINE))
                    .text_sm()
                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                    .child("全局光影与色彩精修"),
            )
            .children(groups.into_iter().enumerate().map(
                |(index, (id, reset_id, title, modified, resettable, content))| {
                    section_with_actions(
                        id,
                        title,
                        self.open[index],
                        modified,
                        reset_id,
                        resettable.then(|| {
                            cx.listener(move |panel, _, _, cx| {
                                panel.reset_section(index, cx);
                            })
                        }),
                        content,
                        cx.listener(move |panel, _, _, cx| {
                            panel.open[index] = !panel.open[index];
                            cx.notify();
                        }),
                    )
                },
            ))
    }
}
