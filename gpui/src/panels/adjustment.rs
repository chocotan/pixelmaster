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
    detail_rows: Vec<Entity<ResetSlider>>,
    parametric_rows: Vec<Entity<ResetSlider>>,
    bw_rows: Vec<Entity<ResetSlider>>,
    calib_rows: Vec<Entity<ResetSlider>>,
    lens_rows: Vec<Entity<ResetSlider>>,
    curve: Entity<CurveEditor>,
    hsl: Entity<HslGrid>,
    grading_wheels: Vec<Entity<crate::widgets::grading_wheel::GradingWheel>>,
    grading_rows: Vec<Entity<ResetSlider>>,
    open: [bool; 10],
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
    ParamField::Fade,
    ParamField::SoftGlow,
    ParamField::PortraitBlur,
    ParamField::ColorDispersion,
    ParamField::RadialBlur,
    ParamField::Vignette,
    ParamField::VignetteMid,
    ParamField::VignetteFeather,
    ParamField::VignetteRoundness,
    ParamField::VignetteHighlights,
    ParamField::GrainAmount,
    ParamField::GrainSize,
    ParamField::GrainRoughness,
];

const DETAIL_FIELDS: &[ParamField] = &[
    ParamField::Sharpen,
    ParamField::SharpenRadius,
    ParamField::SharpenDetail,
    ParamField::NoiseDetail { index: 4 },
    ParamField::NoiseReduction,
    ParamField::NoiseDetail { index: 0 },
    ParamField::NoiseDetail { index: 1 },
    ParamField::ColorNoise,
    ParamField::NoiseDetail { index: 2 },
    ParamField::NoiseDetail { index: 3 },
    ParamField::AiDenoiseAmount,
];

const PARAMETRIC_FIELDS: &[ParamField] = &[
    ParamField::Parametric { index: 0 },
    ParamField::Parametric { index: 1 },
    ParamField::Parametric { index: 2 },
    ParamField::Parametric { index: 3 },
];

const BW_FIELDS: &[ParamField] = &[
    ParamField::BwEnabled,
    ParamField::BwMix { sector: 0 },
    ParamField::BwMix { sector: 1 },
    ParamField::BwMix { sector: 2 },
    ParamField::BwMix { sector: 3 },
    ParamField::BwMix { sector: 4 },
    ParamField::BwMix { sector: 5 },
    ParamField::BwMix { sector: 6 },
    ParamField::BwMix { sector: 7 },
];

const CALIB_FIELDS: &[ParamField] = &[
    ParamField::CalibRh,
    ParamField::CalibRs,
    ParamField::CalibGh,
    ParamField::CalibGs,
    ParamField::CalibBh,
    ParamField::CalibBs,
];

const LENS_FIELDS: &[ParamField] = &[
    ParamField::Distortion,
    ParamField::ChromaticAberration,
    ParamField::KeystoneV,
    ParamField::KeystoneH,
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
        let detail_rows = rows(DETAIL_FIELDS);
        let parametric_rows = rows(PARAMETRIC_FIELDS);
        let bw_rows = rows(BW_FIELDS);
        let calib_rows = rows(CALIB_FIELDS);
        let lens_rows = rows(LENS_FIELDS);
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
            detail_rows,
            parametric_rows,
            bw_rows,
            calib_rows,
            lens_rows,
            curve,
            hsl,
            grading_wheels,
            grading_rows,
            open: [true, true, false, false, false, false, false, false, false, false],
            _subscriptions: subscriptions,
        }
    }

    fn reset_fields(params: &mut pm_engine::AdjustParams, fields: &[ParamField]) {
        for &f in fields {
            f.set(params, f.default());
        }
    }

    fn reset_section(&mut self, index: usize, cx: &mut Context<Self>) {
        self.editor.update(cx, |state, cx| {
            match index {
                0 => Self::reset_fields(&mut state.params, TONE_FIELDS),
                1 => Self::reset_fields(&mut state.params, COLOR_FIELDS),
                2 => Self::reset_fields(&mut state.params, PARAMETRIC_FIELDS),
                3 => {
                    state.params.hsl = [[0.0; 3]; 8];
                }
                4 => Self::reset_fields(&mut state.params, BW_FIELDS),
                5 => {
                    state.params.color_grading = [[0.0; 3]; 4];
                    state.params.grading_blending = ParamField::GradingBlending.default();
                    state.params.grading_balance = ParamField::GradingBalance.default();
                }
                6 => Self::reset_fields(&mut state.params, DETAIL_FIELDS),
                7 => Self::reset_fields(&mut state.params, EFFECT_FIELDS),
                8 => Self::reset_fields(&mut state.params, CALIB_FIELDS),
                9 => Self::reset_fields(&mut state.params, LENS_FIELDS),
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
        let any_mod = |fields: &[ParamField]| {
            fields
                .iter()
                .any(|f| (f.get(&params) - f.default()).abs() > 0.005)
        };
        let tone_modified = any_mod(TONE_FIELDS);
        let color_modified = any_mod(COLOR_FIELDS);
        let parametric_modified = any_mod(PARAMETRIC_FIELDS);
        let hsl_modified = params.hsl.iter().flatten().any(|v| v.abs() > 0.005);
        let bw_modified = any_mod(BW_FIELDS);
        let grading_modified = params
            .color_grading
            .iter()
            .flatten()
            .any(|v| v.abs() > 0.005)
            || (params.grading_blending - ParamField::GradingBlending.default()).abs() > 0.005
            || (params.grading_balance - ParamField::GradingBalance.default()).abs() > 0.005;
        let detail_modified = any_mod(DETAIL_FIELDS);
        let effects_modified = any_mod(EFFECT_FIELDS);
        let calib_modified = any_mod(CALIB_FIELDS);
        let lens_modified = any_mod(LENS_FIELDS);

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
        let groups: [(&'static str, &'static str, &'static str, bool, bool, AnyElement); 10] = [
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
                parametric_modified,
                parametric_modified,
                div()
                    .flex()
                    .flex_col()
                    .child(self.curve.clone())
                    .children(self.parametric_rows.iter().cloned())
                    .into_any_element(),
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
                "bw-section",
                "reset-bw-section",
                "黑白混色",
                bw_modified,
                true,
                div()
                    .flex()
                    .flex_col()
                    .children(self.bw_rows.iter().cloned())
                    .into_any_element(),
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
                "detail-section",
                "reset-detail-section",
                "锐化与降噪",
                detail_modified,
                true,
                div()
                    .flex()
                    .flex_col()
                    .children(self.detail_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "effects-section",
                "reset-effects-section",
                "效果与胶片",
                effects_modified,
                true,
                div()
                    .flex()
                    .flex_col()
                    .children(self.effect_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "calib-section",
                "reset-calib-section",
                "相机校准",
                calib_modified,
                true,
                div()
                    .flex()
                    .flex_col()
                    .children(self.calib_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "lens-section",
                "reset-lens-section",
                "镜头与透视校正",
                lens_modified,
                true,
                div()
                    .flex()
                    .flex_col()
                    .children(self.lens_rows.iter().cloned())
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
