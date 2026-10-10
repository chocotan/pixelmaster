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

pub struct AdjustmentPanel {
    curve: Entity<CurveEditor>,
    hsl: Entity<HslGrid>,
    tone_rows: Vec<Entity<ResetSlider>>,
    color_rows: Vec<Entity<ResetSlider>>,
    effect_rows: Vec<Entity<ResetSlider>>,
    detail_rows: Vec<Entity<ResetSlider>>,
    calibration_rows: Vec<Entity<ResetSlider>>,
    open: [bool; 7],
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
        let mut rows = |fields: &[ParamField]| {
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
        let effect_rows = rows(&[
            ParamField::Texture,
            ParamField::Clarity,
            ParamField::Dehaze,
            ParamField::Vignette,
            ParamField::VignetteMid,
            ParamField::GrainAmount,
            ParamField::GrainSize,
        ]);
        let detail_rows = rows(&[
            ParamField::Sharpen,
            ParamField::SharpenRadius,
            ParamField::SharpenDetail,
            ParamField::NoiseReduction,
            ParamField::ColorNoise,
        ]);
        let calibration_rows = rows(&[
            ParamField::CalibRh,
            ParamField::CalibRs,
            ParamField::CalibGh,
            ParamField::CalibGs,
            ParamField::CalibBh,
            ParamField::CalibBs,
        ]);
        Self {
            curve,
            hsl,
            tone_rows,
            color_rows,
            effect_rows,
            detail_rows,
            calibration_rows,
            open: [true, true, false, false, false, false, false],
        }
    }
}

impl Render for AdjustmentPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tone = div()
            .flex()
            .flex_col()
            .children(self.tone_rows.iter().cloned())
            .into_any_element();
        let groups = [
            ("basic-section", "光影", tone),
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
            (
                "effects-section",
                "效果",
                div()
                    .flex()
                    .flex_col()
                    .children(self.effect_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "detail-section",
                "细节",
                div()
                    .flex()
                    .flex_col()
                    .children(self.detail_rows.iter().cloned())
                    .into_any_element(),
            ),
            (
                "calibration-section",
                "校准",
                div()
                    .flex()
                    .flex_col()
                    .children(self.calibration_rows.iter().cloned())
                    .into_any_element(),
            ),
        ];
        div()
            .id("adjust-scroll")
            .size_full()
            .min_h_0()
            .bg(theme::rgb(theme::PANEL_BG))
            .overflow_y_scroll()
            .children(
                groups
                    .into_iter()
                    .enumerate()
                    .map(|(i, (id, title, content))| {
                        section(
                            id,
                            title,
                            self.open[i],
                            content,
                            cx.listener(move |this, _, _, cx| {
                                this.open[i] = !this.open[i];
                                cx.notify();
                            }),
                        )
                    }),
            )
    }
}
