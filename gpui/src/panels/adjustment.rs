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
    calibration_rows: Vec<Entity<ResetSlider>>,
    open: [bool; 4],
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
            ParamField::Kelvin,
            ParamField::Tint,
            ParamField::Exposure,
            ParamField::Contrast,
            ParamField::Brightness,
            ParamField::Highlights,
            ParamField::Shadows,
            ParamField::Whites,
            ParamField::Blacks,
            ParamField::Texture,
            ParamField::Clarity,
            ParamField::Dehaze,
            ParamField::Vibrance,
            ParamField::Saturation,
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
            calibration_rows,
            open: [true, false, false, false],
        }
    }
}

impl Render for AdjustmentPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tone = div()
            .flex()
            .flex_col()
            .children(self.tone_rows.iter().cloned().enumerate().map(|(i, row)| {
                div()
                    .children(
                        match i {
                            0 => Some("白平衡"),
                            2 => Some("色调"),
                            9 => Some("偏好"),
                            _ => None,
                        }
                        .map(|label| {
                            div()
                                .mt_2()
                                .mb_1()
                                .text_size(px(11.0))
                                .text_color(theme::rgb(theme::TEXT_DISABLED))
                                .child(label)
                        }),
                    )
                    .child(row)
            }))
            .into_any_element();
        let groups = [
            ("basic-section", "基本", tone),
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
