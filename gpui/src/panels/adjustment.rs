use std::sync::Arc;

use gpui_kit::{
    div, px, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
};

use crate::widgets::{
    curve::CurveEditor,
    histogram::HistogramView,
    hsl_grid::HslGrid,
    reset_slider::{ParamField, ResetSlider},
};
use crate::{
    bridge::RenderBridge,
    state::{EditorState, InspectorTab, RenderState},
    theme,
};

pub struct AdjustmentPanel {
    editor: Entity<EditorState>,
    render_state: Entity<RenderState>,
    _bridge: Arc<RenderBridge>,
    histogram: Entity<HistogramView>,
    curve: Entity<CurveEditor>,
    hsl: Entity<HslGrid>,
    tone_rows: Vec<Entity<ResetSlider>>,
    calibration_rows: Vec<Entity<ResetSlider>>,
}

impl AdjustmentPanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<crate::state::ProjectState>,
        editor: Entity<EditorState>,
        render_state: Entity<RenderState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let histogram = cx.new(|_| HistogramView::new(render_state.clone()));
        let curve = cx.new(|_| CurveEditor::new(project.clone(), editor.clone(), bridge.clone()));
        let hsl = cx.new(|_| HslGrid::new(project.clone(), editor.clone(), bridge.clone()));
        let tone_fields = [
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
            ParamField::Kelvin,
            ParamField::Tint,
        ];
        let calibration_fields = [
            ParamField::CalibRh,
            ParamField::CalibRs,
            ParamField::CalibGh,
            ParamField::CalibGs,
            ParamField::CalibBh,
            ParamField::CalibBs,
        ];
        let tone_rows = tone_fields
            .into_iter()
            .map(|field| {
                cx.new(|cx| {
                    ResetSlider::new(cx, project.clone(), editor.clone(), bridge.clone(), field)
                })
            })
            .collect();
        let calibration_rows = calibration_fields
            .into_iter()
            .map(|field| {
                cx.new(|cx| {
                    ResetSlider::new(cx, project.clone(), editor.clone(), bridge.clone(), field)
                })
            })
            .collect();
        Self {
            editor,
            render_state,
            _bridge: bridge,
            histogram,
            curve,
            hsl,
            tone_rows,
            calibration_rows,
        }
    }
}

impl Render for AdjustmentPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tab = self.editor.read(cx).inspector_tab;
        let status = match &self.render_state.read(cx).engine_status {
            crate::state::EngineStatus::Empty => "准备打开 RAW",
            crate::state::EngineStatus::Loading => "正在加载",
            crate::state::EngineStatus::WorkerDown(_) => "渲染器不可用",
            crate::state::EngineStatus::Ready => "渲染器就绪",
        };
        let rows = self
            .tone_rows
            .iter()
            .cloned()
            .map(|row| row.into_any_element());
        let calibration = self
            .calibration_rows
            .iter()
            .cloned()
            .map(|row| row.into_any_element());
        let tabs = {
            let editor = self.editor.clone();
            div().h(px(32.0)).flex().gap_1().children(
                [
                    (InspectorTab::Adjust, "调整"),
                    (InspectorTab::Curve, "曲线"),
                    (InspectorTab::Hsl, "HSL"),
                ]
                .into_iter()
                .enumerate()
                .map(|(index, (tab, label))| {
                    let editor = editor.clone();
                    div()
                        .id(("inspector-tool", index))
                        .flex_1()
                        .items_center()
                        .justify_center()
                        .text_sm()
                        .text_color(theme::rgb(if tab == self.editor.read(cx).inspector_tab {
                            theme::TEXT_PRIMARY
                        } else {
                            theme::TEXT_SECONDARY
                        }))
                        .bg(theme::rgb(if tab == self.editor.read(cx).inspector_tab {
                            theme::ACCENT
                        } else {
                            theme::RAISED_BG
                        }))
                        .on_click(move |_, _, cx| {
                            editor.update(cx, |state, cx| {
                                state.inspector_tab = tab;
                                cx.notify();
                            })
                        })
                        .child(label)
                }),
            )
        };
        let body = match tab {
            InspectorTab::Adjust => div()
                .flex()
                .flex_col()
                .child(
                    div()
                        .text_color(theme::rgb(theme::TEXT_PRIMARY))
                        .text_sm()
                        .child("影调"),
                )
                .children(rows)
                .child(
                    div()
                        .mt_3()
                        .text_color(theme::rgb(theme::TEXT_PRIMARY))
                        .text_sm()
                        .child("校准"),
                )
                .children(calibration)
                .into_any_element(),
            InspectorTab::Curve => self.curve.clone().into_any_element(),
            InspectorTab::Hsl => self.hsl.clone().into_any_element(),
            InspectorTab::Portrait | InspectorTab::LocalTone => {
                div().child("切换到 AI Retouch 面板").into_any_element()
            }
        };
        div()
            .w(px(300.0))
            .h_full()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .bg(theme::rgb(theme::PANEL_BG))
            .border_l_1()
            .border_color(theme::rgb(theme::HAIRLINE))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child("调整")
                    .child(status),
            )
            .child(self.histogram.clone())
            .child(tabs)
            .child(
                div()
                    .id("adjustment-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(body),
            )
    }
}
