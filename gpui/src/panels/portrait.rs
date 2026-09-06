use std::sync::Arc;

use gpui_kit::{
    div, px, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
};

use crate::{
    bridge::RenderBridge,
    state::{AnalysisStatus, EditorState, RenderState},
    theme,
    widgets::reset_slider::{ParamField, ResetSlider},
};

pub struct PortraitPanel {
    project: Entity<crate::state::ProjectState>,
    editor: Entity<EditorState>,
    render_state: Entity<RenderState>,
    bridge: Arc<RenderBridge>,
    rows: Vec<Entity<ResetSlider>>,
}

impl PortraitPanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<crate::state::ProjectState>,
        editor: Entity<EditorState>,
        render_state: Entity<RenderState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let fields = [
            ParamField::SkinSmooth,
            ParamField::Blemish,
            ParamField::KeepTexture,
            ParamField::Deoil,
            ParamField::SkinTexture,
            ParamField::SkinGlow,
            ParamField::SkinWhiten,
            ParamField::SkinRuddy,
            ParamField::FaceBright,
            ParamField::FaceSkinUniform,
            ParamField::BodySkinUniform,
            ParamField::DarkCircle,
            ParamField::TeethWhite,
            ParamField::EyeBright,
            ParamField::EyeRed,
            ParamField::FaceSlim,
            ParamField::FaceSmall,
            ParamField::VFace,
            ParamField::ChinLen,
            ParamField::ChinSharp,
            ParamField::EyeSize,
            ParamField::EyeDist,
            ParamField::NoseSize,
            ParamField::MouthSize,
            ParamField::MouthWidth,
        ];
        let rows = fields
            .into_iter()
            .map(|field| {
                cx.new(|cx| {
                    ResetSlider::new(cx, project.clone(), editor.clone(), bridge.clone(), field)
                })
            })
            .collect();
        Self {
            project,
            editor,
            render_state,
            bridge,
            rows,
        }
    }
}

impl Render for PortraitPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let analysis = self.render_state.read(cx).analysis_status.clone();
        let (analysis_label, analysis_error) = match &analysis {
            AnalysisStatus::Idle => ("等待分析".to_string(), None),
            AnalysisStatus::Analyzing => ("分析中…".to_string(), None),
            AnalysisStatus::Ready { person_count } => {
                (format!("分析完成 · {} 张人脸", person_count), None)
            }
            AnalysisStatus::Degraded(failed) => (format!("部分功能不可用：{failed}"), None),
            AnalysisStatus::Unavailable(message) => ("AI 不可用".to_string(), Some(message.clone())),
        };
        let analysis_retry = matches!(&analysis, AnalysisStatus::Degraded(_) | AnalysisStatus::Unavailable(_));
        let source_for_retry = self.project.read(cx).source_path.clone();
        let retry_editor = self.editor.clone();
        let retry_render = self.render_state.clone();
        let retry_bridge = self.bridge.clone();
        let retry_button = analysis_retry.then(|| {
            div()
                .id("portrait-analysis-retry")
                .px_2()
                .py_1()
                .bg(theme::rgb(theme::RAISED_BG))
                .text_color(theme::rgb(theme::AI_ACCENT))
                .child("重新识别")
                .on_click(move |_, _, cx| {
                    let Some(source) = source_for_retry.clone() else { return };
                    retry_render.update(cx, |state, cx| {
                        state.analysis_status = AnalysisStatus::Analyzing;
                        cx.notify();
                    });
                    let _ = retry_bridge.load_source(source);
                    let _ = retry_bridge.submit_render(retry_editor.read(cx).params, 1536, 1024);
                })
        });
        let person_count = match analysis {
            AnalysisStatus::Ready { person_count } => person_count,
            _ => 0,
        };
        let project = self.project.clone();
        let target = self.editor.read(cx).params.active_face;
        let editor = self.editor.clone();
        let bridge = self.bridge.clone();
        let target_row = div()
            .flex()
            .items_center()
            .gap_2()
            .child(
                div()
                    .w(px(76.0))
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .text_sm()
                    .child("目标"),
            )
            .child(
                div()
                    .id("portrait-target")
                    .flex_1()
                    .h(px(28.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_2()
                    .bg(theme::rgb(theme::RAISED_BG))
                    .text_color(theme::rgb(theme::AI_ACCENT))
                    .child(if target < 0.0 {
                        "所有人".to_string()
                    } else {
                        format!("人脸 {}", target as u8 + 1)
                    })
                    .on_click(move |_, _, cx| {
                        editor.update(cx, |state, cx| {
                            let active = if state.params.active_face < 0.0 {
                                person_count
                            } else {
                                state.params.active_face as u32
                            };
                            let next = (active + 1) % (person_count + 1).max(1);
                            state.params.active_face = if next == person_count {
                                -1.0
                            } else {
                                next as f32
                            };
                            cx.notify();
                        });
                        let params = editor.read(cx).params;
                        let _ = bridge.refresh_face_mask(params.active_face);
                        let _ = bridge.refresh_geometry(params);
                        project.update(cx, |state, cx| {
                            if let Some(index) = state.current {
                                state.sync_from_editor(index, &editor.read(cx));
                                cx.notify();
                            }
                        });
                    }),
            );
        div()
            .w(px(300.0))
            .h_full()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .bg(theme::rgb(theme::PANEL_BG))
            .child(
                div()
                    .text_color(theme::rgb(theme::AI_ACCENT))
                    .text_sm()
                    .child("人像精修"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .text_color(theme::rgb(theme::AI_ACCENT))
                    .child(analysis_label)
                    .children(retry_button),
            )
            .children(analysis_error.into_iter().map(|message| {
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::HISTO_R))
                    .child(message)
            }))
            .child(target_row)
            .child(
                div()
                    .id("portrait-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .children(self.rows.iter().cloned().map(|row| row.into_any_element())),
            )
    }
}
