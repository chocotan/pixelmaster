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
    open: [bool; 4],
    _subscriptions: Vec<gpui_kit::Subscription>,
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
            ParamField::NeutralGrayStereoscopic,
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
            ParamField::TeethBrightness,
            ParamField::TeethDesaturation,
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
            ParamField::SkinTemperature,
            ParamField::SkinTint,
        ];
        let rows = fields
            .into_iter()
            .map(|field| {
                cx.new(|cx| {
                    ResetSlider::new(cx, project.clone(), editor.clone(), bridge.clone(), field)
                })
            })
            .collect();
        let subscriptions = vec![
            cx.observe(&render_state, |_, _, cx| cx.notify()),
            cx.observe(&editor, |_, _, cx| cx.notify()),
        ];
        Self {
            project,
            editor,
            render_state,
            bridge,
            rows,
            open: [true, true, false, false],
            _subscriptions: subscriptions,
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
            AnalysisStatus::Unavailable(message) => {
                ("AI 不可用".to_string(), Some(message.clone()))
            }
        };
        let analysis_retry = matches!(
            &analysis,
            AnalysisStatus::Degraded(_) | AnalysisStatus::Unavailable(_)
        );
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
                    let Some(source) = source_for_retry.clone() else {
                        return;
                    };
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
        let mask_faces = self.render_state.read(cx).portrait_mask_faces;
        let has_regions = |face: f32| face < 0.0 || mask_faces.contains(&(face as i32));
        let regions_supported = has_regions(target);
        let covered = mask_faces.iter().filter(|face| **face >= 0).count();
        let coverage_message = if !regions_supported {
            Some("该人物的肤色和眼牙区域未识别，可进行面部塑形。".to_string())
        } else if covered < person_count as usize {
            Some(format!("{covered}/{person_count} 人支持肤色和眼牙调整；其余人物仅支持塑形。"))
        } else { None };
        let target_label = |face: f32| {
            if face < 0.0 {
                "所有人".to_string()
            } else {
                format!("人脸 {}{}", face as u8 + 1, if has_regions(face) { "" } else { "（仅塑形）" })
            }
        };
        // Choices come from the analysis result, so an absent face cannot be targeted.
        let choices: Vec<f32> = std::iter::once(-1.0)
            .chain((0..person_count).map(|i| i as f32))
            .collect();
        let target_valid = target < 0.0 || (target as u32) < person_count;
        let target_row = div()
            .flex()
            .items_center()
            .gap_2()
            .child(
                div()
                    .w(px(theme::LABEL_W))
                    .flex_shrink_0()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .text_sm()
                    .child("目标"),
            )
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .children(choices.into_iter().enumerate().map(|(i, face)| {
                        let editor = self.editor.clone();
                        let bridge = self.bridge.clone();
                        let project = project.clone();
                        let active = target == face;
                        div()
                            .id(("portrait-target", i))
                            .h(px(26.0))
                            .px_2()
                            .flex()
                            .items_center()
                            .text_sm()
                            .cursor_pointer()
                            .bg(theme::rgb(if active {
                                theme::ACCENT
                            } else {
                                theme::RAISED_BG
                            }))
                            .text_color(theme::rgb(if active {
                                theme::ON_ACCENT
                            } else {
                                theme::TEXT_SECONDARY
                            }))
                            .child(target_label(face))
                            .on_click(move |_, _, cx| {
                                editor.update(cx, |state, cx| {
                                    state.params.active_face = face;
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
                            })
                    }))
                    .children((!target_valid).then(|| {
                        div()
                            .text_xs()
                            .text_color(theme::rgb(theme::HISTO_R))
                            .child(format!(
                                "已保存的{}不在本次识别结果中",
                                target_label(target)
                            ))
                    })),
            );
        let groups = [
            ("skin-section", "皮肤", 0..6),
            ("skin-color-section", "肤色", 6..11),
            ("features-section", "眼部与牙齿", 11..17),
            ("geometry-section", "面部形体", 17..27),
        ];
        div()
            .id("portrait-scroll")
            .w_full()
            .h_full()
            .min_h_0()
            .bg(theme::rgb(theme::PANEL_BG))
            .overflow_y_scroll()
            .child(
                div()
                    .p_3()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .text_xs()
                            .text_color(theme::rgb(theme::TEXT_SECONDARY))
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
                    .children(coverage_message.map(|text| div().text_xs().text_color(theme::rgb(theme::TEXT_SECONDARY)).child(text))),
            )
            .children(
                groups
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| regions_supported || *i == 3)
                    .map(|(i, (id, title, range))| {
                        crate::widgets::section(
                            id,
                            title,
                            self.open[i],
                            div()
                                .flex()
                                .flex_col()
                                .children(self.rows[range].iter().cloned())
                                .children((i == 1).then_some(&self.rows[27..29])
                                    .into_iter().flatten().cloned()),
                            cx.listener(move |this, _, _, cx| {
                                this.open[i] = !this.open[i];
                                cx.notify();
                            }),
                        )
                    }),
            )
    }
}
