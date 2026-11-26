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
    fields: [ParamField; 33],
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
            // 0..7: 皮肤磨皮与祛瑕 (PixCake HLFreq + SoftLight + Portraiture + Spotless + Deoil)
            ParamField::SkinSmooth,
            ParamField::KeepTexture,
            ParamField::NeutralGrayStereoscopic,
            ParamField::SkinGlow,
            ParamField::SkinTexture,
            ParamField::Blemish,
            ParamField::Deoil,
            // 7..14: 肤色与光影统一
            ParamField::SkinWhiten,
            ParamField::SkinRuddy,
            ParamField::FaceBright,
            ParamField::FaceSkinUniform,
            ParamField::BodySkinUniform,
            ParamField::SkinTemperature,
            ParamField::SkinTint,
            // 14..21: 眼部与牙齿
            ParamField::DarkCircle,
            ParamField::TeethWhite,
            ParamField::TeethBrightness,
            ParamField::TeethDesaturation,
            ParamField::EyeBright,
            ParamField::EyeRed,
            ParamField::Silkworm,
            // 21..33: 面部与身形重塑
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
            ParamField::BodySlim,
            ParamField::LongLegs,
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
            fields,
            rows,
            open: [true, true, false, false],
            _subscriptions: subscriptions,
        }
    }

    fn apply_recipe(&mut self, recipe: usize, cx: &mut Context<Self>) {
        let recipe_pairs: &[(ParamField, f32)] = match recipe {
            0 => &[
                (ParamField::Blemish, 45.0),
                (ParamField::Deoil, 25.0),
                (ParamField::SkinSmooth, 35.0),
                (ParamField::KeepTexture, 68.0),
                (ParamField::NeutralGrayStereoscopic, 20.0),
                (ParamField::SkinTexture, 15.0),
                (ParamField::SkinGlow, 18.0),
                (ParamField::FaceSkinUniform, 25.0),
                (ParamField::FaceBright, 10.0),
                (ParamField::DarkCircle, 30.0),
            ],
            1 => &[
                (ParamField::Blemish, 55.0),
                (ParamField::Deoil, 20.0),
                (ParamField::SkinSmooth, 45.0),
                (ParamField::KeepTexture, 55.0),
                (ParamField::NeutralGrayStereoscopic, 28.0),
                (ParamField::SkinTexture, -10.0),
                (ParamField::SkinGlow, 68.0),
                (ParamField::SkinWhiten, 22.0),
                (ParamField::SkinRuddy, 16.0),
                (ParamField::FaceBright, 22.0),
                (ParamField::FaceSkinUniform, 35.0),
                (ParamField::DarkCircle, 40.0),
                (ParamField::EyeBright, 25.0),
            ],
            2 => &[
                (ParamField::Blemish, 75.0),
                (ParamField::Deoil, 45.0),
                (ParamField::SkinSmooth, 68.0),
                (ParamField::KeepTexture, 58.0),
                (ParamField::NeutralGrayStereoscopic, 48.0),
                (ParamField::SkinTexture, 20.0),
                (ParamField::SkinGlow, 38.0),
                (ParamField::SkinWhiten, 28.0),
                (ParamField::SkinRuddy, 12.0),
                (ParamField::FaceBright, 25.0),
                (ParamField::FaceSkinUniform, 55.0),
                (ParamField::BodySkinUniform, 45.0),
                (ParamField::DarkCircle, 55.0),
                (ParamField::TeethWhite, 30.0),
                (ParamField::EyeBright, 32.0),
            ],
            _ => &[
                (ParamField::Blemish, 70.0),
                (ParamField::Deoil, 40.0),
                (ParamField::SkinSmooth, 62.0),
                (ParamField::KeepTexture, 48.0),
                (ParamField::NeutralGrayStereoscopic, 35.0),
                (ParamField::SkinTexture, -18.0),
                (ParamField::SkinGlow, 52.0),
                (ParamField::SkinWhiten, 58.0),
                (ParamField::SkinRuddy, 10.0),
                (ParamField::FaceBright, 30.0),
                (ParamField::FaceSkinUniform, 60.0),
                (ParamField::BodySkinUniform, 55.0),
                (ParamField::SkinTemperature, -22.0),
                (ParamField::SkinTint, 8.0),
                (ParamField::DarkCircle, 50.0),
            ],
        };
        let skin_fields: Vec<ParamField> = self.fields[0..20].to_vec();
        self.editor.update(cx, |state, cx| {
            for field in skin_fields {
                let value = recipe_pairs
                    .iter()
                    .find(|(f, _)| *f == field)
                    .map(|(_, v)| *v)
                    .unwrap_or_else(|| field.default());
                field.set_ui(&mut state.params, value);
            }
            cx.notify();
        });
        self.open[0] = true;
        self.open[1] = true;
        let params = self.editor.read(cx).params;
        let _ = self.bridge.submit_render(params, 1536, 1024);
        let editor = self.editor.clone();
        self.project.update(cx, |state, cx| {
            if let Some(index) = state.current {
                state.sync_from_editor(index, &editor.read(cx));
                state.end_history_gesture();
                cx.notify();
            }
        });
        cx.notify();
    }

    fn reset_range(&mut self, range: std::ops::Range<usize>, cx: &mut Context<Self>) {
        let fields_to_reset: Vec<ParamField> = self.fields[range].to_vec();
        let touches_geometry = fields_to_reset.iter().any(|f| f.is_geometry());
        self.editor.update(cx, |state, cx| {
            for field in &fields_to_reset {
                field.set_ui(&mut state.params, field.default());
            }
            cx.notify();
        });
        let params = self.editor.read(cx).params;
        let _ = self.bridge.submit_render(params, 1536, 1024);
        if touches_geometry {
            let _ = self.bridge.refresh_geometry(params);
        }
        let editor = self.editor.clone();
        self.project.update(cx, |state, cx| {
            if let Some(index) = state.current {
                state.sync_from_editor(index, &editor.read(cx));
                state.end_history_gesture();
                cx.notify();
            }
        });
        cx.notify();
    }
}

impl Render for PortraitPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let analysis = self.render_state.read(cx).analysis_status.clone();
        let (analysis_label, analysis_error) = match &analysis {
            AnalysisStatus::Idle => ("等待人物识别".to_string(), None),
            AnalysisStatus::Analyzing => ("AI 人物与语义解析中…".to_string(), None),
            AnalysisStatus::Ready { person_count } => {
                (format!("AI 识别就绪 · {} 位人物", person_count), None)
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
                .rounded(px(4.0))
                .cursor_pointer()
                .bg(theme::rgb(theme::RAISED_BG))
                .border_1()
                .border_color(theme::rgb(theme::AI_BADGE_BORDER))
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
        let current_params = self.editor.read(cx).params;
        let target = current_params.active_face;
        let mask_faces = self.render_state.read(cx).portrait_mask_faces;
        let has_regions = |face: f32| face < 0.0 || mask_faces.contains(&(face as i32));
        let regions_supported = has_regions(target);
        let covered = mask_faces.iter().filter(|face| **face >= 0).count();
        let coverage_message = if !regions_supported {
            Some("该人物的肤色和眼牙区域未识别，可进行面部塑形。".to_string())
        } else if covered < person_count as usize {
            Some(format!(
                "{covered}/{person_count} 人支持肤色和眼牙调整；其余人物仅支持塑形。"
            ))
        } else {
            None
        };
        let target_label = |face: f32| {
            if face < 0.0 {
                "所有人".to_string()
            } else {
                format!(
                    "人物 {}{}",
                    face as u8 + 1,
                    if has_regions(face) { "" } else { "（仅塑形）" }
                )
            }
        };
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
                    .w(px(64.0))
                    .flex_shrink_0()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .text_xs()
                    .child("调整人物"),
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
                            .h(px(25.0))
                            .px_2()
                            .rounded(px(5.0))
                            .flex()
                            .items_center()
                            .text_xs()
                            .cursor_pointer()
                            .border_1()
                            .border_color(theme::rgb(if active {
                                theme::ACCENT
                            } else {
                                theme::HAIRLINE
                            }))
                            .bg(theme::rgb(if active {
                                theme::ACCENT
                            } else {
                                theme::RAISED_BG
                            }))
                            .text_color(theme::rgb(if active {
                                theme::ON_ACCENT
                            } else {
                                theme::TEXT_PRIMARY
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

        let any_modified = self
            .fields
            .iter()
            .any(|f| (f.get(&current_params) - f.default()).abs() > 0.01);
        let recipes = ["原生肌理", "清透水润", "商业精修", "冷白瓷肌"];
        let recipe_bar = regions_supported.then(|| {
            div()
                .flex()
                .flex_col()
                .gap_1()
                .pt_1()
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::rgb(theme::SECTION_HEADER))
                        .child("PixCake 一键商业美颜配方"),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .children(recipes.into_iter().enumerate().map(|(idx, title)| {
                            div()
                                .id(("pixcake-recipe", idx))
                                .h(px(26.0))
                                .px_2()
                                .rounded(px(5.0))
                                .flex()
                                .items_center()
                                .cursor_pointer()
                                .text_xs()
                                .bg(theme::rgb(theme::RAISED_BG))
                                .border_1()
                                .border_color(theme::rgb(theme::CARD_BORDER))
                                .text_color(theme::rgb(theme::TEXT_PRIMARY))
                                .child(title)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.apply_recipe(idx, cx);
                                }))
                        })),
                )
        });

        let groups: [(&'static str, &'static str, &'static str, std::ops::Range<usize>); 4] = [
            ("skin-section", "portrait-reset-skin", "高低频磨皮与祛瑕", 0..7),
            ("skin-color-section", "portrait-reset-tone", "肤色与光影统一", 7..14),
            ("features-section", "portrait-reset-features", "眼部与牙齿", 14..21),
            ("geometry-section", "portrait-reset-geometry", "面部与身形重塑", 21..33),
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
                    .px_3()
                    .py_2()
                    .flex()
                    .items_center()
                    .justify_between()
                    .bg(theme::rgb(theme::APP_BG))
                    .border_b_1()
                    .border_color(theme::rgb(theme::HAIRLINE))
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme::rgb(theme::ACCENT))
                            .child("AI 人像精修 · PixCake Studio"),
                    )
                    .children(any_modified.then(|| {
                        div()
                            .id("portrait-reset-all")
                            .h(px(22.0))
                            .px_2()
                            .rounded(px(4.0))
                            .flex()
                            .items_center()
                            .cursor_pointer()
                            .text_xs()
                            .bg(theme::rgb(theme::AI_BADGE_BG))
                            .border_1()
                            .border_color(theme::rgb(theme::AI_BADGE_BORDER))
                            .text_color(theme::rgb(theme::ACCENT))
                            .child("重置全部")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.reset_range(0..33, cx);
                            }))
                    })),
            )
            .child(
                div()
                    .m_2()
                    .p_3()
                    .rounded(px(7.0))
                    .bg(theme::rgb(theme::CARD_SURFACE))
                    .border_1()
                    .border_color(theme::rgb(theme::CARD_BORDER))
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .text_xs()
                            .text_color(theme::rgb(theme::ACCENT))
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
                    .children(coverage_message.map(|text| {
                        div()
                            .text_xs()
                            .text_color(theme::rgb(theme::TEXT_SECONDARY))
                            .child(text)
                    }))
                    .children(recipe_bar),
            )
            .children(
                groups
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| regions_supported || *i == 3)
                    .map(|(i, (id, reset_id, title, range))| {
                        let group_modified = self.fields[range.clone()]
                            .iter()
                            .any(|f| (f.get(&current_params) - f.default()).abs() > 0.01);
                        let reset_range = range.clone();
                        crate::widgets::section_with_actions(
                            id,
                            title,
                            self.open[i],
                            group_modified,
                            reset_id,
                            Some(cx.listener(move |this, _, _, cx| {
                                this.reset_range(reset_range.clone(), cx);
                            })),
                            div()
                                .flex()
                                .flex_col()
                                .children(self.rows[range].iter().cloned()),
                            cx.listener(move |this, _, _, cx| {
                                this.open[i] = !this.open[i];
                                cx.notify();
                            }),
                        )
                    }),
            )
    }
}
