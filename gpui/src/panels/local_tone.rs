use std::sync::Arc;

use gpui_kit::{
    div, img, px, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement,
    Render, StatefulInteractiveElement, Styled, Window,
};

use crate::{
    bridge::RenderBridge,
    state::{AnalysisStatus, EditorState, RenderState},
    theme,
    widgets::{
        curve::CurveEditor,
        reset_slider::{ParamField, ResetSlider},
    },
};

pub const MASKS: [&str; 6] = ["所有人", "背景", "人物 1", "人物 2", "人物 3", "人物 4"];
pub const SEMANTICS: [&str; 17] = [
    "整个人",
    "衣服",
    "全部皮肤",
    "面部皮肤",
    "身体皮肤",
    "头发",
    "眉毛",
    "眼睛",
    "嘴唇",
    "牙齿",
    "口周",
    "背景",
    "面部",
    "颈部皮肤",
    "口腔",
    "眼白",
    "虹膜",
];
const LOCAL_LABELS: [&str; 12] = [
    "曝光",
    "对比度",
    "亮度",
    "高光",
    "阴影",
    "白色",
    "黑色",
    "纹理",
    "清晰度",
    "祛雾",
    "自然饱和度",
    "饱和度",
];

pub fn record(mask: usize, semantic: usize) -> u8 {
    (mask * 17 + semantic) as u8
}

pub struct LocalTonePanel {
    project: Entity<crate::state::ProjectState>,
    editor: Entity<EditorState>,
    render_state: Entity<RenderState>,
    bridge: Arc<RenderBridge>,
    selected_mask: usize,
    selected_semantic: usize,
    tab: bool,
    rows: Vec<Entity<ResetSlider>>,
    curve: Entity<CurveEditor>,
    _subscriptions: Vec<gpui_kit::Subscription>,
}

impl LocalTonePanel {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<crate::state::ProjectState>,
        editor: Entity<EditorState>,
        render_state: Entity<RenderState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let rows = Self::rows(cx, &project, &editor, &bridge, record(0, 0));
        let curve = cx.new(|cx| {
            CurveEditor::new_local(
                cx,
                project.clone(),
                editor.clone(),
                bridge.clone(),
                record(0, 0),
            )
        });
        let subscriptions = vec![
            cx.observe(&render_state, |_, _, cx| cx.notify()),
            cx.observe(&editor, |_, _, cx| cx.notify()),
        ];
        Self {
            project,
            editor,
            render_state,
            bridge,
            selected_mask: 0,
            selected_semantic: 0,
            tab: false,
            rows,
            curve,
            _subscriptions: subscriptions,
        }
    }

    fn rows(
        cx: &mut Context<Self>,
        project: &Entity<crate::state::ProjectState>,
        editor: &Entity<EditorState>,
        bridge: &Arc<RenderBridge>,
        record: u8,
    ) -> Vec<Entity<ResetSlider>> {
        (0..12)
            .map(|index| {
                cx.new(|cx| {
                    ResetSlider::new(
                        cx,
                        project.clone(),
                        editor.clone(),
                        bridge.clone(),
                        ParamField::Local { record, index },
                    )
                })
            })
            .collect()
    }

    fn refresh_overlay(&self, cx: &Context<Self>) {
        let editor = self.editor.read(cx);
        if editor.mask_overlay_enabled || editor.mask_hover.is_some() {
            let (mask, semantic) = editor
                .mask_hover
                .unwrap_or((self.selected_mask as u8, self.selected_semantic as u8));
            let _ = self.bridge.refresh_local_overlay(mask, semantic);
        }
    }

    fn selected_record(&self) -> u8 {
        record(self.selected_mask, self.selected_semantic)
    }

    pub fn selected_mask(&self) -> usize {
        self.selected_mask
    }

    pub fn selected_semantic(&self) -> usize {
        self.selected_semantic
    }

    pub fn target_exists(&self, mask: usize, semantic: usize, cx: &gpui_kit::App) -> bool {
        let record = record(mask, semantic) as usize;
        let params = &self.editor.read(cx).params;
        let stored = self
            .project
            .read(cx)
            .store
            .as_ref()
            .and_then(|project| {
                project
                    .current
                    .max(0)
                    .try_into()
                    .ok()
                    .and_then(|index: usize| project.photos.get(index))
            })
            .and_then(|photo| photo.local_masks.as_object())
            .is_some_and(|masks| masks.contains_key(&crate::project::record_key(record)));
        let adjustment_start = record * 12;
        let hsl_start = record * 24;
        params.lt_adjustment_bank[adjustment_start..adjustment_start + 12]
            .iter()
            .any(|value| value.abs() > f32::EPSILON)
            || params.lt_hsl_bank[hsl_start..hsl_start + 24]
                .iter()
                .any(|value| value.abs() > f32::EPSILON)
            || params.lt_curve_active[record] != 0
            || self
                .editor
                .read(cx)
                .local_curves
                .contains_key(&(record as u8))
            || stored
    }

    pub fn set_hover_target(&mut self, target: Option<(usize, usize)>, cx: &mut Context<Self>) {
        self.editor.update(cx, |state, cx| {
            state.mask_hover = target.map(|(mask, semantic)| (mask as u8, semantic as u8));
            cx.notify();
        });
        if let Some((mask, semantic)) = target {
            let _ = self
                .bridge
                .refresh_local_overlay(mask as u8, semantic as u8);
        } else if self.editor.read(cx).mask_overlay_enabled {
            let _ = self
                .bridge
                .refresh_local_overlay(self.selected_mask as u8, self.selected_semantic as u8);
        }
        cx.notify();
    }

    pub fn select_mask(&mut self, mask: usize, semantic: usize, cx: &mut Context<Self>) {
        self.selected_mask = mask;
        self.selected_semantic = semantic;
        let record = self.selected_record();
        self.rows = Self::rows(cx, &self.project, &self.editor, &self.bridge, record);
        self.curve
            .update(cx, |curve, _| curve.set_local_record(record));
        self.refresh_overlay(cx);
        cx.notify();
    }
}

impl Render for LocalTonePanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let active = self.selected_record();
        let overlay = self.editor.read(cx).mask_overlay_enabled;
        let analysis = self.render_state.read(cx).analysis_status.clone();
        let person_count = match &analysis {
            AnalysisStatus::Ready { person_count } => *person_count as usize,
            _ => 0,
        };
        let (analysis_label, analysis_error) = match analysis {
            AnalysisStatus::Idle => ("等待分析".to_string(), None),
            AnalysisStatus::Analyzing => ("分析中…".to_string(), None),
            AnalysisStatus::Ready { person_count } => {
                (format!("分析完成 · {} 张人脸", person_count), None)
            }
            AnalysisStatus::Degraded(failed) => (format!("部分功能不可用：{failed}"), None),
            AnalysisStatus::Unavailable(message) => ("AI 不可用".to_string(), Some(message)),
        };
        let rows = self.rows.iter().cloned();
        let view = cx.entity();
        let previews = self.render_state.read(cx).person_previews.clone();
        let selected_semantic = self.selected_semantic;
        let mask_buttons =
            MASKS
                .into_iter()
                .enumerate()
                .filter(|(mask, _)| *mask < 2 || *mask - 2 < person_count)
                .map(|(mask, name)| {
                    let view = view.clone();
                    let hover_view = view.clone();
                    let leave_view = view.clone();
                    let hover_semantic = if mask == 1 { 0 } else { selected_semantic };
                    let preview = mask
                        .checked_sub(2)
                        .and_then(|slot| previews.get(slot).cloned().flatten());
                    div()
                        .id(("local-mask", mask))
                        .flex_1()
                        .h(px(36.0))
                        .px_1()
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap_1()
                        .text_sm()
                        .text_color(theme::rgb(if self.selected_mask == mask {
                            theme::ON_ACCENT
                        } else {
                            theme::TEXT_SECONDARY
                        }))
                        .bg(theme::rgb(if self.selected_mask == mask {
                            theme::ACCENT
                        } else {
                            theme::RAISED_BG
                        }))
                        .on_click(move |_, _, cx| {
                            view.update(cx, |panel, cx| {
                                panel.select_mask(
                                    mask,
                                    if mask == 1 {
                                        0
                                    } else {
                                        panel.selected_semantic
                                    },
                                    cx,
                                );
                            })
                        })
                        .on_hover(move |hovered, _, cx| {
                            if *hovered {
                                hover_view.update(cx, |panel, cx| {
                                    panel.set_hover_target(Some((mask, hover_semantic)), cx);
                                });
                            } else {
                                leave_view.update(cx, |panel, cx| panel.set_hover_target(None, cx));
                            }
                        })
                        .children(preview.map(|image| {
                            img(image).size(px(22.0)).flex_shrink_0().rounded(px(11.0))
                        }))
                        .child(name)
                });
        let semantic_buttons = SEMANTICS
            .into_iter()
            .enumerate()
            .filter(|(_, name)| *name != "未使用")
            .map(|(semantic, name)| {
                let view = view.clone();
                let hover_view = view.clone();
                let leave_view = view.clone();
                let hover_mask = self.selected_mask;
                div()
                    .id(("local-semantic", semantic))
                    .h(px(25.0))
                    .px_1()
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .text_color(theme::rgb(if self.selected_semantic == semantic {
                        theme::TEXT_PRIMARY
                    } else {
                        theme::TEXT_SECONDARY
                    }))
                    .bg(theme::rgb(if self.selected_semantic == semantic {
                        theme::RAISED_BG
                    } else {
                        theme::PANEL_BG
                    }))
                    .on_click(move |_, _, cx| {
                        view.update(cx, |panel, cx| {
                            panel.select_mask(panel.selected_mask, semantic, cx);
                        })
                    })
                    .on_hover(move |hovered, _, cx| {
                        if *hovered {
                            hover_view.update(cx, |panel, cx| {
                                panel.set_hover_target(Some((hover_mask, semantic)), cx);
                            });
                        } else {
                            leave_view.update(cx, |panel, cx| panel.set_hover_target(None, cx));
                        }
                    })
                    .child(name)
            });
        let editor = self.editor.clone();
        let overlay_bridge = self.bridge.clone();
        let overlay_selection = (self.selected_mask as u8, self.selected_semantic as u8);
        let overlay_button = div()
            .id("mask-overlay-toggle")
            .h(px(28.0))
            .flex()
            .items_center()
            .justify_between()
            .px_2()
            .bg(theme::rgb(theme::RAISED_BG))
            .text_color(theme::rgb(theme::TEXT_SECONDARY))
            .child(if overlay {
                "蒙版范围 · 显示中"
            } else {
                "显示蒙版范围"
            })
            .child(if overlay { "●" } else { "○" })
            .on_click(move |_, _, cx| {
                editor.update(cx, |state, cx| {
                    state.mask_overlay_enabled = !state.mask_overlay_enabled;
                    eprintln!(
                        "[pixelmaster] mask overlay enabled={}",
                        state.mask_overlay_enabled
                    );
                    cx.notify();
                });
                let _ =
                    overlay_bridge.refresh_local_overlay(overlay_selection.0, overlay_selection.1);
            });
        let tabs = {
            let view_adjust = view.clone();
            let view_curve = view.clone();
            div()
                .flex()
                .gap_1()
                .child(
                    div()
                        .id("local-adjust-tab")
                        .flex_1()
                        .h(px(28.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_sm()
                        .text_color(theme::rgb(if !self.tab {
                            theme::ON_ACCENT
                        } else {
                            theme::TEXT_SECONDARY
                        }))
                        .bg(theme::rgb(if !self.tab {
                            theme::ACCENT
                        } else {
                            theme::RAISED_BG
                        }))
                        .on_click(move |_, _, cx| {
                            view_adjust.update(cx, |panel, cx| {
                                panel.tab = false;
                                cx.notify();
                            })
                        })
                        .child("局部蒙版")
                        .child(
                            div()
                                .px_2()
                                .py_2()
                                .text_xs()
                                .text_color(theme::rgb(theme::TEXT_SECONDARY))
                                .child("人物 / 身体 / 背景 AI 蒙版 · 悬停查看覆盖范围"),
                        ),
                )
                .child(
                    div()
                        .id("local-curve-tab")
                        .flex_1()
                        .h(px(28.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_sm()
                        .text_color(theme::rgb(if self.tab {
                            theme::ON_ACCENT
                        } else {
                            theme::TEXT_SECONDARY
                        }))
                        .bg(theme::rgb(if self.tab {
                            theme::ACCENT
                        } else {
                            theme::RAISED_BG
                        }))
                        .on_click(move |_, _, cx| {
                            view_curve.update(cx, |panel, cx| {
                                panel.tab = true;
                                cx.notify();
                            })
                        })
                        .child("局部曲线"),
                )
        };
        let body = if self.tab {
            self.curve.clone().into_any_element()
        } else {
            div()
                .flex()
                .flex_col()
                .children(rows.map(|row| row.into_any_element()))
                .into_any_element()
        };
        div()
            .w_full()
            .h_full()
            .min_h_0()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .bg(theme::rgb(theme::PANEL_BG))
            .child(
                div()
                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                    .text_sm()
                    .child("局部影调"),
            )
            .child(div().flex().gap_1().children(mask_buttons))
            .children(
                (self.selected_mask >= 2 && self.selected_mask - 2 >= person_count).then(|| {
                    div()
                        .text_xs()
                        .text_color(theme::rgb(theme::HISTO_R))
                        .child(format!(
                            "{} 不在本次识别结果中，调整不会生效",
                            MASKS[self.selected_mask]
                        ))
                }),
            )
            .children(
                (self.selected_mask != 1)
                    .then(|| div().flex().flex_wrap().gap_1().children(semantic_buttons)),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::AI_ACCENT))
                    .child(analysis_label),
            )
            .children(analysis_error.into_iter().map(|message| {
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::HISTO_R))
                    .child(message)
            }))
            .child(
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_DISABLED))
                    .child(format!("记录 {} · {}", active, LOCAL_LABELS.len())),
            )
            .child(overlay_button)
            .child(tabs)
            .child(
                div()
                    .id("local-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(body),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::{record, SEMANTICS};
    #[test]
    fn labels_follow_the_model_bank_contract() {
        use pm_ai::body_parser::LocalToneSemantic as S;
        assert_eq!(SEMANTICS[S::FaceSkin as usize], "面部皮肤");
        assert_eq!(SEMANTICS[S::Clothes as usize], "衣服");
        assert_eq!(SEMANTICS[S::BodySkin as usize], "身体皮肤");
        assert_eq!(SEMANTICS[S::EyeWhite as usize], "眼白");
        assert_eq!(SEMANTICS[S::Iris as usize], "虹膜");
    }
    #[test]
    fn local_record_layout_is_six_by_seventeen() {
        assert_eq!(record(0, 0), 0);
        assert_eq!(record(5, 16), 101);
    }
}
