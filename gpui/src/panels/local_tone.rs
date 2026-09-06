use std::sync::Arc;

use gpui_kit::{
    div, px, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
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

const MASKS: [&str; 6] = ["所有人", "背景", "人物 1", "人物 2", "人物 3", "人物 4"];
const SEMANTICS: [&str; 17] = [
    "整个人",
    "面部皮肤",
    "全部皮肤",
    "全部衣服",
    "头发",
    "眉毛",
    "眼珠",
    "眼白",
    "嘴唇",
    "牙齿",
    "鼻子",
    "耳朵",
    "未使用",
    "未使用",
    "身体",
    "服装细节",
    "其他",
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

fn record(mask: usize, semantic: usize) -> u8 {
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
        let curve = cx.new(|_| {
            CurveEditor::new_local(
                project.clone(),
                editor.clone(),
                bridge.clone(),
                record(0, 0),
            )
        });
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

    fn selected_record(&self) -> u8 {
        record(self.selected_mask, self.selected_semantic)
    }
}

impl Render for LocalTonePanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let active = self.selected_record();
        let overlay = self.editor.read(cx).mask_overlay_enabled;
        let analysis = self.render_state.read(cx).analysis_status.clone();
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
        let mask_buttons = MASKS.into_iter().enumerate().map(|(mask, name)| {
            let view = view.clone();
            div()
                .id(("local-mask", mask))
                .flex_1()
                .h(px(28.0))
                .flex()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(theme::rgb(if self.selected_mask == mask {
                    theme::TEXT_PRIMARY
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
                        panel.selected_mask = mask;
                        let record = panel.selected_record();
                        panel.rows =
                            Self::rows(cx, &panel.project, &panel.editor, &panel.bridge, record);
                        panel
                            .curve
                            .update(cx, |curve, _| curve.set_local_record(record));
                        cx.notify();
                    })
                })
                .child(name)
        });
        let semantic_buttons = SEMANTICS
            .into_iter()
            .enumerate()
            .filter(|(_, name)| *name != "未使用")
            .map(|(semantic, name)| {
                let view = view.clone();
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
                            panel.selected_semantic = semantic;
                            let record = panel.selected_record();
                            panel.rows = Self::rows(
                                cx,
                                &panel.project,
                                &panel.editor,
                                &panel.bridge,
                                record,
                            );
                            panel
                                .curve
                                .update(cx, |curve, _| curve.set_local_record(record));
                            cx.notify();
                        })
                    })
                    .child(name)
            });
        let editor = self.editor.clone();
        let overlay_button = div()
            .id("mask-overlay-toggle")
            .h(px(28.0))
            .flex()
            .items_center()
            .justify_between()
            .px_2()
            .bg(theme::rgb(theme::RAISED_BG))
            .text_color(theme::rgb(theme::TEXT_SECONDARY))
            .child("蒙版叠加")
            .child(if overlay { "●" } else { "○" })
            .on_click(move |_, _, cx| {
                editor.update(cx, |state, cx| {
                    state.mask_overlay_enabled = !state.mask_overlay_enabled;
                    eprintln!(
                        "[pixelmaster] mask overlay enabled={}",
                        state.mask_overlay_enabled
                    );
                    cx.notify();
                })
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
                            theme::TEXT_PRIMARY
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
                        .child("局部调整"),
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
                            theme::TEXT_PRIMARY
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
            .w(px(300.0))
            .h_full()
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
            .child(div().flex().flex_wrap().gap_1().children(semantic_buttons))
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
    use super::record;
    #[test]
    fn local_record_layout_is_six_by_seventeen() {
        assert_eq!(record(0, 0), 0);
        assert_eq!(record(5, 16), 101);
    }
}
