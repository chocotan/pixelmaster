use gpui_kit::component::{button::Button, Disableable, Selectable};
use gpui_kit::*;

use crate::{
    project::history::{HistoryAction, HISTORY_LIMIT},
    state::ProjectState,
    theme,
};

/// Subscribe to HistoryAction in the owning view; all buttons and rows use the same action API.
pub struct HistoryPanel {
    project: Entity<ProjectState>,
    _subscription: Subscription,
}

impl EventEmitter<HistoryAction> for HistoryPanel {}

impl HistoryPanel {
    pub fn new(cx: &mut Context<Self>, project: Entity<ProjectState>) -> Self {
        let subscription = cx.observe(&project, |_, _, cx| cx.notify());
        Self {
            project,
            _subscription: subscription,
        }
    }
}

impl Render for HistoryPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let history = self.project.read(cx).current_history();
        let can_undo = history.is_some_and(|h| h.can_undo());
        let can_redo = history.is_some_and(|h| h.can_redo());
        let cursor = history.map(|h| h.cursor()).unwrap_or(0);
        let rows: Vec<_> = history
            .into_iter()
            .flat_map(|h| h.steps().iter().enumerate())
            .rev()
            .map(|(index, step)| {
                let status = if index == cursor {
                    "当前"
                } else if index > cursor {
                    "可重做"
                } else {
                    ""
                };
                Button::new(("history-step", index))
                    .w_full()
                    .h(px(36.0))
                    .label(format!("{} · {} {}", index + 1, step.label, status))
                    .selected(index == cursor)
                    .on_click(cx.listener(move |_, _, _, cx| cx.emit(HistoryAction::Jump(index))))
            })
            .collect();
        div()
            .size_full()
            .min_h_0()
            .flex()
            .flex_col()
            .bg(theme::rgb(theme::PANEL_BG))
            .text_color(theme::rgb(theme::TEXT_PRIMARY))
            .child(
                div()
                    .px_3()
                    .py_2()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(div().text_sm().child("历史记录"))
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(
                                Button::new("history-undo")
                                    .label("撤销")
                                    .disabled(!can_undo)
                                    .on_click(
                                        cx.listener(|_, _, _, cx| cx.emit(HistoryAction::Undo)),
                                    ),
                            )
                            .child(
                                Button::new("history-redo")
                                    .label("重做")
                                    .disabled(!can_redo)
                                    .on_click(
                                        cx.listener(|_, _, _, cx| cx.emit(HistoryAction::Redo)),
                                    ),
                            ),
                    )
                    .child(
                        Button::new("history-clear")
                            .label("清空历史")
                            .disabled(!can_undo && !can_redo)
                            .on_click(cx.listener(|_, _, _, cx| cx.emit(HistoryAction::Clear))),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::rgb(theme::TEXT_SECONDARY))
                            .child(format!("每张照片最多保留 {HISTORY_LIMIT} 个状态")),
                    ),
            )
            .child(
                div()
                    .id("history-list")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px_2()
                    .pb_2()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .children(rows)
                    .children(
                        (!can_undo && !can_redo && history.is_none_or(|h| h.steps().is_empty()))
                            .then(|| {
                                div()
                                    .p_3()
                                    .text_sm()
                                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                                    .child(if history.is_some() {
                                        "尚无编辑记录"
                                    } else {
                                        "选择照片后查看历史记录"
                                    })
                            }),
                    ),
            )
    }
}
