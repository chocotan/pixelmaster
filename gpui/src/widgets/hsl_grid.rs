use std::sync::Arc;

use gpui_kit::{
    div, px, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
};

use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState},
    theme,
    widgets::reset_slider::{ParamField, ResetSlider},
};

pub struct HslGrid {
    component: usize,
    rows: [Vec<Entity<ResetSlider>>; 3],
}

impl HslGrid {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let rows = std::array::from_fn(|component| {
            (0..8)
                .map(|sector| {
                    cx.new(|cx| {
                        ResetSlider::new(
                            cx,
                            project.clone(),
                            editor.clone(),
                            bridge.clone(),
                            ParamField::Hsl {
                                sector,
                                component: component as u8,
                            },
                        )
                    })
                })
                .collect()
        });
        Self { component: 0, rows }
    }
}

impl Render for HslGrid {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div().flex().gap_1().children(
                    ["色相", "饱和度", "明亮度"]
                        .into_iter()
                        .enumerate()
                        .map(|(index, label)| {
                            let view = view.clone();
                            let active = self.component == index;
                            div()
                                .id(("hsl-component", index))
                                .flex_1()
                                .h(px(28.0))
                                .rounded(px(5.0))
                                .border_1()
                                .border_color(theme::rgb(if active {
                                    theme::ACCENT
                                } else {
                                    theme::CARD_BORDER
                                }))
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_sm()
                                .text_color(theme::rgb(if active {
                                    theme::ON_ACCENT
                                } else {
                                    theme::TEXT_SECONDARY
                                }))
                                .bg(theme::rgb(if active {
                                    theme::ACCENT
                                } else {
                                    theme::RAISED_BG
                                }))
                                .cursor_pointer()
                                .on_click(move |_, _, cx| {
                                    view.update(cx, |grid, cx| {
                                        grid.component = index;
                                        cx.notify();
                                    })
                                })
                                .child(label)
                        }),
                ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .children(self.rows[self.component].iter().cloned()),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::ParamField;
    use pm_engine::AdjustParams;

    #[test]
    fn mixer_controls_use_signed_units_and_only_change_the_selected_color() {
        for sector in 0..8 {
            for component in 0..3 {
                let field = ParamField::Hsl { sector, component };
                assert_eq!(field.range(), (-100.0, 100.0, 1.0));
                for value in [-100.0, 0.0, 100.0] {
                    let mut params = AdjustParams::default();
                    field.set(&mut params, value);
                    assert_eq!(field.get(&params), value);
                    for row in 0..8 {
                        for channel in 0..3 {
                            assert_eq!(
                                params.hsl[row][channel],
                                if row == sector as usize && channel == component as usize {
                                    value
                                } else {
                                    0.0
                                }
                            );
                        }
                    }
                }
            }
        }
    }
}
