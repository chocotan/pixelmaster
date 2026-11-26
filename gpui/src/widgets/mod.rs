pub mod curve;
pub mod histogram;
pub mod hsl_grid;
pub mod reset_slider;

use crate::theme;
use gpui_kit::{
    component::{
        button::{Button, ButtonVariants},
        collapsible::Collapsible,
        IconName, Sizable,
    },
    *,
};

pub fn section(
    id: &'static str,
    title: &'static str,
    open: bool,
    content: impl IntoElement,
    toggle: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    section_with_actions::<fn(&ClickEvent, &mut Window, &mut App)>(
        id, title, open, false, "", None, content, toggle,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn section_with_actions<R>(
    id: &'static str,
    title: &'static str,
    open: bool,
    modified: bool,
    reset_id: &'static str,
    on_reset: Option<R>,
    content: impl IntoElement,
    toggle: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement
where
    R: Fn(&ClickEvent, &mut Window, &mut App) + 'static,
{
    let show_reset = modified && on_reset.is_some();
    Collapsible::new()
        .open(open)
        .w_full()
        .flex_shrink_0()
        .child(
            div()
                .w_full()
                .h(px(38.0))
                .px_2()
                .flex()
                .items_center()
                .gap_1()
                .bg(theme::rgb(theme::CARD_SURFACE))
                .border_b_1()
                .border_color(theme::rgb(if modified {
                    theme::AI_BADGE_BORDER
                } else {
                    theme::HAIRLINE
                }))
                .child(
                    Button::new(id)
                        .ghost()
                        .flex_1()
                        .h(px(32.0))
                        .rounded(px(4.0))
                        .justify_start()
                        .text_color(theme::rgb(theme::TEXT_PRIMARY))
                        .icon(if open {
                            IconName::ChevronDown
                        } else {
                            IconName::ChevronRight
                        })
                        .label(title)
                        .children(modified.then(|| {
                            div()
                                .ml_1()
                                .text_xs()
                                .text_color(theme::rgb(theme::ACCENT))
                                .child("●")
                        }))
                        .child(div().flex_1())
                        .small()
                        .on_click(toggle),
                )
                .children(on_reset.filter(|_| show_reset).map(|reset_handler| {
                    div()
                        .id(reset_id)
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
                        .child("重置")
                        .on_click(reset_handler)
                })),
        )
        .content(div().px_3().py_3().child(content))
}

pub fn icon_button(id: &'static str, icon: IconName, label: &'static str) -> Button {
    Button::new(id)
        .ghost()
        .small()
        .w(px(30.0))
        .h(px(30.0))
        .icon(icon)
        .tooltip(label)
}
pub mod grading_wheel;
