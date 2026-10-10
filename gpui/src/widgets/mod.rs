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
    Collapsible::new()
        .open(open)
        .w_full()
        .flex_shrink_0()
        .child(
            Button::new(id)
                .ghost()
                .w_full()
                .h(px(37.0))
                .rounded(px(0.0))
                .justify_start()
                .text_color(theme::rgb(theme::TEXT_PRIMARY))
                .bg(theme::rgb(theme::PANEL_BG))
                .border_b_1()
                .border_color(theme::rgb(theme::HAIRLINE))
                .icon(if open {
                    IconName::ChevronDown
                } else {
                    IconName::ChevronRight
                })
                .label(title)
                .child(div().flex_1())
                .small()
                .on_click(toggle),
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
