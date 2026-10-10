use gpui_kit::{
    canvas, div, point, px, Bounds, Context, IntoElement, ParentElement, PathBuilder, Render,
    Styled, Window,
};

use crate::{state::RenderState, theme};

fn channel_path(
    plot: Bounds<gpui_kit::Pixels>,
    bins: &[u32; 256],
    peak: u32,
    filled: bool,
) -> PathBuilder {
    let mut path = if filled {
        PathBuilder::fill()
    } else {
        PathBuilder::stroke(px(1.4))
    };
    if filled {
        path.move_to(point(plot.origin.x, plot.origin.y + plot.size.height));
    }
    for (index, count) in bins.iter().enumerate() {
        let x = plot.origin.x + plot.size.width * index as f32 / 255.0;
        let normalized = (*count as f32 / peak as f32).sqrt();
        let y = plot.origin.y + plot.size.height * (1.0 - normalized);
        let point = point(x, y);
        if index == 0 && !filled {
            path.move_to(point);
        } else {
            path.line_to(point);
        }
    }
    if filled {
        path.line_to(point(
            plot.origin.x + plot.size.width,
            plot.origin.y + plot.size.height,
        ));
        path.close();
    }
    path
}

fn alpha(hex: u32, value: f32) -> gpui_kit::Hsla {
    let color = theme::rgb(hex);
    gpui_kit::hsla(color.h, color.s, color.l, value)
}

pub struct HistogramView {
    render_state: gpui_kit::Entity<RenderState>,
    _subscription: gpui_kit::Subscription,
}

impl HistogramView {
    pub fn new(cx: &mut Context<Self>, render_state: gpui_kit::Entity<RenderState>) -> Self {
        let subscription = cx.observe(&render_state, |_, _, cx| cx.notify());
        Self {
            render_state,
            _subscription: subscription,
        }
    }
}

impl Render for HistogramView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bins = self.render_state.read(cx).histogram_bins;
        let samples = bins
            .as_ref()
            .map(|channels| channels[0].iter().sum::<u32>())
            .unwrap_or(0);
        let chart = canvas(
            move |bounds, _, _| (bounds, bins),
            move |_, (plot, bins), window, _| {
                for i in 1..4 {
                    let x = plot.origin.x + plot.size.width * (i as f32 / 4.0);
                    let y = plot.origin.y + plot.size.height * (i as f32 / 4.0);
                    let mut vertical = PathBuilder::stroke(px(1.0));
                    vertical.move_to(point(x, plot.origin.y));
                    vertical.line_to(point(x, plot.origin.y + plot.size.height));
                    let mut horizontal = PathBuilder::stroke(px(1.0));
                    horizontal.move_to(point(plot.origin.x, y));
                    horizontal.line_to(point(plot.origin.x + plot.size.width, y));
                    if let Ok(path) = vertical.build() {
                        window.paint_path(path, theme::rgb(theme::HAIRLINE));
                    }
                    if let Ok(path) = horizontal.build() {
                        window.paint_path(path, theme::rgb(theme::HAIRLINE));
                    }
                }
                let Some(bins) = bins else { return };
                let peak = bins
                    .iter()
                    .flat_map(|channel| channel.iter())
                    .copied()
                    .max()
                    .unwrap_or(0);
                if peak == 0 {
                    return;
                }
                let colors = [theme::HISTO_R, theme::HISTO_G, theme::HISTO_B];
                for (channel, color) in bins.iter().zip(colors) {
                    if let Ok(path) = channel_path(plot, channel, peak, true).build() {
                        window.paint_path(path, alpha(color, 0.18));
                    }
                    let line = channel_path(plot, channel, peak, false);
                    if let Ok(path) = line.build() {
                        window.paint_path(path, theme::rgb(color));
                    }
                }
            },
        )
        .size_full();
        div()
            .h(px(104.0))
            .flex()
            .flex_col()
            .gap_1()
            .child(chart)
            .child(
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_DISABLED))
                    .child(if samples == 0 {
                        "直方图暂无数据".to_string()
                    } else {
                        format!("RGB · {samples} 个采样")
                    }),
            )
    }
}
