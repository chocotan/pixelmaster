use gpui_kit::{
    canvas, div, point, px, Bounds, Context, IntoElement, ParentElement, PathBuilder, Render,
    Styled, Window,
};

use crate::{state::RenderState, theme};

fn smooth_bins(bins: &[u32; 256]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    for i in 0..256usize {
        let prev = bins[i.saturating_sub(1)] as f32;
        let curr = bins[i] as f32;
        let next = bins[(i + 1).min(255)] as f32;
        out[i] = 0.25 * prev + 0.50 * curr + 0.25 * next;
    }
    out
}

fn channel_path(
    plot: Bounds<gpui_kit::Pixels>,
    bins: &[f32; 256],
    peak: f32,
    filled: bool,
) -> PathBuilder {
    let mut path = if filled {
        PathBuilder::fill()
    } else {
        PathBuilder::stroke(px(1.35))
    };
    let top_pad = px(4.0);
    let usable_h = (plot.size.height - top_pad).max(px(1.0));
    let base_y = plot.origin.y + plot.size.height;
    if filled {
        path.move_to(point(plot.origin.x, base_y));
    }
    for (index, count) in bins.iter().enumerate() {
        let x = plot.origin.x + plot.size.width * index as f32 / 255.0;
        let normalized = (*count / peak.max(1.0)).sqrt().clamp(0.0, 1.0);
        let y = plot.origin.y + top_pad + usable_h * (1.0 - normalized);
        let pt = point(x, y);
        if index == 0 && !filled {
            path.move_to(pt);
        } else {
            path.line_to(pt);
        }
    }
    if filled {
        path.line_to(point(plot.origin.x + plot.size.width, base_y));
        path.close();
    }
    path
}

fn clipping_triangle(plot: Bounds<gpui_kit::Pixels>, left: bool) -> PathBuilder {
    let mut tri = PathBuilder::fill();
    let pad = px(4.0);
    let size = px(7.0);
    let top = plot.origin.y + pad;
    if left {
        let x0 = plot.origin.x + pad;
        tri.move_to(point(x0, top + size));
        tri.line_to(point(x0 + size, top));
        tri.line_to(point(x0 + size, top + size));
    } else {
        let x1 = plot.origin.x + plot.size.width - pad;
        tri.move_to(point(x1, top + size));
        tri.line_to(point(x1 - size, top));
        tri.line_to(point(x1 - size, top + size));
    }
    tri.close();
    tri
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
                // 5-zone Lightroom tonal vertical guides (Blacks, Shadows, Exposure, Highlights, Whites)
                for i in 1..5 {
                    let x = plot.origin.x + plot.size.width * (i as f32 / 5.0);
                    let mut vertical = PathBuilder::stroke(px(1.0));
                    vertical.move_to(point(x, plot.origin.y));
                    vertical.line_to(point(x, plot.origin.y + plot.size.height));
                    if let Ok(path) = vertical.build() {
                        window.paint_path(path, alpha(theme::HAIRLINE, 0.75));
                    }
                }
                for i in 1..3 {
                    let y = plot.origin.y + plot.size.height * (i as f32 / 3.0);
                    let mut horizontal = PathBuilder::stroke(px(1.0));
                    horizontal.move_to(point(plot.origin.x, y));
                    horizontal.line_to(point(plot.origin.x + plot.size.width, y));
                    if let Ok(path) = horizontal.build() {
                        window.paint_path(path, alpha(theme::HAIRLINE, 0.55));
                    }
                }
                let Some(bins) = bins else { return };
                let r_sm = smooth_bins(&bins[0]);
                let g_sm = smooth_bins(&bins[1]);
                let b_sm = smooth_bins(&bins[2]);
                let mut l_sm = [0.0f32; 256];
                let mut peak = 0.0f32;
                for i in 0..256 {
                    l_sm[i] = 0.2126 * r_sm[i] + 0.7152 * g_sm[i] + 0.0722 * b_sm[i];
                    peak = peak.max(r_sm[i]).max(g_sm[i]).max(b_sm[i]).max(l_sm[i]);
                }
                if peak <= 0.0 {
                    return;
                }
                // Luminance backdrop envelope
                if let Ok(path) = channel_path(plot, &l_sm, peak, true).build() {
                    window.paint_path(path, alpha(0xD4D8E2, 0.14));
                }
                if let Ok(path) = channel_path(plot, &l_sm, peak, false).build() {
                    window.paint_path(path, alpha(0xE8EAF0, 0.42));
                }
                // RGB channels
                let channels = [
                    (&r_sm, theme::HISTO_R),
                    (&g_sm, theme::HISTO_G),
                    (&b_sm, theme::HISTO_B),
                ];
                for (channel, color) in channels {
                    if let Ok(path) = channel_path(plot, channel, peak, true).build() {
                        window.paint_path(path, alpha(color, 0.22));
                    }
                    if let Ok(path) = channel_path(plot, channel, peak, false).build() {
                        window.paint_path(path, alpha(color, 0.88));
                    }
                }
                // Shadow & Highlight clipping indicator triangles
                let shadow_clipped = bins[0][0] + bins[1][0] + bins[2][0] > 0;
                let highlight_clipped = bins[0][255] + bins[1][255] + bins[2][255] > 0;
                if let Ok(tri) = clipping_triangle(plot, true).build() {
                    let c = if shadow_clipped {
                        alpha(0x5294E2, 0.92)
                    } else {
                        alpha(theme::TEXT_DISABLED, 0.35)
                    };
                    window.paint_path(tri, c);
                }
                if let Ok(tri) = clipping_triangle(plot, false).build() {
                    let c = if highlight_clipped {
                        alpha(0xFFDD4C, 0.95)
                    } else {
                        alpha(theme::TEXT_DISABLED, 0.35)
                    };
                    window.paint_path(tri, c);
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
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_DISABLED))
                    .child(if samples == 0 {
                        "直方图暂无数据".to_string()
                    } else {
                        format!("RGB+L · {samples} 采样")
                    })
                    .child("黑色 · 阴影 · 曝光 · 高光 · 白色"),
            )
    }
}
