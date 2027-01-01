use crate::{
    i18n::is_en,
    library::widgets::Palette,
    render::Target,
    style,
    widgets::card,
};
use egui::{pos2, vec2, Color32, CursorIcon, Rect, Sense, Shape, Stroke, StrokeKind, Ui};

pub(crate) type HistogramBins = [[u32; 256]; 4];

struct Sample {
    source: u64,
    edit: u64,
    bins: Box<HistogramBins>,
}

impl Sample {
    fn matches(&self, source: u64, edit: u64) -> bool {
        self.source == source && self.edit == edit
    }
}

#[derive(Default)]
pub struct Histogram {
    sample: Option<Sample>,
    bounds: Option<Rect>,
    shapes: Vec<Shape>,
    pub shadow_clipping: bool,
    pub highlight_clipping: bool,
}

impl Histogram {
    /// Only an edited overview represents the whole photo. Keep the producer's
    /// revision through asynchronous readback, even when the inspector has moved on.
    pub fn publish(&mut self, target: Target, bins: Box<HistogramBins>) {
        if target.original || target.liquify_compare || target.region.is_some() {
            return;
        }
        self.sample = Some(Sample {
            source: target.source,
            edit: target.edit,
            bins,
        });
        self.bounds = None;
    }

    pub fn bins(&self, source: u64, edit: u64) -> Option<&HistogramBins> {
        self.sample
            .as_ref()
            .filter(|s| s.matches(source, edit))
            .map(|s| s.bins.as_ref())
    }

    pub fn show(&mut self, ui: &Ui, r: Rect, p: Palette, source: u64, edit: u64) {
        card(ui, r, p.histogram_well, style::R_MD);
        let inner = r.shrink(6.0);
        for n in 1..4 {
            ui.painter().vline(
                inner.left() + n as f32 * inner.width() / 4.,
                inner.y_range(),
                (1., Color32::from_white_alpha(16)),
            );
        }

        let sample = self.sample.as_ref().filter(|s| s.matches(source, edit));
        let (shadow_pct, highlight_pct) = if let Some(sample) = sample {
            let bins = sample.bins.as_ref();
            if self.bounds != Some(inner) {
                self.bounds = Some(inner);
                self.shapes.clear();
                build(&mut self.shapes, inner, bins);
            }
            ui.painter().extend(self.shapes.iter().cloned());
            let total = bins[0].iter().sum::<u32>().max(1) as f32;
            let sh = bins[1..4].iter().map(|c| c[0]).max().unwrap_or(0) as f32 / total * 100.0;
            let hi = bins[1..4].iter().map(|c| c[255]).max().unwrap_or(0) as f32 / total * 100.0;
            (sh, hi)
        } else {
            (0.0, 0.0)
        };

        let shadow_lit = shadow_pct >= 0.05;
        let highlight_lit = highlight_pct >= 0.05;
        let sh_rect = Rect::from_min_size(pos2(r.left() + 4.0, r.top() + 4.0), vec2(15.0, 15.0));
        let hi_rect = Rect::from_min_size(pos2(r.right() - 19.0, r.top() + 4.0), vec2(15.0, 15.0));

        let sh_tip = if is_en() {
            format!("Shadow Clipping ({shadow_pct:.1}%)\nClick to toggle indicator")
        } else {
            format!("暗部溢出警告 ({shadow_pct:.1}%)\n点击切换指示状态")
        };
        let hi_tip = if is_en() {
            format!("Highlight Clipping ({highlight_pct:.1}%)\nClick to toggle indicator")
        } else {
            format!("高光溢出警告 ({highlight_pct:.1}%)\n点击切换指示状态")
        };

        if clipping_triangle(
            ui,
            sh_rect,
            "hist-shadow-clip",
            shadow_lit,
            self.shadow_clipping,
            Color32::from_rgb(0x3B, 0x82, 0xF6),
            &sh_tip,
        ) {
            self.shadow_clipping = !self.shadow_clipping;
        }
        if clipping_triangle(
            ui,
            hi_rect,
            "hist-highlight-clip",
            highlight_lit,
            self.highlight_clipping,
            Color32::from_rgb(0xEF, 0x44, 0x44),
            &hi_tip,
        ) {
            self.highlight_clipping = !self.highlight_clipping;
        }
    }
}

fn clipping_triangle(
    ui: &Ui,
    rect: Rect,
    id_salt: &str,
    lit: bool,
    active: bool,
    lit_color: Color32,
    tooltip: &str,
) -> bool {
    let resp = ui
        .interact(rect, ui.id().with(id_salt), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(tooltip);

    let painter = ui.painter();
    if active || resp.hovered() {
        let bg = Color32::from_white_alpha(if active { 26 } else { 14 });
        let stroke = if active {
            Stroke::new(1.0_f32, lit_color.gamma_multiply(0.8))
        } else {
            Stroke::NONE
        };
        painter.rect(rect, style::R_XS, bg, stroke, StrokeKind::Inside);
    }

    let fill = if lit || active {
        lit_color
    } else if resp.hovered() {
        Color32::from_rgb(0x78, 0x78, 0x86)
    } else {
        Color32::from_rgb(0x4A, 0x4A, 0x55)
    };
    let c = rect.center();
    let pts = vec![
        pos2(c.x, c.y - 3.5),
        pos2(c.x + 4.0, c.y + 3.0),
        pos2(c.x - 4.0, c.y + 3.0),
    ];
    painter.add(Shape::convex_polygon(pts, fill, Stroke::NONE));
    resp.clicked()
}

fn build(shapes: &mut Vec<Shape>, r: Rect, bins: &HistogramBins) {
    let peak = bins
        .iter()
        .flat_map(|channel| &channel[2..254])
        .max()
        .copied()
        .unwrap_or(1)
        .max(1) as f32;
    for (channel, color) in bins.iter().zip([
        Color32::GRAY,
        Color32::from_rgb(240, 75, 85),
        Color32::from_rgb(84, 218, 112),
        Color32::from_rgb(78, 142, 250),
    ]) {
        let points: Vec<_> = channel
            .iter()
            .enumerate()
            .map(|(i, n)| {
                pos2(
                    r.left() + r.width() * i as f32 / 255.,
                    r.bottom() - (*n as f32 / peak).min(1.) * (r.height() - 4.),
                )
            })
            .collect();
        let mut mesh = egui::Mesh::default();
        let col = color.gamma_multiply(0.3);
        mesh.vertices.reserve(points.len() * 2);
        mesh.indices.reserve((points.len() - 1) * 6);
        for (idx, point) in points.iter().enumerate() {
            mesh.colored_vertex(*point, col);
            mesh.colored_vertex(pos2(point.x, r.bottom()), col);
            if idx > 0 {
                let i = (idx * 2) as u32;
                mesh.add_triangle(i - 2, i - 1, i);
                mesh.add_triangle(i - 1, i, i + 1);
            }
        }
        shapes.push(Shape::mesh(mesh));
        if color != Color32::GRAY {
            shapes.push(Shape::line(points, (0.9, color.gamma_multiply(0.85))));
        }
    }
}
