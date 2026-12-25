use crate::{library::widgets::Palette, widgets::card};
use egui::{pos2, Color32, Rect, Shape, Ui};

type Bins = Box<[[u32; 256]; 4]>;

#[derive(Default)]
pub struct Histogram {
    bins: Option<Bins>,
    bounds: Option<Rect>,
    shapes: Vec<Shape>,
}

impl Histogram {
    pub fn update(&mut self, bins: Bins) {
        self.bins = Some(bins);
        self.bounds = None;
    }

    pub fn show(&mut self, ui: &Ui, r: Rect, p: Palette) {
        card(ui, r, p.inset, 6);
        let r = r.shrink(1.);
        for n in 1..4 {
            ui.painter().vline(
                r.left() + n as f32 * r.width() / 4.,
                r.y_range(),
                (1., p.line_subtle),
            );
        }
        let Some(bins) = self.bins.as_deref() else {
            return;
        };
        if self.bounds != Some(r) {
            self.bounds = Some(r);
            self.shapes.clear();
            build(&mut self.shapes, r, bins);
        }
        ui.painter().extend(self.shapes.iter().cloned());
    }
}

fn build(shapes: &mut Vec<Shape>, r: Rect, bins: &[[u32; 256]; 4]) {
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
                    r.bottom() - (*n as f32 / peak).min(1.) * (r.height() - 5.),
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
