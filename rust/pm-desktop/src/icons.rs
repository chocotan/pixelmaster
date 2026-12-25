use egui::{self, Color32, Painter, Rect};
use resvg::{tiny_skia, usvg};
use std::{collections::HashMap, sync::Arc};

const SPRITE: &str = include_str!("../assets/lucide.svg");
struct Atlas {
    texture: egui::TextureHandle,
    regions: HashMap<&'static str, Rect>,
}

pub fn install(ctx: &egui::Context) {
    let tree =
        usvg::Tree::from_str(SPRITE, &usvg::Options::default()).expect("embedded Lucide SVG");
    let size = tree.size();
    let mut pixels =
        tiny_skia::Pixmap::new(size.width() as u32 * 2, size.height() as u32 * 2).unwrap();
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(2., 2.),
        &mut pixels.as_mut(),
    );
    let image = egui::ColorImage::from_rgba_premultiplied(
        [pixels.width() as _, pixels.height() as _],
        pixels.data(),
    );
    let texture = ctx.load_texture("lucide", image, egui::TextureOptions::LINEAR);
    let regions = SPRITE
        .lines()
        .filter_map(|l| l.strip_prefix("<g id=\""))
        .enumerate()
        .map(|(i, line)| {
            let name = line.split('"').next().unwrap();
            let col = (i % 12) as f32 * 28. + 2.;
            let row = (i / 12) as f32 * 28. + 2.;
            (
                name,
                Rect::from_min_size(
                    egui::pos2(col / size.width(), row / size.height()),
                    egui::vec2(24. / size.width(), 24. / size.height()),
                ),
            )
        })
        .collect();
    ctx.data_mut(|d| {
        d.insert_temp(
            egui::Id::new("lucide"),
            Arc::new(Atlas { texture, regions }),
        )
    });
}

pub fn paint(painter: &Painter, rect: Rect, name: &str, color: Color32) {
    let name = if name == "square-filled" {
        // Lucide Square's stroke is inset 3 units in its 24-unit viewBox.
        painter.rect_filled(rect.shrink(rect.width() * 3. / 24.), 1, color);
        "square"
    } else {
        name
    };
    let atlas = painter
        .ctx()
        .data(|d| d.get_temp::<Arc<Atlas>>(egui::Id::new("lucide")))
        .expect("icon atlas installed");
    if let Some(uv) = atlas.regions.get(name) {
        painter.image(atlas.texture.id(), rect, *uv, color);
    }
}
