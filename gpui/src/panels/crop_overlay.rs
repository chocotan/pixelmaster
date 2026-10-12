//! Overlay on the uncropped EXIF-oriented image. The parent owns pointer capture.
//! Geometry follows LightCraft, fixed commit b70ae1741e8236757377ca85eecaafb8788a82ab,
//! MIT; Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
//! See docs/third-party/lightcraft-LICENSE-MIT.txt.
use super::crop::model::{CropHandle, CropSettings, SourceSize};
use gpui_kit::{canvas, point, px, rgba, Bounds, IntoElement, PathBuilder, Pixels, Styled, Window};

/// Source normalized handle positions. Handle identities refer to rect axes,
/// independent of output quarter turns/flips, so pointer deltas have one meaning.
pub fn handles(
    settings: CropSettings,
    source: SourceSize,
) -> Result<Vec<(CropHandle, [f64; 2])>, String> {
    let mut physical = settings;
    physical.quarter_turns = 0;
    physical.flip_h = false;
    physical.flip_v = false;
    physical.aspect = super::crop::model::CropAspect::Free;
    let frame = physical.frame(source)?;
    Ok([
        (CropHandle::NorthWest, [0.0, 0.0]),
        (CropHandle::North, [0.5, 0.0]),
        (CropHandle::NorthEast, [1.0, 0.0]),
        (CropHandle::East, [1.0, 0.5]),
        (CropHandle::SouthEast, [1.0, 1.0]),
        (CropHandle::South, [0.5, 1.0]),
        (CropHandle::SouthWest, [0.0, 1.0]),
        (CropHandle::West, [0.0, 0.5]),
    ]
    .into_iter()
    .map(|(h, p)| {
        let q = frame.output_to_source(p);
        (h, [q[0] / source.width as f64, q[1] / source.height as f64])
    })
    .collect())
}
pub fn hit_test(
    settings: CropSettings,
    source: SourceSize,
    p: [f64; 2],
    display: [f64; 2],
    radius: f64,
) -> Option<CropHandle> {
    if !p
        .into_iter()
        .chain(display)
        .chain([radius])
        .all(f64::is_finite)
        || display[0] <= 0.0
        || display[1] <= 0.0
        || radius < 0.0
    {
        return None;
    }
    if let Some((h, _)) = handles(settings, source)
        .ok()?
        .into_iter()
        .find(|(_, q)| ((q[0] - p[0]) * display[0]).hypot((q[1] - p[1]) * display[1]) <= radius)
    {
        return Some(h);
    }
    let f = settings.frame(source).ok()?;
    let uv = f.source_to_output([p[0] * source.width as f64, p[1] * source.height as f64]);
    ((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1])).then_some(CropHandle::Move)
}
/// Size this element exactly to the displayed uncropped image, excluding letterbox.
pub fn crop_overlay(settings: CropSettings, source: SourceSize) -> impl IntoElement {
    canvas(
        move |bounds, _, _| bounds,
        move |_, bounds, window, _| {
            paint_crop(
                settings,
                source,
                bounds,
                (super::crop_guides::CropGuide::Thirds, 0),
                window,
            )
        },
    )
    .size_full()
}

pub fn paint_crop(
    settings: CropSettings,
    source: SourceSize,
    bounds: Bounds<Pixels>,
    guide: (super::crop_guides::CropGuide, u8),
    window: &mut Window,
) {
    let Ok(f) = settings.frame(source) else {
        return;
    };
    let screen = |p: [f64; 2]| {
        let q = f.output_to_source(p);
        point(
            bounds.origin.x + bounds.size.width * (q[0] / source.width as f64) as f32,
            bounds.origin.y + bounds.size.height * (q[1] / source.height as f64) as f32,
        )
    };
    let corners = handles(settings, source).unwrap_or_default();
    let quad: Vec<_> = corners
        .iter()
        .step_by(2)
        .map(|(_, p)| {
            point(
                bounds.origin.x + bounds.size.width * p[0] as f32,
                bounds.origin.y + bounds.size.height * p[1] as f32,
            )
        })
        .collect();
    if quad.len() == 4 {
        let outer = [
            bounds.origin,
            point(bounds.right(), bounds.top()),
            point(bounds.right(), bounds.bottom()),
            point(bounds.left(), bounds.bottom()),
        ];
        for i in 0..4 {
            let j = (i + 1) % 4;
            let mut mask = PathBuilder::fill();
            mask.move_to(outer[i]);
            mask.line_to(outer[j]);
            mask.line_to(quad[j]);
            mask.line_to(quad[i]);
            mask.close();
            if let Ok(path) = mask.build() {
                window.paint_path(path, rgba(0x00000088));
            }
        }
        let mut border = PathBuilder::stroke(px(1.5));
        border.move_to(quad[0]);
        for p in quad.iter().skip(1) {
            border.line_to(*p);
        }
        border.close();
        if let Ok(path) = border.build() {
            window.paint_path(path, rgba(0xffffffff));
        }
    }
    for points in super::crop_guides::paths(
        guide.0,
        guide.1,
        f.native_width as f32,
        f.native_height as f32,
    ) {
        if let Some(first) = points.first() {
            let mut path = PathBuilder::stroke(px(1.0));
            path.move_to(screen([first.0 as f64, first.1 as f64]));
            for p in points.iter().skip(1) {
                path.line_to(screen([p.0 as f64, p.1 as f64]));
            }
            if let Ok(path) = path.build() {
                window.paint_path(path, rgba(0xffffffaa));
            }
        }
    }
    for (index, (_, p)) in corners.into_iter().enumerate() {
        let q = point(
            bounds.origin.x + bounds.size.width * p[0] as f32,
            bounds.origin.y + bounds.size.height * p[1] as f32,
        );
        let mut path = PathBuilder::stroke(px(3.0));
        let half = px(if index % 2 == 0 { 6.0 } else { 4.5 });
        path.move_to(point(q.x - half, q.y));
        path.line_to(point(q.x + half, q.y));
        path.move_to(point(q.x, q.y - half));
        path.line_to(point(q.x, q.y + half));
        if let Ok(path) = path.build() {
            window.paint_path(path, rgba(0xffffffff));
        }
    }
}
