//! The original S1 person texture had opaque alpha. Preserve that for legacy
//! callers and encode the *kind* of reconstruction only for regional fields.
use pm_render_contract::geometry::{SubjectRegions, SubjectSampling};

pub(super) fn project(rgba: &mut [u8], [width, height]: [u32; 2], regions: &SubjectRegions) {
    let initial = if regions.is_empty() { 255 } else { 0 };
    for alpha in rgba.iter_mut().skip(3).step_by(4) {
        *alpha = initial;
    }
    if regions.is_empty() {
        return;
    }
    let [cols, rows] = regions.size();
    let scale_x = width as f32 / cols as f32;
    let scale_y = height as f32 / rows as f32;
    // A displaced sample can use four adjacent lattice cells. Rasterize each
    // run with the additional half-cell of bilinear support on either side.
    for (y, row) in regions.cells().chunks_exact(cols as usize).enumerate() {
        let top = ((y as f32 - 0.5) * scale_y).floor() as usize;
        let bottom = ((y as f32 + 1.5) * scale_y).ceil().min(height as f32) as usize;
        let mut start = 0;
        while start < row.len() {
            let policy = row[start];
            let mut end = start + 1;
            while end < row.len() && row[end] == policy {
                end += 1;
            }
            let value = match policy {
                SubjectSampling::Mapped => 0,
                SubjectSampling::Receding => 128,
                SubjectSampling::Silhouette => 255,
            };
            if value != 0 {
                let left = ((start as f32 - 0.5) * scale_x).floor() as usize;
                let right = ((end as f32 + 0.5) * scale_x).ceil().min(width as f32) as usize;
                for py in top..bottom {
                    let offset = py * width as usize;
                    let span = &mut rgba[4 * (offset + left)..4 * (offset + right)];
                    for alpha in span.iter_mut().skip(3).step_by(4) {
                        *alpha = (*alpha).max(value);
                    }
                }
            }
            start = end;
        }
    }
}
