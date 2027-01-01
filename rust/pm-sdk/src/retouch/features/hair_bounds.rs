//! Shared contour geometry for per-person hair masks.

pub(super) fn union(a: [usize; 4], b: [usize; 4]) -> [usize; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// Trace the external contours at pixel centers with an eight-neighbor Moore
/// walk. Polygon area, unlike pixel count, ignores isolated points and lines.
/// A hole or nested island cannot increase the enclosing contour's area or
/// bounds, so it cannot change the accepted union.
pub(super) fn hair_bounds(mask: &[u8], w: usize, h: usize) -> Option<[usize; 4]> {
    const DIR: [(isize, isize); 8] = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];
    let mut seen = vec![0u8; mask.len()];
    let mut contours = Vec::new();
    for i in 0..mask.len() {
        if mask[i] <= 50 || seen[i] != 0 || (i % w != 0 && mask[i - 1] > 50) {
            continue;
        }
        let start = (i % w, i / w);
        let mut bounds = [start.0, start.1, start.0 + 1, start.1 + 1];
        let (mut x, mut y) = start;
        let mut back = 4; // Enter from the left.
        let mut twice_area = 0i64;
        loop {
            let next = (0..8).find_map(|j| {
                let d = (back + j) % 8;
                let nx = x.wrapping_add_signed(DIR[d].0);
                let ny = y.wrapping_add_signed(DIR[d].1);
                (nx < w && ny < h && mask[ny * w + nx] > 50).then_some((nx, ny, d))
            });
            let Some((nx, ny, d)) = next else {
                break;
            };
            // A narrow bridge can revisit the starting pixel from another
            // direction. Stop only on the original directed edge.
            let visited = &mut seen[y * w + x];
            if *visited & (1 << d) != 0 {
                break;
            }
            *visited |= 1 << d;
            twice_area += x as i64 * ny as i64 - y as i64 * nx as i64;
            bounds = union(bounds, [nx, ny, nx + 1, ny + 1]);
            (x, y) = (nx, ny);
            back = ((d & !1) + 6) % 8;
        }
        if twice_area != 0 {
            contours.push((twice_area.unsigned_abs(), bounds));
        }
    }
    let max_area = contours.iter().map(|c| c.0 / 2).max()?;
    contours
        .into_iter()
        .filter(|(twice, _)| twice * 10 > max_area)
        .map(|(_, b)| b)
        .reduce(union)
}

// A foreground obstruction crossing below the chin can be joined to the
// hair component. Require unambiguous foreground for the strands alongside
// a missing torso. Probe the same two-pixel footprint as the support erosion.
pub(super) fn protect_occlusion(
    bank: pm_render_contract::semantics::Bank<'_>,
    owned: &mut [u8],
    w: usize,
    [l, _, r, b]: [usize; 4],
) {
    let r = r.min(w);
    if l >= r {
        return;
    }
    let inset = (r - l) / 4;
    let (left, right) = (l + inset, r - inset);
    let h = owned.len() / w;
    for (y, row) in owned.chunks_exact_mut(w).enumerate().skip(b) {
        let below = (y + 2).min(h - 1) * w;
        let hidden = (left..right)
            .filter(|&x| bank.background(below + x) >= 128)
            .count();
        if 2 * hidden <= right - left {
            continue;
        }
        // A narrow object such as a microphone can hide the middle of the neck
        // while both sides are still visible. Require a broad interruption too.
        let far = (y + (r - l) / 10).min(h - 1) * w;
        let broad = (l..r).filter(|&x| bank.background(far + x) >= 128).count();
        if 2 * broad <= r - l {
            continue;
        }
        for (x, keep) in row.iter_mut().enumerate() {
            if *keep > 0 && bank.background(y * w + x) > 0 {
                *keep = 0;
            }
        }
    }
}

/// Native origin and extent, followed by their rounded projection back to the mask grid.
pub(super) fn hair_span(
    start: usize,
    end: usize,
    pad: usize,
    grid: usize,
    native: u32,
) -> Option<(usize, usize, usize, usize)> {
    let len = (end - start + pad + start.min(pad)).min(grid);
    if len <= 1 || native == 0 {
        return None;
    }
    let s = grid as f32 / native as f32;
    let offset = (start.saturating_sub(pad) as f32 / s).round() as usize;
    let size = ((len as f32 / s).round() as usize).min((native as usize).saturating_sub(offset));
    let first = (offset as f32 * s).round() as usize;
    let count = ((size as f32 * s).round() as usize).min(grid.saturating_sub(first));
    (size >= 3 && count > 0).then_some((offset, size, first, count))
}

pub(super) struct HairCrop {
    pub(super) source: [f64; 4],
    pub(super) rect: [u32; 4],
    pub(super) mask_xywh: [usize; 4],
}

impl super::Context {
    /// Expand on the parser grid by 20% of the width on every side. Round
    /// origin and extent separately through the native image and back. The
    /// resulting sampling region is independent of preview or export scale.
    pub(super) fn project_hair_crop(
        &self,
        [l, t, r, b]: [usize; 4],
        [gw, gh]: [usize; 2],
    ) -> Option<HairCrop> {
        if l >= r || t >= b {
            return None;
        }
        let pad = ((r - l) as f32 * 0.2) as usize;
        let (x, w, mx, mw) = hair_span(l, r, pad, gw, self.analysis.source_width)?;
        let (y, h, my, mh) = hair_span(t, b, pad, gh, self.analysis.source_height)?;
        let source = [x as f64, y as f64, (x + w) as f64, (y + h) as f64];
        let bounds = match self.geometry.project_source_rect(source) {
            Ok(bounds) => bounds?,
            Err(e) => {
                *self.projection_error.lock().unwrap() = Some(e.to_string());
                return None;
            }
        };
        let rect = std::array::from_fn(|i| {
            let n = if i % 2 == 0 {
                self.canvas.0
            } else {
                self.canvas.1
            };
            (bounds[i] * f64::from(n)).round().clamp(0., f64::from(n)) as u32
        });
        (rect[2] > rect[0] && rect[3] > rect[1]).then_some(HairCrop {
            source,
            rect,
            mask_xywh: [mx, my, mw, mh],
        })
    }
}
