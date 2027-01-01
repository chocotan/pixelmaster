//! Integer pixel centres, an eight-connected boundary and even-odd spans.
//! Fractional, area-sampled coverage requires a different rasterizer.

/// Truncate projected coordinates towards zero. Reject a collapsed outline
/// so its boundary alone cannot establish visible support.
pub fn integer_contour<const N: usize>(
    points: impl IntoIterator<Item = [f32; 2]>,
) -> Option<[[i16; 2]; N]> {
    let mut points = points.into_iter();
    let mut contour = [[0; 2]; N];
    for vertex in &mut contour {
        let p = points.next()?.map(f32::trunc);
        if !p
            .iter()
            .all(|v| (i16::MIN as f32..=i16::MAX as f32).contains(v))
        {
            return None;
        }
        *vertex = p.map(|v| v as i16);
    }
    if points.next().is_some() {
        return None;
    }
    let mut area = 0i64;
    let mut prev = contour.last()?.map(i64::from);
    for point in &contour {
        let next = point.map(i64::from);
        area += prev[0] * next[1] - prev[1] * next[0];
        prev = next;
    }
    (area != 0).then_some(contour)
}

/// One clipped rectangle in full-image coordinates. Pixels are 0 or 1.
pub struct PolygonMask {
    pub origin: [usize; 2],
    pub size: [usize; 2],
    pub pixels: Vec<u8>,
}

/// Keep a caller-specified border for subsequent filters, bounded by the image.
/// Offscreen vertices are retained so clipping cannot create spurious edges.
pub fn polygon_mask_8(
    contour: &[[i16; 2]],
    canvas: [usize; 2],
    padding: usize,
) -> Option<PolygonMask> {
    if contour.len() < 3 {
        return None;
    }
    let padding = i32::try_from(padding).ok()?;
    let range = |axis: usize| {
        let points = contour.iter().map(|p| i32::from(p[axis]));
        let first = points.clone().min()?.saturating_sub(padding);
        let last = (points.max()? + 1).saturating_add(padding);
        let limit = i32::try_from(canvas[axis]).ok()?;
        Some(first.clamp(0, limit)..last.clamp(0, limit))
    };
    let (xs, ys) = (range(0)?, range(1)?);
    let (w, h) = (xs.len(), ys.len());
    if w == 0 || h == 0 {
        return None;
    }
    let mut mask = vec![0u8; w.checked_mul(h)?];
    let mut crossings = vec![Vec::new(); h];
    let mut prev = contour[contour.len() - 1].map(i32::from);
    for point in contour {
        let next = point.map(i32::from);
        let ([x0, y0], [x1, y1]) = if prev[1] <= next[1] {
            (prev, next)
        } else {
            (next, prev)
        };
        for y in y0.max(ys.start)..y1.min(ys.end) {
            let t = (y - y0) as f64 / (y1 - y0) as f64;
            crossings[(y - ys.start) as usize].push(x0 as f64 + t * (x1 - x0) as f64);
        }
        stroke(prev, next, |x, y| {
            if xs.contains(&x) && ys.contains(&y) {
                mask[(y - ys.start) as usize * w + (x - xs.start) as usize] = 1;
            }
        });
        prev = next;
    }
    for (row, cuts) in mask.chunks_exact_mut(w).zip(&mut crossings) {
        cuts.sort_unstable_by(f64::total_cmp);
        for pair in cuts.chunks_exact(2) {
            let start = (pair[0].ceil() as i32).max(xs.start);
            let end = (pair[1].floor() as i32).min(xs.end - 1);
            if start <= end {
                row[(start - xs.start) as usize..=(end - xs.start) as usize].fill(1);
            }
        }
    }
    Some(PolygonMask {
        origin: [xs.start as usize, ys.start as usize],
        size: [w, h],
        pixels: mask,
    })
}

fn stroke(a: [i32; 2], b: [i32; 2], mut plot: impl FnMut(i32, i32)) {
    let ([mut x, mut y], [x1, y1]) = if a[0] <= b[0] { (a, b) } else { (b, a) };
    let (dx, dy) = (x1 - x, (y1 - y).abs());
    let step = (y1 - y).signum();
    let (major, minor) = (dx.max(dy), dx.min(dy));
    let mut error = major;
    for _ in 0..=major {
        plot(x, y);
        if error < 2 * minor {
            if dx >= dy {
                y += step
            } else {
                x += 1
            }
            error += 2 * major;
        }
        error -= 2 * minor;
        if dx >= dy {
            x += 1
        } else {
            y += step
        }
    }
}
