// Separable pixel overlap weights for the RGB8 INTER_AREA analysis proxy.
fn area_weights(source: u32, target: u32) -> Vec<(usize, usize, f32)> {
    let scale = source as f64 / target as f64;
    let mut weights = Vec::with_capacity(source as usize + target as usize);
    for dst in 0..target {
        let left = dst as f64 * scale;
        let right = (dst + 1) as f64 * scale;
        for src in left.floor() as u32..(right.ceil() as u32).min(source) {
            let overlap = right.min((src + 1) as f64) - left.max(src as f64);
            if overlap > 0.0 {
                weights.push((src as usize, dst as usize, (overlap / scale) as f32));
            }
        }
    }
    weights
}

pub(crate) fn resize_rgb8(
    (source_width, source_height): (u32, u32),
    (width, height): (u32, u32),
    rgb: impl Fn(usize, usize) -> [f32; 3],
) -> image::RgbImage {
    let xs = area_weights(source_width, width);
    let stride = width as usize * 3;
    let mut raw = image::RgbImage::new(width, height);
    let mut row = vec![0.0; stride];
    let mut sum = vec![0.0; stride];
    let mut previous = None;
    let mut ys = area_weights(source_height, height).into_iter().peekable();
    while let Some((sy, y, wy)) = ys.next() {
        if previous != Some(sy) {
            row.fill(0.0);
            for &(sx, x, wx) in &xs {
                let pixel = rgb(sx, sy);
                for c in 0..3 {
                    row[x * 3 + c] += pixel[c] * wx;
                }
            }
            previous = Some(sy);
        }
        for (v, &sample) in sum.iter_mut().zip(&row) {
            *v += sample * wy;
        }
        if ys.peek().is_none_or(|&(_, next, _)| next != y) {
            for (out, value) in raw.as_mut()[y * stride..].iter_mut().zip(&mut sum) {
                *out = value.round_ties_even() as u8;
                *value = 0.0;
            }
        }
    }
    raw
}
