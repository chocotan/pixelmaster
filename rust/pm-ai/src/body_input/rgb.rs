//! Shared by the standalone Rust input encoders, which are also built without Cargo.
pub(super) const INV_255: f32 = 1.0 / 255.0;

pub(super) fn byte_len(width: usize, height: usize) -> Option<usize> {
    width.checked_mul(height)?.checked_mul(3)
}

/// RGB8 to CHW. Keep interpolation in f64 and round half up to a byte before
/// normalizing. Callers own the pixel centre convention and the border policy.
pub(super) fn planes(
    [width, height]: [usize; 2],
    source_xy: impl Fn(usize, usize) -> [f64; 2],
    read: impl Fn(i64, i64) -> [u8; 3],
) -> Vec<u8> {
    let area = width * height;
    let mut output = vec![0u8; 3 * area];
    for y in 0..height {
        for x in 0..width {
            let [sx, sy] = source_xy(x, y);
            let (ix, iy) = (sx.floor() as i64, sy.floor() as i64);
            let (fx, fy) = (sx - ix as f64, sy - iy as f64);
            let a = read(ix, iy);
            let b = read(ix + 1, iy);
            let c = read(ix, iy + 1);
            let d = read(ix + 1, iy + 1);
            for channel in 0..3 {
                let top = f64::from(a[channel]) * (1.0 - fx) + f64::from(b[channel]) * fx;
                let bottom = f64::from(c[channel]) * (1.0 - fx) + f64::from(d[channel]) * fx;
                output[channel * area + y * width + x] =
                    (top * (1.0 - fy) + bottom * fy + 0.5).floor() as u8;
            }
        }
    }
    output
}
