//! Validation shared by the rectangle and square encoders. The latter expands
//! this clipped source rectangle into a padded square only after clipping.
pub(super) fn validate_rgb(rgb: &[u8], width: usize, height: usize) -> Result<(), &'static str> {
    if width == 0 || height == 0 || width > i32::MAX as usize || height > i32::MAX as usize {
        return Err("rgb dimensions must be positive i32");
    }
    let expected =
        super::rgb::byte_len(width, height).ok_or("rgb dimensions overflow byte length")?;
    if rgb.len() != expected {
        return Err("rgb byte length must equal width*height*3");
    }
    Ok(())
}

pub(super) fn valid_coordinate(value: f32) -> bool {
    let truncated = f64::from(value).trunc();
    truncated.is_finite() && truncated >= f64::from(i32::MIN) && truncated <= f64::from(i32::MAX)
}

/// Truncate before clipping to [0,width] × [0,height]. Upper bounds are exclusive.
pub(super) fn clipped_bbox(
    width: usize,
    height: usize,
    bbox: [f32; 4],
) -> Result<[i64; 4], &'static str> {
    if !bbox.into_iter().all(valid_coordinate) {
        return Err("bbox coordinates must be finite and fit i32 after truncation");
    }
    let [x1, y1, x2, y2] = bbox.map(|v| i64::from(v as i32));
    let (x1, x2) = (x1.clamp(0, width as i64), x2.clamp(0, width as i64));
    let (y1, y2) = (y1.clamp(0, height as i64), y2.clamp(0, height as i64));
    if x2 <= x1 || y2 <= y1 {
        return Err("bbox must have positive width and height after clipping");
    }
    Ok([x1, y1, x2, y2])
}
