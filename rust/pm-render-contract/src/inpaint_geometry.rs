//! Shared source-rectangle operations used by both native and GPU repair publication.
use crate::{ProtocolError, ProtocolResult, MAX_INPAINT_PATCHES, MAX_INPAINT_PATCH_EDGE};

pub fn inpaint_tiles(
    source_width: u32,
    source_height: u32,
    patches: &[([u32; 4], &[u8])],
) -> ProtocolResult<Vec<([u32; 4], Vec<u8>)>> {
    let mut count = 0u64;
    for &(rect, rgba) in patches {
        let [x, y, w, h] = rect;
        if w == 0
            || h == 0
            || u64::from(x) + u64::from(w) > u64::from(source_width)
            || u64::from(y) + u64::from(h) > u64::from(source_height)
            || u64::from(w) * u64::from(h) * 4 != rgba.len() as u64
        {
            return Err(ProtocolError::InvalidMapping(
                "repair patch extent/payload mismatch".into(),
            ));
        }
        count += u64::from(w.div_ceil(MAX_INPAINT_PATCH_EDGE))
            * u64::from(h.div_ceil(MAX_INPAINT_PATCH_EDGE));
    }
    if count > MAX_INPAINT_PATCHES as u64 {
        return Err(ProtocolError::InvalidMapping(
            "repair exceeds 16 tile capacity".into(),
        ));
    }
    let mut tiles = Vec::with_capacity(count as usize);
    for &([x, y, width, height], rgba) in patches {
        for top in (0..height).step_by(MAX_INPAINT_PATCH_EDGE as usize) {
            for left in (0..width).step_by(MAX_INPAINT_PATCH_EDGE as usize) {
                let w = (width - left).min(MAX_INPAINT_PATCH_EDGE);
                let h = (height - top).min(MAX_INPAINT_PATCH_EDGE);
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact((w * h * 4) as usize)
                    .map_err(|e| ProtocolError::InvalidMapping(e.to_string()))?;
                for row in top..top + h {
                    let start = (row as usize * width as usize + left as usize) * 4;
                    bytes.extend_from_slice(&rgba[start..start + w as usize * 4]);
                }
                tiles.push(([x + left, y + top, w, h], bytes));
            }
        }
    }
    Ok(tiles)
}
/// Validated source rectangles only; retain the disjoint old area outside replacement.
pub fn subtract_repair_rect(old: [u32; 4], new: [u32; 4]) -> Vec<[u32; 4]> {
    let [x, y, w, h] = old;
    let left = x.max(new[0]);
    let top = y.max(new[1]);
    let right = (x + w).min(new[0] + new[2]);
    let bottom = (y + h).min(new[1] + new[3]);
    if left >= right || top >= bottom {
        return vec![old];
    }
    [
        [x, y, w, top - y],
        [x, bottom, w, y + h - bottom],
        [x, top, left - x, bottom - top],
        [right, top, x + w - right, bottom - top],
    ]
    .into_iter()
    .filter(|r| r[2] != 0 && r[3] != 0)
    .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_tiles_and_subtraction_preserve_pixels_and_capacity() {
        let rgba = [1, 2, 3, 255].repeat(1100 * 2);
        let tiles = inpaint_tiles(1100, 2, &[([0, 0, 1100, 2], &rgba)]).unwrap();
        assert_eq!(tiles.len(), 2);
        assert_eq!(tiles[1].0, [1024, 0, 76, 2]);
        assert_eq!(tiles[1].1, [1, 2, 3, 255].repeat(76 * 2));
        assert_eq!(
            subtract_repair_rect([2, 3, 8, 7], [4, 5, 3, 2])
                .iter()
                .map(|r| r[2] * r[3])
                .sum::<u32>(),
            50
        );
        assert!(inpaint_tiles(1100, 2, &[([0, 0, 1100, 2], &rgba[..4])]).is_err());
    }
}
