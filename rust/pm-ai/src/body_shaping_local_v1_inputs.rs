//! Portable rectangle inputs for the independent 11-ID local student; pure std.
//!
//! Direct half-pixel bilinear sampling clamps to the integer bbox crop, with
//! double weights and half-up u8 rounding. This own protocol does not claim
//! identical host crop rounding or teacher OpenCV resize. The model owns mean/std.

use std::fmt;

#[path = "body_input/rgb.rs"]
mod rgb;
#[path = "body_input/roi.rs"]
mod roi;
use rgb::INV_255;

pub const VERSION: &str = "pm_body_shaping_local_inputs_v1";
pub const HEIGHT: usize = 512;
pub const WIDTH: usize = 384;
pub const MAX_MASK_SIDE: usize = 512;

#[derive(Debug)]
pub struct PreparedLocalInputs {
    /// Contiguous RGB01 float32 CHW [3,512,384], no mean/std transform.
    pub image: Vec<f32>,
    /// Integer (x0,y0,width,height) rectangle, clipped inside the source image.
    pub crop: (i32, i32, i32, i32),
    pub mask_width: usize,
    pub mask_height: usize,
    /// Source pixels per mask pixel, independently width/mw and height/mh.
    pub source_from_mask: [f32; 2],
    pub roi_origin: [f32; 2],
    pub source_width: usize,
    pub source_height: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalInputError(pub &'static str);

impl fmt::Display for LocalInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}
impl std::error::Error for LocalInputError {}

pub(crate) fn crop_for_bbox(
    width: usize,
    height: usize,
    bbox: [f32; 4],
) -> Result<(i32, i32, i32, i32), LocalInputError> {
    let [x1, y1, x2, y2] = roi::clipped_bbox(width, height, bbox).map_err(LocalInputError)?;
    Ok((x1 as i32, y1 as i32, (x2 - x1) as i32, (y2 - y1) as i32))
}

pub(crate) fn mask_dimensions(width: i32, height: i32) -> (usize, usize) {
    let scale = (MAX_MASK_SIDE as f64 / f64::from(width.max(height))).min(1.0);
    let size = |v| ((f64::from(v) * scale + 0.5).floor() as usize).max(1);
    (size(width), size(height))
}

/// Returns the actual per-axis pixel step after independent dimension rounding.
pub(crate) fn mask_geometry(width: i32, height: i32) -> ((usize, usize), [f32; 2]) {
    let (mw, mh) = mask_dimensions(width, height);
    let steps = [(f64::from(width) / mw as f64) as f32, (f64::from(height) / mh as f64) as f32];
    ((mw, mh), steps)
}

fn image_plane(rgb: &[u8], source_width: usize, crop: (i32, i32, i32, i32)) -> Vec<u8> {
    let (x0, y0, width, height) = crop;
    let right = x0 + width - 1;
    let bottom = y0 + height - 1;
    let pixels = rgb.as_chunks::<3>().0;
    rgb::planes(
        [WIDTH, HEIGHT],
        |x, y| {
            let sx = f64::from(x0) + (x as f64 + 0.5) * f64::from(width) / WIDTH as f64 - 0.5;
            let sy = f64::from(y0) + (y as f64 + 0.5) * f64::from(height) / HEIGHT as f64 - 0.5;
            [sx.clamp(f64::from(x0), f64::from(right)), sy.clamp(f64::from(y0), f64::from(bottom))]
        },
        |x, y| pixels[(y as usize).min(bottom as usize) * source_width + (x as usize).min(right as usize)],
    )
}

/// Prepare rectangle RGB01 CHW without model, teacher or external-library I/O.
/// Dimensions and byte lengths are validated before sampling; errors never panic.
pub fn prepare_local_inputs(
    rgb: &[u8],
    width: usize,
    height: usize,
    bbox: [f32; 4],
) -> Result<PreparedLocalInputs, LocalInputError> {
    roi::validate_rgb(rgb, width, height).map_err(LocalInputError)?;
    let crop = crop_for_bbox(width, height, bbox)?;
    let ((mask_width, mask_height), source_from_mask) = mask_geometry(crop.2, crop.3);
    let image = image_plane(rgb, width, crop)
        .into_iter()
        .map(|value| f32::from(value) * INV_255)
        .collect();
    Ok(PreparedLocalInputs {
        image,
        crop,
        mask_width,
        mask_height,
        source_from_mask,
        roi_origin: [crop.0 as f32, crop.1 as f32],
        source_width: width,
        source_height: height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Cursor, Read, Write};

    #[test]
    fn invalid_inputs_return_errors_without_panicking() {
        for (width, height) in [
            (0, 4),
            (4, 0),
            (usize::MAX, 1),
            (1, usize::MAX),
            (i32::MAX as usize + 1, 4),
            (i32::MAX as usize, i32::MAX as usize),
        ] {
            assert!(prepare_local_inputs(&[], width, height, [0.0, 0.0, 3.0, 3.0]).is_err());
        }
        assert!(prepare_local_inputs(&[0; 47], 4, 4, [0.0, 0.0, 3.0, 3.0]).is_err());
        for bbox in [
            [0.0, 0.0, 0.0, 2.0],
            [2.0, 0.0, 1.0, 2.0],
            [9.0, 9.0, 20.0, 20.0],
            [f32::NAN, 0.0, 3.0, 3.0],
            [0.0, f32::INFINITY, 3.0, 3.0],
            [0.0, 0.0, 3.0, f32::NEG_INFINITY],
            [-2147483904.0, 0.0, 3.0, 3.0],
            [0.0, 0.0, 2147483648.0, 3.0],
        ] {
            assert!(
                prepare_local_inputs(&[0; 48], 4, 4, bbox).is_err(),
                "{bbox:?}"
            );
        }
    }

    #[test]
    fn rectangle_geometry_preserves_small_crops_and_rounds_each_axis() {
        assert_eq!(
            crop_for_bbox(43, 31, [-9.8, 1.9, 43.9, 23.9]).unwrap(),
            (0, 1, 43, 22)
        );
        assert_eq!(
            crop_for_bbox(43, 31, [2.9, 3.8, 13.9, 18.9]).unwrap(),
            (2, 3, 11, 15)
        );
        assert_eq!(mask_dimensions(11, 15), (11, 15));
        assert_eq!(mask_dimensions(1001, 333), (512, 170));
        assert_eq!(mask_dimensions(1, 10000), (1, 512));
        let one = prepare_local_inputs(&[12, 34, 56], 1, 1, [0.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!(one.crop, (0, 0, 1, 1));
        assert_eq!(one.source_from_mask, [1.0, 1.0]);
        for channel in 0..3 {
            let expected = f32::from([12u8, 34, 56][channel]) * INV_255;
            assert!(
                one.image[channel * HEIGHT * WIDTH..(channel + 1) * HEIGHT * WIDTH]
                    .iter()
                    .all(|&v| v == expected)
            );
        }
    }

    #[test]
    fn half_pixel_rounding_and_crop_edge_clamp() {
        let mut rgb = vec![255; 4 * 4 * 3];
        for y in 1..3 {
            for x in 1..3 {
                rgb[(y * 4 + x) * 3..(y * 4 + x) * 3 + 3].fill(if x == 1 { 0 } else { 1 });
            }
        }
        let planes = image_plane(&rgb, 4, (1, 1, 2, 2));
        assert_eq!(planes[0], 0);
        assert_eq!(planes[WIDTH - 1], 1);
        assert_eq!(planes[(HEIGHT - 1) * WIDTH], 0);
        assert!(planes.iter().all(|&v| v <= 1));
        // Exact half-pixel weights: a 768-wide crop reduces to 384 at .5,2.5,...
        let mut rgb = vec![0; 768 * 3];
        for x in (1..768).step_by(2) {
            rgb[x * 3..x * 3 + 3].fill(1);
        }
        assert!(image_plane(&rgb, 768, (0, 0, 768, 1))
            .iter()
            .all(|&v| v == 1));
    }

    fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
        let mut bytes = [0u8; 4];
        reader.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn read_f32(reader: &mut impl Read) -> io::Result<f32> {
        let mut bytes = [0u8; 4];
        reader.read_exact(&mut bytes)?;
        Ok(f32::from_le_bytes(bytes))
    }

    /// Synthetic fixture only; called explicitly by the Python CPU parity test.
    #[test]
    #[ignore = "requires local synthetic fixture paths"]
    fn export_parity_fixture() -> Result<(), Box<dyn std::error::Error>> {
        let input = std::fs::read(
            std::env::var_os("PM_BODY_SHAPING_LOCAL_INPUT_FIXTURE")
                .ok_or("missing fixture path")?,
        )?;
        let mut reader = Cursor::new(input.as_slice());
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != b"PMBLI01\0" {
            return Err("invalid synthetic fixture header".into());
        }
        let count = read_u32(&mut reader)?;
        let mut output = io::BufWriter::new(std::fs::File::create(
            std::env::var_os("PM_BODY_SHAPING_LOCAL_OUTPUT_FIXTURE")
                .ok_or("missing output path")?,
        )?);
        output.write_all(b"PMBLO01\0")?;
        output.write_all(&count.to_le_bytes())?;
        for _ in 0..count {
            let width = read_u32(&mut reader)? as usize;
            let height = read_u32(&mut reader)? as usize;
            let mut bbox = [0.0f32; 4];
            for value in &mut bbox {
                *value = read_f32(&mut reader)?;
            }
            let length = width
                .checked_mul(height)
                .and_then(|v| v.checked_mul(3))
                .ok_or("fixture length overflow")?;
            let start = reader.position() as usize;
            let end = start.checked_add(length).ok_or("fixture end overflow")?;
            let rgb = input.get(start..end).ok_or("truncated fixture RGB")?;
            reader.set_position(end as u64);
            let result = prepare_local_inputs(rgb, width, height, bbox)?;
            for value in [result.crop.0, result.crop.1, result.crop.2, result.crop.3] {
                output.write_all(&value.to_le_bytes())?;
            }
            for size in [result.mask_width, result.mask_height] {
                output.write_all(&(size as u32).to_le_bytes())?;
            }
            let [sx, sy] = result.source_from_mask.map(f64::from);
            let [x0, y0] = result.roi_origin.map(f64::from);
            // Affines derive from stored f32 geometry, just as a consumer does.
            for value in [
                sx as f32,
                sy as f32,
                x0 as f32,
                y0 as f32,
                (1.0 / sx) as f32,
                0.0,
                (-x0 / sx) as f32,
                0.0,
                (1.0 / sy) as f32,
                (-y0 / sy) as f32,
                sx as f32,
                0.0,
                x0 as f32,
                0.0,
                sy as f32,
                y0 as f32,
            ] {
                output.write_all(&value.to_le_bytes())?;
            }
            output.write_all(&image_plane(rgb, width, result.crop))?;
            for value in result.image {
                output.write_all(&value.to_le_bytes())?;
            }
        }
        if reader.position() as usize != input.len() {
            return Err("trailing fixture data".into());
        }
        output.flush()?;
        Ok(())
    }
}
