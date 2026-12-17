//! Portable student-only body_shaping_v1 inputs; pure std, no model/teacher I/O.
//!
//! This own distance-coverage encoding is not OpenCV AA. VERSION freezes the
//! student protocol. Image and skeleton share a square crop, with black padding.

use std::fmt;

pub const VERSION: &str = "pm_body_shaping_inputs_v1";
pub const SIZE: usize = 256;
const FEATURE_SIZE: usize = 512;
const FEATURE_AREA: usize = FEATURE_SIZE * FEATURE_SIZE;
const INV_255: f32 = 1.0f32 / 255.0f32;
const BONES: [(usize, usize); 13] = [
    (6, 5),
    (5, 11),
    (6, 12),
    (12, 11),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (18, 17),
];

#[derive(Debug)]
pub struct PreparedBodyShapingInputs {
    /// Contiguous float32 CHW [3,256,256], RGB in [0,1].
    pub image: Vec<f32>,
    /// Contiguous float32 CHW [14,256,256], in [0,1].
    pub skeleton: Vec<f32>,
    /// Row-major 2x3 source-position -> flow-grid affine, including -.25 offset.
    pub flow_from_source: [f32; 6],
    /// Row-major 2x2 flow-vector -> source-vector linear transform.
    pub source_from_flow: [f32; 4],
    /// (x0, y0, side) in source pixels; origins can be negative.
    pub crop: (i32, i32, i32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyShapingInputError(pub &'static str);

impl fmt::Display for BodyShapingInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for BodyShapingInputError {}

fn valid_coordinate(value: f32) -> bool {
    let truncated = f64::from(value).trunc();
    truncated.is_finite() && truncated >= f64::from(i32::MIN) && truncated <= f64::from(i32::MAX)
}

pub(crate) fn crop_for_bbox(
    width: usize,
    height: usize,
    bbox: [f32; 4],
) -> Result<(i32, i32, i32), BodyShapingInputError> {
    if !bbox.iter().all(|&v| valid_coordinate(v)) {
        return Err(BodyShapingInputError(
            "bbox coordinates must be finite and fit i32 after truncation",
        ));
    }
    let [x1, y1, x2, y2] = bbox.map(|v| i64::from(v as i32));
    let (x1, x2) = (x1.clamp(0, width as i64), x2.clamp(0, width as i64));
    let (y1, y2) = (y1.clamp(0, height as i64), y2.clamp(0, height as i64));
    if x2 <= x1 || y2 <= y1 {
        return Err(BodyShapingInputError(
            "bbox must have positive width and height after clipping",
        ));
    }
    let half = (1.25 * (x2 - x1).max(y2 - y1) as f64).trunc() as i64 / 2;
    let side = 2 * half;
    if side <= 0 || side > i64::from(i32::MAX) {
        return Err(BodyShapingInputError(
            "bbox must produce a positive i32 crop side",
        ));
    }
    Ok((
        ((x1 + x2) / 2 - half) as i32,
        ((y1 + y2) / 2 - half) as i32,
        side as i32,
    ))
}

fn feature_points(
    keypoints: &[[f32; 3]; 17],
    crop: (i32, i32, i32),
) -> Result<[[f32; 3]; 19], BodyShapingInputError> {
    let (x0, y0, side) = crop;
    let scale = 512.0 / f64::from(side);
    let translation = [-f64::from(x0) * scale, -f64::from(y0) * scale];
    let mut points = [[0.0f32; 3]; 19];
    for (index, point) in keypoints.iter().enumerate() {
        for axis in 0..2 {
            let transformed = f64::from(point[axis]) * scale + translation[axis];
            points[index][axis] = ((100.0 * transformed).round() / 100.0) as f32;
        }
        points[index][2] = point[2];
    }
    for axis in 0..3 {
        points[17][axis] = (points[5][axis] + points[6][axis]) / 2.0f32;
        points[18][axis] = (points[0][axis] + points[17][axis]) / 2.0f32;
    }
    if !points
        .iter()
        .all(|p| valid_coordinate(p[0]) && valid_coordinate(p[1]) && p[2].is_finite())
    {
        return Err(BodyShapingInputError(
            "keypoints must produce finite scores and i32 feature coordinates",
        ));
    }
    Ok(points)
}

fn skeleton_planes(points: &[[f32; 3]; 19]) -> Vec<u8> {
    let mut planes = vec![0u8; 14 * FEATURE_AREA];
    for (channel, &(a, b)) in BONES.iter().enumerate() {
        if !(points[a][2] > 0.3f32 && points[b][2] > 0.3f32) {
            continue;
        }
        let (ax, ay) = (
            f64::from(points[a][0].trunc()),
            f64::from(points[a][1].trunc()),
        );
        let (bx, by) = (
            f64::from(points[b][0].trunc()),
            f64::from(points[b][1].trunc()),
        );
        let left = (ax.min(bx) as i64 - 6).max(0);
        let right = (ax.max(bx) as i64 + 6).min(511);
        let top = (ay.min(by) as i64 - 6).max(0);
        let bottom = (ay.max(by) as i64 + 6).min(511);
        let (vx, vy) = (bx - ax, by - ay);
        let length_squared = vx * vx + vy * vy;
        for y in top..=bottom {
            for x in left..=right {
                let (dx, dy) = if length_squared == 0.0 {
                    (x as f64 - ax, y as f64 - ay)
                } else {
                    let fraction = (((x as f64 - ax) * vx + (y as f64 - ay) * vy) / length_squared)
                        .clamp(0.0, 1.0);
                    (
                        x as f64 - (ax + fraction * vx),
                        y as f64 - (ay + fraction * vy),
                    )
                };
                let distance = (dx * dx + dy * dy).sqrt();
                let coverage = (5.5 - distance).clamp(0.0, 1.0);
                planes[channel * FEATURE_AREA + y as usize * FEATURE_SIZE + x as usize] =
                    (255.0 * coverage + 0.5).floor() as u8;
            }
        }
    }
    for index in 0..FEATURE_AREA {
        if (0..13).any(|channel| planes[channel * FEATURE_AREA + index] == 255) {
            planes[13 * FEATURE_AREA + index] = 255;
        }
    }
    planes
}

pub(crate) fn image_plane(rgb: &[u8], width: usize, height: usize, crop: (i32, i32, i32)) -> Vec<u8> {
    let (x0, y0, side) = crop;
    let mut planes = vec![0u8; 3 * FEATURE_AREA];
    let at = |x: i64, y: i64, channel: usize| -> f64 {
        if x < 0 || y < 0 || x >= width as i64 || y >= height as i64 {
            0.0
        } else {
            f64::from(rgb[(y as usize * width + x as usize) * 3 + channel])
        }
    };
    for y in 0..FEATURE_SIZE {
        let sy = f64::from(y0) + y as f64 * f64::from(side) / 512.0;
        let iy = sy.floor() as i64;
        let fy = sy - iy as f64;
        for x in 0..FEATURE_SIZE {
            let sx = f64::from(x0) + x as f64 * f64::from(side) / 512.0;
            let ix = sx.floor() as i64;
            let fx = sx - ix as f64;
            for channel in 0..3 {
                let top = at(ix, iy, channel) * (1.0 - fx) + at(ix + 1, iy, channel) * fx;
                let bottom =
                    at(ix, iy + 1, channel) * (1.0 - fx) + at(ix + 1, iy + 1, channel) * fx;
                let value = top * (1.0 - fy) + bottom * fy;
                planes[channel * FEATURE_AREA + y * FEATURE_SIZE + x] = (value + 0.5).floor() as u8;
            }
        }
    }
    planes
}

fn average_2x2(a: u8, b: u8, c: u8, d: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + u16::from(c) + u16::from(d) + 2) / 4) as u8
}

fn downsample_planes(planes: &[u8], channels: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; channels * SIZE * SIZE];
    for channel in 0..channels {
        for y in 0..SIZE {
            for x in 0..SIZE {
                let at = channel * FEATURE_AREA + (2 * y) * FEATURE_SIZE + 2 * x;
                let value = average_2x2(
                    planes[at],
                    planes[at + 1],
                    planes[at + FEATURE_SIZE],
                    planes[at + FEATURE_SIZE + 1],
                );
                output[channel * SIZE * SIZE + y * SIZE + x] = f32::from(value) * INV_255;
            }
        }
    }
    output
}

/// Prepare float32 CHW student inputs without loading models or supervision.
///
/// Bbox float32 coordinates are truncated to i32 then clipped to continuous ROI
/// bounds [0,width] / [0,height]. Finite out-of-image keypoints are allowed within i32 range;
/// transformed coordinates must also fit i32. M512 uses double multiply then add,
/// rounds hundredths away from zero, then casts to float32. Virtual points average
/// x/y/score with float32 sum then /2. Flow matrices use double then float32.
/// After 2x2 averaging, flow pixel q samples origin + (q+.25)*side/256, hence -.25
/// in the forward affine. source_from_flow maps displacements, not positions.
pub fn prepare_inputs(
    rgb: &[u8],
    width: usize,
    height: usize,
    bbox: [f32; 4],
    keypoints: &[[f32; 3]; 17],
) -> Result<PreparedBodyShapingInputs, BodyShapingInputError> {
    if width == 0 || height == 0 || width > i32::MAX as usize || height > i32::MAX as usize {
        return Err(BodyShapingInputError("rgb dimensions must be positive i32"));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|area| area.checked_mul(3))
        .ok_or(BodyShapingInputError("rgb dimensions overflow byte length"))?;
    if rgb.len() != expected {
        return Err(BodyShapingInputError(
            "rgb byte length must equal width*height*3",
        ));
    }
    if !keypoints
        .iter()
        .all(|p| valid_coordinate(p[0]) && valid_coordinate(p[1]) && p[2].is_finite())
    {
        return Err(BodyShapingInputError(
            "keypoints must be finite with i32 coordinates after truncation",
        ));
    }
    let crop = crop_for_bbox(width, height, bbox)?;
    let points = feature_points(keypoints, crop)?;
    let image = downsample_planes(&image_plane(rgb, width, height, crop), 3);
    let skeleton = downsample_planes(&skeleton_planes(&points), 14);
    let (x0, y0, side) = crop;
    let scale = 256.0 / f64::from(side);
    Ok(PreparedBodyShapingInputs {
        image,
        skeleton,
        flow_from_source: [
            scale as f32,
            0.0,
            (-f64::from(x0) * 256.0 / f64::from(side) - 0.25) as f32,
            0.0,
            scale as f32,
            (-f64::from(y0) * 256.0 / f64::from(side) - 0.25) as f32,
        ],
        source_from_flow: [
            (f64::from(side) / 256.0) as f32,
            0.0,
            0.0,
            (f64::from(side) / 256.0) as f32,
        ],
        crop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Cursor, Read, Write};

    #[test]
    fn crop_clips_truncates_and_preserves_integer_centers() {
        assert_eq!(
            crop_for_bbox(43, 31, [-9.8, 1.9, 43.9, 23.9]).unwrap(),
            (-5, -14, 52)
        );
        assert_eq!(
            crop_for_bbox(43, 31, [2.9, 3.8, 13.9, 18.9]).unwrap(),
            (-2, 1, 18)
        );
        assert_eq!(
            crop_for_bbox(5, 5, [0.0, 0.0, 2.99, 3.99]).unwrap(),
            (0, 0, 2)
        );
        assert_eq!(
            crop_for_bbox(43, 31, [1.0, 2.0, 43.99, 31.99]).unwrap(),
            (-4, -10, 52)
        );
        assert_eq!(
            crop_for_bbox(4, 3, [-0.9, -0.9, 4.9, 3.9]).unwrap(),
            (0, -1, 4)
        );
        let thin = prepare_inputs(&[255; 12], 1, 4, [0.0, 0.0, 1.0, 4.0], &[[0.0; 3]; 17]).unwrap();
        assert_eq!(thin.crop, (-2, 0, 4));
        assert_eq!(thin.image[SIZE / 2], 254.0 * INV_255);
    }

    #[test]
    fn invalid_inputs_return_errors_without_panicking() {
        let points = [[0.0f32; 3]; 17];
        for (width, height) in [(0, 4), (4, 0), (usize::MAX, 1), (1, usize::MAX)] {
            assert!(prepare_inputs(&[], width, height, [0.0, 0.0, 3.0, 3.0], &points).is_err());
        }
        assert!(prepare_inputs(&[0; 47], 4, 4, [0.0, 0.0, 3.0, 3.0], &points).is_err());
        let rgb = [0u8; 48];
        for bbox in [
            [0.0, 0.0, 0.0, 2.0],
            [2.0, 0.0, 1.0, 2.0],
            [9.0, 9.0, 20.0, 20.0],
            [0.0, 0.0, 1.0, 1.0],
            [f32::NAN, 0.0, 3.0, 3.0],
            [0.0, 0.0, f32::INFINITY, 3.0],
            [-2147483904.0, 0.0, 3.0, 3.0],
            [0.0, 0.0, 2147483648.0, 3.0],
        ] {
            assert!(
                prepare_inputs(&rgb, 4, 4, bbox, &points).is_err(),
                "{bbox:?}"
            );
        }
        for axis in 0..3 {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bad = points;
                bad[0][axis] = value;
                assert!(prepare_inputs(&rgb, 4, 4, [0.0, 0.0, 3.0, 3.0], &bad).is_err());
            }
        }
        for value in [2147483648.0, -2147483904.0, 100000000.0] {
            let mut bad = points;
            bad[0][0] = value;
            assert!(prepare_inputs(&rgb, 4, 4, [0.0, 0.0, 3.0, 3.0], &bad).is_err());
        }
        let mut overflow = points;
        overflow[5][2] = f32::MAX;
        overflow[6][2] = f32::MAX;
        assert!(prepare_inputs(&rgb, 4, 4, [0.0, 0.0, 3.0, 3.0], &overflow).is_err());
    }

    #[test]
    fn rounding_is_away_at_double_ties_then_virtual_points_average_in_f32() {
        assert_eq!((0.5f64).round(), 1.0);
        assert_eq!((-0.5f64).round(), -1.0);
        assert_eq!(f64::from_bits(0.5f64.to_bits() - 1).round(), 0.0);
        let mut points = [[0.0f32; 3]; 17];
        points[0] = [0.03125, -62.03125, 0.31415];
        points[5] = [1.125, 2.125, 0.2];
        points[6] = [3.125, 4.125, 1.0];
        let transformed = feature_points(&points, (-13, -62, 128)).unwrap();
        assert_eq!(transformed[0], [52.13, -0.13, 0.31415]);
        for axis in 0..3 {
            assert_eq!(
                transformed[17][axis],
                (transformed[5][axis] + transformed[6][axis]) / 2.0f32
            );
            assert_eq!(
                transformed[18][axis],
                (transformed[0][axis] + transformed[17][axis]) / 2.0f32
            );
        }
    }

    #[test]
    fn strict_confidence_point_distance_and_core_union_precede_downsampling() {
        let mut points = [[256.0, 256.0, 0.0]; 19];
        points[5][2] = 0.3f32;
        points[6][2] = 1.0;
        assert!(skeleton_planes(&points).iter().all(|&v| v == 0));
        points[5][2] = f32::from_bits(0.3f32.to_bits() + 1);
        let planes = skeleton_planes(&points);
        let center = 256 * FEATURE_SIZE + 256;
        assert_eq!(planes[center], 255);
        assert_eq!(planes[center + 5], 128);
        assert_eq!(planes[center + 6], 0);
        assert_eq!(planes[13 * FEATURE_AREA + center + 5], 0);
        for index in 0..FEATURE_AREA {
            assert_eq!(
                planes[13 * FEATURE_AREA + index],
                if planes[index] == 255 { 255 } else { 0 }
            );
        }
        let output = downsample_planes(&planes, 14);
        assert!(output[13 * SIZE * SIZE..]
            .iter()
            .any(|&v| v > 0.0 && v < 1.0));
        assert_eq!(average_2x2(0, 0, 0, 1), 0);
        assert_eq!(average_2x2(0, 0, 0, 2), 1);
        assert_eq!(average_2x2(255, 255, 255, 255), 255);
    }

    #[test]
    fn linear_rgb_ramp_and_affine_inverse_include_quarter_pixel() {
        let (width, height) = (700, 700);
        let mut rgb = vec![0u8; width * height * 3];
        // The interior patch is linear with slope one; all sampled values fit u8.
        for y in 290..450 {
            for x in 290..450 {
                let index = (y * width + x) * 3;
                rgb[index] = (x - 250) as u8;
                rgb[index + 1] = (y - 250) as u8;
                rgb[index + 2] = (x + y - 550) as u8;
            }
        }
        let output = prepare_inputs(
            &rgb,
            width,
            height,
            [100.0, 100.0, 510.0, 510.0],
            &[[0.0; 3]; 17],
        )
        .unwrap();
        assert_eq!(output.crop, (49, 49, 512));
        let [a, _, tx, _, d, ty] = output.flow_from_source;
        for (qx, qy) in [(125usize, 130usize), (150, 150), (175, 160)] {
            let sx = 49.0 + (qx as f64 + 0.25) * 2.0;
            let sy = 49.0 + (qy as f64 + 0.25) * 2.0;
            assert_eq!(f64::from(a) * sx + f64::from(tx), qx as f64);
            assert_eq!(f64::from(d) * sy + f64::from(ty), qy as f64);
            assert_eq!(
                (qx as f64 - f64::from(tx)) * f64::from(output.source_from_flow[0]),
                sx
            );
            assert_eq!(
                (qy as f64 - f64::from(ty)) * f64::from(output.source_from_flow[3]),
                sy
            );
            let pixel = qy * SIZE + qx;
            assert_eq!(
                output.image[pixel],
                (sx - 250.0 + 0.5).floor() as f32 * INV_255
            );
            assert_eq!(
                output.image[SIZE * SIZE + pixel],
                (sy - 250.0 + 0.5).floor() as f32 * INV_255
            );
            assert_eq!(
                output.image[2 * SIZE * SIZE + pixel],
                (sx + sy - 550.0) as f32 * INV_255
            );
        }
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

    /// Only synthetic inputs from Python's single fixture generator; no image/model I/O.
    #[test]
    #[ignore = "run explicitly by ml/train/test_body_shaping_inputs.py with fixture paths"]
    fn export_parity_fixture() -> Result<(), Box<dyn std::error::Error>> {
        let input = std::fs::read(
            std::env::var_os("PM_BODY_SHAPING_INPUT_FIXTURE").ok_or("missing fixture path")?,
        )?;
        let mut reader = Cursor::new(input.as_slice());
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != b"PMBSI01\0" {
            return Err("invalid synthetic fixture header".into());
        }
        let count = read_u32(&mut reader)?;
        let mut output = std::io::BufWriter::new(std::fs::File::create(
            std::env::var_os("PM_BODY_SHAPING_OUTPUT_FIXTURE").ok_or("missing output path")?,
        )?);
        output.write_all(b"PMBSO01\0")?;
        output.write_all(&count.to_le_bytes())?;
        for _ in 0..count {
            let width = read_u32(&mut reader)? as usize;
            let height = read_u32(&mut reader)? as usize;
            let mut bbox = [0.0f32; 4];
            for value in &mut bbox {
                *value = read_f32(&mut reader)?;
            }
            let mut points = [[0.0f32; 3]; 17];
            for point in &mut points {
                for value in point {
                    *value = read_f32(&mut reader)?;
                }
            }
            let length = width
                .checked_mul(height)
                .and_then(|v| v.checked_mul(3))
                .ok_or("fixture length overflow")?;
            let start = reader.position() as usize;
            let end = start.checked_add(length).ok_or("fixture end overflow")?;
            let rgb = input.get(start..end).ok_or("truncated fixture RGB")?;
            reader.set_position(end as u64);
            let result = prepare_inputs(rgb, width, height, bbox, &points)?;
            for value in [result.crop.0, result.crop.1, result.crop.2] {
                output.write_all(&value.to_le_bytes())?;
            }
            for value in result
                .image
                .iter()
                .chain(&result.skeleton)
                .chain(&result.flow_from_source)
                .chain(&result.source_from_flow)
            {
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
