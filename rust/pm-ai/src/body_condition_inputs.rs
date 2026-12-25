//! Own pm_body_condition_inputs_v1 RGB8 + five f32 SDK/SCRFD-order points.
//! No teacher/MNN, bbox, orientation guessing or no-face defaults. See model README.

pub const VERSION: &str = "pm_body_condition_inputs_v1";
pub const SIZE: usize = 96;
const TEMPLATE: [[f64; 2]; 5] = [
    [19.200000000000003, 38.400000000000006],
    [76.80000000000001, 38.400000000000006],
    [48.0, 57.599999999999994],
    [48.0, 72.0],
    [48.0, 81.6],
];

#[derive(Debug)]
pub struct PreparedInputs {
    pub image: Vec<f32>,
    pub image_u8: Vec<u8>,
    /// Row-major [2,3] destination integer pixel -> source pixel matrix.
    pub matrix: [f32; 6],
}

pub fn matrix_dest_to_source(
    points: &[[f32; 2]; 5],
    width: usize,
    height: usize,
) -> Result<[f32; 6], &'static str> {
    if width == 0 || height == 0 || width > i32::MAX as usize || height > i32::MAX as usize {
        return Err("source dimensions must be positive i32");
    }
    if points.iter().flatten().any(|p| !p.is_finite()) {
        return Err("points must be finite f32");
    }
    if points.iter().all(|p| *p == points[0]) {
        return Err("degenerate coincident source points");
    }
    let mut modified = *points;
    let mut total = [0.0f32; 2];
    for point in points {
        total[0] += point[0];
        total[1] += point[1];
    }
    for axis in 0..2 {
        modified[3][axis] = total[axis] / 5.0f32;
        modified[2][axis] = (points[0][axis] + points[1][axis]) * 0.5f32;
    }
    if modified.iter().flatten().any(|p| !p.is_finite()) {
        return Err("v2 rewrite must be finite f32");
    }
    let (mut tx, mut ty, mut ux, mut uy) = (0.0, 0.0, 0.0, 0.0);
    for (template, point) in TEMPLATE.iter().zip(modified.iter()) {
        tx += template[0];
        ty += template[1];
        ux += point[0] as f64;
        uy += point[1] as f64;
    }
    tx /= 5.0;
    ty /= 5.0;
    ux /= 5.0;
    uy /= 5.0;
    let (mut denominator, mut real, mut imaginary) = (0.0, 0.0, 0.0);
    for (template, point) in TEMPLATE.iter().zip(modified.iter()) {
        let (x, y) = (template[0] - tx, template[1] - ty);
        let (u, v) = (point[0] as f64 - ux, point[1] as f64 - uy);
        denominator += x * x + y * y;
        real += x * u + y * v;
        imaginary += x * v - y * u;
    }
    let (a, b) = (real / denominator, imaginary / denominator);
    let scale = (a * a + b * b).sqrt();
    let span = 96.0 * scale - 1.0;
    if !scale.is_finite() || scale <= 1e-12 || span.abs() <= 1e-12 {
        return Err("degenerate similarity/chip span");
    }
    let (shift_x, shift_y) = (ux - (a * tx - b * ty), uy - (b * tx + a * ty));
    let center_x = (a * 48.0 - b * 48.0) + shift_x;
    let center_y = (b * 48.0 + a * 48.0) + shift_y;
    let (step, r, i) = (span / 95.0, a / scale, b / scale);
    let (xx, xy, yx, yy) = (step * r, step * (-i), step * i, step * r);
    let chip = [
        xx as f32,
        xy as f32,
        (center_x - (xx * 47.5 + xy * 47.5)) as f32,
        yx as f32,
        yy as f32,
        (center_y - (yx * 47.5 + yy * 47.5)) as f32,
    ];
    let mut matrix = [0.0f32; 6];
    for (row, dimension) in [width, height].iter().enumerate() {
        let reciprocal = 1.0f32 / (*dimension as f32);
        let orientation = ((reciprocal as f64) * ((*dimension as f32) as f64)) as f32;
        let inverse = (1.0 / (orientation as f64)) as f32;
        for column in 0..3 {
            matrix[row * 3 + column] = ((inverse as f64) * (chip[row * 3 + column] as f64)) as f32;
        }
        matrix[row * 3 + 2] += 0.0f32;
    }
    if matrix.iter().any(|p| !p.is_finite()) {
        return Err("non-finite sampling matrix");
    }
    Ok(matrix)
}

pub fn prepare_inputs(
    rgb: &[u8],
    width: usize,
    height: usize,
    points: &[[f32; 2]; 5],
) -> Result<PreparedInputs, &'static str> {
    let matrix = matrix_dest_to_source(points, width, height)?;
    let length = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("source length overflow")?;
    if rgb.len() != length {
        return Err("source length must equal width*height*3");
    }
    let m = matrix.map(|value| value as f64);
    let mut image_u8 = vec![0u8; 3 * SIZE * SIZE];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let sx =
                ((m[0] * (x as f64) + m[1] * (y as f64)) + m[2]).clamp(0.0, (width - 1) as f64);
            let sy =
                ((m[3] * (x as f64) + m[4] * (y as f64)) + m[5]).clamp(0.0, (height - 1) as f64);
            let (ix, iy) = (sx.floor() as usize, sy.floor() as usize);
            let (nx, ny) = ((ix + 1).min(width - 1), (iy + 1).min(height - 1));
            let (fx, fy) = (sx - ix as f64, sy - iy as f64);
            for c in 0..3 {
                let at = |px, py| rgb[(py * width + px) * 3 + c] as f64;
                let top = at(ix, iy) * (1.0 - fx) + at(nx, iy) * fx;
                let bottom = at(ix, ny) * (1.0 - fx) + at(nx, ny) * fx;
                image_u8[c * SIZE * SIZE + y * SIZE + x] =
                    (top * (1.0 - fy) + bottom * fy + 0.5).floor() as u8;
            }
        }
    }
    let image = image_u8
        .iter()
        .map(|value| (*value as f32) * (1.0f32 / 255.0f32))
        .collect();
    Ok(PreparedInputs {
        image,
        image_u8,
        matrix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        env, fs,
        io::{Read, Write},
    };

    #[test]
    fn validation_and_constant_rgb() {
        let points = TEMPLATE.map(|p| [p[0] as f32, p[1] as f32]);
        assert_eq!(VERSION, "pm_body_condition_inputs_v1");
        let result = prepare_inputs(&[12, 34, 56], 1, 1, &points).unwrap();
        for c in 0..3 {
            assert!(result.image_u8[c * SIZE * SIZE..(c + 1) * SIZE * SIZE]
                .iter()
                .all(|v| *v == [12, 34, 56][c]));
        }
        assert!(prepare_inputs(&[0; 3], 0, 1, &points).is_err());
        assert!(prepare_inputs(&[0; 2], 1, 1, &points).is_err());
        assert!(prepare_inputs(&[0; 4], 1, 1, &points).is_err());
        assert!(prepare_inputs(&[], i32::MAX as usize + 1, 1, &points).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            assert!(prepare_inputs(&[0; 3], 1, 1, &[[bad; 2]; 5]).is_err());
        }
        assert!(prepare_inputs(&[0; 3], 1, 1, &[[3.0; 2]; 5]).is_err());
    }

    /// Python supplies only binary data; this on-disk Rust code owns the runner.
    #[test]
    #[ignore]
    fn export_parity_fixture() {
        let mut input = fs::File::open(env::var("PM_CONDITION_INPUT_FIXTURE").unwrap()).unwrap();
        let mut header = [0u8; 12];
        input.read_exact(&mut header).unwrap();
        assert_eq!(&header[..8], b"PMBCI01\0");
        let count = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let mut output =
            fs::File::create(env::var("PM_CONDITION_OUTPUT_FIXTURE").unwrap()).unwrap();
        output.write_all(b"PMBCO01\0").unwrap();
        output.write_all(&count.to_le_bytes()).unwrap();
        for _ in 0..count {
            let mut dimensions = [0u8; 8];
            input.read_exact(&mut dimensions).unwrap();
            let width = u32::from_le_bytes(dimensions[..4].try_into().unwrap()) as usize;
            let height = u32::from_le_bytes(dimensions[4..].try_into().unwrap()) as usize;
            let mut points = [[0.0f32; 2]; 5];
            for point in &mut points {
                for axis in point {
                    let mut bytes = [0u8; 4];
                    input.read_exact(&mut bytes).unwrap();
                    *axis = f32::from_le_bytes(bytes);
                }
            }
            let mut rgb = vec![0u8; width * height * 3];
            input.read_exact(&mut rgb).unwrap();
            let prepared = prepare_inputs(&rgb, width, height, &points).unwrap();
            for value in prepared.matrix {
                output.write_all(&value.to_le_bytes()).unwrap();
            }
            output.write_all(&prepared.image_u8).unwrap();
            for value in prepared.image {
                output.write_all(&value.to_le_bytes()).unwrap();
            }
        }
        assert_eq!(input.read(&mut [0u8; 1]).unwrap(), 0);
    }
}
