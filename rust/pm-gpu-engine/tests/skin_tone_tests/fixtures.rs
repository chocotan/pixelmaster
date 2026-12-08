use super::super::*;
use std::io::Write;

pub struct Fixture {
    pub name: String,
    pub params: SkinToneParams,
    pub mean: f32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
    pub coordinates: Vec<[f32; 4]>,
    pub face_extent: [u32; 2],
    pub face: Vec<u8>,
    pub local_extent: [u32; 2],
    pub local: Vec<u8>,
    pub has_skin: bool,
}
impl Fixture {
    pub fn new(name: &str, params: SkinToneParams, mean: f32) -> Self {
        let (width, height) = (48, 24);
        let mut seed = 0x1a32_5678u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / 16_777_215.
        };
        let mut pixels = Vec::new();
        let mut coordinates = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let mut rgb = [
                    random(),
                    random(),
                    random(),
                    if x % 3 == 0 {
                        0.
                    } else if x % 3 == 1 {
                        0.5
                    } else {
                        1.
                    },
                ];
                if x % 11 == 0 {
                    rgb = [0.62, 0.32, 0.17, rgb[3]];
                }
                if x % 13 == 0 {
                    rgb = [0.001, 0.0031308, 0.04, rgb[3]];
                }
                if x % 17 == 0 {
                    rgb = [1.75, 0.53, 1.05, rgb[3]];
                }
                if x % 19 == 0 {
                    rgb = [0.37, 0.37, 0.37, rgb[3]];
                }
                pixels.push(rgb.map(|v| half::f16::from_f32(v).to_f32()));
                let u = (x as f32 + 0.5) / width as f32;
                let v = (y as f32 + 0.5) / height as f32;
                // Unequal source/output extents, translation, shear and exterior UVs.
                coordinates.push([
                    u * 1.13 + v * 0.07 - 0.09,
                    v * 0.94 - u * 0.08 + 0.06,
                    0.,
                    1.,
                ]);
            }
        }
        let face_extent = [23, 13];
        let mut face = Vec::new();
        for y in 0..face_extent[1] {
            for x in 0..face_extent[0] {
                let skin = if x % 5 == 0 {
                    255
                } else {
                    ((x * 11 + y * 7) % 256) as u8
                };
                let protection = if y % 4 == 0 {
                    255
                } else if x % 7 == 0 {
                    64
                } else {
                    0
                };
                let body = if y > 6 {
                    ((x * 17 + y * 9) % 256) as u8
                } else {
                    0
                };
                face.extend([skin, protection, body, 0]);
            }
        }
        let local_extent = [19, 11];
        let mut local = vec![0u8; (local_extent[0] * local_extent[1] * 68) as usize];
        for y in 0..local_extent[1] {
            for x in 0..local_extent[0] {
                // Teeth semantic union must include all four person slots, after interpolation.
                let slot = ((x + y) % 4) as usize;
                local[((y * local_extent[0] + x) * 68) as usize + slot * 17 + 9] =
                    ((x * 29 + y * 13) % 256) as u8;
            }
        }
        Self {
            name: name.to_owned(),
            params,
            mean,
            width,
            height,
            pixels,
            coordinates,
            face_extent,
            face,
            local_extent,
            local,
            has_skin: true,
        }
    }
    pub fn write(&self, directory: &std::path::Path, index: usize) {
        let mut file =
            std::fs::File::create(directory.join(format!("case-{index}.input"))).unwrap();
        for v in [
            self.width,
            self.height,
            self.face_extent[0],
            self.face_extent[1],
            self.local_extent[0],
            self.local_extent[1],
        ] {
            file.write_all(&v.to_le_bytes()).unwrap();
        }
        let p = self.params;
        for v in [
            p.whiten,
            p.ruddy,
            p.temperature,
            p.tint,
            p.face_bright,
            p.translucency,
            p.preset as u8 as f32,
            p.preset_amount,
            self.mean,
        ] {
            file.write_all(&v.to_le_bytes()).unwrap();
        }
        for values in [&self.pixels, &self.coordinates] {
            for pixel in values {
                for v in pixel {
                    file.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        }
        file.write_all(&self.face).unwrap();
        file.write_all(&self.local).unwrap();
    }
}

pub fn cases() -> Vec<Fixture> {
    let mut cases = vec![Fixture::new(
        "translucency-only-no-lut",
        SkinToneParams {
            translucency: 40.,
            ..Default::default()
        },
        160.,
    )];
    cases.push(Fixture::new("identity", SkinToneParams::default(), 160.));
    for (name, params) in [
        (
            "whiten",
            SkinToneParams {
                whiten: 100.,
                ..Default::default()
            },
        ),
        (
            "ruddy",
            SkinToneParams {
                ruddy: 100.,
                ..Default::default()
            },
        ),
        (
            "cold",
            SkinToneParams {
                temperature: -100.,
                ..Default::default()
            },
        ),
        (
            "warm",
            SkinToneParams {
                temperature: 100.,
                ..Default::default()
            },
        ),
        (
            "tint-green",
            SkinToneParams {
                tint: -100.,
                ..Default::default()
            },
        ),
        (
            "tint-magenta",
            SkinToneParams {
                tint: 100.,
                ..Default::default()
            },
        ),
        (
            "late-face-bright",
            SkinToneParams {
                face_bright: 100.,
                ..Default::default()
            },
        ),
        (
            "ordered-five-luts",
            SkinToneParams {
                whiten: 80.,
                ruddy: 55.,
                temperature: -60.,
                tint: 50.,
                face_bright: 40.,
                ..Default::default()
            },
        ),
        (
            "zero-threshold",
            SkinToneParams {
                whiten: 0.1,
                ..Default::default()
            },
        ),
        (
            "near-threshold",
            SkinToneParams {
                whiten: 0.1001,
                ..Default::default()
            },
        ),
        (
            "activeFace-prepared-bank",
            SkinToneParams {
                whiten: 75.,
                active_face: ActiveFace::Index(2),
                ..Default::default()
            },
        ),
    ] {
        cases.push(Fixture::new(name, params, 160.));
    }
    for degree in [
        0.1, 0.11, 5., 15., 25., 35., 45., 49.999, 50., 55., 65., 75., 85., 90., 90.001, 95., 100.,
    ] {
        cases.push(Fixture::new(
            &format!("translucency-degree-{degree}"),
            SkinToneParams {
                translucency: degree,
                ..Default::default()
            },
            160.,
        ));
    }
    for mean in [0., 1., 80., 130., 140., 180., 200., 255.] {
        cases.push(Fixture::new(
            &format!("translucency-mean-{mean}"),
            SkinToneParams {
                translucency: 100.,
                ..Default::default()
            },
            mean,
        ));
    }
    for id in 1..=8 {
        cases.push(Fixture::new(
            &format!("preset-{id}"),
            SkinToneParams {
                preset: SkinPreset::try_from(id).unwrap(),
                preset_amount: 100.,
                ..Default::default()
            },
            160.,
        ));
    }
    cases.push(Fixture::new(
        "preset-partial",
        SkinToneParams {
            preset: SkinPreset::Preset3,
            preset_amount: 35.,
            ..Default::default()
        },
        160.,
    ));
    cases.push(Fixture::new(
        "all-active",
        SkinToneParams {
            whiten: 80.,
            ruddy: 55.,
            temperature: -60.,
            tint: 50.,
            face_bright: 40.,
            translucency: 75.,
            preset: SkinPreset::Preset4,
            preset_amount: 70.,
            ..Default::default()
        },
        140.,
    ));
    let mut zero = Fixture::new(
        "zero-mask-identity",
        SkinToneParams {
            whiten: 100.,
            translucency: 100.,
            ..Default::default()
        },
        160.,
    );
    zero.face.fill(0);
    zero.has_skin = false;
    cases.push(zero);
    let mut teeth = Fixture::new(
        "preset-teeth-exclusion",
        SkinToneParams {
            preset: SkinPreset::Preset2,
            preset_amount: 100.,
            ..Default::default()
        },
        160.,
    );
    for pixel in teeth.face.chunks_exact_mut(4) {
        pixel.copy_from_slice(&[255, 255, 255, 0]);
    }
    for pixel in teeth.local.chunks_exact_mut(68) {
        pixel[60] = 255;
    }
    cases.push(teeth);
    let mut warped = Fixture::new(
        "geometry-nonlinear-boundaries",
        SkinToneParams {
            whiten: 85.0,
            ruddy: 40.0,
            preset: SkinPreset::Preset2,
            preset_amount: 65.0,
            ..Default::default()
        },
        160.0,
    );
    for (index, point) in warped.coordinates.iter_mut().enumerate() {
        let u = (index as u32 % warped.width) as f32 / (warped.width - 1) as f32;
        let v = (index as u32 / warped.width) as f32 / (warped.height - 1) as f32;
        point[0] = 1.3 * (1.0 - u) - 0.15 + 0.12 * (v * 6.2831855).sin();
        point[1] = v * 1.2 - 0.1 + 0.1 * (u * 6.2831855).cos();
        if index % (warped.width as usize) < 6 {
            point[0] =
                [-0.1, 0.0, 0.5 / 23.0, 22.5 / 23.0, 1.0, 1.1][index % warped.width as usize];
        }
    }
    let mut output_uv = Fixture::new("geometry-output-uv-counterexample", warped.params, 160.0);
    for (index, point) in output_uv.coordinates.iter_mut().enumerate() {
        point[0] = (index as u32 % output_uv.width) as f32 / (output_uv.width - 1) as f32;
        point[1] = (index as u32 / output_uv.width) as f32 / (output_uv.height - 1) as f32;
    }
    cases.extend([warped, output_uv]);
    cases
}
