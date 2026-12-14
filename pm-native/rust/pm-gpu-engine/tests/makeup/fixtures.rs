use pm_gpu_engine::passes::beauty_makeup::*;
use std::path::Path;
#[derive(Clone)]
pub struct Case {
    pub name: String,
    pub params: MakeupParams,
    pub pixels: Vec<[f32; 4]>,
    pub coordinates: Vec<[f32; 4]>,
    pub face: Vec<u8>,
    pub semantics: Vec<u8>,
    pub poses: Option<[FacePose; 4]>,
    pub covered: bool,
}
pub const W: u32 = 48;
pub const H: u32 = 32;
pub const FW: u32 = 13;
pub const FH: u32 = 9;
pub const SW: u32 = 17;
pub const SH: u32 = 11;
pub(super) fn base() -> Case {
    let mut pixels = Vec::new();
    let mut coordinates = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let v = 0.04 + 0.9 * x as f32 / (W - 1) as f32;
            let rgb = if x % 17 == 0 {
                [0.98, 0.95, 0.99]
            } else if y % 7 == 0 {
                [v, (v - 0.17).max(0.), (v - 0.10).max(0.)]
            } else {
                [v, 0.04 + 0.9 * y as f32 / (H - 1) as f32, 0.15 + v * 0.55]
            };
            pixels.push(
                [
                    rgb[0],
                    rgb[1],
                    rgb[2],
                    if x % 5 == 0 {
                        0.
                    } else {
                        ((x + y) % 4) as f32 / 4.
                    },
                ]
                .map(|v| half::f16::from_f32(v).to_f32()),
            );
            coordinates.push([
                (x as f32 + 0.5) / W as f32,
                (y as f32 + 0.5) / H as f32,
                0.,
                0.,
            ]);
        }
    }
    let mut face = vec![0; (FW * FH * 4) as usize];
    for y in 0..FH {
        for x in 0..FW {
            let at = ((y * FW + x) * 4) as usize;
            face[at] = 255;
            face[at + 1] = if y < 5 { 230 } else { 70 };
            face[at + 3] = if y < 4 { 150 } else { 0 };
        }
    }
    let mut semantics = vec![0; (SW * SH * 68) as usize];
    for y in 0..SH {
        for x in 0..SW {
            for person in 0..4 {
                let at = ((y * SW + x) * 68 + person * 17) as usize;
                let channels = [3, 6, 7, 8, 9, 12, 14, 15, 16];
                for ch in channels {
                    semantics[at + ch] = if ch == 3 || ch == 12 {
                        190
                    } else {
                        (((x * 29 + y * 17 + ch as u32 * 13 + person * 59) % 256) as u8)
                            .saturating_sub(60)
                    };
                }
            }
        }
    }
    Case {
        name: String::new(),
        params: MakeupParams::default(),
        pixels,
        coordinates,
        face,
        semantics,
        poses: None,
        covered: true,
    }
}
pub fn cases() -> Vec<Case> {
    let mut result = Vec::new();
    let mut add = |name: &str, params: MakeupParams| {
        let mut c = base();
        c.name = name.into();
        c.params = params;
        result.push(c);
    };
    add("identity", MakeupParams::default());
    add(
        "teeth-whiten",
        MakeupParams {
            teeth_white: 100.,
            teeth_desaturation: 100.,
            ..Default::default()
        },
    );
    add(
        "teeth-bright",
        MakeupParams {
            teeth_white: 100.,
            teeth_brightness: 100.,
            ..Default::default()
        },
    );
    add(
        "teeth-two-lut",
        MakeupParams {
            teeth_white: 73.,
            teeth_desaturation: 83.,
            teeth_brightness: 51.,
            ..Default::default()
        },
    );
    for (name, w, h, p) in [
        ("eye-white", 100., 0., 0.),
        ("eye-highlight", 0., 100., 0.),
        ("eye-pupil", 0., 0., 100.),
        ("eye-all", 100., 100., 100.),
    ] {
        add(
            name,
            MakeupParams {
                eye_bright: 100.,
                eye_white: w,
                eye_highlight: h,
                eye_pupil: p,
                ..Default::default()
            },
        );
    }
    add(
        "eye-red-full",
        MakeupParams {
            eye_red: 100.,
            ..Default::default()
        },
    );
    add(
        "eye-red-fractional",
        MakeupParams {
            eye_red: 43.,
            ..Default::default()
        },
    );
    add(
        "teeth-eye-combination",
        MakeupParams {
            teeth_white: 100.,
            teeth_desaturation: 80.,
            teeth_brightness: 70.,
            eye_bright: 77.,
            eye_white: 90.,
            eye_highlight: 70.,
            eye_pupil: 80.,
            eye_red: 60.,
            ..Default::default()
        },
    );
    add(
        "silkworm",
        MakeupParams {
            silkworm: 87.,
            ..Default::default()
        },
    );
    add(
        "brow",
        MakeupParams {
            brow_enhance: 82.,
            ..Default::default()
        },
    );
    add(
        "eye-enhance-fallback",
        MakeupParams {
            eye_enhance: 100.,
            ..Default::default()
        },
    );
    for (name, s, l) in [
        ("eye-sat-negative", -87., 0.),
        ("eye-sat-positive", 92., 0.),
        ("eye-luma-negative", 0., -100.),
        ("eye-luma-positive", 0., 100.),
    ] {
        add(
            name,
            MakeupParams {
                eye_saturation: s,
                eye_luma: l,
                ..Default::default()
            },
        );
    }
    add(
        "lip-enhance",
        MakeupParams {
            lip_enhance: 100.,
            ..Default::default()
        },
    );
    for (name, s, l) in [
        ("lip-sat-negative", -100., 0.),
        ("lip-sat-positive", 100., 0.),
        ("lip-luma-negative", 0., -100.),
        ("lip-luma-positive", 0., 100.),
    ] {
        add(
            name,
            MakeupParams {
                lip_saturation: s,
                lip_luma: l,
                ..Default::default()
            },
        );
    }
    add(
        "lip-stereo",
        MakeupParams {
            lip_stereo: 100.,
            ..Default::default()
        },
    );
    add(
        "lip-all",
        MakeupParams {
            lip_enhance: 100.,
            lip_saturation: -67.,
            lip_luma: 89.,
            lip_stereo: 92.,
            ..Default::default()
        },
    );
    add(
        "contour-poses",
        MakeupParams {
            stereo_highlight: 100.,
            stereo_shadow: 90.,
            ..Default::default()
        },
    );
    add(
        "eye-makeup-poses",
        MakeupParams {
            eye_enhance: 80.,
            eye_saturation: -60.,
            eye_luma: 72.,
            eye_stereo: 100.,
            ..Default::default()
        },
    );
    add(
        "empty-producer",
        MakeupParams {
            eye_red: 100.,
            eye_bright: 100.,
            teeth_white: 100.,
            teeth_desaturation: 100.,
            ..Default::default()
        },
    );
    add(
        "empty-bank",
        MakeupParams {
            eye_red: 100.,
            eye_bright: 100.,
            teeth_white: 100.,
            teeth_desaturation: 100.,
            ..Default::default()
        },
    );
    add(
        "warped-source-coordinate",
        MakeupParams {
            teeth_white: 100.,
            teeth_desaturation: 100.,
            eye_red: 80.,
            lip_enhance: 100.,
            ..Default::default()
        },
    );
    add(
        "hdr-combination",
        MakeupParams {
            teeth_white: 100.,
            teeth_desaturation: 100.,
            eye_red: 100.,
            lip_stereo: 100.,
            ..Default::default()
        },
    );
    for c in &mut result {
        if c.name.contains("poses") {
            let mut poses = [FacePose::default(); 4];
            poses[0] = FacePose {
                source_to_template: [[1200., 0., -100.], [0., 1300., -100.]],
                valid: true,
            };
            poses[2] = FacePose {
                source_to_template: [[900., 50., 50.], [-30., 1000., 150.]],
                valid: true,
            };
            c.poses = Some(poses);
        }
        if c.name == "empty-producer" {
            c.covered = false;
            c.face.fill(0);
            c.semantics.fill(0);
        }
        if c.name == "empty-bank" {
            c.face.fill(0);
            c.semantics.fill(0);
        }
        if c.name == "warped-source-coordinate" {
            for xy in &mut c.coordinates {
                xy[0] = 1.1 - xy[0] * 1.2;
                xy[1] = xy[1] * 0.8 + 0.15;
            }
        }
        if c.name == "hdr-combination" {
            for (i, rgb) in c.pixels.iter_mut().enumerate() {
                if i % 3 == 0 {
                    rgb[0] = 1.75;
                    rgb[2] = 1.25;
                }
            }
        }
    }
    result.extend(super::variations::cases());
    result
}
impl Case {
    pub fn write(&self, dir: &Path, index: usize) {
        let header = [W, H, FW, FH, SW, SH, u32::from(self.covered)];
        let mut bytes = bytemuck::cast_slice(&header).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(&self.params.values()));
        let poses: Vec<f32> = self
            .poses
            .unwrap_or_default()
            .iter()
            .flat_map(|p| {
                p.source_to_template
                    .iter()
                    .flatten()
                    .copied()
                    .chain([f32::from(p.valid)])
            })
            .collect();
        bytes.extend_from_slice(bytemuck::cast_slice(&poses));
        bytes.extend_from_slice(bytemuck::cast_slice(&self.pixels));
        bytes.extend_from_slice(bytemuck::cast_slice(&self.coordinates));
        bytes.extend_from_slice(&self.face);
        bytes.extend_from_slice(&self.semantics);
        std::fs::write(dir.join(format!("case-{index}.bin")), bytes).unwrap();
        std::fs::write(
            dir.join(format!("case-{index}.params.txt")),
            format!(
                "name={}\nparams={:#?}\nposes={:#?}\ncoverage={}\n",
                self.name, self.params, self.poses, self.covered
            ),
        )
        .unwrap();
    }
}
