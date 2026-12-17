use pm_render_contract::{BayerMetadata, ElementType, MappingDescriptor, MappingRole};
#[derive(Clone)]
pub struct Case {
    pub name: String,
    pub descriptor: MappingDescriptor,
    pub metadata: BayerMetadata,
    pub roi: [u32; 4],
    pub raw: Vec<u16>,
    pub original: Vec<f32>,
    pub amount: f32,
    pub kind: u32,
}
pub fn base() -> BayerMetadata {
    BayerMetadata {
        cfa_channels: [[0, 1], [3, 2]],
        red_offset: [0, 0],
        black: 64,
        channel_black: [3, 5, 7, 9],
        black_pattern_width: 3,
        black_pattern_height: 2,
        black_pattern: vec![0, 2, 4, 1, 3, 5],
        white_level: 4095,
        daylight_wb: [2.1, 1.0, 1.6, 1.02],
        rgb_cam: [
            [0.8, 0.1, 0.03, 0.07],
            [0.03, 0.85, 0.03, 0.09],
            [0.02, 0.1, 0.81, 0.07],
        ],
        orientation: 0,
        crop: [0, 0, 34, 26],
    }
}
pub fn cases() -> Vec<Case> {
    (0..31)
        .map(|i| {
            let mut m = base();
            let rx = (i % 4) % 2;
            let ry = (i % 4) / 2;
            m.red_offset = [rx as u8, ry as u8];
            m.cfa_channels = std::array::from_fn(|y| {
                std::array::from_fn(|x| {
                    if x == rx && y == ry {
                        0
                    } else if x != rx && y != ry {
                        2
                    } else if x != rx {
                        1
                    } else {
                        3
                    }
                })
            });
            let (w, h) = if (8..12).contains(&i) {
                (1102, 1030)
            } else if i == 12 {
                (1922, 1086)
            } else if i == 23 {
                (1054, 1062)
            } else if i >= 24 {
                (1102, 1030)
            } else {
                (34, 26)
            };
            m.orientation = (i % 8) as u8;
            let (ow, oh) = if m.orientation & 4 != 0 {
                (h, w)
            } else {
                (w, h)
            };
            m.crop = [1, 2, ow - 2, oh - 4];
            let roi = if i == 23 {
                [0, 0, 1024, 1024]
            } else if w > 1000 {
                [m.crop[2] / 2 - 21, m.crop[3] / 2 - 17, 43, 35]
            } else {
                [1, 1, m.crop[2] - 3, m.crop[3] - 2]
            };
            if i >= 24 {
                m.black = 0;
                m.channel_black = [0; 4];
                m.white_level = 1000;
                m.black_pattern.fill(0);
            }
            if i == 13 {
                m.daylight_wb[3] = 0.0;
            }
            if i == 14 {
                m.black_pattern_width = 0;
                m.black_pattern_height = 0;
                m.black_pattern.clear();
            }
            if i == 15 {
                m.white_level = 65535;
                m.black = 1024;
            }
            if i == 16 {
                m.rgb_cam = [
                    [1.3, -0.3, 0.1, 0.2],
                    [-0.2, 1.4, -0.1, 0.1],
                    [0.1, -0.4, 1.6, -0.1],
                ];
            }
            let kind = match i {
                17 => 1,
                18 => 2,
                19 => 3,
                20 => 4,
                21 => 5,
                22 => 6,
                24..=30 => 7 + (i - 24) as u32,
                _ => 0,
            };
            let raw = (0..w * h)
                .map(|j| match kind {
                    1 => 64,
                    2 => m.white_level as u16,
                    3 => 80 + (j % 7) as u16,
                    7..=10 => 3,
                    11 => 2,
                    12 => 4,
                    13 => {
                        if (j / 2) % 2 == 0 {
                            1
                        } else {
                            5
                        }
                    }
                    _ => (100 + (j.wrapping_mul(1664525).wrapping_add(1013904223) % 4500)) as u16,
                })
                .collect();
            let original = (0..roi[2] * roi[3] * 4)
                .map(|j| {
                    if j % 4 == 3 {
                        if i % 3 == 0 {
                            (j % 13) as f32 / 13.0
                        } else {
                            1.0
                        }
                    } else {
                        ((j * 29 + 17) % 997) as f32 / 997.0 * if i >= 20 { 8.0 } else { 1.0 }
                    }
                })
                .collect();
            let amount = match i % 4 {
                0 => 0.0,
                1 => 1.0,
                2 => 0.37,
                _ => 0.73,
            };
            let descriptor =
                MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U16, w, h, 1, 71, 9)
                    .unwrap();
            Case {
                name: format!("case-{i:02}-cfa{rx}{ry}-flip{}-kind{kind}", m.orientation),
                descriptor,
                metadata: m,
                roi,
                raw,
                original,
                amount,
                kind,
            }
        })
        .collect()
}
/// Deterministic tensor fixture, not a model replacement. Both GPU and real AOT
/// consume these exact millionfold camera-RGB values for algorithm-level parity.
pub fn prediction(input: &[f32], kind: u32, index: usize) -> Vec<f32> {
    let mut out = vec![0.0; 3 * 1024 * 1024];
    for c in 0..3 {
        for y in 0..1024 {
            for x in 0..1024 {
                let q = (y / 2) * 512 + x / 2;
                let plain = match c {
                    0 => input[q],
                    1 => (input[262144 + q] + input[524288 + q]) * 0.5,
                    _ => input[786432 + q],
                };
                let gain = match kind {
                    4 | 7 | 8 | 9 | 10 | 11 | 12 | 13 => 800000.0,
                    5 => 1200000.0,
                    6 => -1000000.0,
                    _ => 1000000.0,
                };
                let perturb = if kind >= 7 {
                    0.0
                } else {
                    ((x * 13 + y * 7 + c * 3 + index * 17) % 101) as f32 / 100.0 - 0.5
                };
                out[c * 1048576 + y * 1024 + x] = (plain + perturb * 0.001) * gain;
            }
        }
    }
    out
}
