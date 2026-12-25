use crate::*;

pub fn cases() -> Vec<fixtures::Case> {
    let mut result = fixtures::cases();
    // The original 32 named algorithm/pose/mask cases, including the ten-LUT bank.
    result.truncate(32);
    for c in &mut result {
        for px in &mut c.pixels {
            for v in &mut px[..3] {
                *v = encode(v.clamp(0., 1.));
            }
        }
        if c.name == "hdr-combination" {
            c.name = "hdr-bounded-display-gamut".into();
        }
    }
    let template = result
        .iter()
        .find(|c| c.name == "all-active")
        .unwrap()
        .clone();
    for (name, red) in [
        ("gamut-boundaries", 0.),
        ("gamut-byte-rounding", 73.),
        ("alpha-full-f32", 0.),
        ("alpha-zero-f32", 73.),
        ("neutral-fractional-f32", 0.),
        ("hdr-display-near-black", 0.),
        ("hdr-display-highlight", 73.),
        ("source-fractional-mask", 0.),
    ] {
        let mut c = template.clone();
        c.name = name.into();
        c.params.eye_red = red;
        let values = [
            0.,
            f32::from_bits(0.04045f32.to_bits() - 1),
            0.04045,
            f32::from_bits(0.04045f32.to_bits() + 1),
            1. / 255.,
            127.5 / 255.,
            f32::from_bits(1f32.to_bits() - 1),
            1.,
        ];
        for (i, px) in c.pixels.iter_mut().enumerate() {
            for ch in 0..3 {
                px[ch] = if name == "hdr-display-near-black" {
                    ((i * 13 + ch * 7) % 1024) as f32 / 1048576.
                } else if name == "hdr-display-highlight" {
                    1. - ((i * 13 + ch * 7) % 1024) as f32 / 1048576.
                } else {
                    values[(i + ch * 3) % values.len()]
                };
            }
            px[3] = if name == "alpha-zero-f32" {
                0.
            } else {
                [0., 0.1234567, 0.5001234, 1.][i % 4]
            };
        }
        if name == "neutral-fractional-f32" {
            c.params = MakeupParams::default();
        }
        if name == "source-fractional-mask" {
            for xy in &mut c.coordinates {
                xy[0] = xy[0] * 1.17 - 0.083;
                xy[1] = xy[1] * 0.83 + 0.069;
            }
        }
        result.push(c);
    }
    assert_eq!(result.len(), 40);
    result
}
pub fn encode(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    }
}
