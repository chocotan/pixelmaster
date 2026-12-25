//! Isolated SDR hair development. The overlay boundary is display sRGB8;
//! scene-linear HDR export rejects active overlays before entering this pass.
use super::hair_color_catalog::HairLook;
use super::palettes::{rgb_to_luma_rec601, smoothstep};
use anyhow::{ensure, Result};
use pm_engine::{linear_to_srgb, render_params::grading_wheel, srgb_to_linear};

type Rgb = [f32; 3];

pub(super) struct CompiledHairLook {
    basic: [f32; 11],
    gains: Rgb,
    centers: [f32; 4],
    bands: [f32; 4],
    pivot: f32,
    width: f32,
    wheels: [Rgb; 4],
    sectors: [Rgb; 8],
    curves: [[f32; 256]; 4],
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

fn curve(points: &[[u8; 2]]) -> Result<[f32; 256]> {
    ensure!(
        points.len() != 1
            && points
                .windows(2)
                .all(|p| p[0][0] < p[1][0] && p[0][1] <= p[1][1]),
        "invalid hair point curve"
    );
    Ok(std::array::from_fn(|i| {
        let x = i as u8;
        let j = points.partition_point(|p| p[0] < x);
        let y = match (points.get(..j).and_then(|p| p.last()), points.get(j)) {
            (None, None) => x as f32,
            (Some(p), None) | (None, Some(p)) => p[1] as f32,
            (Some(&[a, lo]), Some(&[b, hi])) => {
                mix(lo as f32, hi as f32, (x - a) as f32 / (b - a) as f32)
            }
        };
        y / 255.
    }))
}

pub(super) fn compile(look: &HairLook) -> Result<CompiledHairLook> {
    let g = look.grade;
    let p = look.param;
    ensure!(
        0 < p[0] && p[0] < p[1] && p[1] < p[2] && p[2] < 100,
        "invalid hair band splits"
    );
    ensure!(
        look.basic
            .iter()
            .chain(&p[3..])
            .chain(look.hsl.iter().flatten())
            .chain(&g[..1])
            .all(|v| (-100..=100).contains(v)),
        "invalid signed hair adjustment"
    );
    ensure!(
        (0..=100).contains(&g[1])
            && g[2..].chunks_exact(3).all(|w| (0..=360).contains(&w[0])
                && (0..=100).contains(&w[1])
                && (-100..=100).contains(&w[2])),
        "invalid hair grade"
    );
    let percent = |x: i16| x as f32 / 100.;
    let basic = look.basic.map(percent);
    let exposure = (2. * basic[0]).exp2();
    let warm = basic[5] * 0.42;
    let tint = basic[6] * 0.25;
    let gains = [warm + tint, -tint, -warm + tint].map(|v| exposure * v.exp2());
    let [a, b, c, d, e, f, h] = p.map(percent);
    let [master, red, green, blue] = look.curves;
    // Authoring order starts with midtones; PM evaluates shadows first.
    let wheels = [5, 2, 8, 11].map(|i| grading_wheel([g[i], g[i + 1], g[i + 2]].map(f32::from)));
    Ok(CompiledHairLook {
        basic,
        gains,
        centers: [a, a + b, b + c, c + 1.].map(|v| v * 0.5),
        bands: [d, e, f, h],
        pivot: 0.5 - 0.25 * percent(g[0]),
        width: 0.15 + 0.5 * percent(g[1]),
        wheels,
        sectors: look.hsl.map(|s| s.map(percent)),
        curves: [curve(master)?, curve(red)?, curve(green)?, curve(blue)?],
    })
}

pub(super) fn prepare_basic(look: &CompiledHairLook, source: Rgb, detail: f32) -> Rgb {
    let [_, contrast, highlights, shadows, saturation, _, _, whites, blacks, clarity, vibrance] =
        look.basic;
    let rgb: Rgb =
        std::array::from_fn(|i| linear_to_srgb(srgb_to_linear(source[i]) * look.gains[i]).min(1.));
    let [r, g, b] = rgb;
    let y = rgb_to_luma_rec601(r, g, b);
    let chroma = r.max(g).max(b) - r.min(g).min(b);
    let tone = contrast * (2. * y - 1.)
        + shadows * (1. - smoothstep(0., 0.58, y))
        + highlights * smoothstep(0.42, 1., y)
        + blacks * (1. - smoothstep(0., 0.23, y))
        + whites * smoothstep(0.77, 1., y);
    let relief = clarity * detail.clamp(-0.12, 0.12) * 4. * y * (1. - y);
    let color = (1. + saturation) * (1. + vibrance * (1. - chroma));
    rgb.map(|x| (y + (x - y) * color + y * (1. - y) * tone + relief).clamp(0., 1.))
}

fn lookup(lut: &[f32; 256], x: f32) -> f32 {
    let t = x * 255.;
    let i = t as usize;
    mix(lut[i], lut[(i + 1).min(255)], t - i as f32)
}

fn band(look: &CompiledHairLook, x: f32) -> f32 {
    let centers = look.centers;
    let i = centers.partition_point(|&c| c < x);
    let adj = match i {
        0 => look.bands[0],
        4 => look.bands[3],
        _ => mix(
            look.bands[i - 1],
            look.bands[i],
            (x - centers[i - 1]) / (centers[i] - centers[i - 1]),
        ),
    };
    (x + x * (1. - x) * adj).clamp(0., 1.)
}

// Standard D65 sRGB <-> Oklab. Grade offsets are PM (a,b,L) wheels.
fn grade(look: &CompiledHairLook, rgb: Rgb) -> Rgb {
    let [r, g, b] = rgb.map(srgb_to_linear);
    let l = (0.41222146 * r + 0.53633255 * g + 0.051445995 * b).cbrt();
    let m = (0.2119035 * r + 0.6806995 * g + 0.10739696 * b).cbrt();
    let s = (0.08830246 * r + 0.28171885 * g + 0.6299787 * b).cbrt();
    let mut light = 0.21045426 * l + 0.7936178 * m - 0.004072047 * s;
    let mut a = 1.9779985 * l - 2.4285922 * m + 0.4505937 * s;
    let mut b = 0.025904037 * l + 0.78277177 * m - 0.80867577 * s;
    let t = (light - look.pivot) / look.width;
    let shadow = 1. - smoothstep(-1., 0.25, t);
    let high = smoothstep(-0.25, 1., t);
    for ([da, db, dl], w) in
        look.wheels
            .into_iter()
            .zip([shadow, (1. - shadow - high).max(0.), high, 1.])
    {
        a += w * da;
        b += w * db;
        light += w * dl;
    }
    let l = (light + 0.39633778 * a + 0.21580376 * b).powi(3);
    let m = (light - 0.105561346 * a - 0.06385417 * b).powi(3);
    let s = (light - 0.08948418 * a - 1.2914855 * b).powi(3);
    [
        4.0767417 * l - 3.3077116 * m + 0.23096994 * s,
        -1.268438 * l + 2.6097574 * m - 0.3413194 * s,
        -0.0041960863 * l - 0.7034186 * m + 1.7076147 * s,
    ]
    .map(|v| linear_to_srgb(v).min(1.))
}

fn hsl(look: &CompiledHairLook, rgb: Rgb) -> Rgb {
    let [r, g, b] = rgb;
    let hi = r.max(g).max(b);
    let lo = r.min(g).min(b);
    let c = hi - lo;
    if c < 1e-6 {
        return rgb;
    }
    let hue = if hi == r {
        (g - b) / c
    } else if hi == g {
        2. + (b - r) / c
    } else {
        4. + (r - g) / c
    };
    let hue = hue.rem_euclid(6.) * 60.;
    const CENTERS: [f32; 9] = [0., 30., 60., 120., 180., 240., 280., 320., 360.];
    let i = CENTERS.partition_point(|&v| v <= hue).min(8) - 1;
    let t = (hue - CENTERS[i]) / (CENTERS[i + 1] - CENTERS[i]);
    let [dh, ds, dl]: Rgb =
        std::array::from_fn(|k| mix(look.sectors[i][k], look.sectors[(i + 1) % 8][k], t));
    let light = (hi + lo) * 0.5;
    let sat = (c / (1. - (2. * light - 1.).abs()).max(1e-6) * (1. + ds)).clamp(0., 1.);
    let light = light + dl * light * (1. - light) * smoothstep(0., 0.12, c);
    let h = (hue + 30. * dh) / 30.;
    [0., 8., 4.].map(|offset| {
        let k = (h + offset).rem_euclid(12.);
        light - sat * light.min(1. - light) * (k - 3.).min(9. - k).clamp(-1., 1.)
    })
}

pub(super) fn apply_local(look: &CompiledHairLook, original: Rgb, basic: Rgb, coverage: u8) -> Rgb {
    if coverage == 0 {
        return original;
    }
    let rgb = std::array::from_fn(|i| {
        let master = lookup(&look.curves[0], band(look, basic[i]));
        lookup(&look.curves[i + 1], master)
    });
    let adjusted = hsl(look, grade(look, rgb));
    std::array::from_fn(|i| mix(original[i], adjusted[i], coverage as f32 / 255.))
}
