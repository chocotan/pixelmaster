//! Scalar CPU oracle transcribed from tone_color.cpp and graph/composition.h.
//! It intentionally does not call shader helpers or use an approximate HSL model.
use pm_gpu_engine::uniforms::color::{parametric_lut, ColorParams, ColorSidecars};
type V = [f32; 3];
fn map(v: V, f: impl Fn(f32) -> f32) -> V {
    v.map(f)
}
fn zip(a: V, b: V, f: impl Fn(f32, f32) -> f32) -> V {
    std::array::from_fn(|i| f(a[i], b[i]))
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn mat(v: V, m: [V; 3]) -> V {
    m.map(|row| dot(v, row))
}
fn clamp(v: V) -> V {
    map(v, |x| x.clamp(0., 1.))
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn smooth(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn wrap(x: f32) -> f32 {
    x - x.floor()
}
fn angle(x: f32) -> f32 {
    x - ((x + std::f32::consts::PI) / std::f32::consts::TAU).floor() * std::f32::consts::TAU
}
fn decode(x: f32) -> f32 {
    let x = x.clamp(0., 1.);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn encode(x: f32) -> f32 {
    let x = x.max(0.);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    }
}
fn lookup(table: &[f32], x: f32) -> f32 {
    let pos = x.clamp(0., 1.) * (table.len() - 1) as f32;
    let lo = (pos.floor() as usize).min(table.len() - 2);
    mix(table[lo], table[lo + 1], pos - lo as f32)
}
fn tables() -> Vec<f32> {
    include_bytes!("../../assets/native-ei-ek.f32le")
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}
fn preserve(v: V, table: &[f32]) -> V {
    let hi = v.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let lo = v.into_iter().fold(f32::INFINITY, f32::min);
    let nh = lookup(table, hi);
    let nl = lookup(table, lo);
    clamp(map(v, |x| {
        if hi - lo > 1e-6 {
            nl + (x - lo) * (nh - nl) / (hi - lo)
        } else {
            nh
        }
    }))
}
fn hsv(v: V) -> [f32; 4] {
    let hi = v[0].max(v[1]).max(v[2]);
    let lo = v[0].min(v[1]).min(v[2]);
    let d = hi - lo;
    let h = if d <= 1e-6 {
        0.
    } else if hi == v[0] {
        (v[1] - v[2]) / d
    } else if hi == v[1] {
        2. + (v[2] - v[0]) / d
    } else {
        4. + (v[0] - v[1]) / d
    };
    [wrap(h / 6.), if hi > 1e-6 { d / hi } else { 0. }, lo, hi]
}
fn vibrance(v: V, slider: f32) -> V {
    if slider.abs() <= 1e-4 {
        return v;
    }
    let [h, s, mn, mx] = hsv(v);
    let vv = (slider / 100.).clamp(-1., 1.);
    let t = (mx * 16.).clamp(0., 1.);
    let gs = t * (2. - t);
    let mid = s * (1. - s);
    let wm = mid * (2. - mid);
    let skinh = wrap(h + 1. / 6.) * 6.;
    let skin = skinh.min(1. - 4. * (skinh - 1.5)).clamp(0., 1.);
    let guard = (1. - s * s) * skin;
    let vs = vv * (1. - guard + guard * vv);
    let mxp = mx * (1. + (1. - mx) * (0.25 * wm * gs * vs));
    let boost = (0.8333333 - 0.404762 * guard) * gs * vs;
    let mnp = mxp * (1. - s / (1. - (1. - mn) * boost * (1. - s)).max(1e-4));
    let mxn = mx * (1. + (1. - mx) * (wm * gs * vv));
    let neg = (1. + 0.25 * vv) * s * (1. + vv - vv * s * 0.5 * (s + 1.) * gs);
    let mnn = mxn * (1. - neg);
    let low = if vv > 0. { mnp } else { mnn }.clamp(0., 1.);
    let high = if vv > 0. { mxp } else { mxn }.clamp(0., 1.);
    clamp(map(v, |x| {
        if mx - mn > 1e-6 {
            low + (x - mn) * (high - low) / (mx - mn)
        } else {
            x
        }
    }))
}
fn hsl(v: V, p: &ColorParams) -> V {
    let [h, _, mn, mx] = hsv(v);
    let c = mx - mn;
    if c <= 1e-6 {
        return v;
    }
    let centers = [0., 30., 55., 95., 160., 230., 275., 330.];
    let left = [30., 30., 25., 40., 65., 70., 45., 55.];
    let right = [30., 25., 40., 65., 70., 45., 55., 30.];
    let neg = [30., 30., 30., 36., 58.5, 63., 40.5, 49.5];
    let pos = [30., 30., 36., 58.5, 63., 40.5, 49.5, 30.];
    let mut delta = [0.; 3];
    for i in 0..8 {
        let raw = h - centers[i] / 360.;
        let deg = (raw - raw.round()) * 360.;
        let w = (1. - deg.abs() / if deg < 0. { left[i] } else { right[i] }).max(0.);
        let a: V = std::array::from_fn(|c| p.hsl[i][c].clamp(-100., 100.) / 100.);
        delta[0] += w * a[0] * if a[0] < 0. { neg[i] } else { pos[i] };
        delta[1] += w * a[1];
        delta[2] += w * a[2];
    }
    let c2 = c * (2. - c);
    let c4 = c2 * (2. - c2);
    let c8 = c4 * (2. - c4);
    let le = delta[2] * c8;
    let lift = |x: f32| x * (1. + le * (1. - x));
    let lo = if le.abs() > 1e-6 {
        lift(lift(mn)).clamp(0., 1.)
    } else {
        mn
    };
    let hi = if le.abs() > 1e-6 {
        lift(lift(mx)).clamp(0., 1.)
    } else {
        mx
    };
    let ch = hi - lo;
    let sat = if hi > 1e-6 { ch / hi } else { 0. };
    let t = (hi * 16.).clamp(0., 1.);
    let sk = 0.8333333 * delta[1] * t * (2. - t) * (1. - sat);
    let den = (1. - (1. - lo) * sk).max(1e-4);
    let mid = 0.5 * (lo + hi);
    let outlo = if delta[1] > 0. {
        hi - ch / den
    } else {
        lo - (mid - lo) * delta[1]
    }
    .clamp(0., 1.);
    let outhi = if delta[1] > 0. {
        hi
    } else {
        hi + (hi - mid) * delta[1]
    }
    .clamp(0., 1.);
    let h6 = wrap(h + delta[0] / 360.) * 6.;
    [5., 3., 1.].map(|off| {
        let k = wrap((h6 + off) / 6.) * 6.;
        (outlo + (outhi - outlo) * (1. - k.min(4. - k).clamp(0., 1.))).clamp(0., 1.)
    })
}
fn native(v: V, p: &ColorParams, luts: &[f32]) -> V {
    let hsl_enabled = p.hsl.iter().any(|a| a[..3].iter().any(|x| *x != 0.));
    if p.controls[0].abs() <= 1e-4 && p.controls[1].abs() <= 1e-4 && !hsl_enabled {
        return v;
    }
    let lin = map(v, decode);
    let pp = clamp(mat(
        lin,
        [
            [0.52925831, 0.33015621, 0.14058548],
            [0.098386407, 0.87345207, 0.028161526],
            [0.016864598, 0.11764175, 0.86549366],
        ],
    ));
    let mut pp = vibrance(preserve(pp, &luts[..257]), p.controls[1]);
    if hsl_enabled {
        pp = hsl(pp, p);
    }
    if p.controls[0].abs() > 1e-4 {
        let y = pp[0] * 0.28808594 + pp[1] * 0.71191406;
        let scale = 1. + (p.controls[0] / 100.).clamp(-1., 1.);
        pp = clamp(map(pp, |x| y + (x - y) * scale));
    }
    let pp = preserve(pp, &luts[257..]);
    map(
        clamp(mat(
            pp,
            [
                [2.03448720, -0.72769541, -0.30679179],
                [-0.22889137, 1.23179183, -0.00290047],
                [-0.00853112, -0.15325110, 1.16178221],
            ],
        )),
        encode,
    )
}
fn calibration(v: V, p: &ColorParams) -> V {
    let cs: V = std::array::from_fn(|i| (p.calibration_sat[i] / 100.).clamp(-1., 1.));
    if cs.iter().all(|x| x.abs() <= 1e-4) {
        return v;
    }
    let mx = v[0].max(v[1]).max(v[2]);
    let mn = v[0].min(v[1]).min(v[2]);
    let d = mx - mn;
    let sat = d / (mx + 1e-10);
    let h = if d <= 1e-10 {
        0.
    } else if mx == v[0] {
        wrap((v[1] - v[2]) / (6. * d + 1e-10))
    } else if mx == v[1] {
        (v[2] - v[0]) / (6. * d + 1e-10) + 1. / 3.
    } else {
        (v[0] - v[1]) / (6. * d + 1e-10) + 2. / 3.
    }
    .abs();
    let r2 = map(cs, |x| x * if x < 0. { 0.8 } else { 1. });
    let sum = r2.iter().sum::<f32>();
    let r1 = ((sum + 1.6) * (-2.5)).clamp(0., 1.);
    let ry = ((sum + 2.) * 2.5).clamp(0., 1.);
    let adj = map(r2, |x| (-x - 1.) * r1 + x);
    let eff = if sum < -1.6 {
        (sat - 1.) * ry + 1.
    } else {
        sat
    };
    let tr = (h * 6.06061).min(1.);
    let r6 = clamp([
        (h - 0.839) * 6.21118,
        (h - 0.333) * (-5.95238),
        (h - 0.165) * 5.95238,
    ]);
    let rw = ((h - 0.165) * (-6.06061)).max(0.);
    let r4 = [
        (h - 0.498) * (-6.06061),
        (h - 0.333) * 6.06061,
        (h - 0.498) * 5.78035,
        (h - 0.839) * (-5.95238),
    ]
    .map(|x| x.clamp(0., 1.));
    let r3 = clamp([
        (h - 0.671) * (-5.78035),
        (h - 0.671) * 5.95238,
        (h - 1.) * (-6.21118),
    ]);
    let ar = r6[0] + rw;
    let am = r3[1] * r3[2];
    let ary = tr * r6[1];
    let ayg = r4[0] * r6[2];
    let agc = r4[1] * r3[0];
    let acb = r4[3] * r4[2];
    let r7 = [ary + am + ar, ary + ayg + agc, acb + agc + am];
    let m = zip(r7, [0.52, 0.10, 0.38], |x, y| (1. - x) * y + x);
    let lum = map(
        [
            ar * 0.543 + ary * 0.349 + am * 0.38,
            ayg * 0.642 + ary * 0.349 + agc * 0.321,
            acb * 0.55 + agc * 0.321 + am * 0.38,
        ],
        |x| x + (1. - sat) * 0.165,
    );
    let y = dot(v, lum);
    let k = zip(adj, m, |a, b| a * eff * b);
    clamp(map(v, |x| {
        let v1 = x - k[0] * (y - x);
        let v2 = v1 - k[1] * (y - v1);
        v2 - k[2] * (y - v2)
    }))
}
fn lab(v: V) -> V {
    let c = map(
        mat(
            v,
            [
                [0.4121764600, 0.5362739563, 0.05144037306],
                [0.2119092047, 0.6807178855, 0.1073998436],
                [0.08834481239, 0.2818539739, 0.6302809119],
            ],
        ),
        |x| x.signum() * x.abs().powf(1. / 3.),
    );
    mat(
        c,
        [
            [0.2104542553, 0.7936177850, -0.004072046839],
            [1.977998495, -2.428592205, 0.4505937099],
            [0.02590403706, 0.7827717662, -0.8086757660],
        ],
    )
}
fn rgb(v: V) -> V {
    let c = map(
        mat(
            v,
            [
                [1., 0.3963377774, 0.2158037573],
                [1., -0.1055613458, -0.06385417283],
                [1., -0.08948418498, -1.291485548],
            ],
        ),
        |x| x * x * x,
    );
    mat(
        c,
        [
            [4.077186584, -3.307622433, 0.2308591902],
            [-1.268576503, 2.609687090, -0.3411557376],
            [-0.004196542781, -0.7033996582, 1.706796050],
        ],
    )
}
#[path = "reference/perceptual.rs"]
mod perceptual;
use perceptual::{perceptual, vignette};
fn hash(x: i32, y: i32) -> f32 {
    let mut h =
        (x as u32).wrapping_mul(0x9e3779b1) ^ (y as u32).wrapping_mul(0x85ebca77) ^ 0x68bc21eb;
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
    h ^= h >> 16;
    (h & 0xffffff) as f32 / 16777215.
}
fn grain(xy: [f32; 2], lum: f32, p: &ColorParams) -> f32 {
    let amount = (p.finish[0] / 100.).clamp(0., 1.);
    if amount <= 1e-6 {
        return 0.;
    }
    let cell = 0.65 + p.finish[1].clamp(0.2, 4.) * 0.75;
    let rough = p.finish[2].clamp(0., 1.);
    let pixel = xy.map(f32::floor);
    let coord = pixel.map(|x| x / cell);
    let base = coord.map(|x| x.floor() as i32);
    let f = coord.map(|x| smooth(x - x.floor()));
    let [x, y] = base;
    let coarse = mix(
        mix(hash(x, y), hash(x + 1, y), f[0]),
        mix(hash(x, y + 1), hash(x + 1, y + 1), f[0]),
        f[1],
    ) - 0.5;
    let fine = hash(pixel[0] as i32 + 17, pixel[1] as i32 + 31) - 0.5;
    let noise = mix(coarse, coarse * 0.60 + fine * 0.65, rough) * (0.85 + rough * 0.30);
    let l = lum.clamp(0., 1.);
    noise * amount * 0.42 * (0.25 + 2.1 * l * (1. - l) - 0.35 * l).max(0.08)
}
fn guide_sample(guide: &[[f32; 4]], size: [u32; 2], xy: [f32; 2]) -> f32 {
    let pixel = |x: i32, y: i32| {
        guide[y.clamp(0, size[1] as i32 - 1) as usize * size[0] as usize
            + x.clamp(0, size[0] as i32 - 1) as usize][1]
    };
    let [x, y] = xy.map(|v| v.floor() as i32);
    let t = xy.map(|v| v - v.floor());
    let g = mix(
        mix(pixel(x, y), pixel(x + 1, y), t[0]),
        mix(pixel(x, y + 1), pixel(x + 1, y + 1), t[0]),
        t[1],
    );
    g.clamp(0., 1.).sqrt()
}
pub fn render(
    input: &[[f32; 4]],
    size: [u32; 2],
    guide: &[[f32; 4]],
    guide_size: [u32; 2],
    coordinates: Option<&[[f32; 4]]>,
    p: &ColorParams,
    side: &ColorSidecars,
) -> Vec<u8> {
    let luts = tables();
    let parametric = parametric_lut(p);
    let curve = |v: f32, c: usize| {
        let pos = v.clamp(0., 1.) * (side.curves.len() - 1) as f32;
        let base = pos.floor() as usize;
        mix(
            side.curves[base][c],
            side.curves[(base + 1).min(side.curves.len() - 1)][c],
            pos - pos.floor(),
        )
    };
    let mut result = Vec::with_capacity(input.len() * 4);
    for (index, src) in input.iter().enumerate() {
        let xy = [
            (index as u32 % size[0]) as f32,
            (index as u32 / size[0]) as f32,
        ];
        let global = [xy[0] + p.canvas[2] + 0.5, xy[1] + p.canvas[3] + 0.5];
        let mut color = calibration(
            native(clamp(map([src[0], src[1], src[2]], encode)), p, &luts),
            p,
        );
        let active = p.finish[3] > 0.5
            || p.grade_control[3] > 0.5
            || p.grade_control[0] > 0.5
            || p.config[1] > 0;
        if active || p.vignette[0] != 0. {
            let mut lin = map(color, decode);
            if active {
                lin = perceptual(lin, p);
            }
            color = clamp(map(vignette(lin, global, p, &luts), encode));
        } else {
            let hi = color[0].max(color[1]).max(color[2]);
            let lo = color[0].min(color[1]).min(color[2]);
            if hi - lo <= 1e-6 {
                color = [(hi + lo) * 0.5; 3];
            }
        }
        if p.config[0] != 0 {
            for c in 0..3 {
                let v = if p.parametric != [0.; 4] {
                    lookup(&parametric, color[c])
                } else {
                    color[c]
                };
                color[c] = curve(curve(v, 0), c + 1).clamp(0., 1.);
            }
        }
        let fade = (p.controls[2] / 100.).clamp(0., 1.);
        if fade > 0.001 {
            color = map(color, |v| {
                mix(v, ((-0.87 * v + 1.515) * v) * v + 0.24, fade)
            });
        }
        let glow = (p.controls[3] / 100.).clamp(0., 1.);
        if glow > 0.001 {
            let gxy = if let Some(coords) = coordinates {
                std::array::from_fn(|axis| {
                    let value = coords[index][axis];
                    if p.guide_options[1] > 0.5 {
                        value * guide_size[axis] as f32 - 0.5
                    } else {
                        value
                    }
                })
            } else {
                std::array::from_fn(|c| {
                    let scale = if p.guide_transform[0] == 0. && p.guide_transform[1] == 0. {
                        guide_size[c] as f32 / size[c] as f32
                    } else {
                        p.guide_transform[c]
                    };
                    (xy[c] + 0.5) * scale + p.guide_transform[c + 2] - 0.5
                })
            };
            let tap = |off: [f32; 2]| {
                let g = guide_sample(guide, guide_size, [gxy[0] + off[0], gxy[1] + off[1]]);
                smooth((g - 0.35) / 0.55) * g
            };
            let bloom = (tap([0., 0.]) * 4.
                + tap([-4., -4.])
                + tap([4., -4.])
                + tap([-4., 4.])
                + tap([4., 4.]))
                * 0.125;
            let local = smooth((guide_sample(guide, guide_size, gxy) - 0.30) / 0.55);
            color = map(color, |c| {
                let v = ((bloom * 0.72 + c * local * 0.35) * glow).clamp(0., 1.);
                (c + v - c * v).clamp(0., 1.)
            });
        }
        let offset = grain(global, dot(color, [0.2126, 0.7152, 0.0722]), p);
        result.extend(color.map(|x| ((x + offset).clamp(0., 1.) * 255. + 0.5).floor() as u8));
        result.push((src[3].clamp(0., 1.) * 255. + 0.5).floor() as u8);
    }
    result
}
