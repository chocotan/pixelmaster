use super::*;

pub(super) fn perceptual(v: V, p: &ColorParams) -> V {
    let labs = lab(v);
    let mut l = labs[0];
    let mut c = (labs[1] * labs[1] + labs[2] * labs[2]).sqrt();
    let mut h = labs[2].atan2(labs[1]);
    let bw = p.grade_control[3] > 0.5;
    if !bw {
        for point in &p.points[..p.config[1] as usize] {
            let widths = point.widths.map(|x| x.max(1e-6));
            let fade = |w: f32, d: f32| 1. - smooth((d - w * 0.5) / (w * 0.5).max(1e-6));
            let [sl, sc, sh, variance] = point.sample;
            let hw = if sc < 0.02 {
                1.
            } else {
                fade(widths[0], angle(h - sh).abs()) * smooth((c - 0.005) / 0.02)
            };
            let w = hw * fade(widths[1], (c - sc).abs()) * fade(widths[2], (l - sl).abs());
            h += w * (variance * angle(h - sh) + point.adjustment[0]);
            c = ((c + w * variance * (c - sc)) * (1. + w * point.adjustment[1])).max(0.);
            l += w * (variance * (l - sl) + point.adjustment[2]);
        }
    }
    if p.finish[3] > 0.5 {
        c *= 0.88;
    }
    if bw {
        let hues = [
            0.5101099610,
            0.9210542440,
            1.916153312,
            2.487289429,
            -2.883094788,
            -1.678377032,
            -1.155968547,
            -0.2840927839,
        ];
        let mut value = 0.;
        for i in (0..8).rev() {
            let next = (i + 1) % 8;
            let mut span = angle(hues[next] - hues[i]);
            if span < 0. {
                span += std::f32::consts::TAU;
            }
            let mut dist = angle(h - hues[i]);
            if dist < 0. {
                dist += std::f32::consts::TAU;
            }
            if dist <= span {
                let blend = 0.5 - 0.5 * ((dist / span).clamp(0., 1.) * std::f32::consts::PI).cos();
                value = mix(p.bw_mix[i / 4][i % 4], p.bw_mix[next / 4][next % 4], blend);
            }
        }
        l = (l + value * (c / 0.2).min(1.) * 0.25).max(0.);
        c = 0.;
    }
    let mut result = [l, c * h.cos(), c * h.sin()];
    if p.grade_control[0] > 0.5 {
        let m = 0.5 - p.grade_control[2].clamp(-1., 1.) * 0.25;
        let width = 0.15 + p.grade_control[1].clamp(0., 1.) * 0.5;
        let ws = 1. - smooth((l - (m - width)) / (width * 1.25));
        let wh = smooth((l - (m - width * 0.25)) / (width * 1.25));
        let weights = [ws, (1. - ws - wh).max(0.), wh, 1.];
        for (i, w) in weights.into_iter().enumerate() {
            result[0] += p.grading[i][2] * w;
            result[1] += p.grading[i][0] * w;
            result[2] += p.grading[i][1] * w;
        }
    }
    rgb(result)
}
pub(super) fn vignette(v: V, xy: [f32; 2], p: &ColorParams, luts: &[f32]) -> V {
    let amount = (p.vignette[0] / 100.).clamp(-1., 1.);
    if amount.abs() <= 1e-4 {
        return v;
    }
    let mid = (p.vignette[1] / 100.).clamp(0., 1.);
    let feather = p.vignette[2].clamp(0., 1.);
    let round = p.vignette[3].clamp(-1., 1.);
    let [w, h, _, _] = p.canvas;
    let uv = [
        (xy[0] / w).clamp(0., 1.) * 2. - 1.,
        (xy[1] / h).clamp(0., 1.) * 2. - 1.,
    ];
    let landscape = w >= h;
    let aspect = (w / h).max(h / w);
    let k = aspect.powf(-2. * round);
    let coef = if landscape {
        [1. / (1. + k), k / (1. + k)]
    } else {
        [k / (1. + k), 1. / (1. + k)]
    };
    let dpos = uv[0] * uv[0] * coef[0] + uv[1] * uv[1] * coef[1];
    let il = (0.5 - (0.5 + 0.45 * round) * aspect).max(0.);
    let ish = -0.45 * round;
    let inset = if landscape { [ish, il] } else { [il, ish] };
    let f: [f32; 2] = std::array::from_fn(|i| {
        (uv[i].abs() * 0.5 - inset[i]).max(0.) / (0.5 - inset[i]).max(1e-6)
    });
    let d2 = if round >= 0. {
        dpos
    } else {
        0.5 * (f[0] * f[0] + f[1] * f[1])
    }
    .clamp(0., 1.);
    let v15 = (mid * 0.25 + 0.75) * (2. * mid - 1.) * 0.25989318568658965 + std::f32::consts::FRAC_1_SQRT_2;
    let tau = (1. - v15 * v15) / (v15 * v15).max(1e-9);
    let vf = 1.5 * feather / (0.5 * feather + 1.);
    let alpha = (1. - vf) / 8. + vf;
    let power = 1. / (alpha * alpha);
    let dw = tau * d2 / ((tau - 1.) * d2 + 1.).max(1e-9);
    let t = 2. * dw - 1.;
    let raw = if t <= -0.9999 {
        0.
    } else if t <= 0. {
        (1. + t).max(1e-9).powf(power) * 0.5
    } else if t < 1. {
        1. - (1. - t).max(1e-9).powf(power) * 0.5
    } else {
        1.
    };
    let pos = 1. - 0.62 * decode(amount.max(0.)) * decode(raw);
    let neg = 1. - (1. - decode((1. - raw).max(0.))) * (1. - decode((amount + 1.).max(0.)));
    let gain = if amount >= 0. { pos } else { neg };
    if p.vignette_extra[1] > 1.5 {
        return map(v, |x| {
            let s = encode(x);
            decode(
                if amount < 0. {
                    s * gain
                } else {
                    s + (1. - s) * (1. - gain)
                }
                .clamp(0., 1.),
            )
        });
    }
    let pp = clamp(mat(
        clamp(v),
        [
            [0.529360, 0.330103, 0.140661],
            [0.098388, 0.873463, 0.028098],
            [0.016851, 0.117711, 0.865681],
        ],
    ));
    let sc = map(pp, |x| lookup(&luts[..257], x));
    let th = ((sc[0].max(sc[1]).max(sc[2]) - 0.18) / 0.82).clamp(0., 1.);
    let ng = gain + p.vignette_extra[0].clamp(0., 1.) * th * (1. - gain);
    let os = clamp(map(sc, |x| {
        if amount < 0. {
            x * ng
        } else {
            1. - (1. - x) * gain
        }
    }));
    let op = map(os, |x| lookup(&luts[257..], x));
    map(
        mat(
            op,
            [
                [2.034030, -0.727352, -0.306893],
                [-0.228844, 1.231730, -0.002795],
                [-0.008475, -0.153327, 1.161514],
            ],
        ),
        |x| x.max(0.),
    )
}
