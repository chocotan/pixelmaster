//! Color-picker solver. Calibration and the white-balance model belong to
//! the engine; the editor decides which temperature control is active.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemperatureScale {
    Kelvin,
    Relative,
}

/// Fit the user's discrete temperature and tint controls to a scene-linear RGB sample.
/// Solve in the same order as S5. Kelvin adaptation is applied in linear sRGB,
/// followed by the relative temperature/tint matrix in hue-preserving ProPhoto EI.
/// A single inverse chromaticity solve alone would count the tint correction twice.
pub fn pick_white_balance(
    rgb: [f32; 3],
    scale: TemperatureScale,
    wb_model_version: u8,
) -> Option<(f32, f32)> {
    use crate::native_wb_tables::native_wb_matrix;
    use crate::raw::{kelvin2xy, neutral_linear_srgb_to_kelvin_tint};
    use crate::wb_ohno::{
        adapt_linear_sample, neutral_linear_srgb_to_ohno_kelvin_tint, ohno_xy_for_shader,
    };
    use pm_gpu_engine::passes::s5_tone_local::white_balance_matrix_input;

    let absolute = scale == TemperatureScale::Kelvin;
    let ohno = wb_model_version >= 1;
    if rgb.iter().any(|v| !v.is_finite() || *v <= 1e-5) || rgb.iter().all(|v| *v > 0.96) {
        return None;
    }
    let (start, limits, scale) = if absolute {
        let (k, t) = if ohno {
            neutral_linear_srgb_to_ohno_kelvin_tint(rgb)?
        } else {
            let wb = neutral_linear_srgb_to_kelvin_tint(rgb)?;
            (wb.kelvin, wb.tint)
        };
        ((k, t), (2000., 12500.), 50.)
    } else {
        ((0., 0.), (-100., 100.), 1.)
    };
    let reference = if absolute {
        kelvin2xy(6500.)
    } else {
        ohno_xy_for_shader(5250., 0.)
    };
    let input = white_balance_matrix_input(rgb);
    let cost = |temp: f32, tint: f32| {
        let pp = if absolute || ohno {
            let k = if absolute {
                temp
            } else {
                1_000_000. / (1_000_000. / 5250. - 0.8 * temp)
            };
            let white = if ohno {
                ohno_xy_for_shader(k, tint)
            } else {
                kelvin2xy(k)
            };
            white_balance_matrix_input(adapt_linear_sample(rgb, white, reference))
        } else {
            input
        };
        let [a, b, c, d, e, f, g, h, i] = native_wb_matrix(if absolute { 0. } else { temp }, tint);
        let matrix = [[a, b, c], [d, e, f], [g, h, i]];
        let [r, g, b] = crate::color_math::mat3_mul_vec_f32(&matrix, pp);
        if g <= 1e-5 {
            return f32::INFINITY;
        }
        (r / g - 1.).powi(2) + (b / g - 1.).powi(2)
    };
    let mut best = (
        start.0.round().clamp(limits.0, limits.1),
        start.1.round().clamp(-100., 100.),
    );
    let mut error = cost(best.0, best.1);
    // Search discrete slider values directly, including diagonal moves for
    // coupled channels. Absolute temperature has a finer final step of 1 K.
    for step in [32.0_f32, 16., 8., 4., 2., 1., 0.25, 0.0625, 0.02] {
        let dk = (scale * step).round();
        if dk < 1. {
            break;
        }
        let dt = step.max(1.);
        for _ in 0..8 {
            let (t, m) = best;
            for x in [-dk, 0., dk] {
                for y in [-dt, 0., dt] {
                    let pair = (
                        (t + x).clamp(limits.0, limits.1),
                        (m + y).clamp(-100., 100.),
                    );
                    let candidate = cost(pair.0, pair.1);
                    if candidate < error {
                        error = candidate;
                        best = pair;
                    }
                }
            }
            if best == (t, m) {
                break;
            }
        }
    }
    error.is_finite().then_some(best)
}
