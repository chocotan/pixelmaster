//! SourceBuild -> SourceAnalysis -> ToneStatistics, without materializing a source copy.
use anyhow::{ensure, Result};
use half::f16;
use pm_render_contract::{RenderExtent, SourceEncoding};

/// Computes Halide's {low, median, high} scene EVs from packed LE RGBA f16.
/// At most min(W,64)*min(H,64) source pixels are decoded. RAW is already linear;
/// gamma rasters are linearized after SourceBuild's finite/negative cleanup.
/// Alpha does not contribute. Values outside the f16 domain are zeroed again at
/// SourceAnalysis, including very bright gamma values after linearization.
pub fn source_tone_statistics(
    width: u32,
    height: u32,
    pixels_f16: &[u8],
    encoding: SourceEncoding,
) -> Result<[f32; 3]> {
    RenderExtent::source(width, height)?;
    ensure!(
        pixels_f16.len() as u64 == u64::from(width) * u64::from(height) * 8,
        "tone statistics require exactly width * height * 8 RGBA f16 bytes"
    );
    let (proxy_width, proxy_height) = (width.min(64), height.min(64));
    let mut histogram = [0u32; 256];
    for py in 0..proxy_height {
        let y = (((py as f32 + 0.5) * height as f32 / proxy_height as f32) as u32).min(height - 1);
        for px in 0..proxy_width {
            let x = (((px as f32 + 0.5) * width as f32 / proxy_width as f32) as u32).min(width - 1);
            let offset = (y as usize * width as usize + x as usize) * 8;
            let rgb: [f32; 3] = std::array::from_fn(|c| {
                let i = offset + c * 2;
                let value = finite(f16::from_le_bytes([pixels_f16[i], pixels_f16[i + 1]]).to_f32())
                    .max(0.0);
                let linear = if encoding == SourceEncoding::GammaSrgb {
                    if value <= 0.04045 {
                        value / 12.92
                    } else {
                        ((value + 0.055) / 1.055).powf(2.4)
                    }
                } else {
                    value
                };
                finite(linear)
            });
            let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
            let ev = finite(luma).max(1.0 / 65536.0).ln() * std::f32::consts::LOG2_E;
            let bucket = (((ev.clamp(-16.0, 8.0) + 16.0) / 24.0 * 255.0) as usize).min(255);
            histogram[bucket] += 1;
        }
    }
    Ok(histogram_statistics(&histogram, proxy_width * proxy_height))
}

pub(crate) fn source_tone_statistics_reader(
    width:u32, height:u32, mut pixel:impl FnMut(u32,u32)->Result<[f32;4]>,
) -> Result<[f32;3]> {
    RenderExtent::source(width,height)?;
    let (pw,ph)=(width.min(64),height.min(64));
    let mut histogram=[0;256];
    for py in 0..ph {
        let y=(((py as f32+0.5)*height as f32/ph as f32)as u32).min(height-1);
        for px in 0..pw {
            let x=(((px as f32+0.5)*width as f32/pw as f32)as u32).min(width-1);
            let p=pixel(x,y)?;
            let luma=finite(p[0]).max(0.)*0.2126+finite(p[1]).max(0.)*0.7152+finite(p[2]).max(0.)*0.0722;
            let ev=finite(luma).max(1./65536.).ln()*std::f32::consts::LOG2_E;
            histogram[(((ev.clamp(-16.,8.)+16.)/24.*255.)as usize).min(255)]+=1;
        }
    }
    Ok(histogram_statistics(&histogram,pw*ph))
}

fn finite(v: f32) -> f32 {
    if v.is_finite() && v.abs() <= 65504.0 {
        v
    } else {
        0.0
    }
}

fn histogram_statistics(histogram: &[u32; 256], total: u32) -> [f32; 3] {
    let mut cumulative = [0u32; 256];
    let mut count = 0;
    for (prefix, &bin) in cumulative.iter_mut().zip(histogram) {
        count += bin;
        *prefix = count;
    }
    [0.02f32, 0.50, 0.98].map(|fraction| {
        let target = ((total as f32 * fraction).ceil() as u32).max(1);
        let mut selected = 0;
        let mut best = u32::MAX;
        for (bin, &count) in cumulative.iter().enumerate() {
            // Preserve argmin's first-index tie break and its asymmetric penalty.
            let penalty = if count >= target {
                count - target
            } else {
                total + target - count
            };
            if penalty < best {
                best = penalty;
                selected = bin;
            }
        }
        // Halide folds /255 then *24 into this f32 reciprocal product.
        // Keep its rounding: the top bin reconstructs to 8.000002, not 8.0.
        -16.0 + selected as f32 * ((1.0f32 / 255.0) * 24.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(values: &[[f32; 4]]) -> Vec<u8> {
        values
            .iter()
            .flatten()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect()
    }

    #[test]
    fn validates_dimensions_length_and_source_cleanup() {
        assert!(source_tone_statistics(0, 1, &[], SourceEncoding::LinearSrgb).is_err());
        assert!(source_tone_statistics(1, 1, &[0; 7], SourceEncoding::LinearSrgb).is_err());
        let bad = image(&[[f32::NAN, f32::INFINITY, -1.0, 1.0]]);
        assert_eq!(
            source_tone_statistics(1, 1, &bad, SourceEncoding::LinearSrgb).unwrap(),
            [-16.0; 3]
        );
        let gamma_overflow = image(&[[65504.0, 65504.0, 65504.0, 1.0]]);
        assert_eq!(
            source_tone_statistics(1, 1, &gamma_overflow, SourceEncoding::GammaSrgb).unwrap(),
            [-16.0; 3]
        );
        let opaque = image(&[[0.5, 0.5, 0.5, 1.0]]);
        let transparent = image(&[[0.5, 0.5, 0.5, f32::NAN]]);
        for encoding in [SourceEncoding::LinearSrgb, SourceEncoding::GammaSrgb] {
            assert_eq!(
                source_tone_statistics(1, 1, &opaque, encoding).unwrap(),
                source_tone_statistics(1, 1, &transparent, encoding).unwrap()
            );
        }
        assert_ne!(
            source_tone_statistics(1, 1, &opaque, SourceEncoding::LinearSrgb).unwrap(),
            source_tone_statistics(1, 1, &opaque, SourceEncoding::GammaSrgb).unwrap()
        );
    }

    #[test]
    fn nearest_proxy_samples_only_the_halide_selected_centers() {
        // W=128 -> proxy W=64 samples x=1,3,...127. Unsampled pixels must not
        // influence statistics; a full-image histogram would give a different median.
        let pixels: Vec<_> = (0..128)
            .map(|x| if x % 2 == 0 { [32.0; 4] } else { [0.0; 4] })
            .collect();
        assert_eq!(
            source_tone_statistics(128, 1, &image(&pixels), SourceEncoding::LinearSrgb).unwrap(),
            [-16.0; 3]
        );
        // One tiny axis is NOT stretched to 64; total=1 here, not 4096.
        assert_eq!(
            source_tone_statistics(1, 1, &image(&[[0.0; 4]]), SourceEncoding::GammaSrgb).unwrap(),
            [-16.0; 3]
        );
    }

    #[test]
    fn penalty_argmin_preserves_targets_and_first_index_ties() {
        let mut histogram = [0; 256];
        histogram[0] = 4;
        histogram[10] = 96;
        // target=2. First crossing's penalty=2; after the jump penalty=98.
        assert_eq!(histogram_statistics(&histogram, 100)[0], -16.0);
        // Halide argmin picks FIRST equal minimum, not the end of an empty run.
        let mut constant = [0; 256];
        constant[170] = 17;
        assert_eq!(histogram_statistics(&constant, 17), [1.9073486e-6; 3]);
        // Empty bins before the first population must not win the penalty argmin.
        let mut saturated = [0; 256];
        saturated[255] = 100;
        assert_eq!(histogram_statistics(&saturated, 100)[0], 8.000002);
    }
}
