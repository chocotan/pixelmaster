use super::*;

pub(super) fn evaluate_assertions(
    suite: &VisualSuite,
    frames: &BTreeMap<String, LoadedFrame>,
) -> Result<Vec<AssertionResult>> {
    let mut results = Vec::new();
    for assertion in &suite.assertions {
        let (actual_name, reference_name) = assertion.pair();
        let actual = &frames
            .get(actual_name)
            .with_context(|| format!("assertion case is missing: {actual_name}"))?
            .image;
        let reference = &frames
            .get(reference_name)
            .with_context(|| format!("assertion case is missing: {reference_name}"))?
            .image;
        ensure_same_dimensions(actual, reference)?;
        let (kind, score, min, max, exact_max) = match assertion {
            VisualAssertion::Exact {
                region,
                roi,
                max_absolute_error,
                ..
            } => (
                "exact",
                region_max_absolute(actual, reference, *region, *roi)?,
                None,
                None,
                Some(f64::from(*max_absolute_error)),
            ),
            VisualAssertion::MeanLumaDelta {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "mean-luma-delta",
                region_mean_luma(actual, *region, *roi)?
                    - region_mean_luma(reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LumaStddevDelta {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "luma-stddev-delta",
                region_luma_stddev(actual, *region, *roi)?
                    - region_luma_stddev(reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LumaBinDelta {
                region,
                roi,
                luma_min,
                luma_max,
                min,
                max,
                ..
            } => (
                "luma-bin-delta",
                luma_bin_delta(actual, reference, *region, *roi, *luma_min, *luma_max)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LinearChromaticityP95 {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "linear-chromaticity-p95",
                linear_chromaticity_p95(actual, reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LaplacianEnergyRatio {
                region,
                roi,
                min,
                max,
                ..
            } => {
                let reference_energy = laplacian_energy(reference, *region, *roi)?;
                if reference_energy < LAPLACIAN_REFERENCE_EPSILON {
                    bail!(
                        "assertion {} reference Laplacian energy {:.12} is below epsilon {:.12}",
                        assertion.id(),
                        reference_energy,
                        LAPLACIAN_REFERENCE_EPSILON
                    );
                }
                (
                    "laplacian-energy-ratio",
                    laplacian_energy(actual, *region, *roi)? / reference_energy,
                    *min,
                    *max,
                    None,
                )
            }
            VisualAssertion::VisibleRmse {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "visible-rmse",
                region_rmse(actual, reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
        };
        if !score.is_finite() {
            bail!("assertion {} produced a non-finite score", assertion.id());
        }
        let mut failures = Vec::new();
        if let Some(limit) = exact_max {
            if score > limit {
                failures.push(format!("score {score:.9} exceeds {limit:.9}"));
            }
        } else {
            if min.is_some_and(|limit| score < limit) {
                failures.push(format!("score {score:.9} is below {:.9}", min.unwrap()));
            }
            if max.is_some_and(|limit| score > limit) {
                failures.push(format!("score {score:.9} exceeds {:.9}", max.unwrap()));
            }
        }
        results.push(AssertionResult {
            id: assertion.id().to_owned(),
            kind: kind.to_owned(),
            passed: failures.is_empty(),
            score,
            threshold_min: min,
            threshold_max: exact_max.or(max),
            failures,
        });
    }
    Ok(results)
}

pub(super) fn write_failed_exact_assertion_artifacts(
    suite: &VisualSuite,
    frames: &BTreeMap<String, LoadedFrame>,
    results: &[AssertionResult],
    report_dir: &Path,
) -> Result<()> {
    let failed = results
        .iter()
        .filter(|result| !result.passed && result.kind == "exact")
        .map(|result| result.id.as_str())
        .collect::<BTreeSet<_>>();
    for assertion in &suite.assertions {
        let VisualAssertion::Exact {
            id,
            actual,
            reference,
            ..
        } = assertion
        else {
            continue;
        };
        if !failed.contains(id.as_str()) {
            continue;
        }
        let actual = &frames
            .get(actual)
            .with_context(|| format!("missing exact assertion actual frame {actual}"))?
            .image;
        let reference = &frames
            .get(reference)
            .with_context(|| format!("missing exact assertion reference frame {reference}"))?
            .image;
        write_failure_artifacts(report_dir, id, reference, actual)?;
    }
    Ok(())
}

pub(super) fn compatibility_coverage_is_zero(x: u32, y: u32, width: u32, height: u32) -> bool {
    let x_start = x.saturating_sub(1);
    let y_start = y.saturating_sub(1);
    let x_end = (x + 1).min(width - 1);
    let y_end = (y + 1).min(height - 1);
    (y_start..=y_end).all(|sample_y| {
        (x_start..=x_end).all(|sample_x| ellipse_mask_value(sample_x, sample_y, width, height) == 0)
    })
}

pub(super) fn selected_indices(
    image: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<Vec<usize>> {
    let (width, height) = image.dimensions();
    let mut indices = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let center_x = (f64::from(x) + 0.5) / f64::from(width);
            let center_y = (f64::from(y) + 0.5) / f64::from(height);
            let in_roi = roi.is_none_or(|[rx, ry, rw, rh]| {
                center_x >= rx && center_x < rx + rw && center_y >= ry && center_y < ry + rh
            });
            let coverage = ellipse_mask_value(x, y, width, height);
            let in_region = match region {
                VisualRegion::Full => true,
                VisualRegion::InsideLocalMask => coverage != 0,
                VisualRegion::OutsideLocalMask => {
                    compatibility_coverage_is_zero(x, y, width, height)
                }
            };
            if in_roi && in_region {
                indices.push((y * width + x) as usize);
            }
        }
    }
    if indices.is_empty() {
        bail!("visual assertion selected an empty region");
    }
    Ok(indices)
}

pub fn ellipse_mask_value(x: u32, y: u32, width: u32, height: u32) -> u8 {
    let u = x as f32 / width.max(1) as f32;
    let v = y as f32 / height.max(1) as f32;
    let dx = (u - 0.49) / 0.25;
    let dy = (v - 0.52) / 0.48;
    let distance = (dx * dx + dy * dy).sqrt();
    let value = ((1.08 - distance) / 0.16).clamp(0.0, 1.0);
    (value * 255.0).round() as u8
}

pub(super) fn pixel_luma(pixel: Rgb<u8>) -> f64 {
    (f64::from(pixel[0]) * 0.2126 + f64::from(pixel[1]) * 0.7152 + f64::from(pixel[2]) * 0.0722)
        / 255.0
}

pub(super) fn raw_pixel(raw: &[u8], index: usize) -> Rgb<u8> {
    Rgb([raw[index * 3], raw[index * 3 + 1], raw[index * 3 + 2]])
}

pub(super) fn region_mean_luma(image: &RgbImage, region: VisualRegion, roi: Option<[f64; 4]>) -> Result<f64> {
    let indices = selected_indices(image, region, roi)?;
    let raw = image.as_raw();
    Ok(indices
        .iter()
        .map(|index| pixel_luma(raw_pixel(raw, *index)))
        .sum::<f64>()
        / indices.len() as f64)
}

pub(super) fn region_luma_stddev(
    image: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(image, region, roi)?;
    let raw = image.as_raw();
    let values = indices
        .iter()
        .map(|index| pixel_luma(raw_pixel(raw, *index)))
        .collect::<Vec<_>>();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    Ok((values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt())
}

pub(super) fn region_max_absolute(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_raw = actual.as_raw();
    let reference_raw = reference.as_raw();
    let mut maximum = 0u8;
    for index in indices {
        for channel in 0..3 {
            maximum = maximum
                .max(actual_raw[index * 3 + channel].abs_diff(reference_raw[index * 3 + channel]));
        }
    }
    Ok(f64::from(maximum))
}

pub(super) fn region_rmse(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_raw = actual.as_raw();
    let reference_raw = reference.as_raw();
    let mut sum = 0.0;
    let count = indices.len() * 3;
    for index in indices {
        for channel in 0..3 {
            let difference = f64::from(actual_raw[index * 3 + channel])
                - f64::from(reference_raw[index * 3 + channel]);
            sum += difference * difference;
        }
    }
    Ok((sum / count as f64).sqrt())
}

pub(super) fn luma_bin_delta(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
    luma_min: f64,
    luma_max: f64,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_pixels = actual.as_raw();
    let reference_pixels = reference.as_raw();
    let mut sum = 0.0;
    let mut count = 0usize;
    for index in indices {
        let reference_pixel = Rgb([
            reference_pixels[index * 3],
            reference_pixels[index * 3 + 1],
            reference_pixels[index * 3 + 2],
        ]);
        let reference_luma = pixel_luma(reference_pixel);
        let reference_in_bin = if luma_max == 1.0 {
            reference_luma >= luma_min && reference_luma <= luma_max
        } else {
            reference_luma >= luma_min && reference_luma < luma_max
        };
        if reference_in_bin {
            let actual_pixel = Rgb([
                actual_pixels[index * 3],
                actual_pixels[index * 3 + 1],
                actual_pixels[index * 3 + 2],
            ]);
            sum += pixel_luma(actual_pixel) - reference_luma;
            count += 1;
        }
    }
    if count == 0 {
        bail!("luma-bin assertion selected no pixels");
    }
    Ok(sum / count as f64)
}

pub(super) fn linear_chromaticity_p95(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_raw = actual.as_raw();
    let reference_raw = reference.as_raw();
    let mut differences = Vec::new();
    for index in indices {
        let a = [
            srgb8_to_linear(actual_raw[index * 3]),
            srgb8_to_linear(actual_raw[index * 3 + 1]),
            srgb8_to_linear(actual_raw[index * 3 + 2]),
        ];
        let b = [
            srgb8_to_linear(reference_raw[index * 3]),
            srgb8_to_linear(reference_raw[index * 3 + 1]),
            srgb8_to_linear(reference_raw[index * 3 + 2]),
        ];
        let a_sum = a.iter().sum::<f64>();
        let b_sum = b.iter().sum::<f64>();
        // Normalized chromaticity is unstable at quantized black. A linear RGB
        // sum of 0.003 retains the scene content while excluding that singularity.
        if a_sum > 0.003 && b_sum > 0.003 {
            differences.push(
                (0..3)
                    .map(|channel| (a[channel] / a_sum - b[channel] / b_sum).abs())
                    .fold(0.0f64, f64::max),
            );
        }
    }
    if differences.is_empty() {
        bail!("chromaticity assertion selected no finite non-black pixels");
    }
    differences.sort_by(f64::total_cmp);
    percentile(&differences, 0.95)
}

pub(super) fn laplacian_energy(image: &RgbImage, region: VisualRegion, roi: Option<[f64; 4]>) -> Result<f64> {
    let (width, height) = image.dimensions();
    if width < 3 || height < 3 {
        bail!("image is too small for Laplacian energy");
    }
    let selected = selected_indices(image, region, roi)?
        .into_iter()
        .collect::<BTreeSet<_>>();
    let mut sum = 0.0;
    let mut count = 0usize;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = (y * width + x) as usize;
            if !selected.contains(&index) {
                continue;
            }
            let center = pixel_luma(*image.get_pixel(x, y));
            let laplacian = 4.0 * center
                - pixel_luma(*image.get_pixel(x - 1, y))
                - pixel_luma(*image.get_pixel(x + 1, y))
                - pixel_luma(*image.get_pixel(x, y - 1))
                - pixel_luma(*image.get_pixel(x, y + 1));
            sum += laplacian * laplacian;
            count += 1;
        }
    }
    if count == 0 {
        bail!("Laplacian assertion selected no interior pixels");
    }
    Ok(sum / count as f64)
}

pub fn ssim_8x8(reference: &RgbImage, actual: &RgbImage) -> Result<f64> {
    ensure_same_dimensions(reference, actual)?;
    let (width, height) = reference.dimensions();
    if width == 0 || height == 0 {
        bail!("SSIM image is empty");
    }
    const C1: f64 = 6.5025; // (0.01 * 255)^2
    const C2: f64 = 58.5225; // (0.03 * 255)^2
    let mut weighted_sum = 0.0;
    let mut pixel_count = 0u64;
    for origin_y in (0..height).step_by(8) {
        for origin_x in (0..width).step_by(8) {
            let end_x = (origin_x + 8).min(width);
            let end_y = (origin_y + 8).min(height);
            let count = f64::from((end_x - origin_x) * (end_y - origin_y));
            let mut mean_a = 0.0;
            let mut mean_b = 0.0;
            for y in origin_y..end_y {
                for x in origin_x..end_x {
                    mean_a += pixel_luma_255(*reference.get_pixel(x, y));
                    mean_b += pixel_luma_255(*actual.get_pixel(x, y));
                }
            }
            mean_a /= count;
            mean_b /= count;
            let mut variance_a = 0.0;
            let mut variance_b = 0.0;
            let mut covariance = 0.0;
            for y in origin_y..end_y {
                for x in origin_x..end_x {
                    let a = pixel_luma_255(*reference.get_pixel(x, y)) - mean_a;
                    let b = pixel_luma_255(*actual.get_pixel(x, y)) - mean_b;
                    variance_a += a * a;
                    variance_b += b * b;
                    covariance += a * b;
                }
            }
            variance_a /= count;
            variance_b /= count;
            covariance /= count;
            let numerator = (2.0 * mean_a * mean_b + C1) * (2.0 * covariance + C2);
            let denominator =
                (mean_a * mean_a + mean_b * mean_b + C1) * (variance_a + variance_b + C2);
            let window_ssim = numerator / denominator;
            weighted_sum += window_ssim * count;
            pixel_count += count as u64;
        }
    }
    let value = weighted_sum / pixel_count as f64;
    if !value.is_finite() {
        bail!("SSIM produced a non-finite value");
    }
    Ok(value)
}

pub(super) fn pixel_luma_255(pixel: Rgb<u8>) -> f64 {
    f64::from(pixel[0]) * 0.2126 + f64::from(pixel[1]) * 0.7152 + f64::from(pixel[2]) * 0.0722
}

/// Returns the nearest-rank percentile: sort ascending, select rank
/// `ceil(N * quantile)` using one-based ranks, and clamp rank zero to one.
pub(super) fn percentile(sorted: &[f64], quantile: f64) -> Result<f64> {
    if sorted.is_empty() || !quantile.is_finite() || !(0.0..=1.0).contains(&quantile) {
        bail!("invalid percentile input");
    }
    let rank = ((sorted.len() as f64 * quantile).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    Ok(sorted[rank])
}

#[derive(Clone, Copy, Debug)]
pub struct Lab {
    pub l: f64,
    pub a: f64,
    pub b: f64,
}

pub(super) fn srgb8_to_linear(value: u8) -> f64 {
    let value = f64::from(value) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

pub(super) fn rgb8_to_lab(pixel: Rgb<u8>) -> Lab {
    let r = srgb8_to_linear(pixel[0]);
    let g = srgb8_to_linear(pixel[1]);
    let b = srgb8_to_linear(pixel[2]);
    let x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375;
    let y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
    let z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041;
    fn lab_f(value: f64) -> f64 {
        let delta = 6.0 / 29.0;
        if value > delta * delta * delta {
            value.cbrt()
        } else {
            value / (3.0 * delta * delta) + 4.0 / 29.0
        }
    }
    let fx = lab_f(x / 0.95047);
    let fy = lab_f(y);
    let fz = lab_f(z / 1.08883);
    Lab {
        l: 116.0 * fy - 16.0,
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
    }
}

pub fn ciede2000(first: Lab, second: Lab) -> f64 {
    let c1 = (first.a * first.a + first.b * first.b).sqrt();
    let c2 = (second.a * second.a + second.b * second.b).sqrt();
    let mean_c = (c1 + c2) / 2.0;
    let mean_c7 = mean_c.powi(7);
    let g = 0.5 * (1.0 - (mean_c7 / (mean_c7 + 25.0f64.powi(7))).sqrt());
    let a1_prime = (1.0 + g) * first.a;
    let a2_prime = (1.0 + g) * second.a;
    let c1_prime = (a1_prime * a1_prime + first.b * first.b).sqrt();
    let c2_prime = (a2_prime * a2_prime + second.b * second.b).sqrt();
    let h1_prime = hue_degrees(first.b, a1_prime);
    let h2_prime = hue_degrees(second.b, a2_prime);
    let delta_l = second.l - first.l;
    let delta_c = c2_prime - c1_prime;
    let delta_h_angle = if c1_prime * c2_prime == 0.0 {
        0.0
    } else if (h2_prime - h1_prime).abs() <= 180.0 {
        h2_prime - h1_prime
    } else if h2_prime <= h1_prime {
        h2_prime - h1_prime + 360.0
    } else {
        h2_prime - h1_prime - 360.0
    };
    let delta_h = 2.0 * (c1_prime * c2_prime).sqrt() * (delta_h_angle.to_radians() / 2.0).sin();
    let mean_l = (first.l + second.l) / 2.0;
    let mean_c_prime = (c1_prime + c2_prime) / 2.0;
    let mean_h = if c1_prime * c2_prime == 0.0 {
        h1_prime + h2_prime
    } else if (h1_prime - h2_prime).abs() <= 180.0 {
        (h1_prime + h2_prime) / 2.0
    } else if h1_prime + h2_prime < 360.0 {
        (h1_prime + h2_prime + 360.0) / 2.0
    } else {
        (h1_prime + h2_prime - 360.0) / 2.0
    };
    let t = 1.0 - 0.17 * (mean_h - 30.0).to_radians().cos()
        + 0.24 * (2.0 * mean_h).to_radians().cos()
        + 0.32 * (3.0 * mean_h + 6.0).to_radians().cos()
        - 0.20 * (4.0 * mean_h - 63.0).to_radians().cos();
    let delta_theta = 30.0 * (-((mean_h - 275.0) / 25.0).powi(2)).exp();
    let mean_c_prime7 = mean_c_prime.powi(7);
    let r_c = 2.0 * (mean_c_prime7 / (mean_c_prime7 + 25.0f64.powi(7))).sqrt();
    let s_l = 1.0 + 0.015 * (mean_l - 50.0).powi(2) / (20.0 + (mean_l - 50.0).powi(2)).sqrt();
    let s_c = 1.0 + 0.045 * mean_c_prime;
    let s_h = 1.0 + 0.015 * mean_c_prime * t;
    let r_t = -r_c * (2.0 * delta_theta).to_radians().sin();
    let l_term = delta_l / s_l;
    let c_term = delta_c / s_c;
    let h_term = delta_h / s_h;
    (l_term * l_term + c_term * c_term + h_term * h_term + r_t * c_term * h_term).sqrt()
}

pub(super) fn hue_degrees(b: f64, a: f64) -> f64 {
    let angle = b.atan2(a).to_degrees();
    if angle < 0.0 {
        angle + 360.0
    } else {
        angle
    }
}

pub(super) fn write_failure_artifacts(
    report_dir: &Path,
    case: &str,
    baseline: &RgbImage,
    actual: &RgbImage,
) -> Result<()> {
    let mut difference = RgbImage::new(actual.width(), actual.height());
    let mut heatmap = RgbImage::new(actual.width(), actual.height());
    for (index, (left, right)) in baseline.pixels().zip(actual.pixels()).enumerate() {
        let x = index as u32 % actual.width();
        let y = index as u32 / actual.width();
        difference.put_pixel(
            x,
            y,
            Rgb([
                left[0].abs_diff(right[0]),
                left[1].abs_diff(right[1]),
                left[2].abs_diff(right[2]),
            ]),
        );
        let delta = ciede2000(rgb8_to_lab(*left), rgb8_to_lab(*right));
        let scaled = (delta / 5.0).clamp(0.0, 1.0);
        heatmap.put_pixel(
            x,
            y,
            Rgb([
                (255.0 * scaled) as u8,
                (32.0 * scaled) as u8,
                (255.0 * scaled) as u8,
            ]),
        );
    }
    save_private_image(&difference, &report_dir.join(format!("{case}-diff.png")))?;
    save_private_image(&heatmap, &report_dir.join(format!("{case}-heatmap.png")))?;
    let max_width = 384u32;
    let thumb_width = actual.width().min(max_width);
    let thumb_height = ((actual.height() as f64 / actual.width() as f64) * f64::from(thumb_width))
        .round()
        .max(1.0) as u32;
    let baseline_thumb = imageops::resize(
        baseline,
        thumb_width,
        thumb_height,
        imageops::FilterType::Triangle,
    );
    let actual_thumb = imageops::resize(
        actual,
        thumb_width,
        thumb_height,
        imageops::FilterType::Triangle,
    );
    let heatmap_thumb = imageops::resize(
        &heatmap,
        thumb_width,
        thumb_height,
        imageops::FilterType::Triangle,
    );
    let mut triptych = RgbImage::new(thumb_width * 3, thumb_height);
    imageops::overlay(&mut triptych, &baseline_thumb, 0, 0);
    imageops::overlay(&mut triptych, &actual_thumb, i64::from(thumb_width), 0);
    imageops::overlay(&mut triptych, &heatmap_thumb, i64::from(thumb_width * 2), 0);
    save_private_image(&triptych, &report_dir.join(format!("{case}-triptych.png")))
}

pub(super) fn save_private_image(image: &RgbImage, path: &Path) -> Result<()> {
    image
        .save(path)
        .with_context(|| format!("write private image {}", path.display()))?;
    set_private_file(path)
}

pub(super) fn publish_report(report_dir: &Path, report: &VisualReport) -> Result<()> {
    atomic_write_json(&report_dir.join("report.json"), report)?;
    let mut summary = String::new();
    summary.push_str(&format!("# Visual regression: {}\n\n", report.suite));
    summary.push_str(&format!("- Backend: `{}`\n", report.backend));
    summary.push_str(&format!(
        "- Result: `{}`\n",
        if report.passed { "PASS" } else { "FAIL" }
    ));
    summary.push_str(&format!("- Golden cases: `{}`\n", report.golden.len()));
    summary.push_str(&format!(
        "- Relational assertions: `{}`\n",
        report.assertions.len()
    ));
    if !report.authority_drift.is_empty() {
        summary.push_str(&format!(
            "- Authority drift: `{}`\n",
            report.authority_drift.join(", ")
        ));
    }
    summary.push_str("\n## Failures\n\n");
    let mut failure_count = 0usize;
    for result in &report.golden {
        for failure in &result.failures {
            summary.push_str(&format!("- `{}`: {}\n", result.case, failure));
            failure_count += 1;
        }
    }
    for result in &report.assertions {
        for failure in &result.failures {
            summary.push_str(&format!("- `{}`: {}\n", result.id, failure));
            failure_count += 1;
        }
    }
    if failure_count == 0 {
        summary.push_str("- None.\n");
    }
    atomic_write(&report_dir.join("summary.md"), summary.as_bytes())
}

pub(super) fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    atomic_write(path, &bytes)
}

pub(super) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("atomic output has no parent")?;
    create_private_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .context("invalid output filename")?;
    let temporary = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    if temporary.exists() {
        bail!("stale atomic output exists: {}", temporary.display());
    }
    fs::write(&temporary, bytes).with_context(|| format!("write {}", temporary.display()))?;
    set_private_file(&temporary)?;
    fs::rename(&temporary, path).with_context(|| format!("publish {}", path.display()))?;
    set_private_file(path)
}

pub(super) fn create_private_dir_new(path: &Path) -> Result<()> {
    fs::create_dir(path).with_context(|| format!("create private directory {}", path.display()))?;
    set_private_dir(path)
}

pub(super) fn create_private_dir_all(path: &Path) -> Result<()> {
    fs::create_dir_all(path)
        .with_context(|| format!("create private directory {}", path.display()))?;
    set_private_dir(path)
}

#[cfg(unix)]
pub(super) fn set_private_dir(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("chmod 0700 {}", path.display()))
}

#[cfg(not(unix))]
pub(super) fn set_private_dir(_path: &Path) -> Result<()> {
    Ok(())
}

#[cfg(unix)]
pub(super) fn set_private_file(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .with_context(|| format!("chmod 0600 {}", path.display()))
}

#[cfg(not(unix))]
pub(super) fn set_private_file(_path: &Path) -> Result<()> {
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    Ok(sha256_bytes(&fs::read(path).with_context(|| {
        format!("read {} for SHA-256", path.display())
    })?))
}

pub(super) fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

