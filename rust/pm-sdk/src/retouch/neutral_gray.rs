//! Body neutral-gray endpoint protection and the cached endpoint's degree contract.

pub(super) fn protect_model_delta(delta: &mut [f32], mask: &[f32]) {
    for (rgb, &m) in delta.chunks_exact_mut(3).zip(mask) {
        // The RGBMask4 endpoint already owns soft-mask conditioning; only zero is a hard gate.
        if m == 0.0 {
            rgb.fill(0.0);
        }
    }
}

pub(super) fn degree_ratio(mask: f32, degree: f32) -> f32 {
    if mask <= 0.0 || degree <= 0.0 {
        0.0
    } else {
        degree.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_gray_identity_and_small_signed_deltas_survive_soft_masks() {
        let mask = [0.0, 0.01, 0.25, 0.75, 1.0];
        for value in [0.0, 0.000_01, -0.000_01, 0.08, -0.08] {
            let mut delta = vec![value; mask.len() * 3];
            protect_model_delta(&mut delta, &mask);
            assert_eq!(&delta[..3], &[0.0; 3]);
            assert!(delta[3..].iter().all(|&d| d == value));
        }
    }

    #[test]
    fn neutral_gray_strength_matches_endpoint_saturation_and_zero_fifty_zero() {
        for m in [0.0_f32, 0.01, 0.1, 0.25, 0.5, 0.75, 1.0] {
            let mut previous = 0.0;
            for d in 0..=100 {
                let degree = d as f32 / 100.0;
                let expected = if m <= 0.0 { 0.0 } else { degree };
                let ratio = degree_ratio(m, degree);
                assert_eq!(ratio, expected);
                assert!(ratio >= previous && ratio <= 1.0);
                previous = ratio;
            }
            let source = [0.2, 0.5, 0.8];
            let delta = [0.1, -0.1, 0.0];
            let at = |d| std::array::from_fn::<_, 3, _>(|c| source[c] + delta[c] * degree_ratio(m, d));
            assert_eq!(at(0.0), source);
            if m > 0.0 {
                assert!((at(0.5)[0] - 0.25).abs() < 1e-6);
                assert!((at(0.5)[1] - 0.45).abs() < 1e-6);
                assert_eq!(at(1.0), [0.3, 0.4, 0.8]);
            }
            assert_eq!(at(0.0), source);
        }
        assert_eq!(degree_ratio(1.0, 0.5), 0.5);
        assert_eq!(degree_ratio(0.25, 0.5), 0.5);
        assert_eq!(degree_ratio(0.25, 1.0), 1.0);
        assert_eq!(degree_ratio(0.0, 1.0), 0.0);
    }
}
