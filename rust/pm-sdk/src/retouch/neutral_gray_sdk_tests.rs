use super::*;

#[test]
fn neutral_gray_body_sparse_matches_cached_endpoint_and_region_rows() {
    let masks = vec![0.0, 0.1, 0.25, 0.5, 0.75, 1.0];
    let width = masks.len();
    let source = [0.2, 0.5, 0.8].repeat(width);
    let patch = SparseDeltaPatch {
        rect: [0, 0, width as u32, 1],
        delta: [0.1, -0.1, 0.0].repeat(width),
        body_mask: Some(masks.clone()),
        wocan_mask: None,
        multihead_masks: None,
        high_freq_rgb: None,
    };
    for degree in [0.0, 25.0, 50.0, 100.0, 0.0] {
        let mut full = source.clone();
        stages::apply_sparse_patches(
            &mut full, width, StageId::BodyNeutralGray.index(), std::slice::from_ref(&patch),
            degree, SparseSubParams::default(),
        );
        for (i, &m) in masks.iter().enumerate() {
            let ratio = if m <= 0.0 { 0.0 } else { (degree / 100.0).clamp(0.0, 1.0) };
            for c in 0..3 {
                let expected = source[i * 3 + c] + [0.1, -0.1, 0.0][c] * ratio;
                assert!((full[i * 3 + c] - expected).abs() < 1e-6);
            }
        }
        let mut region = source[3..width * 3 - 3].to_vec();
        stages::apply_sparse_patches_row(
            &mut region, 0, 1, width - 2, StageId::BodyNeutralGray.index(),
            std::slice::from_ref(&patch), degree, SparseSubParams::default(),
        );
        assert_eq!(region, full[3..width * 3 - 3]);
        if degree == 0.0 { assert_eq!(full, source); }
    }
}

#[test]
fn neutral_gray_children_remain_native_and_do_not_enable_the_model_parent() {
    let p = AdjustParams {
        skin_smooth: 50.0,
        neutral_gray_stereoscopic: 60.0,
        retouch_feature_lighting: 25.0,
        retouch_contour_lighting: 30.0,
        ..AdjustParams::default()
    };
    let strengths = degrees(&p);
    assert_eq!(strengths[StageId::FaceNeutralGrayFlat.index()], 0.0);
    assert_eq!(strengths[StageId::FaceNeutralGrayStereo.index()], 0.0);
    assert_eq!(strengths[StageId::FaceFeatureLighting.index()], 25.0);
    assert_eq!(strengths[StageId::FaceContourLighting.index()], 30.0);
    let native = native_params(&p, None);
    assert_eq!(native.skin_smooth, 50.0);
    assert_eq!(native.neutral_gray_stereoscopic, 60.0);
}
