use super::*;
use crate::retouch::features::tests::{analysis, synthetic_cache};
use crate::retouch::stages::apply_sparse_patches;

#[test]
fn removal_endpoints_keep_full_strength_under_soft_support_and_preserve_zero() -> Result<()> {
    for stage_id in [StageId::BeardShadow, StageId::BeardStubble, StageId::TattooRemove, StageId::EyeDarkCircles, StageId::EyeBag] {
        for auxiliary in [false, true] {
            let c = Context::new(analysis(96, 128), &AdjustParams::default(), (96, 128))?;
            let cache = synthetic_cache(96, 128, c, [128, 128, 128, 73]);
            for mask in [0.0, 0.01, 0.25, 0.8, 1.0] {
                let entry = CachedFeatureDelta512 {
                    roi_idx: 0, edge: 4, delta_512: vec![0.125; 4 * 4 * 3].into(),
                    mask_512: vec![mask; 4 * 4].into(),
                    wocan_512: auxiliary.then(|| vec![1.0; 4 * 4].into()),
                    multihead_masks_512: None, high_freq_512: None,
                };
                let patches = sparse_deltas_from_cached(&cache, stage_id.index(), &[entry], &CancellationToken::default())?;
                assert_eq!(patches.len(), 1);
                let patch = &patches[0];
                let rw = (patch.rect[2] - patch.rect[0]) as usize;
                let rh = (patch.rect[3] - patch.rect[1]) as usize;
                let center = (rh / 2 * rw + rw / 2) * 3;
                let expected = if mask == 0.0 { 0.0 } else { 0.125 };
                assert!((patch.delta[center] - expected).abs() < 1e-7,
                    "{stage_id:?}, auxiliary={auxiliary}, mask={mask}: endpoint delta {} != {expected}", patch.delta[center]);
                for degree in [0.0, 50.0, 100.0] {
                    let mut rgb = vec![0.5; 96 * 128 * 3];
                    apply_sparse_patches(&mut rgb, 96, stage_id.index(), &patches, degree, SparseSubParams::default());
                    let p = ((patch.rect[1] as usize + rh / 2) * 96 + patch.rect[0] as usize + rw / 2) * 3;
                    assert!((rgb[p] - (0.5 + expected * degree / 100.0)).abs() < 1e-7);
                }
                if auxiliary && matches!(stage_id, StageId::EyeDarkCircles | StageId::EyeBag) && mask > 0.0 {
                    for keep in [0.0, 0.5, 1.0] {
                        let mut rgb = vec![0.5; 96 * 128 * 3];
                        apply_sparse_patches(&mut rgb, 96, stage_id.index(), &patches, 100.0,
                            SparseSubParams { wocan_keep: keep, ..Default::default() });
                        let p = ((patch.rect[1] as usize + rh / 2) * 96 + patch.rect[0] as usize + rw / 2) * 3;
                        assert!((rgb[p] - (0.5 + 0.125 * (1.0 - keep))).abs() < 1e-7,
                            "explicit wocan protects the main delta");
                    }
                }
                if auxiliary && matches!(stage_id, StageId::BeardShadow | StageId::BeardStubble) && mask > 0.0 {
                    let mut rgb = vec![0.5; 96 * 128 * 3];
                    let sub = SparseSubParams { huxu_protect: 1.0, ..Default::default() };
                    apply_sparse_patches(&mut rgb, 96, stage_id.index(), &patches, 100.0, sub);
                    let p = ((patch.rect[1] as usize + rh / 2) * 96 + patch.rect[0] as usize + rw / 2) * 3;
                    assert!((rgb[p] - (0.5 + 0.125 * 0.12)).abs() < 1e-7, "explicit beard protection must survive");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn removal_projection_keeps_exact_pixel_gate_and_roi_feather() {
    let mask = [0.25; 16];
    let delta = [0.125; 48];
    let indices = [0, 1, 2, 3];
    let next = [1, 2, 3, 3];
    let fractions = [0.0; 4];
    let mut gates = [1; 16];
    gates[5] = 0;
    for stage_id in [StageId::BeardShadow, StageId::BeardStubble, StageId::TattooRemove, StageId::EyeDarkCircles, StageId::EyeBag,
        StageId::ForeheadWrinkles, StageId::EyeAegyosalRemove, StageId::HairSmooth, StageId::FaceSkinUnify, StageId::BodySkinUnify] {
        let params = UpsampleStdParams {
            stage_id, edge: 4, full_rw: 4, full_rh: 4, cw: 4, ch: 4, off_x: 0, off_y: 0,
            bw_f: 2.0, bh_f: 2.0, do_feather: true, is_qsf_multi: false,
            mask_px: &mask, delta_512: &delta, gate_roi: Some(&gates),
            x0s: &indices, x1s: &next, xts: &fractions,
        };
        let mut actual = [0.0; 48];
        upsample_standard_patch(&params, &mut actual, &mut Vec::new());
        for y in 0..4 {
            for x in 0..4 {
                let alpha = if matches!(stage_id, StageId::ForeheadWrinkles | StageId::EyeAegyosalRemove | StageId::HairSmooth
                    | StageId::FaceSkinUnify | StageId::BodySkinUnify) { 0.25 / 0.8 } else { 1.0 };
                let expected = if gates[y * 4 + x] == 0 { 0.0 }
                    else { 0.125 * alpha * patch_feather_weight(x, y, 4, 4) };
                assert!((actual[(y * 4 + x) * 3] - expected).abs() < 1e-7,
                    "{stage_id:?} ({x},{y}): exact gate/feather changed");
            }
        }
    }
}
