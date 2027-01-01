use super::super::wgpu_params;
use super::*;
use crate::{render_params::RecipeValidator, AdjustParams};

fn check_records(params: &AdjustParams, expected: &[(u8, u8, f32)]) {
    RecipeValidator::validate(1, params).unwrap();
    let records = wgpu_params::local_records(params).unwrap();
    assert_eq!(records.len(), expected.len());
    for (record, &(mask, semantic, exposure)) in records.iter().zip(expected) {
        let mut values = [0.; crate::LOCAL_ADJUSTMENT_VALUES];
        values[0] = exposure;
        assert_eq!(
            (record.mask, record.semantic, record.values),
            (mask, semantic, values)
        );
    }
}
#[test]
fn curve_and_hsl_only_records_preserve_scalar_precedence() {
    let mut p = AdjustParams::default();
    p.lt_hsl_bank[109 * 24 + 4] = 20.;
    check_records(&p, &[(14, 0, 0.)]);
    p.lt_curve_active[34] = 1;
    p.lt_mask = 3.;
    p.lt_exposure = 0.3;
    check_records(&p, &[(3, 0, 0.), (14, 0, 0.), (3, 0, 0.3)]);
    p.lt_adjustment_bank[34 * crate::LOCAL_ADJUSTMENT_VALUES] = 0.7;
    check_records(&p, &[(3, 0, 0.7), (14, 0, 0.)]);
    p.lt_adjustment_bank.fill(0.);
    p.lt_curve_active.fill(1);
    assert!(wgpu_params::local_records(&p).is_err());
    assert!(RecipeValidator::validate(1, &p).is_err());
}

#[test]
fn shared_local_curve_bank_validation_is_transactional() {
    let bank = LocalCurveBanks::default();
    let next = bank
        .candidate(34, 0, &[(1., 1.), (0.3, 0.5), (0., 0.)])
        .unwrap();
    assert_eq!(bank.banks[34].channels[0], vec![(0., 0.), (1., 1.)]);
    assert_eq!(next.banks[34].channels[0][1], (0.3, 0.5));
    assert!(next.candidate(crate::LOCAL_ADJUSTMENT_RECORDS as u8, 0, &[]).is_err());
    assert!(next.candidate(34, 4, &[]).is_err());
    assert!(next.candidate(34, 0, &[(f32::NAN, 0.)]).is_err());
    let cleared = next.candidate(34, 0, &[]).unwrap();
    assert_eq!(cleared.banks[34].channels[0], bank.banks[34].channels[0]);
}
