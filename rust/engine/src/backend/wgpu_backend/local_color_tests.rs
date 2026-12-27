use super::super::wgpu_params;
use super::*;
use crate::{AdjustParams, HalideParameterSnapshot};
fn matches_native(params: &AdjustParams) {
    let native = HalideParameterSnapshot::new(1, *params, [])
        .unwrap()
        .render_parameters();
    let records = wgpu_params::local_records(params).unwrap();
    assert_eq!(native.get(174) as usize, records.len());
    for (i, r) in records.iter().enumerate() {
        let base = 175 + i * 13;
        assert_eq!(
            native.get(base),
            (u32::from(r.mask) * 32 + u32::from(r.semantic)) as f32
        );
        for c in 0..12 {
            assert_eq!(native.get(base + 1 + c), r.values[c]);
        }
    }
}
#[test]
fn curve_and_hsl_only_selection_and_legacy_priority_match_native() {
    let mut p = AdjustParams::default();
    p.lt_hsl_bank[109 * 24 + 4] = 20.;
    matches_native(&p);
    let r = wgpu_params::local_records(&p).unwrap();
    assert_eq!((r[0].mask, r[0].semantic, r[0].values), (14, 0, [0.; crate::LOCAL_ADJUSTMENT_VALUES]));
    p.lt_curve_active[34] = 1;
    p.lt_mask = 3.;
    p.lt_exposure = 0.3;
    matches_native(&p);
    assert_eq!(wgpu_params::local_records(&p).unwrap().len(), 3);
    p.lt_adjustment_bank[34 * crate::LOCAL_ADJUSTMENT_VALUES] = 0.7;
    matches_native(&p);
    assert_eq!(wgpu_params::local_records(&p).unwrap().len(), 2);
    p.lt_adjustment_bank.fill(0.);
    p.lt_curve_active.fill(1);
    assert!(wgpu_params::local_records(&p).is_err());
    assert!(HalideParameterSnapshot::new(1, p, []).is_err());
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
