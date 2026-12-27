use pm_engine::{AdjustParams, LOCAL_ADJUSTMENT_RECORDS};

#[test]
fn legacy_seventy_four_record_projects_remap_ai_strides_and_custom_slots() {
    let mut old_adjustments = vec![0.0f32; 74 * 12];
    let mut old_hsl = vec![0.0f32; 74 * 24];
    let mut old_curves = vec![0u8; 74];
    for record in 0..74 {
        old_adjustments[record * 12] = record as f32 + 1.0;
        old_hsl[record * 24] = record as f32 + 101.0;
        old_curves[record] = (record + 1) as u8;
    }
    let mut value = serde_json::to_value(AdjustParams::default()).unwrap();
    value["ltAdjustmentBank"] = serde_json::json!(old_adjustments);
    value["ltHslBank"] = serde_json::json!(old_hsl);
    value["ltCurveActive"] = serde_json::json!(old_curves);
    let migrated: AdjustParams = serde_json::from_value(value).unwrap();

    assert_eq!(LOCAL_ADJUSTMENT_RECORDS, 134);
    const N: usize = pm_engine::LOCAL_ADJUSTMENT_VALUES;
    // Old mask 1 semantic 10 remains record 10.
    assert_eq!(migrated.lt_adjustment_bank[10 * N], 11.0);
    // Old mask 2 semantic 0 moved from record 11 to record 17.
    assert_eq!(migrated.lt_adjustment_bank[17 * N], 12.0);
    assert_eq!(migrated.lt_adjustment_bank[11 * N], 0.0);
    // Old custom 0 moved from record 66 to record 102.
    assert_eq!(migrated.lt_adjustment_bank[102 * N], 67.0);
    assert_eq!(migrated.lt_hsl_bank[102 * 24], 167.0);
    assert_eq!(migrated.lt_curve_active[102], 67);
    assert_eq!(migrated.lt_adjustment_bank[101 * N], 0.0);
    assert_eq!(migrated.lt_curve_active[101], 0);
}
