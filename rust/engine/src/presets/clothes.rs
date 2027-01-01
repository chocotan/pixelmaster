//! Translate a complete clothing edit or a partial legacy preset at the JSON boundary.
use super::AdjustParams;
use anyhow::Result;
use serde_json::{Map, Value};

pub(super) const V2: &str = "retouchClothesV2";
// Each row is [coarse, detail]. The linked row adds to both regional rows.
const LINKED: [&str; 2] = ["retouchClothesCoarse", "retouchClothesDetail"];
const REGIONS: [[&str; 2]; 2] = [
    ["retouchClothesTopCoarse", "retouchClothesTopDetail"],
    ["retouchClothesBottomCoarse", "retouchClothesBottomDetail"],
];

fn legacy_keys() -> impl Iterator<Item = &'static str> {
    LINKED.into_iter().chain(REGIONS.into_iter().flatten())
}

pub(super) fn is_key(key: &str) -> bool {
    key.starts_with("retouchClothes") && (key == V2 || legacy_keys().any(|k| k == key))
}

/// Clear the additive representation before storing a validated V2 edit.
pub(super) fn remove_legacy(values: &mut Map<String, Value>) {
    for key in legacy_keys() {
        values.remove(key);
    }
}

/// Validate JSON percentages before narrowing to f32. The typed contract checks exclusivity.
pub(super) fn validate_v2(value: &Value) -> Result<()> {
    anyhow::ensure!(
        value.as_array().is_some_and(|items| {
            items.len() == 6
                && items
                    .iter()
                    .all(|v| v.as_f64().is_some_and(|n| (0.0..=100.0).contains(&n)))
        }),
        "预设 {V2} 必须包含六个 0 至 100 的百分数"
    );
    Ok(())
}

/// Prepare the destination before the generic key overlay. Missing clothing is a no-op.
/// A complete row of explicit zeros still replaces its corresponding destination values.
pub(super) fn prepare_merge(
    base: &AdjustParams,
    values: &mut Map<String, Value>,
    patch: &Map<String, Value>,
) -> Result<()> {
    if !patch.contains_key(V2) && !legacy_keys().any(|key| patch.contains_key(key)) {
        return Ok(());
    }
    base.validate_clothes()?;
    if patch.contains_key(V2) {
        remove_legacy(values);
    } else if values.remove(V2).is_some() {
        // A V2 destination has no additive offsets. Carry over omitted bands as
        // regional strengths. A linked key covers both regions of its band.
        for (keys, bands) in REGIONS.into_iter().zip(base.clothes_bands()) {
            for ((linked, key), value) in LINKED.into_iter().zip(keys).zip(bands) {
                if !patch.contains_key(linked) && !patch.contains_key(key) {
                    values.insert(key.into(), Value::from(value * 100.0));
                }
            }
        }
    }
    Ok(())
}

/// The endpoints keep their exact source representation. In between, interpolate
/// four effective amounts once, including overshoot up to the preset's 150% limit.
pub(super) fn interpolate(base: &AdjustParams, out: &mut AdjustParams, t: f32) -> Result<()> {
    let from = base.clothes_bands();
    let mut to = out.clothes_bands();
    if from == to {
        return Ok(());
    }
    for (start, target) in from.into_iter().flatten().zip(to.iter_mut().flatten()) {
        *target = (start + (*target - start) * t).clamp(0.0, 1.0);
    }
    out.set_clothes_bands(to)
}
