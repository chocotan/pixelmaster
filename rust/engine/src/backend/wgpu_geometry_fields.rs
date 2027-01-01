//! Geometry intent includes the selected face as well as the warp sliders.
use crate::AdjustParams;
use std::hash::{Hash, Hasher};
pub(super) const FIELDS: &[&str] = super::GEOMETRY_FIELDS;
#[cfg(test)]
pub(crate) fn intent_key(params:&AdjustParams)->u64 {
    let values=serde_json::to_value(params).expect("AdjustParams serialization");
    let mut hash=std::collections::hash_map::DefaultHasher::new();
    for name in FIELDS {name.hash(&mut hash);values[name].to_string().hash(&mut hash);}
    hash.finish()
}
