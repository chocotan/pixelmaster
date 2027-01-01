/// Row-wise conversion preserves controls which an older writer cannot express.
/// Deserializers start from zero. Native overlays start from the current document.
pub(crate) fn overlay_local_values(
    destination: &mut [f32; crate::LOCAL_ADJUSTMENT_BANK_LEN],
    source: &[f32],
    source_width: usize,
) {
    for (dst, src) in destination
        .chunks_exact_mut(crate::LOCAL_ADJUSTMENT_VALUES)
        .zip(source.chunks_exact(source_width))
    {
        dst[..source_width].copy_from_slice(src);
    }
}

pub(super) mod serde_local_adjustment_bank {
    use crate::{LOCAL_ADJUSTMENT_BANK_LEN, LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_ADJUSTMENT_VALUES};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        value: &[f32; LOCAL_ADJUSTMENT_BANK_LEN],
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<[f32; LOCAL_ADJUSTMENT_BANK_LEN], D::Error>
    where
        D: Deserializer<'de>,
    {
        let values = Vec::<f32>::deserialize(deserializer)?;
        if values.is_empty() {
            return Ok([0.0; LOCAL_ADJUSTMENT_BANK_LEN]);
        }
        let values = if values.len() == 74 * 12 {
            let mut migrated = vec![0.0; LOCAL_ADJUSTMENT_BANK_LEN];
            for mask in 0..6 {
                for semantic in 0..11 {
                    let old = (mask * 11 + semantic) * 12;
                    let new =
                        (mask * LOCAL_ADJUSTMENT_SEMANTICS + semantic) * LOCAL_ADJUSTMENT_VALUES;
                    migrated[new..new + 12].copy_from_slice(&values[old..old + 12]);
                }
            }
            for custom in 0..8 {
                let old = (66 + custom) * 12;
                let new = (102 + custom) * LOCAL_ADJUSTMENT_VALUES;
                migrated[new..new + 12].copy_from_slice(&values[old..old + 12]);
            }
            migrated
        } else if values.len() == 110 * 12 {
            let mut migrated = [0.0; LOCAL_ADJUSTMENT_BANK_LEN];
            super::overlay_local_values(&mut migrated, &values, 12);
            return Ok(migrated);
        } else {
            values
        };
        values.try_into().map_err(|values: Vec<f32>| {
            serde::de::Error::custom(format!(
                "expected {LOCAL_ADJUSTMENT_BANK_LEN} local adjustment values, got {}",
                values.len()
            ))
        })
    }
}

pub(super) mod serde_local_hsl_bank {
    use crate::{LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_HSL_BANK_LEN};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(value: &[f32; LOCAL_HSL_BANK_LEN], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[f32; LOCAL_HSL_BANK_LEN], D::Error>
    where
        D: Deserializer<'de>,
    {
        let values = Vec::<f32>::deserialize(deserializer)?;
        if values.is_empty() {
            return Ok([0.0; LOCAL_HSL_BANK_LEN]);
        }
        let values = if values.len() == 74 * 24 {
            let mut migrated = vec![0.0; LOCAL_HSL_BANK_LEN];
            for mask in 0..6 {
                for semantic in 0..11 {
                    let old = (mask * 11 + semantic) * 24;
                    let new = (mask * LOCAL_ADJUSTMENT_SEMANTICS + semantic) * 24;
                    migrated[new..new + 24].copy_from_slice(&values[old..old + 24]);
                }
            }
            for custom in 0..8 {
                let old = (66 + custom) * 24;
                let new = (102 + custom) * 24;
                migrated[new..new + 24].copy_from_slice(&values[old..old + 24]);
            }
            migrated
        } else if values.len() == 110 * 24 {
            let mut migrated = vec![0.0; LOCAL_HSL_BANK_LEN];
            migrated[..110 * 24].copy_from_slice(&values);
            migrated
        } else {
            values
        };
        values.try_into().map_err(|values: Vec<f32>| {
            serde::de::Error::custom(format!(
                "expected {LOCAL_HSL_BANK_LEN} local HSL values, got {}",
                values.len()
            ))
        })
    }
}

pub(super) mod serde_point_colors {
    use crate::point_color::{PointColor, MAX_POINTS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        value: &[PointColor; MAX_POINTS],
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[PointColor; MAX_POINTS], D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut values = Vec::<PointColor>::deserialize(deserializer)?;
        values.truncate(MAX_POINTS);
        while values.len() < MAX_POINTS {
            values.push(PointColor::default());
        }
        values
            .try_into()
            .map_err(|_| serde::de::Error::custom("expected 8 point color slots"))
    }
}

pub(super) mod serde_local_curve_active {
    use crate::{LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_CURVE_ACTIVE_LEN};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        value: &[u8; LOCAL_CURVE_ACTIVE_LEN],
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[u8; LOCAL_CURVE_ACTIVE_LEN], D::Error>
    where
        D: Deserializer<'de>,
    {
        let values = Vec::<u8>::deserialize(deserializer)?;
        if values.is_empty() {
            return Ok([0; LOCAL_CURVE_ACTIVE_LEN]);
        }
        let values = if values.len() == 74 {
            let mut migrated = vec![0; LOCAL_CURVE_ACTIVE_LEN];
            for mask in 0..6 {
                for semantic in 0..11 {
                    migrated[mask * LOCAL_ADJUSTMENT_SEMANTICS + semantic] =
                        values[mask * 11 + semantic];
                }
            }
            migrated[102..110].copy_from_slice(&values[66..74]);
            migrated
        } else if values.len() == 110 {
            let mut migrated = vec![0; LOCAL_CURVE_ACTIVE_LEN];
            migrated[..110].copy_from_slice(&values);
            migrated
        } else {
            values
        };
        values.try_into().map_err(|values: Vec<u8>| {
            serde::de::Error::custom(format!(
                "expected {LOCAL_CURVE_ACTIVE_LEN} local curve flags, got {}",
                values.len()
            ))
        })
    }
}
