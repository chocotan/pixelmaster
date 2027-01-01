use crate::AdjustParams;
use serde_json::Value;

pub(crate) fn merge_json(target: &mut Value, update: Value) {
    match (target, update) {
        (Value::Object(target), Value::Object(update)) => {
            for (key, value) in update {
                merge_json(target.entry(key).or_insert(Value::Null), value);
            }
        }
        (Value::Array(target), Value::Array(update)) => {
            target.resize(update.len(), Value::Null);
            for (target, value) in target.iter_mut().zip(update) {
                merge_json(target, value);
            }
        }
        (target, update) => *target = update,
    }
}

pub(crate) fn typed_params(document: &Value) -> anyhow::Result<AdjustParams> {
    let mut known = document.clone();
    if let Some(crop) = known.get_mut("crop") {
        let mut schema = serde_json::to_value(crate::crop::CropSettings::default())?;
        schema["aspect"] = serde_json::to_value(crate::crop::CropAspect::Custom { width: 1.0, height: 1.0 })?;
        fn retain_known(value: &mut Value, schema: &Value) {
            if let (Some(object), Some(fields)) = (value.as_object_mut(), schema.as_object()) {
                object.retain(|key, value| {
                    if let Some(field) = fields.get(key) {
                        retain_known(value, field);
                        true
                    } else {
                        false
                    }
                });
            }
        }
        // Strict crop decoding must not erase extension metadata from the original document.
        retain_known(crop, &schema);
    }
    let params: AdjustParams = serde_json::from_value(known)?;
    params.crop.validate(crate::crop::SourceSize { width: 1, height: 1 })
        .map_err(anyhow::Error::msg)?;
    crate::render_params::validate_finite_params(&params)?;
    Ok(params)
}

#[cfg(feature = "native-capi")]
pub(crate) fn normalized_params_json(json: &[u8]) -> anyhow::Result<Value> {
    anyhow::ensure!(json.len() <= 16 * 1024 * 1024, "parameter JSON exceeds 16 MiB");
    let mut document: Value = serde_json::from_slice(json)?;
    anyhow::ensure!(document.is_object(), "parameters must be a JSON object");
    let params = typed_params(&document)?;
    merge_json(&mut document, serde_json::to_value(params)?);
    Ok(document)
}

pub(crate) fn unknown_fields(value: &Value, known: &Value) -> Option<Value> {
    let (Some(value), Some(known)) = (value.as_object(), known.as_object()) else { return None };
    let mut extras = serde_json::Map::new();
    for (key, value) in value {
        if let Some(field) = known.get(key) {
            if let Some(extra) = unknown_fields(value, field) {
                extras.insert(key.clone(), extra);
            }
        } else {
            extras.insert(key.clone(), value.clone());
        }
    }
    (!extras.is_empty()).then_some(Value::Object(extras))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strict_crop_extensions_survive_known_edits_but_invalid_geometry_is_rejected() {
        let original = json!({"crop":{"rect":{"x":0.1,"y":0.0,"width":0.7,"height":1.0,"plugin":"rect"},
            "aspect":{"kind":"free","plugin":"aspect"},"plugin":{"keep":true}}});
        let mut params = typed_params(&original).unwrap();
        let extras = unknown_fields(&original["crop"], &serde_json::to_value(params.crop).unwrap()).unwrap();
        assert_eq!(extras, json!({"rect":{"plugin":"rect"},"aspect":{"plugin":"aspect"},"plugin":{"keep":true}}));
        params.crop.rect.x = 0.2;
        let mut rebuilt = json!({"crop":extras});
        merge_json(&mut rebuilt, serde_json::to_value(params).unwrap());
        assert_eq!(rebuilt["crop"]["rect"]["x"], json!(0.2));
        assert_eq!(rebuilt["crop"]["rect"]["plugin"], "rect");
        assert_eq!(rebuilt["crop"]["plugin"]["keep"], true);
        assert!(typed_params(&json!({"crop":{"rect":{"width":-1}}})).is_err());
    }
}
