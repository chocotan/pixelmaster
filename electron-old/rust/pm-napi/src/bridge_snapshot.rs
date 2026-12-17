use super::*;

#[napi(object)]
pub struct CancellationStateDto {
    /// Exact decimal u64; never a progress sequence.
    pub generation: String,
    pub cancelled: bool,
}

// JSON numbers cannot carry native u64 producer keys losslessly in JavaScript.
fn exact_integers(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Number(n) if n.is_u64() || n.is_i64() => {
            *value = serde_json::Value::String(n.to_string());
        }
        serde_json::Value::Array(values) => values.iter_mut().for_each(exact_integers),
        serde_json::Value::Object(values) => values.values_mut().for_each(exact_integers),
        _ => {}
    }
}

#[napi]
impl PixelMasterBridge {
    /// Read-only: works after cancel, and never initializes an absent backend/source.
    #[napi]
    pub async fn revision_snapshot_json(&self) -> Result<String> {
        self.with_session_read(|session| {
            let mut value = serde_json::to_value(session.revision_snapshot()?)?;
            exact_integers(&mut value);
            Ok(serde_json::to_string(&value)?)
        })
        .await
    }

    #[napi]
    pub fn cancellation_state(&self) -> CancellationStateDto {
        let stamp = self.cancel.capture();
        CancellationStateDto {
            generation: stamp.cancellation_generation().to_string(),
            cancelled: stamp.was_cancelled(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snapshot_json_retains_exact_native_integer_keys() {
        let mut value =
            serde_json::json!({"key": u64::MAX, "absent": null, "amount": 0.37, "selection": -1});
        exact_integers(&mut value);
        assert_eq!(value["key"], u64::MAX.to_string());
        assert_eq!(value["selection"], "-1");
        assert_eq!(value["amount"], 0.37);
        assert!(value["absent"].is_null());
    }
}
