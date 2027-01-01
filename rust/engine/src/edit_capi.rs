use std::ffi::{c_char, CStr};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::{capi::{owned_bytes, PmBytes}, presets::EditPreset,
    project::{PhotoEntry, history::HistoryAction}};

fn photo(request: &Value, key: &str) -> Result<PhotoEntry> {
    serde_json::from_value(request.get(key).context("missing photo")?.clone())
        .with_context(|| format!("invalid {key}"))
}

fn preset(request: &Value) -> Result<EditPreset> {
    let preset: EditPreset = serde_json::from_value(
        request.get("preset").context("missing preset")?.clone())?;
    preset.validate()?;
    Ok(preset)
}

fn preset_request(request: Value) -> Result<Value> {
    match request["op"].as_str().context("missing preset op")? {
        "capture" => {
            let source = photo(&request, "photo")?;
            let name = request["name"].as_str().context("missing preset name")?;
            let is_raw = crate::decode::is_raw_path(&source.path);
            let preset = EditPreset::capture(name.into(), source.params, source.curves)?.for_source(is_raw);
            Ok(json!({"preset": preset}))
        }
        "validate" => Ok(json!({"preset":preset(&request)?})),
        "apply" => {
            let mut target = photo(&request, "photo")?;
            let preset = preset(&request)?;
            let before = target.editor_snapshot();
            let (params, curves) = preset.apply_for_transfer(
                target.params, crate::decode::is_raw_path(&target.path),
            )?;
            target.set_editor_snapshot(params, curves, &target.local_curves.clone());
            let after = target.editor_snapshot();
            target.history.record(before, after, Some(&format!("预设：{}", preset.name)))?;
            Ok(json!({"photo":target}))
        }
        _ => anyhow::bail!("unsupported preset op"),
    }
}

fn history_request(request: Value) -> Result<Value> {
    let op = request["op"].as_str().context("missing history op")?;
    if op == "record" {
        let before = photo(&request, "before")?;
        let mut after_json = request.get("after").context("missing after")?.clone();
        // Edits change params before their history transaction is committed.
        after_json.as_object_mut().context("after must be a photo object")?.remove("history");
        let mut after: PhotoEntry = serde_json::from_value(after_json)?;
        anyhow::ensure!(before.path == after.path, "history cannot cross photo identities");
        let old_snapshot = before.editor_snapshot();
        let new_snapshot = after.editor_snapshot();
        after.history = before.history;
        after.history.record(old_snapshot, new_snapshot, request["label"].as_str())?;
        return Ok(json!({"photo":after}));
    }
    let mut target = photo(&request, "photo")?;
    let action = match op {
        "undo" => HistoryAction::Undo,
        "redo" => HistoryAction::Redo,
        "jump" => HistoryAction::Jump(usize::try_from(request["index"].as_u64()
            .context("history index must be nonnegative")?)?),
        "clear" => HistoryAction::Clear,
        "validate" => return Ok(json!({"photo":target})),
        _ => anyhow::bail!("unsupported history op"),
    };
    let changed = target.apply_history(action).is_some();
    Ok(json!({"photo":target,"changed":changed}))
}

unsafe fn respond(request: *const c_char, operation: fn(Value) -> Result<Value>) -> *mut PmBytes {
    let result = std::panic::catch_unwind(|| -> Result<Value> {
        anyhow::ensure!(!request.is_null(), "missing edit request");
        let bytes = unsafe { CStr::from_ptr(request) }.to_bytes();
        anyhow::ensure!(bytes.len() <= 64 * 1024 * 1024, "edit request exceeds 64 MiB");
        let value: Value = serde_json::from_slice(bytes)?;
        anyhow::ensure!(value.is_object(), "edit request must be an object");
        operation(value)
    });
    let response = match result {
        Ok(Ok(mut value)) => { value["ok"] = Value::Bool(true); value }
        Ok(Err(error)) => json!({"ok":false,"error":format!("{error:#}")}),
        Err(_) => json!({"ok":false,"error":"native edit operation failed"}),
    };
    owned_bytes(serde_json::to_vec(&response).expect("JSON edit response"))
}

/// Shared global preset operations. `request` is borrowed NUL-terminated UTF-8;
/// release the returned JSON buffer once with `pm_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn pm_edit_preset_json(request: *const c_char) -> *mut PmBytes {
    unsafe { respond(request, preset_request) }
}

/// Shared per-photo history operations, using the existing .pmp v2 snapshots.
#[no_mangle]
pub unsafe extern "C" fn pm_edit_history_json(request: *const c_char) -> *mut PmBytes {
    unsafe { respond(request, history_request) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn call(operation: unsafe extern "C" fn(*const c_char) -> *mut PmBytes, value: Value) -> Value {
        let text = CString::new(serde_json::to_vec(&value).unwrap()).unwrap();
        unsafe {
            let bytes = operation(text.as_ptr());
            assert!(!bytes.is_null());
            let result = serde_json::from_slice(std::slice::from_raw_parts((*bytes).data, (*bytes).len)).unwrap();
            crate::capi::pm_bytes_free(bytes);
            result
        }
    }

    fn source() -> Value {
        json!({"path":"photo.png","params":{"futureExtension":{"keep":true},
            "crop":{"flipH":true,"plugin":{"keep":true}}},"photoExtension":"keep"})
    }

    #[test]
    fn ffi_history_persists_unknown_fields_and_supports_branching() {
        let before = source();
        let mut after = before.clone();
        after["params"]["exposure"] = json!(1.0);
        let edited = call(pm_edit_history_json, json!({"op":"record","before":before,"after":after}));
        assert_eq!(edited["ok"], true, "{edited}");
        assert_eq!(edited["photo"]["history"]["steps"].as_array().unwrap().len(), 2);
        let undo = call(pm_edit_history_json, json!({"op":"undo","photo":edited["photo"]}));
        assert_eq!(undo["photo"]["params"]["exposure"], 0.0);
        assert_eq!(undo["photo"]["params"]["crop"]["plugin"]["keep"], true);
        assert_eq!(undo["photo"]["photoExtension"], "keep");
        let redo = call(pm_edit_history_json, json!({"op":"redo","photo":undo["photo"]}));
        assert_eq!(redo["photo"]["params"]["exposure"], 1.0);
        let mut branch = undo["photo"].clone();
        branch["params"]["contrast"] = json!(20.0);
        let edited = call(pm_edit_history_json, json!({"op":"record","before":undo["photo"],"after":branch}));
        let redo = call(pm_edit_history_json, json!({"op":"redo","photo":edited["photo"]}));
        assert_eq!(redo["changed"], false);
    }

    #[test]
    fn ffi_preset_is_compatible_and_preserves_destination_geometry_and_portrait() {
        let capture = call(pm_edit_preset_json, json!({"op":"capture","name":"明亮", "photo":
            {"path":"source.png","params":{"exposure":1.0,"skinSmooth":80.0}}}));
        assert_eq!(capture["ok"], true, "{capture}");
        assert!(capture["preset"]["adjustments"].get("skinSmooth").is_none());
        let target = source();
        let applied = call(pm_edit_preset_json, json!({"op":"apply","preset":capture["preset"],"photo":target}));
        assert_eq!(applied["ok"], true, "{applied}");
        assert_eq!(applied["photo"]["params"]["exposure"], 1.0);
        assert_eq!(applied["photo"]["params"]["crop"]["flipH"], true);
        assert_eq!(applied["photo"]["params"]["crop"]["plugin"]["keep"], true);
        assert_eq!(applied["photo"]["params"]["futureExtension"]["keep"], true);
        assert_eq!(applied["photo"]["history"]["steps"].as_array().unwrap().len(), 2);
        let mut invalid = capture["preset"].clone();
        invalid["adjustments"]["crop"] = json!({});
        assert_eq!(call(pm_edit_preset_json, json!({"op":"validate","preset":invalid}))["ok"], false);
        assert_eq!(call(pm_edit_history_json, json!({"op":"jump","index":-1,"photo":source()}))["ok"], false);
    }
}
