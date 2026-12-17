//! ABI boundary tests run without models, an ORT library, or a render worker.
use std::ffi::{c_char, CStr, CString};
use std::ptr;

use pm_sdk_capi::*;

fn text(value: &str) -> CString {
    CString::new(value).unwrap()
}

unsafe fn empty_session() -> *mut PmSdkSession {
    let config = text(&serde_json::to_string(&pm_sdk::SdkConfig::default()).unwrap());
    let mut handle = ptr::null_mut();
    let mut error = ptr::null_mut();
    let code = pm_sdk_v1_session_create(config.as_ptr(), &mut handle, &mut error);
    if code != PM_SDK_OK {
        let message = if error.is_null() {
            String::new()
        } else {
            CStr::from_ptr(error).to_string_lossy().into_owned()
        };
        pm_sdk_v1_string_free(error);
        panic!("lazy default session failed: {code}: {message}");
    }
    assert!(!handle.is_null());
    assert!(error.is_null());
    handle
}

unsafe fn last_error(handle: *mut PmSdkSession) -> String {
    let error = pm_sdk_v1_last_error(handle);
    assert!(!error.is_null());
    CStr::from_ptr(error).to_str().unwrap().to_owned()
}

#[test]
fn capabilities_are_owned_json_without_a_runtime_and_clear_prior_errors() {
    unsafe {
        assert_eq!(
            pm_sdk_v1_capabilities(ptr::null_mut(), ptr::null_mut()),
            PM_SDK_INVALID_ARGUMENT
        );
        let handle = empty_session();
        assert_eq!(
            pm_sdk_v1_capabilities(handle, ptr::null_mut()),
            PM_SDK_INVALID_ARGUMENT
        );
        assert!(last_error(handle).contains("output"));
        let mut json = ptr::null_mut();
        assert_eq!(pm_sdk_v1_capabilities(handle, &mut json), PM_SDK_OK);
        assert!(!json.is_null());
        assert!(pm_sdk_v1_last_error(handle).is_null());
        let text = CStr::from_ptr(json).to_str().unwrap().to_owned();
        let capabilities: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(capabilities["sdkAbiVersion"], 1);
        assert_eq!(capabilities["recipeVersion"], 1);
        assert_eq!(capabilities["pixelFormat"], "rgba8");
        assert_eq!(capabilities["colorSpace"], "srgb");
        assert_eq!(capabilities["modelsConfigured"], false);
        assert_eq!(capabilities["cacheEnabled"], false);
        assert!(capabilities["rendererIdentity"].is_null());
        let backends = capabilities["renderBackends"].as_array().unwrap();
        let halide = backends.iter().find(|b| b["backend"] == "halide").unwrap();
        assert_eq!(halide["compiled"], false);
        assert_eq!(halide["supportedScopes"], serde_json::json!([]));
        let wgpu = backends.iter().find(|b| b["backend"] == "wgpu").unwrap();
        assert_eq!(wgpu["compiled"], true);
        assert!(!wgpu["supportedScopes"].as_array().unwrap().is_empty());
        assert!(capabilities["missingModels"].as_array().unwrap().len() >= 3);
        // Returned JSON is independently owned, like frame storage.
        pm_sdk_v1_session_destroy(handle);
        assert_eq!(CStr::from_ptr(json).to_str().unwrap(), text);
        pm_sdk_v1_string_free(json);
    }
}

#[test]
fn retired_backend_errors_keep_constructor_outputs_owned_and_session_null() {
    unsafe {
        for json in [r#"{"renderBackend":"halide"}"#, r#"{"backend":"cuda"}"#] {
            let config = text(json);
            let mut handle = ptr::null_mut();
            let mut error = ptr::null_mut();
            assert_eq!(
                pm_sdk_v1_session_create(config.as_ptr(), &mut handle, &mut error),
                PM_SDK_ERROR
            );
            assert!(handle.is_null());
            assert!(!error.is_null());
            assert!(CStr::from_ptr(error).to_str().unwrap().contains("retired"));
            pm_sdk_v1_string_free(error);
        }
    }
}

#[test]
fn session_errors_remain_borrowable_until_next_operation() {
    unsafe {
        let handle = empty_session();
        let mut json = ptr::null_mut();
        let code = pm_sdk_v1_open(handle, ptr::null(), &mut json);
        assert_eq!(code, PM_SDK_INVALID_ARGUMENT);
        assert!(json.is_null());
        let message = last_error(handle);
        assert!(message.contains("photo path is null"));
        assert_eq!(last_error(handle), message);
        pm_sdk_v1_string_free(ptr::null_mut());
        assert_eq!(
            last_error(handle),
            message,
            "freeing another output does not clear session errors"
        );

        assert_eq!(
            pm_sdk_v1_analyze(handle, 2, &mut json),
            PM_SDK_INVALID_ARGUMENT
        );
        assert!(last_error(handle).contains("force"));
        assert!(json.is_null());
        pm_sdk_v1_session_destroy(handle);
    }
}

#[test]
fn invalid_dimensions_and_recipe_fail_before_spawning_a_worker() {
    unsafe {
        let handle = empty_session();
        let recipe = text(&serde_json::to_string(&pm_sdk::Recipe::default()).unwrap());
        let mut frame = ptr::null_mut();
        assert_eq!(
            pm_sdk_v1_render_preview(handle, recipe.as_ptr(), 0, 1, 0, &mut frame),
            PM_SDK_INVALID_ARGUMENT
        );
        assert!(frame.is_null());
        assert!(last_error(handle).contains("dimensions"));
        assert_eq!(
            pm_sdk_v1_render_preview(handle, recipe.as_ptr(), 1024, 1024, -1, &mut frame),
            PM_SDK_INVALID_ARGUMENT
        );
        assert!(frame.is_null());
        assert_eq!(
            pm_sdk_v1_render_region(handle, recipe.as_ptr(), u32::MAX, 0, 4, 4, 0, &mut frame),
            PM_SDK_INVALID_ARGUMENT
        );
        assert!(last_error(handle).contains("coordinates"));

        let mut recipe: serde_json::Value = serde_json::from_str(recipe.to_str().unwrap()).unwrap();
        recipe["version"] = serde_json::json!(2);
        let recipe = text(&serde_json::to_string(&recipe).unwrap());
        assert_eq!(
            pm_sdk_v1_render_preview(handle, recipe.as_ptr(), 8, 8, 0, &mut frame),
            PM_SDK_UNSUPPORTED_VERSION
        );
        assert!(frame.is_null());
        assert!(last_error(handle).contains("version"));
        pm_sdk_v1_session_destroy(handle);
    }
}

#[test]
fn malformed_json_nonfinite_values_and_bad_output_are_rejected() {
    unsafe {
        let handle = empty_session();
        let mut frame = ptr::null_mut();
        for recipe in [
            "{",
            "{\"params\":{\"exposure\":NaN}}",
            "{\"params\":{\"exposure\":1e400}}",
        ] {
            let recipe = text(recipe);
            assert_eq!(
                pm_sdk_v1_render_preview(handle, recipe.as_ptr(), 8, 8, 0, &mut frame),
                PM_SDK_INVALID_JSON
            );
            assert!(frame.is_null());
        }
        let recipe = text("{\"params\":{\"exposure\":1e39}}");
        assert_eq!(
            pm_sdk_v1_render_preview(handle, recipe.as_ptr(), 8, 8, 0, &mut frame),
            PM_SDK_INVALID_ARGUMENT
        );
        assert!(last_error(handle).contains("f32"));
        assert_eq!(
            pm_sdk_v1_probe_backend(handle, ptr::null_mut()),
            PM_SDK_INVALID_ARGUMENT
        );
        assert!(last_error(handle).contains("output"));
        pm_sdk_v1_session_destroy(handle);
    }
}

#[test]
fn export_options_are_checked_before_an_sdk_export() {
    unsafe {
        let handle = empty_session();
        let recipe = text(&serde_json::to_string(&pm_sdk::Recipe::default()).unwrap());
        let mut metadata: *mut c_char = ptr::null_mut();
        for options in [
            r#"{"path":"","format":"jpg","quality":95}"#,
            r#"{"path":"output.jpg","format":"jpg","quality":0}"#,
            r#"{"path":"output.webp","format":"webp","quality":95}"#,
        ] {
            let options = text(options);
            assert_eq!(
                pm_sdk_v1_export(handle, recipe.as_ptr(), options.as_ptr(), &mut metadata),
                PM_SDK_INVALID_ARGUMENT
            );
            assert!(metadata.is_null());
        }
        pm_sdk_v1_session_destroy(handle);
    }
}
