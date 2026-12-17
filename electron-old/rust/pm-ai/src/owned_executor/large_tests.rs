//! Explicitly ignored large local weights, each run in a separate measured CPU process.
use super::{large_support as s, *};
use serde_json::json;

#[test]
#[ignore = "large manifest weights; run ml/tools/verify_owned_large_models.py"]
fn owned_executor_actual_face512() -> Result<()> {
    let input = s::input(TensorModel::FaceParser, false, false)?;
    let t = input.transaction.clone();
    let error = OwnedTensorBundle::pack(
        &t,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 3, 512, 384],
            values: s::image_values(384, 512),
        }],
    )
    .err()
    .context("non-square FaceParser input must fail before ORT")?;
    ensure!(
        error.to_string().contains("NCHW contract"),
        "wrong error: {error:#}"
    );
    let output = s::compare(
        "actual-FaceParser",
        "face_parsing_segnext22.onnx",
        input,
        crate::parser::FaceParser::new,
    )?;
    ensure!(
        output.nchw(0)?.0 == [1, 22, 512, 512],
        "actual Face512 output changed"
    );
    s::write_json(
        "face-shape-rejection",
        &json!({
            "shape": [1, 3, 512, 384], "error": format!("{error:#}"),
            "non_square_destination": [t.transform.output_width, t.transform.output_height],
            "resized": false,
        }),
    )
}
#[test]
#[ignore = "large manifest weights; run ml/tools/verify_owned_large_models.py"]
fn owned_executor_actual_lama_named_mask() -> Result<()> {
    let masked = s::compare(
        "actual-Lama-mask",
        "lama_fp32_512.onnx",
        s::input(TensorModel::Lama, true, true)?,
        crate::inpaint::LamaInpaint::new,
    )?;
    let empty = s::compare(
        "actual-Lama-empty",
        "lama_fp32_512.onnx",
        s::input(TensorModel::Lama, false, false)?,
        crate::inpaint::LamaInpaint::new,
    )?;
    ensure!(
        masked.nchw(0)?.0 == [1, 3, 512, 512],
        "actual LaMa output changed"
    );
    let changed = masked
        .values()
        .iter()
        .zip(empty.values())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        changed > 0,
        "real mask had no effect; binding is not demonstrated"
    );
    // Same nonzero mask, canonical storage order: storage order must not become name order.
    let filename = s::path("lama_fp32_512.onnx")?;
    let mut executor = crate::inpaint::LamaInpaint::new(&filename)?;
    let canonical = executor.execute_owned(s::input(TensorModel::Lama, true, false)?)?;
    s::equal(&masked, &canonical)?;
    s::write_json(
        "lama-mask-binding",
        &json!({
            "mask_rectangle_xyxy": [91, 123, 239, 311], "mask_nonzero": 148 * 188,
            "mask_and_empty_outputs_differ_at_f32_values": changed,
            "mask_storage_slot_order": [1, 0], "canonical_storage_slot_order": [0, 1],
            "same_mask_reordered_storage_bit_exact": true,
            "oracle_binding_order": ["mask", "image"], "adapter_binding_order": ["image", "mask"],
            "canonical_output_sha256": s::hash(canonical.values()), "resized": false,
        }),
    )
}
#[test]
#[ignore = "large manifest weights; run ml/tools/verify_owned_large_models.py"]
fn owned_executor_actual_body1024_native_contract() -> Result<()> {
    let input = s::input(TensorModel::BodyParser, false, false)?;
    let t = input.transaction.clone();
    let rejection = OwnedTensorBundle::pack(
        &t,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 3, 512, 512],
            values: s::image_values(512, 512),
        }],
    )
    .err()
    .context("old512 must fail at owned input validation before loading ORT")?;
    ensure!(
        rejection.to_string().contains("NCHW contract"),
        "{rejection:#}"
    );
    let old_values = s::image_values(512, 512);
    let mut old_descriptor = input.bundle.descriptor().clone();
    old_descriptor.slots[0].shape = vec![1, 3, 512, 512];
    old_descriptor.slots[0].length = (old_values.len() as u64) * 4;
    old_descriptor.byte_len = old_descriptor.slots[0].length;
    let mut executor =
        crate::body_parser::BodyParser::new(&s::path(crate::body_parser::MODEL_FILENAME)?)?;
    let prepared_rejection = s::legacy_output(&mut executor, &t, &old_descriptor, &old_values)
        .err()
        .context("old512 prepared input reached ORT")?;
    ensure!(
        prepared_rejection.to_string().contains("NCHW contract"),
        "{prepared_rejection:#}"
    );
    drop(executor);
    let output = s::compare(
        "actual-BodyParser-native-lite-v3",
        crate::body_parser::MODEL_FILENAME,
        input,
        crate::body_parser::BodyParser::new,
    )?;
    ensure!(
        output.descriptor().slots.len() == 2
            && output.nchw(0)?.0 == [1, 29, 256, 192]
            && output.nchw(1)?.0 == [1, 4, 256, 192],
        "native body lite v3 semantic/task outputs differ"
    );
    s::write_json(
        "body-old512-rejected-lite-v3",
        &json!({
            "model": "BodyParser", "filename": crate::body_parser::MODEL_FILENAME,
            "manifest_model_identity": "body parsing lite v3",
            "old_input_shape": [1,3,512,512], "native_input_shape": [1,3,512,384],
            "native_outputs": [
                {"slot": 0, "name": "semantic_logits", "shape": [1,29,256,192]},
                {"slot": 1, "name": "task_logits", "shape": [1,4,256,192]}
            ],
            "error": format!("{rejection:#}"), "prepared_error": format!("{prepared_rejection:#}"),
            "inference_ran_for_old512": false,
            "transaction": t, "shape_fixed_without_reshape_or_resize": true,
            "scope": "v5 tensor/session parity only; legacy GPU postprocessing v5 parity is not verified"
        }),
    )
}
#[test]
#[ignore = "local inventory negative check; run ml/tools/verify_owned_large_models.py"]
fn owned_executor_actual_unregistered_pretrained_faces_rejected() -> Result<()> {
    let root = std::env::var_os("PM_OWNED_EXECUTOR_MODELS").context("models root required")?;
    let mut records = Vec::new();
    for filename in ["bisenet_resnet34.onnx", "face_parsing_resnet18.onnx"] {
        let path = std::path::PathBuf::from(&root)
            .join("pretrained/face")
            .join(filename);
        ensure!(path.is_file(), "local candidate absent: {}", path.display());
        let error = crate::parser::FaceParser::new(path.to_str().context("invalid path")?)
            .err()
            .context("unregistered face weights were accepted")?;
        ensure!(
            error.to_string().contains("未登记"),
            "not manifest rejection: {error:#}"
        );
        records.push(
            json!({"filename": filename, "error": format!("{error:#}"), "inference_ran": false}),
        );
    }
    s::write_json(
        "unregistered-pretrained-faces",
        &json!({"records": records}),
    )
}
