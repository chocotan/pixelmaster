//! Existing native-body checks now bind the v5 dual-head ABI. The old GPU
//! argmax/chroma/morphology path is deliberately not a v5 postprocessor.
use anyhow::{ensure, Result};
use pm_render_contract::{TensorDirection, TensorModel};

use crate::{
    body_parser::{BodyParser, MODEL_FILENAME},
    owned_executor::{large_support as s, OwnedTensorBundle, TensorValues},
};

#[test]
#[ignore = "legacy GPU body postprocess rejection; no v5 GPU-mask parity claim"]
fn body_native_gpu_triangle_and_masks() -> Result<()> {
    let transaction = crate::owned_executor::testing::transaction(TensorModel::BodyParser);
    let outputs = OwnedTensorBundle::pack(
        &transaction,
        TensorDirection::Output,
        vec![
            TensorValues {
                slot: 0,
                shape: vec![1, 29, 512, 384],
                values: vec![0.0; 29 * 512 * 384],
            },
            TensorValues {
                slot: 1,
                shape: vec![1, 4, 512, 384],
                values: vec![0.0; 4 * 512 * 384],
            },
        ],
    )?;
    ensure!(
        pm_gpu_engine::aux::ai_region::PostprocessPlan::new(transaction, &outputs).is_err(),
        "legacy body postprocess must not accept v5 dual heads"
    );
    Ok(())
}

#[test]
#[ignore = "actual v5 FP32 weights and ORT; prepared/owned transport only, no GPU geometry acceptance"]
fn body_native_gpu_actual_owned_prepared_direct_and_parse_crop() -> Result<()> {
    let input = s::input(TensorModel::BodyParser, false, false)?;
    let output = s::compare(
        "actual-BodyParser-v5-dualhead",
        MODEL_FILENAME,
        input,
        BodyParser::new_cpu,
    )?;
    ensure!(
        output.descriptor().slots.len() == 2,
        "body v5 output must preserve both heads"
    );
    ensure!(
        output.nchw(0)?.0 == [1, 29, 512, 384],
        "body v5 semantic output shape mismatch"
    );
    ensure!(
        output.nchw(1)?.0 == [1, 4, 512, 384],
        "body v5 task output shape mismatch"
    );
    ensure!(
        output.values().iter().all(|v| v.is_finite()),
        "body v5 output is non-finite"
    );
    Ok(())
}
