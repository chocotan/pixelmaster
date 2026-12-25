use super::testing::{compare_executors, qa};
use super::*;
use crate::tensor_boundary::PreparedModelExecutor;

fn local<T>(filename: &str, model: TensorModel, make: impl Fn(&str) -> Result<T>) -> Result<()>
where
    T: OwnedModelExecutor + PreparedModelExecutor,
{
    let root =
        std::env::var_os("PM_OWNED_EXECUTOR_MODELS").context("local models directory required")?;
    let path = crate::model_paths::resolve_model_file(std::path::Path::new(&root), filename);
    let path = path.to_str().context("local model path is not UTF-8")?;
    let mut owned = make(path)?;
    let mut legacy = make(path)?;
    compare_executors(&format!("local-{model:?}"), model, &mut owned, &mut legacy)?;
    let manifest = crate::model_manifest::find_by_filename(filename)?;
    std::fs::write(
        qa().join(format!("local-{model:?}-manifest.json")),
        serde_json::to_vec_pretty(&serde_json::json!({
            "id":manifest.id,"filename":filename,"bytes":manifest.artifact.bytes,"sha256":manifest.artifact.sha256,
            "validation":"both constructors use existing manifest verification and pm_session","accuracy_test":false
        }))?,
    )?;
    Ok(())
}
#[test]
#[ignore = "explicit local manifest weights and ORT; run ml/tools/verify_owned_executor.sh"]
fn owned_executor_local_light_models() -> Result<()> {
    local(
        "scrfd_2.5g_bnkps.onnx",
        TensorModel::Scrfd,
        crate::scrfd::Scrfd::new,
    )?;
    local(
        "landmark_2d106.onnx",
        TensorModel::Landmark,
        crate::landmark::Landmark106::new,
    )?;
    local(
        crate::pose::MODEL_FILENAME,
        TensorModel::Pose,
        crate::pose::PoseEstimator::new,
    )
}
#[test]
#[ignore = "explicit 30 MiB local RawNIND weights; run ml/tools/verify_owned_executor.sh"]
fn owned_executor_local_rawnind() -> Result<()> {
    local(
        "rawnind_bayer.onnx",
        TensorModel::RawNindBayer,
        crate::denoise::RawNindDenoise::new,
    )
}
