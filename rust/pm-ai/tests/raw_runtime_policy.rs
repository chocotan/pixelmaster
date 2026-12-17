//! RawNIND's constructor rejects missing or empty weight files before initializing ORT.
use pm_ai::denoise::RawNindDenoise;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml/qa/wgpu-phase3/raw-runtime-contract/policy");
        let path = root.join(format!(
            "{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn rejected(path: &std::path::Path) -> String {
    let error = match RawNindDenoise::new(path.to_str().unwrap()) {
        Ok(_) => panic!("unverified weights reached ORT"),
        Err(e) => format!("{e:#}"),
    };
    assert!(
        !error.contains("load ONNX Runtime"),
        "must fail before runtime load: {error}"
    );
    assert!(
        !error.contains("load model"),
        "must fail before session creation: {error}"
    );
    error
}
#[test]
fn rawnind_replaced_file_size_rejected_before_runtime() {
    let dir = Fixture::new();
    let path = dir.0.join("rawnind_bayer.onnx");
    fs::write(&path, b"").unwrap();
    assert!(rejected(&path).contains("为空"));
}
#[test]
fn rawnind_missing_path_rejected_before_runtime() {
    let dir = Fixture::new();
    assert!(rejected(&dir.0.join("missing.onnx")).contains("读取模型元数据失败"));
}
