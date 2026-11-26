//! Model policy gate: only embedded-manifest models may reach ONNX Runtime.
//! `pm_session` must reject an unregistered basename or a corrupt weight file
//! (size / SHA-256) before the ORT dylib or any GPU session is touched.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use pm_ai::model_manifest;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "pm-ai-model-policy-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, contents: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, contents).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Session has no Debug, so match instead of unwrap_err. Returns the full error
/// chain and proves the failure came from the manifest gate, not from ORT.
fn rejection(path: &Path) -> String {
    let message = match pm_ai::session::pm_session(path.to_str().unwrap()) {
        Ok(_) => panic!("{} 未被拒绝: ONNX Runtime 已加载", path.display()),
        Err(error) => format!("{error:#}"),
    };
    let lowered = message.to_lowercase();
    assert!(!lowered.contains("onnx runtime"), "触及 ORT dylib: {message}");
    assert!(!lowered.contains("dylib"), "触及 ORT dylib: {message}");
    assert!(!lowered.contains("load model"), "触及 ORT 会话加载: {message}");
    message
}

#[test]
fn unregistered_pixcake_filenames_rejected_before_ort() {
    let dir = TempDir::new();
    for name in [
        "pixcake.onnx",
        "pixcake.dunnite",
        "PixCake_Model.dunnite",
        "unknown-model.onnx",
    ] {
        let path = dir.write(name, b"not a reviewed model");
        let message = rejection(&path);
        assert!(message.contains("模型文件未登记"), "{name}: {message}");
    }
}

#[test]
fn registered_basename_with_tiny_file_rejected_by_size_before_ort() {
    let record = model_manifest::find_by_filename("scrfd_2.5g_bnkps.onnx").unwrap();
    assert!(record.artifact.bytes > 1_000_000);
    let dir = TempDir::new();
    let path = dir.write("scrfd_2.5g_bnkps.onnx", b"tiny");
    let message = rejection(&path);
    assert!(message.contains("大小不匹配"), "{message}");
}

#[test]
fn registered_basename_with_zero_filled_exact_size_rejected_by_sha256_before_ort() {
    let record = model_manifest::find_by_filename("scrfd_2.5g_bnkps.onnx").unwrap();
    let dir = TempDir::new();
    let path = dir.0.join("scrfd_2.5g_bnkps.onnx");
    // Sparse allocation: exact declared size, no real weights copied or read.
    let file = fs::File::create(&path).unwrap();
    file.set_len(record.artifact.bytes).unwrap();
    drop(file);
    assert_eq!(fs::metadata(&path).unwrap().len(), record.artifact.bytes);
    let message = rejection(&path);
    assert!(message.contains("SHA-256 不匹配"), "{message}");
}
