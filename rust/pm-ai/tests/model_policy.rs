//! Model policy gate: only embedded-manifest models may reach ONNX Runtime.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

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
fn unregistered_native_filenames_rejected_before_ort() {
    let dir = TempDir::new();
    for name in [
        "native.onnx",
        "native.bin",
        "Native_Model.bin",
        "unknown-model.onnx",
    ] {
        let path = dir.write(name, b"not a reviewed model");
        let message = rejection(&path);
        assert!(message.contains("模型文件未登记"), "{name}: {message}");
    }
}
