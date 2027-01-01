//! Build identity for the shipped renderer and retouch implementation (never model weights).
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path};

fn source_tree(root: &Path, hash: &mut Sha256) {
    println!("cargo:rerun-if-changed={}", root.display());
    let mut entries: Vec<_> = fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            source_tree(&path, hash);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("rs" | "wgsl")) {
            println!("cargo:rerun-if-changed={}", path.display());
            hash.update(path.strip_prefix(root).unwrap().to_string_lossy().as_bytes());
            hash.update(fs::read(path).unwrap());
        }
    }
}
fn source_file(path: &Path, label: &str, hash: &mut Sha256) {
    println!("cargo:rerun-if-changed={}", path.display());
    hash.update(label.as_bytes());
    hash.update(fs::read(path).unwrap());
}
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let root = std::path::PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let mut hash = Sha256::new();
    for tree in [
        "src",
        "../engine/src",
        "../pm-gpu-engine/src",
        "../pm-ai/src",
        "../pm-render-contract/src",
    ] {
        source_tree(&root.join(tree), &mut hash);
    }
    source_file(
        &root.join("../pm-gpu-engine/build.rs"),
        "../pm-gpu-engine/build.rs",
        &mut hash,
    );
    source_file(
        &root.join("../pm-ai/src/warp/assets/face_uv_atlas.bin"),
        "face_uv_atlas.bin",
        &mut hash,
    );
    println!("cargo:rustc-env=PM_EFFECT_PRODUCER_SHA256={:x}", hash.finalize());
}
