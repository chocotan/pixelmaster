//! Build identity for the shipped renderer and retouch implementation (never model weights).
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path};

fn source_file(root: &Path, path: &Path, hash: &mut Sha256) {
    println!("cargo:rerun-if-changed={}", path.display());
    let label = path
        .strip_prefix(root)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/");
    let bytes = fs::read(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    // Distinguish identically named modules and delimit both variable-length fields.
    hash.update((label.len() as u64).to_le_bytes());
    hash.update(label.as_bytes());
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn source_tree(root: &Path, dir: &Path, extensions: &[&str], hash: &mut Sha256) {
    // Watch the directory too so an added or removed module changes the producer.
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            source_tree(root, &path, extensions, hash);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| extensions.contains(&e))
        {
            source_file(root, &path, hash);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = std::path::PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.parent().unwrap().parent().unwrap();
    let mut hash = Sha256::new();
    let sources = &["rs", "wgsl"];
    for tree in [
        "rust/pm-sdk/src",
        "rust/engine/src",
        "rust/pm-ai/src",
        "rust/pm-render-contract/src",
    ] {
        source_tree(root, &root.join(tree), sources, &mut hash);
    }
    for file in [
        "rust/pm-ai/src/warp/assets/face_uv_atlas.bin",
        "config/model-manifest.json",
        "config/model-paths.json",
        "ml/config/body_parsing/goliath29_v1.json",
        "ml/config/body_parsing/retouch_mask_v1.json",
    ] {
        source_file(root, &root.join(file), &mut hash);
    }
    if env::var_os("CARGO_FEATURE_LOCAL_RETOUCH").is_some() {
        source_file(root, &root.join("config/local-retouch.json"), &mut hash);
    }
    if env::var_os("CARGO_FEATURE_WGPU_BACKEND").is_some() {
        source_tree(
            root,
            &root.join("rust/pm-gpu-engine/src"),
            sources,
            &mut hash,
        );
        source_file(root, &root.join("rust/pm-gpu-engine/build.rs"), &mut hash);
        // Only data embedded in the GPU renderer. No documentation or runtime model directory.
        source_tree(
            root,
            &root.join("rust/pm-gpu-engine/assets"),
            &["bin", "f32le", "l8", "lut", "png", "rgb"],
            &mut hash,
        );
    }
    println!(
        "cargo:rustc-env=PM_EFFECT_PRODUCER_SHA256={:x}",
        hash.finalize()
    );
}
