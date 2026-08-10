use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    for path in [
        "scripts/build-halide-pipeline.sh",
        "src-tauri/pm-halide-worker/halide/CMakeLists.txt",
        "src-tauri/pm-halide-worker/halide/aot-manifest.toml",
        "src-tauri/pm-halide-worker/halide/resource-budget.toml",
        "src-tauri/pm-halide-worker/halide/generator/pm_generators.cpp",
        "src-tauri/pm-halide-worker/halide/generator/source_cache.cpp",
        "src-tauri/pm-halide-worker/halide/generator/ai_host.cpp",
        "src-tauri/pm-halide-worker/halide/generator/warp_cache.cpp",
        "src-tauri/pm-halide-worker/halide/generator/render.cpp",
        "src-tauri/pm-halide-worker/halide/runtime/candidate_bridge.cpp",
        "src-tauri/pm-halide-worker/halide/runtime/source_bridge.cpp",
        "src-tauri/pm-halide-worker/halide/runtime/ai_bridge.cpp",
        "src-tauri/pm-halide-worker/halide/tests/generator_contract.cpp",
    ] {
        println!("cargo:rerun-if-changed={}", repo_root.join(path).display());
    }
    println!("cargo:rerun-if-env-changed=PM_HALIDE_ARCHIVE");
    println!("cargo:rerun-if-env-changed=PM_HALIDE_ROOT");
    if let Some(archive) = env::var_os("PM_HALIDE_ARCHIVE") {
        println!(
            "cargo:rerun-if-changed={}",
            PathBuf::from(archive).display()
        );
    }
    if let Some(root) = env::var_os("PM_HALIDE_ROOT") {
        let root = PathBuf::from(root);
        for relative in [
            "lib/libHalide.a",
            "lib/libHalide.so.21.0.0",
            "include/Halide.h",
            "include/HalideRuntime.h",
            "include/HalideBuffer.h",
            "lib/cmake/Halide/HalideConfig.cmake",
            "share/doc/Halide/LICENSE.txt",
            "bin/gengen",
            "bin/get_host_target",
        ] {
            println!("cargo:rerun-if-changed={}", root.join(relative).display());
        }
    }

    if env::var_os("CARGO_FEATURE_HALIDE_AOT").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("halide-u4");
    let status = Command::new("bash")
        .arg(repo_root.join("scripts/build-halide-pipeline.sh"))
        .arg("--out")
        .arg(&out_dir)
        .current_dir(repo_root)
        .status()
        .expect("failed to launch scripts/build-halide-pipeline.sh");
    if !status.success() {
        panic!("Halide U4 AOT build failed with {status}");
    }

    let native_dir = out_dir.join("cmake");
    require_file(&native_dir.join("libpm_halide_u1.a"));
    println!("cargo:rustc-link-search=native={}", native_dir.display());
    println!("cargo:rustc-link-lib=static=pm_halide_u1");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=pthread");
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-link-arg=-Wl,--exclude-libs,ALL");
    println!(
        "cargo:rustc-env=PM_HALIDE_AOT_BUILD_DIR={}",
        out_dir.display()
    );
}

fn require_file(path: &Path) {
    if !path.is_file() {
        panic!(
            "required Halide AOT artifact is missing: {}",
            path.display()
        );
    }
}
