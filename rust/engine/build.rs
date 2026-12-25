// Build-time bindgen for system LibRaw (libraw 0.21+ / 0.22+).
// Cross-platform discovery:
//   - Linux:   system headers/libs (apt: libraw-dev libclang-dev, Arch: libraw clang)
//   - macOS:   Homebrew (/opt/homebrew or /usr/local) or LIBRAW_DIR
//   - Windows: vcpkg (%VCPKG_ROOT%/installed/<triplet>) or LIBRAW_DIR

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=LIBRAW_DIR");
    println!("cargo:rerun-if-env-changed=VCPKG_ROOT");
    println!("cargo:rerun-if-env-changed=HOMEBREW_PREFIX");

    let mut include_dirs: Vec<PathBuf> = Vec::new();
    let mut lib_dirs: Vec<PathBuf> = Vec::new();

    if let Ok(dir) = env::var("LIBRAW_DIR") {
        let root = PathBuf::from(dir);
        include_dirs.push(root.join("include"));
        lib_dirs.push(root.join("lib"));
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        for prefix in [
            env::var("HOMEBREW_PREFIX").ok(),
            Some("/opt/homebrew".to_string()),
            Some("/usr/local".to_string()),
        ]
        .into_iter()
        .flatten()
        {
            let root = PathBuf::from(&prefix);
            let inc = root.join("include");
            let lib = root.join("lib");
            if inc.join("libraw/libraw.h").exists() {
                include_dirs.push(inc);
            }
            if lib.exists() {
                lib_dirs.push(lib);
            }
        }
    } else if target_os == "windows" {
        for candidate in [
            env::var("VCPKG_ROOT").ok(),
            env::var("VCPKG_INSTALLATION_ROOT").ok(),
            Some(r"C:\vcpkg".to_string()),
        ]
        .into_iter()
        .flatten()
        {
            let triplet = env::var("VCPKG_DEFAULT_TRIPLET")
                .unwrap_or_else(|_| "x64-windows".to_string());
            let installed = PathBuf::from(&candidate).join("installed").join(triplet);
            let inc = installed.join("include");
            let lib = installed.join("lib");
            if inc.join("libraw/libraw.h").exists() {
                include_dirs.push(inc);
            }
            if lib.exists() {
                lib_dirs.push(lib);
            }
        }
    }

    for dir in &lib_dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    let raw_lib_name = if target_os == "windows" {
        if lib_dirs.iter().any(|d| d.join("raw.lib").exists()) {
            "raw"
        } else if lib_dirs.iter().any(|d| d.join("raw_r.lib").exists()) {
            "raw_r"
        } else if lib_dirs.iter().any(|d| d.join("libraw.lib").exists()) {
            "libraw"
        } else {
            "raw_r"
        }
    } else {
        "raw"
    };
    println!("cargo:rustc-link-lib={raw_lib_name}");

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        .allowlist_function("libraw_.*")
        .allowlist_type("libraw_.*")
        .allowlist_var("LIBRAW_.*")
        // libraw_data_t embeds huge structs; keep everything but don't derive Copy
        .derive_default(true);
    for dir in &include_dirs {
        builder = builder.clang_arg(format!("-I{}", dir.display()));
    }
    let bindings_path = out.join("libraw_bindings.rs");
    builder
        .generate()
        .expect("bindgen failed for libraw — need libclang and libraw headers")
        .write_to_file(&bindings_path)
        .expect("write bindings");
    println!("cargo:rustc-check-cfg=cfg(libraw_has_rawopcodes)");
    if let Ok(generated) = std::fs::read_to_string(&bindings_path) {
        if generated.contains("pub rawopcodes:") {
            println!("cargo:rustc-cfg=libraw_has_rawopcodes");
        }
    }
}
