// Build-time bindgen for system LibRaw (libraw 0.21+ / 0.22+).
// Cross-platform discovery:
//   - Linux:   system headers/libs (apt: libraw-dev libclang-dev, Arch: libraw clang)
//   - macOS:   Homebrew (/opt/homebrew or /usr/local) or LIBRAW_DIR
//   - Windows: vcpkg (%VCPKG_ROOT%/installed/<triplet>) or LIBRAW_DIR

use std::env;
use std::path::PathBuf;

fn windows_sdk(explicit: Option<PathBuf>) -> (PathBuf, &'static str) {
    let roots = if let Some(root) = explicit {
        vec![root]
    } else {
        let triplet = env::var("VCPKG_DEFAULT_TRIPLET").unwrap_or_else(|_| "x64-windows".into());
        [
            env::var_os("VCPKG_ROOT"),
            env::var_os("VCPKG_INSTALLATION_ROOT"),
            Some(r"C:\vcpkg".into()),
        ]
        .into_iter()
        .flatten()
        .filter(|root| !root.is_empty())
        .map(|root| PathBuf::from(root).join("installed").join(&triplet))
        .collect()
    };
    for root in &roots {
        if !root.join("include/libraw/libraw.h").is_file() {
            continue;
        }
        // Match bundle-native-deps.py: never mix headers, import libs or DLLs across roots.
        for name in ["libraw", "raw", "raw_r"] {
            let import = root.join(format!("lib/{name}.lib"));
            let runtime = root.join(format!("bin/{name}.dll"));
            if import.is_file() && runtime.is_file() {
                println!("cargo:rerun-if-changed={}", import.display());
                println!("cargo:rerun-if-changed={}", runtime.display());
                return (root.clone(), name);
            }
        }
    }
    panic!("Incomplete Windows LibRaw SDK in {roots:?}: need include/libraw/libraw.h and matching lib/*.lib + bin/*.dll");
}

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=LIBRAW_DIR");
    println!("cargo:rerun-if-env-changed=VCPKG_ROOT");
    println!("cargo:rerun-if-env-changed=VCPKG_INSTALLATION_ROOT");
    println!("cargo:rerun-if-env-changed=VCPKG_DEFAULT_TRIPLET");
    println!("cargo:rerun-if-env-changed=HOMEBREW_PREFIX");

    let mut include_dirs: Vec<PathBuf> = Vec::new();
    let mut lib_dirs: Vec<PathBuf> = Vec::new();

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let explicit = env::var_os("LIBRAW_DIR").filter(|s| !s.is_empty()).map(PathBuf::from);
    let mut raw_lib_name = "raw";
    if target_os == "windows" {
        let (root, name) = windows_sdk(explicit);
        include_dirs.push(root.join("include"));
        lib_dirs.push(root.join("lib"));
        raw_lib_name = name;
    } else if let Some(root) = explicit {
        include_dirs.push(root.join("include"));
        lib_dirs.push(root.join("lib"));
    } else if target_os == "macos" {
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
    }

    for dir in &lib_dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib={raw_lib_name}");

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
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
