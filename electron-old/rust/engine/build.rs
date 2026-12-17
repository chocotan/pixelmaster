// Use matching LibRaw headers and libraries. Never mix a pinned Windows SDK with vcpkg.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=LIBRAW_DIR");
    println!("cargo:rerun-if-env-changed=VCPKG_ROOT");
    println!("cargo:rerun-if-env-changed=HOMEBREW_PREFIX");

    let mut include_dirs: Vec<PathBuf> = Vec::new();
    let mut lib_dirs: Vec<PathBuf> = Vec::new();

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let prepared = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("../../build")
        .join(match target_os.as_str() {
            "windows" => "libraw-0.22.3-win32",
            "linux" => "libraw-0.22.3-linux",
            _ => "libraw-system",
        });
    let root = env::var_os("LIBRAW_DIR")
        .map(PathBuf::from)
        .or_else(|| prepared.is_dir().then_some(prepared));
    if let Some(root) = &root {
        assert!(
            root.join("include/libraw/libraw.h").is_file(),
            "LibRaw headers missing in {}",
            root.display()
        );
        include_dirs.push(root.join("include"));
        lib_dirs.push(root.join("lib"));
    }

    if root.is_none() && target_os == "macos" {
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
    } else if root.is_none() && target_os == "windows" {
        for candidate in [
            env::var("VCPKG_ROOT").ok(),
            env::var("VCPKG_INSTALLATION_ROOT").ok(),
            Some(r"C:\vcpkg".to_string()),
        ]
        .into_iter()
        .flatten()
        {
            let triplet =
                env::var("VCPKG_DEFAULT_TRIPLET").unwrap_or_else(|_| "x64-windows".to_string());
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
    if target_os == "windows" {
        let name = ["libraw", "raw_r", "raw"]
            .into_iter()
            .find(|name| {
                lib_dirs
                    .iter()
                    .any(|d| d.join(format!("{name}.lib")).is_file())
            })
            .expect("Missing LibRaw import library. Run python scripts/prepare-libraw.py");
        println!("cargo:rustc-link-lib={name}");
    } else if target_os == "linux" && lib_dirs.iter().any(|d| d.join("libraw_r.a").is_file()) {
        // The old system .so can have the same SONAME as the pinned release.
        println!("cargo:rustc-link-lib=static=raw_r");
        for dep in ["stdc++", "jpeg", "z", "lcms2", "gomp"] {
            println!("cargo:rustc-link-lib={dep}");
        }
        println!(
            "cargo:rerun-if-changed={}",
            lib_dirs[0].join("libraw_r.a").display()
        );
    } else {
        println!("cargo:rustc-link-lib=raw");
    }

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
    builder
        .generate()
        .expect("bindgen failed for libraw — need libclang and libraw headers")
        .write_to_file(out.join("libraw_bindings.rs"))
        .expect("write bindings");
}
