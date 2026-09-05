// Build-time bindgen for system LibRaw (libraw 0.22+).
// Requires: libclang, libraw headers (Arch: pacman -S libraw clang).

use std::env;
use std::path::PathBuf;

fn generate_c_api_header(manifest_dir: &PathBuf) {
    let header = manifest_dir.join("../../qt/include/pm_engine.h");
    cbindgen::generate(manifest_dir)
        .expect("cbindgen failed for pm-engine C API")
        .write_to_file(header);
}

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=src/capi.rs");
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    println!("cargo:rustc-link-lib=raw");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    generate_c_api_header(&manifest_dir);

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindgen::Builder::default()
        .header("wrapper.h")
        .allowlist_function("libraw_.*")
        .allowlist_type("libraw_.*")
        .allowlist_var("LIBRAW_.*")
        // libraw_data_t embeds huge structs; keep everything but don't derive Copy
        .derive_default(true)
        .generate()
        .expect("bindgen failed for libraw — need libclang and libraw headers")
        .write_to_file(out.join("libraw_bindings.rs"))
        .expect("write bindings");
}
