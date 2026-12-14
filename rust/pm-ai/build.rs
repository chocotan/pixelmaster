use std::{fs, io};

fn main() -> io::Result<()> {
    println!("cargo:rustc-check-cfg=cfg(pm_dev_manifest)");
    println!("cargo:rerun-if-changed=build.rs");
    if !cfg!(debug_assertions) {
        return Ok(());
    }

    const DEV: &str = "../../config/model-manifest.development.json";
    match fs::symlink_metadata(DEV) {
        Ok(_) => {
            println!("cargo:rerun-if-changed={DEV}");
            println!("cargo:rustc-cfg=pm_dev_manifest");
        }
        // Watch for creation without forcing a rebuild on every clean-checkout build.
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            println!("cargo:rerun-if-changed=../../config");
        }
        Err(e) => return Err(e),
    }
    Ok(())
}
