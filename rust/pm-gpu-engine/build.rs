//! Generates `$OUT_DIR/shared_abi.wgsl` from `pm_render_contract::gpu_abi`.
use std::{env, fs, path::PathBuf};

/// Pack independent `const ...;` declarations onto compact lines so assembled
/// shaders (including S6 tiled shaders with a 350-line budget) stay concise
/// while preserving every generated `PM_*` constant declaration verbatim.
fn compact_wgsl_header(raw: &str) -> String {
    const CONSTS_PER_LINE: usize = 12;
    let mut out = String::with_capacity(raw.len());
    let mut group: Vec<&str> = Vec::with_capacity(CONSTS_PER_LINE);
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains("//") {
            if !group.is_empty() {
                out.push_str(&group.join(" "));
                out.push('\n');
                group.clear();
            }
            out.push_str(trimmed);
            out.push('\n');
            continue;
        }
        group.push(trimmed);
        if group.len() >= CONSTS_PER_LINE {
            out.push_str(&group.join(" "));
            out.push('\n');
            group.clear();
        }
    }
    if !group.is_empty() {
        out.push_str(&group.join(" "));
        out.push('\n');
    }
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../pm-render-contract/src/semantics.rs");
    println!("cargo:rerun-if-changed=../pm-render-contract/src/gpu_abi.rs");
    println!("cargo:rerun-if-changed=../pm-render-contract/src/geometry.rs");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let header = compact_wgsl_header(&pm_render_contract::gpu_abi::emit_wgsl_abi_header());
    let dest = out_dir.join("shared_abi.wgsl");
    if fs::read_to_string(&dest).ok().as_deref() != Some(header.as_str()) {
        fs::write(&dest, header).expect("failed to write shared_abi.wgsl");
    }
}
