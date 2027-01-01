//! Resolve shader constants from `pm_render_contract::gpu_abi` at build time.
use std::{collections::HashMap, env, fmt::Write, fs, path::PathBuf};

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

/// The standalone compositor declares typed WGSL overrides. Specialize them
/// once for both output formats, without passing unrelated globals to the GPU.
fn retouch_shader(source: &str, abi: &str) -> String {
    let constants: HashMap<_, _> = abi.lines().filter_map(|line| {
        let declaration = line.strip_prefix("const PM_")?;
        declaration.strip_prefix("RETOUCH_").unwrap_or(declaration).split_once(" = ")
    }).collect();
    let mut shader = String::with_capacity(source.len());
    for line in source.lines() {
        if let Some(key) = line.trim().strip_prefix("override ").and_then(|s| s.strip_suffix(';')) {
            let value = constants.get(key).unwrap_or_else(|| panic!("missing retouch ABI constant: {key}"));
            writeln!(shader, "const {key} = {value}").unwrap();
        } else {
            shader.push_str(line);
            shader.push('\n');
        }
    }
    shader
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../pm-render-contract/src/semantics.rs");
    println!("cargo:rerun-if-changed=../pm-render-contract/src/gpu_abi.rs");
    println!("cargo:rerun-if-changed=../pm-render-contract/src/eye_highlight.rs");
    println!("cargo:rerun-if-changed=../pm-render-contract/src/geometry.rs");
    println!("cargo:rerun-if-changed=src/shaders/retouch_composite.wgsl");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let abi = pm_render_contract::gpu_abi::emit_wgsl_abi_header();
    let retouch = include_str!("src/shaders/retouch_composite.wgsl");
    for (name, contents) in [
        ("shared_abi.wgsl", compact_wgsl_header(&abi)),
        ("retouch_composite.wgsl", retouch_shader(retouch, &abi)),
    ] {
        let dest = out_dir.join(name);
        if fs::read_to_string(&dest).ok().as_deref() != Some(contents.as_str()) {
            fs::write(&dest, contents).unwrap_or_else(|e| panic!("failed to write {name}: {e}"));
        }
    }
}
