//! Workspace quality gates: layered dependency architecture & i18n coverage checks.

use anyhow::{bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("rust/xtask lives two levels below repo root")
        .to_path_buf()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("arch-check") => arch_check(&repo_root()),
        Some("translations") => translations::check(&repo_root()),
        Some("baseline-run") => baseline_run(&repo_root()),
        Some(other) => bail!("unknown xtask subcommand: {other}"),
        None => {
            println!("Usage: cargo run -p xtask -- <arch-check|translations|baseline-run>");
            Ok(())
        }
    }
}

fn baseline_run(root: &Path) -> Result<()> {
    let python = std::env::var_os("PYTHON")
        .unwrap_or_else(|| if cfg!(windows) { "python" } else { "python3" }.into());
    let status = std::process::Command::new(python)
        .args(["scripts/qa.py", "fast"])
        .current_dir(root)
        .status()
        .context("run unified desktop checks")?;
    anyhow::ensure!(status.success(), "acceptance failed ({status})");
    Ok(())
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

mod layers;
mod syntax;
mod translations;

fn arch_check(root: &Path) -> Result<()> {
    let mut violations = layers::violations(root)?;

    use syn::visit::Visit;
    let mut files = Vec::new();
    collect_rs_files(&root.join("rust/pm-gpu-engine/src"), &mut files)?;
    files.sort();
    for path in files {
        if path
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s == "tests" || s.ends_with("_tests"))
            || path.ends_with("core/portrait/product_trace.rs")
        {
            continue;
        }
        let file = syntax::parse(&path)?;
        if !syntax::test_only(&file.attrs) {
            syntax::PipelineCaches {
                file: path.strip_prefix(root)?,
                violations: &mut violations,
            }
            .visit_file(&file);
        }
    }

    if !violations.is_empty() {
        for v in &violations {
            eprintln!("[arch-check] FAIL: {v}");
        }
        bail!("arch-check found {} violation(s)", violations.len());
    }
    println!("[arch-check] PASS: all dependency layers and pipeline caches verified");
    Ok(())
}
