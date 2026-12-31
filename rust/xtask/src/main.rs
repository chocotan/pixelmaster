//! Workspace quality gates: layered dependency architecture & i18n coverage checks.

use anyhow::{bail, Context, Result};
use std::collections::HashSet;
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
        Some("translations") => check_translations(&repo_root()),
        Some("baseline-run") => baseline_run(&repo_root()),
        Some(other) => bail!("unknown xtask subcommand: {other}"),
        None => {
            println!("Usage: cargo run -p xtask -- <arch-check|translations|baseline-run>");
            Ok(())
        }
    }
}

fn baseline_run(root: &Path) -> Result<()> {
    arch_check(root)?;
    check_translations(root)?;
    for args in [
        &["test", "--locked", "-p", "pm-gpu-engine", "--test", "shaders"][..],
        &["test", "--locked", "-p", "pm-desktop", "--bin", "pm-desktop", "ui_review_tests"][..],
    ] {
        let status = std::process::Command::new("cargo")
            .args(args)
            .current_dir(root)
            .status()
            .with_context(|| format!("run cargo {}", args.join(" ")))?;
        anyhow::ensure!(status.success(), "cargo {} failed ({status})", args.join(" "));
    }
    println!("[baseline-run] PASS: arch-check, translations, shaders, and headless ui_review_tests succeeded");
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

fn arch_check(root: &Path) -> Result<()> {
    // 1. Enforce strict unidirectional crate dependency boundaries.
    let rules: &[(&str, &[&str])] = &[
        ("rust/pm-render-contract/Cargo.toml", &["egui", "wgpu", "ort", "pm-engine", "pm-sdk"]),
        ("rust/pm-cache/Cargo.toml", &["egui", "wgpu", "ort", "pm-engine", "pm-sdk"]),
        ("rust/pm-domain/Cargo.toml", &["egui", "wgpu", "ort", "pm-sdk"]),
        ("rust/pm-gpu-engine/Cargo.toml", &["egui", "ort", "pm-sdk", "pm-ai"]),
        ("rust/engine/Cargo.toml", &["egui", "ort", "pm-sdk", "pm-ai"]),
        ("rust/pm-ai/Cargo.toml", &["egui", "pm-sdk"]),
    ];
    let mut violations = Vec::new();
    for (manifest_rel, forbidden) in rules {
        let path = root.join(manifest_rel);
        let text = fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let doc: toml::Value = toml::from_str(&text)?;
        for section in ["dependencies", "build-dependencies"] {
            if let Some(table) = doc.get(section).and_then(|v| v.as_table()) {
                for dep in table.keys() {
                    if forbidden.iter().any(|f| dep.starts_with(f)) {
                        violations.push(format!("{manifest_rel} [{section}] forbidden dependency '{dep}'"));
                    }
                }
            }
        }
    }

    // 2. Guard against uncached `create_compute_pipeline(... cache: None)` regressions in `pm-gpu-engine/src`.
    let gpu_src = root.join("rust/pm-gpu-engine/src");
    let mut files = Vec::new();
    collect_rs_files(&gpu_src, &mut files)?;
    for path in files {
        let name = path.to_string_lossy();
        if name.ends_with("tests.rs") || name.contains("_tests/") || name.contains("product_trace.rs") {
            continue;
        }
        let content = fs::read_to_string(&path)?;
        let prod = content.split("#[cfg(test)]").next().unwrap_or(&content);
        let lines: Vec<&str> = prod.lines().collect();
        for i in 0..lines.len() {
            if lines[i].contains("create_compute_pipeline(") || lines[i].contains("create_render_pipeline(") {
                let end = (i + 12).min(lines.len());
                let window = lines[i..end].join("\n");
                if window.contains("cache: None") {
                    violations.push(format!(
                        "{}:{}: pipeline descriptor passes `cache: None` instead of `PipelineCache`",
                        path.strip_prefix(root).unwrap_or(&path).display(),
                        i + 1
                    ));
                }
            }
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

fn check_translations(root: &Path) -> Result<()> {
    let en_path = root.join("rust/pm-desktop/src/i18n/en.rs");
    let en_src = fs::read_to_string(&en_path)?;
    let mut en_keys: HashSet<String> = HashSet::new();
    for line in en_src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("(\"") {
            if let Some(rest) = trimmed.strip_prefix("(\"") {
                if let Some(end_q) = rest.find('"') {
                    en_keys.insert(rest[..end_q].to_string());
                }
            }
        }
    }

    let desktop_src = root.join("rust/pm-desktop/src");
    let mut files = Vec::new();
    collect_rs_files(&desktop_src, &mut files)?;
    let mut used_keys = HashSet::new();
    for path in files {
        let name = path.to_string_lossy();
        if name.contains("/i18n/") {
            continue;
        }
        let content = fs::read_to_string(&path)?;
        let prod = content.split("#[cfg(test)]").next().unwrap_or(&content);
        for pat in ["tr(\"", "tr_str(\""] {
            let mut rest = prod;
            while let Some(pos) = rest.find(pat) {
                rest = &rest[pos + pat.len()..];
                // Take simple single-line literal up to unescaped quote
                let mut key = String::new();
                let mut chars = rest.chars();
                while let Some(ch) = chars.next() {
                    if ch == '\\' {
                        if let Some(next) = chars.next() {
                            key.push('\\');
                            key.push(next);
                        }
                    } else if ch == '"' {
                        break;
                    } else if ch == '\n' {
                        key.clear();
                        break;
                    } else {
                        key.push(ch);
                    }
                }
                if key.chars().any(|c| !c.is_ascii()) {
                    used_keys.insert(key);
                }
            }
        }
    }

    let mut missing: Vec<String> = used_keys.difference(&en_keys).cloned().collect();
    missing.sort();
    println!(
        "[translations] checked {} en.rs entries, {} Chinese tr() literals, {} missing",
        en_keys.len(),
        used_keys.len(),
        missing.len()
    );
    if !missing.is_empty() {
        for m in missing.iter().take(40) {
            eprintln!("[translations] MISSING: {m}");
        }
        if missing.len() > 40 {
            eprintln!("[translations] ... and {} more", missing.len() - 40);
        }
        bail!("translations check failed with {} missing key(s)", missing.len());
    }
    Ok(())
}
