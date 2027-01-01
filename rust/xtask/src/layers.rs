//! Check direct dependencies for every target, even on an offline build host.

use anyhow::{Context, Result};
use std::{fs, path::Path};
use toml::{Table, Value};

/// Direct internal edges plus the three runtime families we isolate. Keep
/// pm-ai → pm-engine one-way even though both live in the same layer.
fn imports(package: &str) -> Option<&'static [&'static str]> {
    Some(match package {
        "pm-domain" | "pm-render-contract" | "pm-cache" | "xtask" => &[],
        "pm-gpu-engine" => &["pm-cache", "pm-render-contract", "wgpu"],
        "pm-engine" => &["pm-cache", "pm-render-contract", "pm-gpu-engine", "wgpu"],
        "pm-ai" => &[
            "pm-domain",
            "pm-cache",
            "pm-render-contract",
            "pm-gpu-engine",
            "pm-engine",
            "ort",
            "wgpu", // GPU tests
        ],
        "pm-sdk" => &[
            "pm-cache",
            "pm-render-contract",
            "pm-engine",
            "pm-ai",
            "wgpu",
        ],
        // The desktop shares a device with the renderer for direct display.
        "pm-desktop" => &[
            "pm-cache",
            "pm-render-contract",
            "pm-gpu-engine",
            "pm-engine",
            "pm-sdk",
            "wgpu",
            "egui",
        ],
        "pm-cli" => &["pm-engine", "pm-sdk"],
        _ => return None,
    })
}

fn boundary(package: &str) -> Option<&str> {
    if imports(package).is_some() {
        return Some(package);
    }
    // egui-wgpu, wgpu_core and ort-sys belong to their runtime family.
    package
        .split(['-', '_'])
        .next()
        .filter(|name| matches!(*name, "egui" | "wgpu" | "ort"))
}

fn manifest(path: &Path) -> Result<Table> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

// Include every target. Filtering by host cfg would miss regressions on
// the other release platforms.
fn dependency_tables(doc: &Table) -> impl Iterator<Item = (String, &Table)> {
    let targets = doc
        .get("target")
        .and_then(Value::as_table)
        .into_iter()
        .flatten();
    let targets =
        targets.filter_map(|(cfg, value)| Some((format!("target.'{cfg}'."), value.as_table()?)));
    std::iter::once((String::new(), doc))
        .chain(targets)
        .flat_map(|(prefix, scope)| {
            ["dependencies", "build-dependencies", "dev-dependencies"]
                .into_iter()
                .filter_map(move |section| {
                    Some((
                        format!("{prefix}{section}"),
                        scope.get(section)?.as_table()?,
                    ))
                })
        })
}

/// Cargo applies a package rename at the declaration, including an inherited
/// workspace declaration. The key used by the importing crate can differ.
fn package_name<'a>(alias: &'a str, dep: &'a Value, workspace: &'a Value) -> Result<&'a str> {
    let spec = if dep.get("workspace").and_then(Value::as_bool) == Some(true) {
        workspace
            .get("dependencies")
            .and_then(|d| d.get(alias))
            .with_context(|| format!("missing workspace.dependencies.{alias}"))?
    } else {
        dep
    };
    Ok(spec.get("package").and_then(Value::as_str).unwrap_or(alias))
}

pub(super) fn violations(root: &Path) -> Result<Vec<String>> {
    let workspace = manifest(&root.join("Cargo.toml"))?;
    let workspace = workspace.get("workspace").context("missing [workspace]")?;
    let members = workspace
        .get("members")
        .and_then(Value::as_array)
        .context("missing workspace.members")?;
    let mut violations = Vec::new();
    for member in members {
        let dir = member.as_str().context("invalid workspace member path")?;
        let path = format!("{dir}/Cargo.toml");
        let doc = manifest(&root.join(&path))?;
        let package = doc
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
            .with_context(|| format!("{path} has no package name"))?;
        let allowed = imports(package)
            .with_context(|| format!("{path}: define dependency boundaries for {package}"))?;

        for (section, dependencies) in dependency_tables(&doc) {
            for (alias, dep) in dependencies {
                let name = package_name(alias, dep, workspace)?;
                if boundary(name).is_some_and(|dep| !allowed.contains(&dep)) {
                    violations.push(format!(
                        "{path} [{section}] {package} cannot depend on {name} (key '{alias}')"
                    ));
                }
            }
        }
    }
    Ok(violations)
}
