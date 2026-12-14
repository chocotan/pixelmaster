use std::{
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result};
use pm_ai::model_manifest::{self, ModelManifest, ModelRecord};
use pm_ai::model_paths::{self, ModelPathsConfig};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "list".to_string());
    let mut model_dir = PathBuf::from("models");
    let mut allow_development_only = false;
    let mut print_files = false;
    let mut ids = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dir" => {
                model_dir = PathBuf::from(args.next().context("--dir 需要目录参数")?);
            }
            "--print-files" => print_files = true,
            "--allow-development-only" => allow_development_only = true,
            _ if arg.starts_with('-') => anyhow::bail!("未知参数: {arg}"),
            _ => ids.push(arg),
        }
    }

    anyhow::ensure!(
        !allow_development_only || command == "fetch",
        "--allow-development-only 仅适用于 fetch，不可用于发布"
    );
    anyhow::ensure!(
        !print_files || matches!(command.as_str(), "release-policy" | "release-check"),
        "--print-files 仅适用于发布预检与正式检查"
    );
    let manifest = model_manifest::manifest()?;
    let selected: Vec<&ModelRecord> = if ids.is_empty() {
        manifest.models.iter().collect()
    } else {
        ids.iter()
            .map(|id| {
                manifest
                    .models
                    .iter()
                    .find(|model| model.id == *id)
                    .with_context(|| format!("模型 id 未登记: {id}"))
            })
            .collect::<Result<_>>()?
    };

    match command.as_str() {
        "list" => {
            println!(
                "模型清单 schema={}，复核日期={}",
                manifest.schema_version, manifest.reviewed_at
            );
            for model in selected {
                println!(
                    "{:<34} {:<16} {:>8.1} MiB  {}",
                    model.id,
                    model.compliance.approval,
                    model.artifact.bytes as f64 / 1024.0 / 1024.0,
                    model.task
                );
            }
        }
        "verify" => {
            let cfg = model_paths::load_config()?;
            for model in selected {
                check_mapping(&cfg, model)?;
                let path = model_paths::resolve_model_file(&model_dir, &model.filename);
                model_manifest::verify_file(model, &path)?;
                println!("校验通过  {}  {}", model.id, path.display());
            }
        }
        "fetch" => {
            let cfg = model_paths::load_config()?;
            for model in selected {
                check_mapping(&cfg, model)?;
                fetch_model(model, &model_dir)?;
            }
        }
        "release-policy" | "release-check" => {
            let verify = command == "release-check";
            let files = check_package(&manifest, &model_dir, &ids, verify)?;
            if print_files {
                println!("{}", serde_json::to_string(&files)?);
            } else {
                println!("模型清单完整性检查通过（{} 个文件）", files.len());
            }
        }
        _ => anyhow::bail!(
            "用法: modelctl <list|verify|fetch|release-policy|release-check> [--dir models] [--print-files] [--allow-development-only] [model-id ...]"
        ),
    }
    Ok(())
}

fn check_mapping(cfg: &ModelPathsConfig, model: &ModelRecord) -> Result<()> {
    let entry = cfg
        .pretrained
        .values()
        .chain(cfg.custom.values())
        .find(|entry| entry.filename == model.filename)
        .with_context(|| format!("{} 缺少模型路径登记", model.id))?;
    anyhow::ensure!(
        entry.manifest_id.as_deref() == Some(&model.id),
        "{} 的 manifestId 与文件名不符", model.id
    );
    if let Some(data_path) = &entry.data_path {
        anyhow::ensure!(
            model.artifact.external_data.keys().any(|name| {
                Path::new(&entry.path).with_file_name(name) == Path::new(data_path)
            }),
            "{} 的外部权重未登记或路径不符: {data_path}", model.id
        );
    }
    Ok(())
}

// Explicit IDs add to the package. They cannot exclude required or installed files.
fn check_package(
    manifest: &ModelManifest,
    model_dir: &Path,
    ids: &[String],
    verify: bool,
) -> Result<Vec<PathBuf>> {
    anyhow::ensure!(std::env::var_os("PM_MODEL_PATHS_CONFIG").is_none(), "发布禁止覆盖模型路径配置");
    let cfg = model_paths::load_config()?;
    anyhow::ensure!(cfg.models_dir == "models", "发布目录必须与桌面端 models 一致");
    let mut files = Vec::new();
    let mut failures = Vec::new();
    if let Err(error) = model_manifest::release_check(manifest) {
        failures.push(error.to_string());
    }
    if !verify && !failures.is_empty() {
        anyhow::bail!("模型清单检查失败\n{}", failures.join("\n"));
    }
    for entry in cfg.pretrained.values().chain(cfg.custom.values()) {
        anyhow::ensure!(
            Path::new(&entry.path).file_name().and_then(|s| s.to_str()) == Some(entry.filename.as_str()),
            "发布路径与文件名不符: {}", entry.path
        );
        let path = model_paths::resolve_model_file(model_dir, &entry.filename);
        if !entry.required && !path_exists(&path) {
            continue;
        }
        if !manifest.models.iter().any(|m| {
            m.filename == entry.filename && Some(m.id.as_str()) == entry.manifest_id.as_deref()
        }) {
            failures.push(format!("发布模型未登记或路径错配: {}", path.display()));
        }
    }
    for model in &manifest.models {
        let path = model_paths::resolve_model_file(model_dir, &model.filename);
        let configured = cfg.pretrained.values().chain(cfg.custom.values())
            .any(|e| e.required && e.filename == model.filename);
        if model.required || configured || ids.contains(&model.id) || path_exists(&path) {
            let start = files.len();
            files.push(path.clone());
            for name in model.artifact.external_data.keys() {
                files.push(path.with_file_name(name));
            }
            if let Err(error) = check_mapping(&cfg, model)
                .and_then(|_| check_bundle_paths(model_dir, &files[start..], verify))
                .and_then(|_| if verify { model_manifest::verify_file(model, &path) } else { Ok(()) })
            {
                failures.push(format!("{}: {error:#}", model.id));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "发布检查失败\n{}", failures.join("\n"));
    files.sort();
    files.dedup();
    Ok(files)
}

fn check_bundle_paths(model_dir: &Path, files: &[PathBuf], verify: bool) -> Result<()> {
    for path in files {
        let rel = path.strip_prefix(model_dir)?;
        anyhow::ensure!(
            rel.parent() == Some(Path::new("../ml/exports/body_condition_v1"))
                || rel.parent() == Some(Path::new("../ml/exports/retouch"))
                || rel.components().all(|c| matches!(c, std::path::Component::Normal(_))),
            "非法模型路径: {}", path.display()
        );
        let mut part = model_dir.to_path_buf();
        for component in std::iter::once(None).chain(rel.components().map(Some)) {
            if let Some(c) = component {
                part.push(c);
            }
            match part.symlink_metadata() {
                Ok(meta) => anyhow::ensure!(!meta.is_symlink(), "发布路径不能是链接: {}", part.display()),
                Err(e) if !verify && e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e).with_context(|| format!("无法检查发布路径: {}", part.display())),
            }
        }
    }
    Ok(())
}

fn path_exists(path: &Path) -> bool {
    !matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

fn fetch_model(model: &ModelRecord, model_dir: &Path) -> Result<()> {
    anyhow::ensure!(model.artifact.bytes > 0 && !model.artifact.sha256.is_empty(),
        "{} 的 artifact 尚待实际 candidate；source URL 仅为源码，不能下载为模型", model.id);
    let destination = model_paths::target_model_file(model_dir, &model.filename);
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("创建模型目录失败: {}", parent.display()))?;
    }
    if destination.exists() && model_manifest::verify_file(model, &destination).is_ok() {
        println!("已存在且校验通过  {}", model.id);
        return Ok(());
    }

    let temp_dir = destination.parent().unwrap_or(model_dir);
    let temporary = temp_dir.join(format!(".{}.{}.part", model.filename, std::process::id()));
    let backup = temp_dir.join(format!(".{}.{}.backup", model.filename, std::process::id()));
    let _ = std::fs::remove_file(&temporary);
    let _ = std::fs::remove_file(&backup);

    println!("下载 {} <- {}", model.id, model.source.url);
    let status = Command::new("curl")
        .args(["--fail", "--location", "--retry", "3", "--output"])
        .arg(&temporary)
        .arg(&model.source.url)
        .status()
        .context("执行 curl 失败")?;
    if !status.success() {
        let _ = std::fs::remove_file(&temporary);
        anyhow::bail!("下载失败: {}", model.id);
    }
    if let Err(error) = model_manifest::verify_file(model, &temporary) {
        let _ = std::fs::remove_file(&temporary);
        return Err(error).context(format!("下载产物校验失败: {}", model.id));
    }

    if destination.exists() {
        std::fs::rename(&destination, &backup)
            .with_context(|| format!("备份旧模型失败: {}", destination.display()))?;
    }
    if let Err(error) = std::fs::rename(&temporary, &destination) {
        if backup.exists() {
            let _ = std::fs::rename(&backup, &destination);
        }
        return Err(error).context(format!("安装模型失败: {}", destination.display()));
    }
    let _ = std::fs::remove_file(&backup);
    println!("安装完成  {}  {}", model.id, destination.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_body_candidates_fail_before_filesystem_or_network_access() {
        for filename in ["body_shaping_v1.onnx", "body_shaping_local_v1.onnx"] {
            let model = model_manifest::find_by_filename(filename).unwrap();
            let error = fetch_model(&model, Path::new("unused-pending-model-download")).unwrap_err();
            assert!(error.to_string().contains("artifact 尚待实际 candidate"));
        }
    }
}
