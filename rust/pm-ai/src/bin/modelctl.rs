use std::{
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result};
use pm_ai::model_manifest::{self, ModelRecord};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "list".to_string());
    let mut model_dir = PathBuf::from("models");
    let mut allow_development_only = false;
    let mut ids = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dir" => {
                model_dir = PathBuf::from(args.next().context("--dir 需要目录参数")?);
            }
            "--allow-development-only" => allow_development_only = true,
            _ if arg.starts_with('-') => anyhow::bail!("未知参数: {arg}"),
            _ => ids.push(arg),
        }
    }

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
            println!("模型清单 schema={}，复核日期={}", manifest.schema_version, manifest.reviewed_at);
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
            for model in selected {
                let path = pm_ai::model_paths::resolve_model_file(&model_dir, &model.filename);
                model_manifest::verify_file(model, &path)?;
                println!("校验通过  {}  {}", model.id, path.display());
            }
        }
        "fetch" => {
            std::fs::create_dir_all(&model_dir)
                .with_context(|| format!("创建模型目录失败: {}", model_dir.display()))?;
            for model in selected {
                if model.compliance.approval != "approved" && !allow_development_only {
                    anyhow::bail!(
                        "{} 仅允许研发使用；明确接受风险后添加 --allow-development-only",
                        model.id
                    );
                }
                fetch_model(model, &model_dir)?;
            }
        }
        "release-check" => {
            model_manifest::release_check(&manifest)?;
            println!("模型商业发布门禁通过");
        }
        _ => anyhow::bail!(
            "用法: modelctl <list|verify|fetch|release-check> [--dir models] [--allow-development-only] [model-id ...]"
        ),
    }
    Ok(())
}

fn fetch_model(model: &ModelRecord, model_dir: &Path) -> Result<()> {
    anyhow::ensure!(model.artifact.bytes > 0 && !model.artifact.sha256.is_empty(),
        "{} 的 artifact 尚待实际 candidate；source URL 仅为源码，不能下载为模型", model.id);
    let destination = pm_ai::model_paths::target_model_file(model_dir, &model.filename);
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
