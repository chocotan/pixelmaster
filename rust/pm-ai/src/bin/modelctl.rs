use std::{
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result};
use pm_ai::model_manifest::{self, ModelArtifact, ModelManifest, ModelRecord};
use pm_ai::model_paths::{self, ModelPathsConfig, RuntimeModelEntry};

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
    let mut manifest = model_manifest::manifest()?;
    let catalog = model_paths::ModelCatalogSnapshot::capture_runtime()?;
    if command != "verify-retouch" {
        catalog.validate_analysis(pm_ai::analyzer::AnalysisScope::Full)?;
    }
    for (filename, selected) in catalog.selected_analysis_records() {
        if let Some(model) = manifest.models.iter_mut().find(|m| m.filename == filename) {
            *model = selected.clone();
        }
    }
    // The embedded registry is already validated. Check packaging on the resolved set.
    manifest.analysis_versions.clear();
    let selected: Vec<&ModelRecord> = if ids.is_empty() || command == "verify-retouch" {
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
        "verify-retouch" => {
            let entries = if ids.is_empty() {
                manifest.retouch_releases.keys().collect::<Vec<_>>()
            } else {
                ids.iter().collect()
            };
            for key in entries {
                let release = manifest
                    .retouch_releases
                    .get(key)
                    .with_context(|| format!("精修预设未登记在发布清单中: {key}"))?;
                let binding = catalog
                    .verified_retouch_binding(&model_dir, key)
                    .map_err(anyhow::Error::msg)?;
                model_manifest::verify_file_integrity(&release.model, &binding.path)?;
                release.verify_report_integrity(
                    &model_dir.join("retouch").join(&release.report_filename),
                )?;
                println!("校验通过  {key}  {}", binding.path.display());
            }
        }
        "verify" => {
            let cfg = model_paths::load_config()?;
            for model in selected {
                check_mapping(&cfg, model)?;
                let path = model_paths::resolve_model_file(&model_dir, &model.filename);
                model_manifest::verify_file_integrity(model, &path)?;
                println!("校验通过  {}  {}", model.id, path.display());
            }
        }
        "fetch" => {
            let cfg = model_paths::load_config()?;
            for model in selected {
                check_mapping(&cfg, model)?;
                // Optional local exports have no download URL. Explicit requests still check installation.
                if ids.is_empty() && !model.required && model.source.url.starts_with("repo:") {
                    continue;
                }
                fetch_model(model, &model_dir)?;
            }
        }
        "release-policy" | "release-check" => {
            let verify = command == "release-check";
            let files = check_package(&manifest, &model_dir, &ids, verify)?;
            if print_files {
                println!("{}", serde_json::to_string(&files)?);
            } else {
                let phase = if verify { "发布文件检查" } else { "下载前许可预检" };
                println!("{phase}通过（{} 个文件）", files.len());
            }
        }
        _ => anyhow::bail!(
            "用法: modelctl <list|verify|verify-retouch|fetch|release-policy|release-check> [--dir models] [--print-files] [--allow-development-only] [model-id ...]"
        ),
    }
    Ok(())
}

fn check_mapping<'a>(cfg: &'a ModelPathsConfig, model: &ModelRecord) -> Result<&'a RuntimeModelEntry> {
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
    Ok(entry)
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
    anyhow::ensure!(cfg.schema_version == 1 && cfg.models_dir == "models", "发布路径配置版本或目录不符");
    let mut weights = Vec::new();
    let mut failures = Vec::new();
    if let Err(error) = model_manifest::release_check(manifest) {
        failures.push(error.to_string());
    }
    if let Err(error) = check_retouch_policy(manifest, &cfg) {
        failures.push(error.to_string());
    }
    let mut filenames = std::collections::HashSet::new();
    for entry in cfg.pretrained.values().chain(cfg.custom.values()) {
        anyhow::ensure!(
            filenames.insert(entry.filename.to_ascii_lowercase()),
            "重复发布文件名: {}", entry.filename
        );
        anyhow::ensure!(
            Path::new(&entry.path).file_name().and_then(|s| s.to_str()) == Some(entry.filename.as_str()),
            "发布路径与文件名不符: {}", entry.path
        );
        let path = model_dir.join(&entry.path);
        if !entry.required && !path_exists(&path) && !path_exists(&model_dir.join(&entry.filename)) {
            continue;
        }
        if entry.development_only {
            let released_eye_bag_companion = manifest.retouch_releases.contains_key("eye_bag")
                && matches!(entry.filename.as_str(), "eye_bag.onnx" | "eye_aegyosal_seg.onnx");
            if !released_eye_bag_companion {
                failures.push(format!("仅供本地开发，禁止分发: {}", path.display()));
            }
        } else if !manifest.models.iter().any(|m| {
            m.filename == entry.filename && Some(m.id.as_str()) == entry.manifest_id.as_deref()
        }) {
            failures.push(format!("发布模型未登记或路径错配: {}", path.display()));
        }
    }
    for model in &manifest.models {
        let entry = check_mapping(&cfg, model)?;
        let path = model_dir.join(&entry.path);
        let approved = model.distributable() && !entry.development_only;
        if !(model.required || entry.required || approved || ids.contains(&model.id)
            || path_exists(&path) || path_exists(&model_dir.join(&model.filename))) {
            continue;
        }
        if !approved {
            let c = &model.compliance;
            failures.push(format!(
                "{} 禁止分发 (approval={}, commercialUse={}, redistribution={}): {}",
                model.id, c.approval, c.commercial_use, c.redistribution,
                c.notes.split('。').next().unwrap_or_default()
            ));
        }
        weights.push((model, path));
    }
    anyhow::ensure!(failures.is_empty(), "发布检查失败\n{}", failures.join("\n"));
    let mut files = Vec::new();
    let retouch = model_dir.join("retouch");
    for release in manifest.retouch_releases.values() {
        weights.push((&release.model, retouch.join(&release.model.filename)));
        files.push(retouch.join(&release.report_filename));
    }
    for (model, path) in &weights {
        files.push(path.clone());
        files.extend(model.sibling_artifacts().map(|(name, _)| path.with_file_name(name)));
    }
    files.sort();
    files.dedup();
    check_bundle_paths(model_dir, &files, verify)?;
    if verify {
        for (model, path) in weights {
            model_manifest::verify_file_integrity(model, path)?;
        }
        for release in manifest.retouch_releases.values() {
            release.verify_report_integrity_with_visual(&retouch.join(&release.report_filename))?;
        }
    }
    Ok(files)
}

// Retired presets remain resolvable for local work, never for distribution.
const RETIRED_RETOUCH: [&str; 2] = ["body_hlsmooth", "wrinkles_v2"];

fn check_retouch_policy(manifest: &ModelManifest, cfg: &ModelPathsConfig) -> Result<()> {
    let releases = &manifest.retouch_releases;
    // The path catalog includes research presets. The shipping surface is exactly Phase 1.
    let active = [
        "eye_dark_circles",
        "eye_redness",
        "face_skin_unify",
        "face_textured_smooth",
        "hair_flyaway",
    ];
    anyhow::ensure!(cfg.retouch_models_dir == cfg.models_dir, "精修发布根目录不符");
    anyhow::ensure!(releases.keys().map(String::as_str).eq(active), "精修预设与一期发布清单不符");
    let mut pins = std::collections::BTreeMap::new();
    for (preset, release) in releases {
        release.validate(preset, &cfg.retouch_models[preset])?;
        let model = &release.model;
        for (name, pin) in [(&model.filename, &model.artifact), (&release.report_filename, &release.report)]
            .into_iter().chain(model.sibling_artifacts())
        {
            anyhow::ensure!(Path::new(name).file_name().and_then(|s| s.to_str()) == Some(name),
                "非法精修发布文件名: {name}");
            if let Some(prev) = pins.insert(name.to_ascii_lowercase(), (name, pin)) {
                anyhow::ensure!(prev == (name, pin), "共享精修文件登记不一致: {name}");
            }
        }
    }
    Ok(())
}

fn check_bundle_paths(model_dir: &Path, files: &[PathBuf], verify: bool) -> Result<()> {
    for path in files {
        let rel = path.strip_prefix(model_dir)?;
        anyhow::ensure!(
            rel.parent() == Some(Path::new("../ml/exports/body_condition"))
                || rel.components().all(|c| matches!(c, std::path::Component::Normal(_))),
            "非法模型路径: {}", path.display()
        );
        let name = rel.file_name().and_then(|s| s.to_str()).context("缺少发布文件名")?;
        let lower = name.to_ascii_lowercase();
        let stem = lower.split(".onnx").next().unwrap_or_default();
        anyhow::ensure!(
            !RETIRED_RETOUCH.contains(&stem)
                && !matches!(stem, "body_parsing_convnext29" | "body_parsing_lite_v3"
                    | "hand_slim_flow" | "teeth_align_flow"),
            "退休或仅限本地的模型不可分发: {name}"
        );
        let mut part = model_dir.to_path_buf();
        for component in std::iter::once(None).chain(rel.components().map(Some)) {
            if let Some(c) = component {
                if let std::path::Component::Normal(value) = c {
                    let s = value.to_string_lossy();
                    anyhow::ensure!(
                        s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                            && !s.starts_with('.') && !s.ends_with('.'),
                        "非法发布路径: {}", path.display()
                    );
                }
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
    if destination.exists() && model_manifest::verify_file_integrity(model, &destination).is_ok() {
        println!("已存在且校验通过  {}", model.id);
        return Ok(());
    }

    anyhow::ensure!(model.source.url.starts_with("https://"),
        "{} 是本地导出产物，请按清单校验并安装 {}", model.id, model.source.url);
    // Install each verified companion before publishing a freshly downloaded graph.
    for (name, artifact) in model.sibling_artifacts() {
        let base = model.source.url.strip_suffix(&model.filename)
            .filter(|url| url.ends_with('/'))
            .context("配套文件需要与模型同目录的下载地址")?;
        fetch_artifact(artifact, &format!("{base}{name}"), &destination.with_file_name(name))?;
    }
    fetch_artifact(&model.artifact, &model.source.url, &destination)?;
    model_manifest::verify_file_integrity(model, &destination)?;
    println!("安装完成  {}  {}", model.id, destination.display());
    Ok(())
}

fn fetch_artifact(artifact: &ModelArtifact, url: &str, destination: &Path) -> Result<()> {
    if destination.is_file() && model_manifest::verify_artifact_integrity(artifact, destination).is_ok() {
        return Ok(());
    }
    let directory = destination.parent().context("模型缺少目标目录")?;
    let temporary = tempfile::NamedTempFile::new_in(directory)?.into_temp_path();
    println!("下载 {} <- {url}", destination.display());
    let status = Command::new("curl")
        .args(["--fail", "--location", "--retry", "3", "--output"])
        .arg(&temporary)
        .arg(url)
        .status()
        .context("执行 curl 失败")?;
    anyhow::ensure!(status.success(), "下载失败: {url}");
    model_manifest::verify_artifact_integrity(artifact, &temporary)
        .with_context(|| format!("下载产物校验失败: {url}"))?;
    temporary.persist(destination)
        .with_context(|| format!("安装模型文件失败: {}", destination.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_body_candidates_fail_before_filesystem_or_network_access() {
        for filename in ["body_shaping.onnx", "body_shaping_local.onnx"] {
            // These model IDs can acquire released weights. Exercise the
            // pending state explicitly so a unit test never fetches a model.
            let mut model = model_manifest::find_by_filename(filename).unwrap();
            model.artifact.bytes = 0;
            model.artifact.sha256.clear();
            model.source.url = "repo:pending".into();
            let error = fetch_model(&model, Path::new("unused-pending-model-download")).unwrap_err();
            assert!(error.to_string().contains("artifact 尚待实际 candidate"));
        }
    }
}
