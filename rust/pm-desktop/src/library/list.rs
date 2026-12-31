use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::i18n::{is_en, tr};
use anyhow::{Context, Result};
use pm_engine::project::project_root;

use super::{
    document::{autosave_path, has_valid_autosave, is_project, source_paths},
    FileStamp,
};

#[derive(Clone)]
pub(super) struct Item {
    pub path: PathBuf,
    pub title: String,
    pub search_key: String,
    pub cover_folder: Option<PathBuf>,
    pub photos: Result<Photos, String>,
    pub stamp: FileStamp,
    pub has_autosave: bool,
    pub cover_missing: bool,
    pub missing_folder: Option<PathBuf>,
    sources: Option<Arc<[PathBuf]>>,
}

pub(super) type Photos = super::document::Header;

fn summary(path: &Path) -> Result<Photos> {
    super::document::header(fs::File::open(path)?)
}

pub(super) fn load(previous: &[Item]) -> Result<Vec<Item>> {
    let root = project_root().with_context(|| tr("无法访问项目目录"))?;
    let cached: HashMap<_, _> = previous.iter().map(|item| (&item.path, item)).collect();
    let mut items = Vec::new();
    let mut seen_canon: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut candidates: Vec<(PathBuf, Option<fs::Metadata>)> = Vec::new();
    for entry in fs::read_dir(&root).with_context(|| {
        if is_en() {
            format!("Failed to read projects folder {}", root.display())
        } else {
            format!("无法读取项目目录 {}", root.display())
        }
    })? {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if !is_project(&path) || !entry.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        if let Ok(canon) = path.canonicalize() {
            seen_canon.insert(canon);
        }
        candidates.push((path, entry.metadata().ok()));
    }
    for ext in super::document::recent_external_projects() {
        let canon = ext.canonicalize().unwrap_or_else(|_| ext.clone());
        if seen_canon.insert(canon) {
            let meta = fs::symlink_metadata(&ext).ok().filter(|m| m.is_file());
            candidates.push((ext, meta));
        }
    }
    for (path, meta_opt) in candidates {
        let Some(meta) = meta_opt else { continue };
        let Ok(stamp) = FileStamp::new(&meta) else {
            continue;
        };
        let unchanged = cached.get(&path).filter(|item| item.stamp == stamp);
        let photos = unchanged
            .and_then(|item| item.photos.as_ref().ok().cloned())
            .map(Ok)
            .unwrap_or_else(|| summary(&path).map_err(|error| error.to_string()));
        let title = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let cover = photos.as_ref().ok().and_then(|s| s.cover.as_deref());
        let cover_folder = cover.and_then(|c| c.parent()).map(Path::to_path_buf);
        let cover_missing = cover.is_some_and(|c| !c.is_file());
        let has_autosave = has_valid_autosave(&path, &stamp);
        let sources = if has_autosave {
            source_paths(&autosave_path(&path)).ok()
        } else {
            unchanged
                .filter(|item| !item.has_autosave)
                .and_then(|item| item.sources.clone())
        }
        .or_else(|| {
            let summary = photos.as_ref().ok()?;
            if summary.count <= 1 {
                Some(summary.cover.iter().cloned().collect())
            } else {
                source_paths(&path).ok()
            }
        });
        let missing_folder = sources
            .as_deref()
            .unwrap_or_default()
            .iter()
            .find(|source| !source.is_file())
            .map(|source| source.parent().map(Path::to_path_buf).unwrap_or_default())
            .or_else(|| cover_missing.then(|| cover_folder.clone().unwrap_or_default()));
        let mut search_key = title.to_lowercase();
        if let Some(dir) = cover_folder.as_deref() {
            search_key.push(' ');
            search_key.push_str(&dir.to_string_lossy().to_lowercase());
        }
        items.push(Item {
            path,
            title,
            search_key,
            cover_folder,
            photos,
            stamp,
            has_autosave,
            cover_missing,
            missing_folder,
            sources,
        });
    }
    items.sort_unstable_by(|a, b| {
        b.stamp
            .modified
            .cmp(&a.stamp.modified)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(items)
}
