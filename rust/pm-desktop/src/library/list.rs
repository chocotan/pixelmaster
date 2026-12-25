use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use crate::i18n::{is_en, tr};
use anyhow::{Context, Result};
use pm_engine::project::project_root;

use super::{
    document::{has_valid_autosave, is_project},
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
}

pub(super) type Photos = super::document::Header;

fn summary(path: &Path) -> Result<Photos> {
    super::document::header(fs::File::open(path)?)
}

pub(super) fn load(previous: &[Item]) -> Result<Vec<Item>> {
    let root = project_root().with_context(|| tr("无法访问项目目录"))?;
    let cached: HashMap<_, _> = previous.iter().map(|item| (&item.path, item)).collect();
    let mut items = Vec::new();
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
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(stamp) = FileStamp::new(&meta) else {
            continue;
        };
        let photos = cached
            .get(&path)
            .filter(|item| item.stamp == stamp)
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
