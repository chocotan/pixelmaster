use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use pm_engine::project::project_root;

use super::{document::is_project, FileStamp};

pub(super) struct Item {
    pub path: PathBuf,
    pub photos: Result<Photos, String>,
    pub stamp: FileStamp,
}

pub(super) type Photos = super::document::Header;

fn summary(path: &Path) -> Result<Photos> {
    super::document::header(fs::File::open(path)?)
}

pub(super) fn load(previous: &[Item]) -> Result<Vec<Item>> {
    let root = project_root().context("无法访问项目目录")?;
    let cached: HashMap<_, _> = previous.iter().map(|item| (&item.path, item)).collect();
    let mut items = Vec::new();
    for entry in
        fs::read_dir(&root).with_context(|| format!("无法读取项目目录 {}", root.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !is_project(&path) || !entry.file_type()?.is_file() {
            continue;
        }
        let stamp = FileStamp::new(&entry.metadata()?)?;
        let photos = cached
            .get(&path)
            .filter(|item| item.stamp == stamp)
            .and_then(|item| item.photos.as_ref().ok().cloned())
            .map(Ok)
            .unwrap_or_else(|| summary(&path).map_err(|error| error.to_string()));
        items.push(Item {
            path,
            photos,
            stamp,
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
