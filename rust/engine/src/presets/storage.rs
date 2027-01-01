//! Native preset persistence and external imports.
use super::{xmp, EditPreset};
use anyhow::{Context, Result};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const MAX_PRESET_BYTES: u64 = 256 * 1024;
const MAX_PRESET_LIBRARY_FILES: usize = 2048;
static NEXT_SAVE: AtomicU64 = AtomicU64::new(1);

impl EditPreset {
    pub fn load(path: &Path) -> Result<Self> {
        let file = fs::File::open(path).with_context(|| format!("打开预设 {}", path.display()))?;
        anyhow::ensure!(file.metadata()?.len() <= MAX_PRESET_BYTES, "预设文件过大");
        let preset: Self = serde_json::from_reader(file).context("读取预设 JSON")?;
        preset.validate()?;
        Ok(preset)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        anyhow::ensure!(bytes.len() as u64 <= MAX_PRESET_BYTES, "预设文件过大");
        let parent = path.parent().context("预设路径无目录")?;
        fs::create_dir_all(parent)?;
        let temporary = parent.join(format!(
            ".preset-{}-{}.tmp",
            std::process::id(),
            NEXT_SAVE.fetch_add(1, Ordering::Relaxed)
        ));
        let result = (|| -> Result<()> {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temporary, path)?;
            pm_cache::blob::fsync_dir(parent).context("预设已保存，但目录同步失败")
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result
    }
}

pub fn directory() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .unwrap_or_default();
    PathBuf::from(home).join("PixelMaster Native/presets")
}

/// Builds a readable, filesystem-safe `.pmpreset` filename for a preset name.
pub fn suggested_filename(name: &str) -> String {
    let slug: String = name
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_control() || matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
            {
                '_'
            } else {
                ch
            }
        })
        .take(36)
        .collect();
    let slug = slug.trim_matches(|c| c == '.' || c == ' ' || c == '_');
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() % 1_000_000_000)
        .unwrap_or(0);
    let seq = NEXT_SAVE.fetch_add(1, Ordering::Relaxed);
    if slug.is_empty() {
        format!("preset-{stamp}-{seq}.pmpreset")
    } else {
        format!("{slug}-{stamp}-{seq}.pmpreset")
    }
}

pub fn list() -> Result<Vec<(PathBuf, EditPreset)>> {
    let (items, _) = list_with_diagnostics()?;
    Ok(items)
}

/// Loads all valid `.pmpreset` files from the native presets directory along with the count
/// of corrupt/unreadable files skipped (never crashing when >128 presets exist).
pub fn list_with_diagnostics() -> Result<(Vec<(PathBuf, EditPreset)>, usize)> {
    let dir = directory();
    if !dir.exists() {
        return Ok((Vec::new(), 0));
    }
    let mut files = fs::read_dir(dir)?
        .map(|item| item.map(|item| item.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pmpreset"))
    });
    files.sort();
    let mut skipped = files.len().saturating_sub(MAX_PRESET_LIBRARY_FILES);
    files.truncate(MAX_PRESET_LIBRARY_FILES);

    let mut loaded = Vec::with_capacity(files.len());
    for path in files {
        match EditPreset::load(&path) {
            Ok(preset) => loaded.push((path, preset)),
            Err(_) => skipped += 1,
        }
    }
    loaded.sort_by(|(_, a), (_, b)| {
        b.favorite
            .cmp(&a.favorite)
            .then_with(|| a.category.as_deref().unwrap_or("").cmp(b.category.as_deref().unwrap_or("")))
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    Ok((loaded, skipped))
}

/// Validates and copies an external `.pmpreset` or Lightroom `.xmp` preset file into the native presets library.
pub fn import_file(src: &Path) -> Result<(PathBuf, EditPreset)> {
    let (dst, preset, _) = import_file_with_warnings(src)?;
    Ok((dst, preset))
}

/// Imports an external `.pmpreset` or `.xmp` preset file, returning any approximate/skipped tag warnings.
pub fn import_file_with_warnings(src: &Path) -> Result<(PathBuf, EditPreset, Vec<String>)> {
    let (preset, warnings) = if xmp::is_xmp_file(src) {
        let imported = xmp::load_xmp_preset(src)?;
        (imported.preset, imported.warnings)
    } else {
        (EditPreset::load(src)?, Vec::new())
    };
    let dst = directory().join(suggested_filename(&preset.name));
    preset.save(&dst)?;
    Ok((dst, preset, warnings))
}

/// Exports a preset (user or built-in) to a user-selected destination path.
pub fn export_file(preset: &EditPreset, dst: &Path) -> Result<()> {
    preset.save(dst)
}
