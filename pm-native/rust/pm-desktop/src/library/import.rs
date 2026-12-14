use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{ensure, Context, Result};
use rfd::FileDialog;

// 与 pm_engine::decode 的光栅格式和 LibRaw 分支一致，选择器和目录扫描共用。
const EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "webp", "arw", "cr2", "cr3", "nef", "nrw", "dng", "orf",
    "raf", "rw2", "pef", "srw", "x3f", "erf", "kdc", "mrw", "raw", "rwl", "iiq",
];

pub fn pick_files() -> Vec<PathBuf> {
    // Linux 文件选择器的通配符可能区分大小写，相机常用大写后缀。
    let extensions: Vec<_> = EXTENSIONS
        .iter()
        .flat_map(|ext| [ext.to_string(), ext.to_ascii_uppercase()])
        .collect();
    FileDialog::new()
        .set_title("导入照片")
        .add_filter("照片和 RAW 文件", &extensions)
        .pick_files()
        .unwrap_or_default()
}

pub fn pick_folder() -> Vec<PathBuf> {
    FileDialog::new()
        .set_title("导入文件夹及其子文件夹")
        .pick_folder()
        .into_iter()
        .collect()
}

fn supported(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            EXTENSIONS
                .iter()
                .any(|known| known.eq_ignore_ascii_case(ext))
        })
}

/// 仅展开用户选择的路径。子目录中的链接不跟随，已展开的目录不重复扫描。
pub fn files(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    let mut photos = Vec::new();
    let mut folders = Vec::new();
    for path in paths {
        let path = path
            .canonicalize()
            .with_context(|| format!("无法访问 {}", path.display()))?;
        let info = path
            .metadata()
            .with_context(|| format!("无法读取 {}", path.display()))?;
        if info.is_dir() {
            folders.push(path);
        } else {
            ensure!(
                info.is_file() && supported(&path),
                "不支持所选文件 {}",
                path.display()
            );
            ensure!(info.len() > 0, "照片文件为空 {}", path.display());
            photos.push(path);
        }
    }
    let mut visited = HashSet::new();
    while let Some(dir) = folders.pop() {
        if !visited.insert(dir.clone()) {
            continue;
        }
        let entries =
            fs::read_dir(&dir).with_context(|| format!("无法读取文件夹 {}", dir.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("无法列出文件夹 {}", dir.display()))?;
            let path = entry.path();
            if path
                .file_name()
                .is_some_and(|name| name.as_encoded_bytes().starts_with(b"."))
            {
                continue;
            }
            let kind = entry
                .file_type()
                .with_context(|| format!("无法识别 {}", path.display()))?;
            if kind.is_dir() {
                folders.push(path);
            } else if kind.is_file() && supported(&path) {
                let info = entry
                    .metadata()
                    .with_context(|| format!("无法读取 {}", path.display()))?;
                ensure!(info.len() > 0, "照片文件为空 {}", path.display());
                photos.push(path);
            }
        }
    }
    photos.sort_unstable();
    photos.dedup();
    ensure!(
        !photos.is_empty(),
        "未找到支持的照片，请选择 RAW、JPEG、PNG、TIFF 或 WebP 文件"
    );
    if let Some(path) = photos.iter().find(|path| path.to_str().is_none()) {
        anyhow::bail!("照片路径无法写入工程，请重命名后重试 {}", path.display());
    }
    Ok(photos)
}
