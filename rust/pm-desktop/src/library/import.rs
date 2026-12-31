use std::{
    collections::{HashSet, VecDeque},
    fs,
    path::{Path, PathBuf},
};

use crate::i18n::{is_en, tr};
use anyhow::{bail, ensure, Context, Result};
use rfd::FileDialog;

// 与 pm_engine::decode 的光栅格式和 LibRaw 分支一致，选择器和目录扫描共用。
const EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "webp", "arw", "cr2", "cr3", "nef", "nrw", "dng", "orf",
    "raf", "rw2", "pef", "srw", "x3f", "erf", "kdc", "mrw", "raw", "rwl", "iiq",
];

const IGNORED_DIRS: &[&str] = &[
    "$RECYCLE.BIN",
    "System Volume Information",
    "__MACOSX",
    ".Trash",
    ".Trash-1000",
    ".Spotlight-V100",
    ".fseventsd",
];

#[derive(Clone, Debug, Default)]
pub(crate) struct ImportReport {
    pub photos: Vec<PathBuf>,
    pub project_name: String,
    pub skipped_non_photo: usize,
    pub skipped_empty: usize,
    pub skipped_unreadable: usize,
    pub skipped_invalid_path: usize,
}

impl ImportReport {
    pub fn skipped_notes(&self, skipped_duplicates: usize) -> Option<String> {
        let mut parts = Vec::new();
        if skipped_duplicates > 0 {
            parts.push(if is_en() {
                format!("skipped {skipped_duplicates} duplicate(s)")
            } else {
                format!("跳过 {skipped_duplicates} 张重复照片")
            });
        }
        if self.skipped_non_photo > 0 {
            parts.push(if is_en() {
                format!("ignored {} non-photo/sidecar file(s)", self.skipped_non_photo)
            } else {
                format!("忽略 {} 个非照片/附属文件", self.skipped_non_photo)
            });
        }
        if self.skipped_empty > 0 {
            parts.push(if is_en() {
                format!("skipped {} empty file(s)", self.skipped_empty)
            } else {
                format!("跳过 {} 个空文件", self.skipped_empty)
            });
        }
        if self.skipped_unreadable > 0 {
            parts.push(if is_en() {
                format!("skipped {} unreadable item(s)", self.skipped_unreadable)
            } else {
                format!("跳过 {} 个无法读取项", self.skipped_unreadable)
            });
        }
        if self.skipped_invalid_path > 0 {
            parts.push(if is_en() {
                format!("skipped {} invalid path(s)", self.skipped_invalid_path)
            } else {
                format!("跳过 {} 个路径编码无效文件", self.skipped_invalid_path)
            });
        }
        let sep = if is_en() { ", " } else { "，" };
        (!parts.is_empty()).then(|| parts.join(sep))
    }
}

fn photo_filter_extensions() -> Vec<String> {
    // Linux 文件选择器的通配符可能区分大小写，相机常用大写后缀。
    EXTENSIONS
        .iter()
        .flat_map(|ext| [ext.to_string(), ext.to_ascii_uppercase()])
        .collect()
}

pub fn pick_files() -> Vec<PathBuf> {
    let extensions = photo_filter_extensions();
    FileDialog::new()
        .set_title(tr("导入照片"))
        .add_filter(tr("照片和 RAW 文件"), &extensions)
        .pick_files()
        .unwrap_or_default()
}

pub fn pick_folder() -> Vec<PathBuf> {
    FileDialog::new()
        .set_title(tr("导入文件夹及其子文件夹"))
        .pick_folder()
        .into_iter()
        .collect()
}

pub(crate) fn pick_project() -> Option<PathBuf> {
    FileDialog::new()
        .set_title(tr("打开已有工程"))
        .add_filter(tr("PixelMaster 工程"), &["pmn", "PMN"])
        .pick_file()
}

pub(crate) fn pick_relink_folder(initial: Option<&Path>) -> Option<PathBuf> {
    let mut dialog = FileDialog::new().set_title(tr("定位原片所在文件夹"));
    if let Some(dir) = initial.and_then(|start| {
        std::iter::successors(Some(start), |p| p.parent()).find(|p| p.is_dir())
    }) {
        dialog = dialog.set_directory(dir);
    }
    dialog.pick_folder()
}

pub(crate) fn supported_photo(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            EXTENSIONS
                .iter()
                .any(|known| known.eq_ignore_ascii_case(ext))
        })
}

fn is_ignored_dir_name(name: &std::ffi::OsStr) -> bool {
    let bytes = name.as_encoded_bytes();
    if bytes.starts_with(b".") {
        return true;
    }
    name.to_str().is_some_and(|s| {
        IGNORED_DIRS
            .iter()
            .any(|ignored| s.eq_ignore_ascii_case(ignored))
    })
}

pub(crate) fn sanitize_project_stem(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .take(56)
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn derive_project_name(top_dirs: &[PathBuf], raw_inputs: &[PathBuf], photos: &[PathBuf]) -> String {
    if let Some(first_dir) = top_dirs.first() {
        let resolved = first_dir
            .canonicalize()
            .unwrap_or_else(|_| first_dir.clone());
        if let Some(name) = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(sanitize_project_stem)
        {
            if top_dirs.len() > 1 {
                return if is_en() {
                    format!("{name} ({} folders)", top_dirs.len())
                } else {
                    format!("{name} 等{}个目录", top_dirs.len())
                };
            }
            return name;
        }
    }
    if raw_inputs.len() > 1 {
        let mut parents = photos
            .iter()
            .filter_map(|p| p.parent())
            .collect::<Vec<_>>();
        parents.dedup();
        if parents.len() == 1 {
            if let Some(folder) = parents[0]
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(sanitize_project_stem)
            {
                return folder;
            }
        }
    }
    photos
        .first()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .and_then(sanitize_project_stem)
        .unwrap_or_else(|| tr("新项目").into())
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum DirKey {
    #[cfg(unix)]
    Inode(u64, u64),
    #[cfg(not(unix))]
    Path(PathBuf),
}

#[cfg(unix)]
fn dir_key(_path: &Path, meta: &fs::Metadata) -> DirKey {
    use std::os::unix::fs::MetadataExt;
    DirKey::Inode(meta.dev(), meta.ino())
}

#[cfg(not(unix))]
fn dir_key(path: &Path, _meta: &fs::Metadata) -> DirKey {
    DirKey::Path(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()))
}

fn resolve_photo_path_cached(
    path: PathBuf,
    dir_cache: &mut std::collections::HashMap<PathBuf, PathBuf>,
) -> PathBuf {
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if !parent.as_os_str().is_empty() {
            let canon_parent = dir_cache
                .entry(parent.to_path_buf())
                .or_insert_with(|| parent.canonicalize().unwrap_or_else(|_| parent.to_path_buf()));
            let candidate = canon_parent.join(name);
            if path.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
                return resolve_photo_path(path);
            }
            return candidate;
        }
    }
    resolve_photo_path(path)
}

fn resolve_photo_path(path: PathBuf) -> PathBuf {
    match path.canonicalize() {
        // Keep the symlink's photo filename if a CAS/git-annex target lacks a photo extension.
        Ok(canonical) if supported_photo(&canonical) => canonical,
        _ if path.is_absolute() => path,
        _ => std::env::current_dir()
            .map(|cwd| cwd.join(&path))
            .unwrap_or(path),
    }
}

/// 容错批量扫描所选文件与目录：自动跳过 `.xmp`/`.mp4` 等附属文件、0 字节损坏文件与无权限子目录，
/// 安全跟随照片文件软链（不跟随子目录软链并做 inode 防环）。
pub(crate) fn scan_import(paths: Vec<PathBuf>) -> Result<ImportReport> {
    ensure!(!paths.is_empty(), "{}", tr("未选择任何文件或文件夹"));
    let single = paths.len() == 1;
    let mut report = ImportReport::default();
    let mut folders = VecDeque::new();
    let mut top_dirs = Vec::new();

    for raw_path in &paths {
        let info = match fs::metadata(raw_path) {
            Ok(meta) => meta,
            Err(err) if single => {
                return Err(err).with_context(|| {
                    if is_en() {
                        format!("Cannot access {}", raw_path.display())
                    } else {
                        format!("无法访问 {}", raw_path.display())
                    }
                });
            }
            Err(_) => {
                report.skipped_unreadable += 1;
                continue;
            }
        };
        if info.is_dir() {
            let dir = raw_path
                .canonicalize()
                .unwrap_or_else(|_| raw_path.clone());
            top_dirs.push(dir.clone());
            folders.push_back((dir, info, true));
        } else if info.is_file() {
            if !supported_photo(raw_path) {
                if single {
                    bail!(
                        "{}",
                        if is_en() {
                            format!(
                                "Unsupported file {}: choose RAW, JPEG, PNG, TIFF, or WebP",
                                raw_path.display()
                            )
                        } else {
                            format!(
                                "不支持所选文件 {}，请选择 RAW、JPEG、PNG、TIFF 或 WebP 文件",
                                raw_path.display()
                            )
                        }
                    );
                }
                report.skipped_non_photo += 1;
                continue;
            }
            if info.len() == 0 {
                if single {
                    bail!(
                        "{}",
                        if is_en() {
                            format!("Photo file is empty: {}", raw_path.display())
                        } else {
                            format!("照片文件为空 {}", raw_path.display())
                        }
                    );
                }
                report.skipped_empty += 1;
                continue;
            }
            let resolved = resolve_photo_path(raw_path.clone());
            if resolved.to_str().is_none() {
                if single {
                    bail!(
                        "{}",
                        if is_en() {
                            format!(
                                "Invalid path encoding; please rename and retry: {}",
                                raw_path.display()
                            )
                        } else {
                            format!("照片路径编码无效，请重命名后重试 {}", raw_path.display())
                        }
                    );
                }
                report.skipped_invalid_path += 1;
                continue;
            }
            report.photos.push(resolved);
        } else if single {
            bail!(
                "{}",
                if is_en() {
                    format!("Unsupported file type: {}", raw_path.display())
                } else {
                    format!("不支持的文件类型 {}", raw_path.display())
                }
            );
        } else {
            report.skipped_non_photo += 1;
        }
    }

    let mut dir_cache = std::collections::HashMap::new();
    let mut visited = HashSet::new();
    while let Some((dir, dir_meta, is_root)) = folders.pop_front() {
        if !visited.insert(dir_key(&dir, &dir_meta)) {
            continue;
        }
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if single && is_root && report.photos.is_empty() && folders.is_empty() => {
                return Err(err).with_context(|| {
                    if is_en() {
                        format!("Failed to read folder {}", dir.display())
                    } else {
                        format!("无法读取文件夹 {}", dir.display())
                    }
                });
            }
            Err(_) => {
                report.skipped_unreadable += 1;
                continue;
            }
        };
        for entry in entries {
            let Ok(entry) = entry else {
                report.skipped_unreadable += 1;
                continue;
            };
            let name = entry.file_name();
            if is_ignored_dir_name(&name) {
                continue;
            }
            let path = entry.path();
            let Ok(kind) = entry.file_type() else {
                report.skipped_unreadable += 1;
                continue;
            };
            if kind.is_dir() {
                match entry.metadata() {
                    Ok(meta) => folders.push_back((path, meta, false)),
                    Err(_) => report.skipped_unreadable += 1,
                }
            } else if kind.is_file() {
                if !supported_photo(&path) {
                    continue;
                }
                let Ok(info) = entry.metadata() else {
                    report.skipped_unreadable += 1;
                    continue;
                };
                if info.len() == 0 {
                    report.skipped_empty += 1;
                    continue;
                }
                let resolved = resolve_photo_path_cached(path, &mut dir_cache);
                if resolved.to_str().is_none() {
                    report.skipped_invalid_path += 1;
                    continue;
                }
                report.photos.push(resolved);
            } else if kind.is_symlink() && supported_photo(&path) {
                // 仅跟随指向普通照片文件的软链，不展开子目录软链。
                match fs::metadata(&path) {
                    Ok(info) if info.is_file() => {
                        if info.len() == 0 {
                            report.skipped_empty += 1;
                            continue;
                        }
                        let resolved = resolve_photo_path_cached(path, &mut dir_cache);
                        if resolved.to_str().is_none() {
                            report.skipped_invalid_path += 1;
                            continue;
                        }
                        report.photos.push(resolved);
                    }
                    Ok(_) => {}
                    Err(_) => report.skipped_unreadable += 1,
                }
            }
        }
    }

    report.photos.sort_unstable();
    report.photos.dedup();
    if report.photos.is_empty() {
        if let Some(notes) = report.skipped_notes(0) {
            bail!(
                "{}",
                if is_en() {
                    format!("No importable photos found ({notes})")
                } else {
                    format!("未找到可导入的照片（{notes}）")
                }
            );
        }
        bail!(
            "{}",
            tr("未找到支持的照片，请选择 RAW、JPEG、PNG、TIFF 或 WebP 文件")
        );
    }
    report.project_name = derive_project_name(&top_dirs, &paths, &report.photos);
    Ok(report)
}

/// 兼容既有公共入口，返回经过容错扫描与去重的照片路径列表。
#[allow(dead_code)]
pub fn files(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    scan_import(paths).map(|report| report.photos)
}
