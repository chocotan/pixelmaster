mod encoding;
mod recovery;

use self::recovery::decode_project_file;
use super::{import::supported_photo, FileStamp};
use crate::i18n::{is_en, pick, tr};
use anyhow::{ensure, Context, Result};
use pm_engine::project::{project_root, PhotoEntry, Project};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex},
    time::{Instant, SystemTime},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PMNATIVE";
// Project's logical version stays at 2. Only the outer PMNATIVE container
// needs a version barrier for named snapshots.
const VERSION: u32 = 2;
// Older writers omit named snapshots. A file that contains them must be
// refused by those writers before the project can be opened and overwritten.
const VERSION_WITH_SNAPSHOTS: u32 = 3;
const MAX_BODY: u64 = 4 << 30;
const MAX_COMPRESSED_BODY: u64 = 1 << 30;
const BLOB_REF_KEY: &str = "$pmBlob";
const BLOB_DEDUP_MIN_BYTES: usize = 4096;
const RELINK_SCAN_LIMIT: usize = 50_000;
const RECENT_PROJECTS_FILE: &str = "recent_projects.json";

#[derive(Default)]
pub(crate) struct AutosaveTracker {
    pub autosaved_version: u64,
    pub dirty_window: Option<(u64, Instant, Instant)>,
    pub in_flight: Option<mpsc::Receiver<Result<Option<u64>>>>,
}

struct DiskState {
    stamp: FileStamp,
    generation: u64,
}

#[derive(Clone)]
pub struct Document {
    pub project: Project,
    // The file worker saves a clone; only a successful replacement advances this stamp.
    disk: Arc<Mutex<DiskState>>,
    pub(crate) autosave: Arc<Mutex<AutosaveTracker>>,
    pub(crate) recovered_from_autosave: bool,
    pub(crate) recovered_warnings: Vec<String>,
    incomplete_recovery: bool,
    pub(crate) initial_missing: (usize, Option<PathBuf>),
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Header {
    pub count: usize,
    pub cover: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    named_snapshots: Option<usize>,
}

fn sync_parent_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(dir_file) = fs::File::open(dir) {
        let _ = dir_file.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

// Legacy clients delete an unreadable .autosave before opening the main
// project. Keep named snapshots out of that path, even for a v2 main file.
fn autosave_paths(project_path: &Path) -> [PathBuf; 2] {
    [".autosave", ".autosave.v3"].map(|suffix| {
        let mut path = project_path.as_os_str().to_os_string();
        path.push(suffix);
        PathBuf::from(path)
    })
}

fn ordered_autosaves(project_path: &Path) -> [(Option<SystemTime>, PathBuf); 2] {
    let mut files = autosave_paths(project_path).map(|path| {
        let modified = fs::symlink_metadata(&path)
            .ok()
            .filter(|meta| meta.is_file() && meta.len() > 0)
            .and_then(|meta| meta.modified().ok());
        (modified, path)
    });
    // Prefer the named backup for equal timestamps on coarse filesystems.
    if files[1].0.is_some() && files[1].0 >= files[0].0 {
        files.swap(0, 1);
    }
    files
}

pub(crate) fn autosave_path(project_path: &Path) -> PathBuf {
    let [(_, newest), _] = ordered_autosaves(project_path);
    newest
}

pub(crate) fn has_valid_autosave(project_path: &Path, project_stamp: &FileStamp) -> bool {
    let [(Some(modified), path), _] = ordered_autosaves(project_path) else {
        return false;
    };
    modified >= project_stamp.modified
        && fs::File::open(path)
            .ok()
            .and_then(|file| header(BufReader::new(file)).ok())
            .is_some()
}

fn remove_autosave_file(sidecar: &Path) -> Result<()> {
    match fs::remove_file(sidecar) {
        Ok(()) => {
            if let Some(dir) = sidecar.parent() {
                sync_parent_dir(dir);
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| {
                if is_en() {
                    format!("Failed to remove autosave backup {}", sidecar.display())
                } else {
                    format!("删除自动备份失败 {}", sidecar.display())
                }
            })
        }
    }
    Ok(())
}

pub(crate) fn remove_autosave_for(project_path: &Path) -> Result<()> {
    for sidecar in autosave_paths(project_path) {
        remove_autosave_file(&sidecar)?;
    }
    Ok(())
}

pub(crate) fn rename_autosave_for(old_path: &Path, new_path: &Path) {
    for (old, new) in autosave_paths(old_path).into_iter().zip(autosave_paths(new_path)) {
        if old.is_file() && fs::rename(&old, &new).is_ok() {
            if let Some(dir) = new.parent() {
                sync_parent_dir(dir);
            }
        }
    }
}

pub(super) fn header(mut input: impl Read) -> Result<Header> {
    let mut signature = [0; 8];
    input.read_exact(&mut signature)?;
    ensure!(&signature == MAGIC, "{}", tr("不是原生版工程"));
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    let version = u32::from_le_bytes(bytes);
    ensure!(
        matches!(version, 1 | VERSION | VERSION_WITH_SNAPSHOTS),
        "{}",
        tr("不支持的工程版本")
    );
    input.read_exact(&mut bytes)?;
    let len = u32::from_le_bytes(bytes) as usize;
    ensure!(len <= 65536, "{}", tr("工程摘要过长"));
    let mut data = vec![0; len];
    input.read_exact(&mut data)?;
    let summary: Header = serde_json::from_slice(&data)?;
    ensure!(
        (summary.count == 0) == summary.cover.is_none(),
        "{}",
        tr("工程封面和照片数量不匹配")
    );
    Ok(summary)
}

fn body_stream(reader: impl Read) -> Result<std::io::Take<impl Read>> {
    let mut stream = zstd::Decoder::new(reader)?;
    stream.window_log_max(27)?;
    Ok(stream.take(MAX_BODY + 1))
}

fn expanded_size_error() -> &'static str {
    pick(
        "工程内容超过 4 GiB 读取上限",
        "Expanded project exceeds the 4 GiB limit",
    )
}

// Library scans need source paths, not edit history, masks or hydrated tool data.
pub(super) fn source_paths(path: &Path) -> Result<Arc<[PathBuf]>> {
    #[derive(Deserialize)]
    struct Sources {
        photos: Vec<Source>,
    }
    #[derive(Deserialize)]
    struct Source {
        path: PathBuf,
    }

    let mut reader = BufReader::new(fs::File::open(path)?);
    let summary = header(&mut reader)?;
    if summary.count <= 1 {
        return Ok(summary.cover.into_iter().collect());
    }
    let mut stream = BufReader::new(body_stream(reader)?);
    let sources: Sources = serde_json::from_reader(&mut stream)?;
    ensure!(
        stream.get_ref().limit() > 0,
        "{}",
        expanded_size_error()
    );
    ensure!(
        sources.photos.len() == summary.count,
        "{}",
        tr("工程摘要不匹配")
    );
    Ok(sources.photos.into_iter().map(|photo| photo.path).collect())
}

impl Document {
    pub fn create(name: &str, paths: Vec<PathBuf>) -> Result<Self> {
        validate_name(name)?;
        let dir = project_root()?;
        let mut project = Project {
            version: VERSION,
            current: if paths.is_empty() { -1 } else { 0 },
            photos: paths.into_iter().map(PhotoEntry::new).collect(),
            meta: Map::new(),
            path: None,
        };
        let mut tmp = Self::encode(&mut project, &dir)?;
        let stamp = FileStamp::new(&tmp.as_file().metadata()?)?;
        for index in 1u32.. {
            let file = if index == 1 {
                format!("{name}.pmn")
            } else {
                format!("{name}-{index}.pmn")
            };
            let path = dir.join(file);
            match tmp.persist_noclobber(&path) {
                Ok(_) => {
                    sync_parent_dir(&dir);
                    project.path = Some(path);
                    return Ok(Self {
                        project,
                        disk: Arc::new(Mutex::new(DiskState {
                            stamp,
                            generation: 0,
                        })),
                        autosave: Arc::new(Mutex::new(AutosaveTracker::default())),
                        recovered_from_autosave: false,
                        recovered_warnings: Vec::new(),
                        incomplete_recovery: false,
                        initial_missing: (0, None),
                    });
                }
                Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => tmp = e.file,
                Err(e) => return Err(e.error.into()),
            }
        }
        anyhow::bail!("{}", tr("无法分配工程名称"))
    }

    pub fn open(path: &Path) -> Result<Self> {
        let stamp = FileStamp::new(&check_file(path)?)?;
        let mut eligible = ordered_autosaves(path).into_iter()
            .filter(|(modified, _)| modified.is_some_and(|t| t >= stamp.modified))
            .map(|(_, path)| path)
            .peekable();
        let mut recovery_error = None;
        let mut recovered = None;
        while let Some(sidecar) = eligible.next() {
            match decode_project_file(&sidecar) {
                Ok(data) => {
                    recovered = Some(data);
                    break;
                }
                Err(err) => {
                    // A backup may belong to a newer version. Never remove
                    // the only copy of edits that this build could not read.
                    recovery_error = Some(format!(
                        "{} · {} · {err:#}",
                        pick("无法完整读取自动备份", "Could not read the autosave"),
                        sidecar.display(),
                    ));
                }
            }
        }
        let recovered_from_autosave = recovered.is_some();
        let (mut project, mut recovery) = match recovered {
            Some(data) => data,
            None => decode_project_file(path)?,
        };
        if let Some(message) = recovery_error {
            recovery.isolate(message);
        }
        if eligible.peek().is_some() {
            recovery.isolate(pick(
                "发现两份独立的自动备份。已打开较新的一份并保留两份文件",
                "Two autosaves were found. The newer one is open and both files are preserved.",
            ).into());
        }
        project.path = Some(path.to_owned());
        if recovery.incomplete {
            // The editor only displays the first warning.
            if let Some(first) = recovery.warnings.first_mut() {
                *first = format!("{} · {first}", incomplete_recovery_message());
            }
        }

        let initial_missing = compute_missing_summary(&project);
        let _ = record_recent_project(path);
        stamp.check_project(path)?;
        Ok(Self {
            disk: Arc::new(Mutex::new(DiskState {
                stamp,
                generation: 0,
            })),
            autosave: Arc::new(Mutex::new(AutosaveTracker::default())),
            recovered_from_autosave,
            recovered_warnings: recovery.warnings,
            incomplete_recovery: recovery.incomplete,
            initial_missing,
            project,
        })
    }

    pub fn save(mut self) -> Result<()> {
        ensure!(!self.incomplete_recovery, "{}", incomplete_recovery_message());
        let path = self
            .project
            .path
            .clone()
            .with_context(|| tr("项目缺少保存路径"))?;
        let dir = path.parent().with_context(|| tr("缺少项目目录"))?;
        let mut disk = self
            .disk
            .lock()
            .map_err(|_| anyhow::anyhow!("{}", tr("工程保存状态异常")))?;
        disk.stamp.check_writable(&path)?;
        let tmp = Self::encode(&mut self.project, dir)?;
        tmp.as_file()
            .set_permissions(disk.stamp.check_writable(&path)?)?;
        let stamp = FileStamp::new(&tmp.as_file().metadata()?)?;
        tmp.persist(&path).with_context(|| {
            if is_en() {
                format!("Failed to replace project file {}", path.display())
            } else {
                format!("替换项目失败 {}", path.display())
            }
        })?;
        disk.stamp = stamp;
        disk.generation += 1;
        sync_parent_dir(dir);
        remove_autosave_for(&path).context(if is_en() {
            "Project saved, but recovery cleanup failed"
        } else {
            "工程已保存，但清理自动备份失败"
        })
    }

    pub(crate) fn discard_autosave(&self) -> Result<()> {
        let mut disk = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        disk.generation += 1;
        if self.incomplete_recovery {
            return Ok(());
        }
        if let Some(path) = self.project.path.as_deref() {
            remove_autosave_for(path)?;
        }
        Ok(())
    }

    pub(crate) fn allows_autosave(&self) -> bool {
        self.project.path.is_some() && !self.incomplete_recovery
    }

    // Reserve before dispatch so even a worker that has not started yet can be cancelled.
    pub(crate) fn next_autosave_generation(&self) -> u64 {
        let mut disk = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        disk.generation += 1;
        disk.generation
    }

    /// Write a recovery sidecar without modifying the main file or its stamp.
    pub(crate) fn save_autosave(mut self, generation: u64) -> Result<bool> {
        ensure!(!self.incomplete_recovery, "{}", incomplete_recovery_message());
        let path = self
            .project
            .path
            .clone()
            .with_context(|| tr("项目缺少保存路径"))?;
        let dir = path.parent().with_context(|| tr("缺少项目目录"))?;
        let [legacy, named] = autosave_paths(&path);
        let (sidecar, previous) = if named_snapshot_count(&self.project) > 0 {
            (named, legacy)
        } else {
            (legacy, named)
        };
        let tmp = Self::encode(&mut self.project, dir)?;
        let disk = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        if generation != disk.generation {
            return Ok(false);
        }
        disk.stamp.check_project(&path)?;
        tmp.persist(&sidecar).with_context(|| {
            if is_en() {
                format!("Failed to write autosave backup {}", sidecar.display())
            } else {
                format!("写入自动备份失败 {}", sidecar.display())
            }
        })?;
        sync_parent_dir(dir);
        // Promote before retiring the previous format so a crash cannot
        // discard the only durable state when adding/deleting the last name.
        remove_autosave_file(&previous)?;
        Ok(true)
    }

    /// 针对移动硬盘改盘符或素材目录迁移，批量重新关联缺失原片路径并同步迁移 `project.meta` 评分/标记键。
    pub(crate) fn relink_folder(&mut self, chosen_dir: &Path) -> Result<usize> {
        ensure!(
            chosen_dir.is_dir(),
            "{}",
            if is_en() {
                format!("Selected folder is not accessible: {}", chosen_dir.display())
            } else {
                format!("所选目录不可访问 {}", chosen_dir.display())
            }
        );
        let root = chosen_dir.canonicalize()?;
        let mut occupied: HashSet<PathBuf> = self
            .project
            .photos
            .iter()
            .map(|p| p.path.canonicalize().unwrap_or_else(|_| p.path.clone()))
            .collect();
        let mut missing_indices = Vec::new();
        for (idx, photo) in self.project.photos.iter().enumerate() {
            if !photo.path.is_file() {
                missing_indices.push(idx);
            }
        }
        if missing_indices.is_empty() {
            return Ok(0);
        }

        let mut relinked = 0usize;
        let mut unresolved = Vec::new();
        // Strategy A: 多级相对后缀匹配（支持选择原目录或其上级目录，保留子目录结构）。
        for idx in missing_indices {
            let old_path = self.project.photos[idx].path.clone();
            let Some(parts) = relink_parts(&old_path) else {
                continue;
            };
            // Leave the bare name to the index: a root-level duplicate must not win.
            let matched = (0..parts.len() - 1).find_map(|start| {
                let tail: PathBuf = parts[start..].iter().collect();
                relink_candidate(&root, &root.join(tail))
            });
            if let Some(new_path) = matched {
                if !occupied.contains(&new_path) {
                    self.apply_relink(idx, &old_path, new_path, &mut occupied);
                    relinked += 1;
                }
            } else {
                unresolved.push(idx);
            }
        }

        // Match nested folders by the longest unique suffix, never by scan order.
        if !unresolved.is_empty() {
            let index = build_relink_index(&root);
            for idx in unresolved {
                let old_path = self.project.photos[idx].path.clone();
                let Some(parts) = relink_parts(&old_path) else {
                    continue;
                };
                let key = parts[parts.len() - 1].to_ascii_lowercase();
                let Some(candidates) = index.get(&key) else {
                    continue;
                };
                let mut best = 0;
                let mut picked = None;
                for candidate in candidates {
                    let Ok(relative) = candidate.strip_prefix(&root) else {
                        continue;
                    };
                    let score = relative
                        .iter()
                        .rev()
                        .zip(parts.iter().rev())
                        .take_while(|(new, old)| new.to_str().is_some_and(|s| s.eq_ignore_ascii_case(old)))
                        .count();
                    if score > best {
                        best = score;
                        picked = Some(candidate);
                    } else if score == best {
                        picked = None;
                    }
                }
                if let Some(new_path) = picked.filter(|p| !occupied.contains(*p)) {
                    self.apply_relink(idx, &old_path, new_path.clone(), &mut occupied);
                    relinked += 1;
                }
            }
        }
        Ok(relinked)
    }

    fn apply_relink(
        &mut self,
        index: usize,
        old_path: &Path,
        new_path: PathBuf,
        occupied: &mut HashSet<PathBuf>,
    ) {
        occupied.remove(old_path);
        occupied.insert(new_path.clone());
        if let (Some(old_key), Some(new_key)) = (old_path.to_str(), new_path.to_str()) {
            if let Some(meta_val) = self.project.meta.remove(old_key) {
                self.project.meta.insert(new_key.to_owned(), meta_val);
            }
        }
        self.project.photos[index].path = new_path;
    }

    pub fn rating(&self, index: usize) -> u8 {
        self.project
            .photos
            .get(index)
            .and_then(|photo| photo.path.to_str())
            .and_then(|path| self.project.meta.get(path))
            .and_then(|meta| meta.get("rating"))
            .and_then(Value::as_f64)
            .unwrap_or_default()
            .round()
            .clamp(0.0, 5.0) as u8
    }

    pub fn set_rating(&mut self, index: usize, rating: u8) {
        let Some(path) = self
            .project
            .photos
            .get(index)
            .and_then(|photo| photo.path.to_str())
        else {
            return;
        };
        let meta = self
            .project
            .meta
            .entry(path)
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(fields) = meta.as_object_mut() {
            fields.insert("rating".into(), Value::from(rating.min(5)));
        }
    }
}

// Split foreign paths before using host Path semantics, excluding drive and UNC roots.
fn relink_parts(path: &Path) -> Option<Vec<&str>> {
    let raw = path.to_str()?;
    let mut parts = raw.split(['/', '\\']).filter(|part| !part.is_empty());
    if raw.starts_with(['/', '\\']) && raw[1..].starts_with(['/', '\\']) {
        match parts.next()? {
            "?" | "." => {
                let prefix = parts.next()?;
                if prefix.eq_ignore_ascii_case("UNC") {
                    parts.next()?;
                    parts.next()?;
                } else if !prefix.ends_with(':') {
                    return None;
                }
            }
            _ => {
                parts.next()?;
            }
        }
    }
    let mut parts: Vec<_> = parts.filter(|part| *part != ".").collect();
    if parts
        .first()
        .is_some_and(|s| s.len() == 2 && s.ends_with(':'))
    {
        parts.remove(0);
    }
    if parts.is_empty()
        || parts
            .iter()
            .any(|part| *part == ".." || part.contains([':', '\0']))
    {
        return None;
    }
    Some(parts)
}

fn relink_candidate(root: &Path, path: &Path) -> Option<PathBuf> {
    let resolved = path.canonicalize().ok()?;
    if !resolved.starts_with(root) || resolved.to_str().is_none() || !supported_photo(path) {
        return None;
    }
    let meta = fs::metadata(&resolved).ok()?;
    (meta.is_file() && meta.len() > 0).then_some(resolved)
}

fn build_relink_index(root: &Path) -> HashMap<String, Vec<PathBuf>> {
    let mut index: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let mut queue = VecDeque::new();
    let mut visited = HashSet::new();
    let mut scanned = 0usize;
    queue.push_back(root.to_path_buf());
    while let Some(dir) = queue.pop_front() {
        if !visited.insert(dir.clone()) || scanned >= RELINK_SCAN_LIMIT {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if scanned >= RELINK_SCAN_LIMIT {
                break;
            }
            let name = entry.file_name();
            if name.as_encoded_bytes().starts_with(b".") {
                continue;
            }
            let path = entry.path();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                queue.push_back(path);
            } else if (kind.is_file() || kind.is_symlink()) && supported_photo(&path) {
                if let Some(resolved) = relink_candidate(root, &path) {
                    scanned += 1;
                    let key = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::to_ascii_lowercase);
                    if let Some(key) = key {
                        index.entry(key).or_default().push(resolved);
                    }
                }
            }
        }
    }
    index
}

pub(super) fn is_project(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pmn"))
}

pub(super) fn validate_name(name: &str) -> Result<()> {
    let name = name.trim();
    ensure!(!name.is_empty(), "{}", tr("请输入项目名称"));
    ensure!(
        !matches!(name, "." | "..")
            && !name.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|'])
            && !name.contains(char::is_control),
        "{}",
        tr("请输入文件名，不能包含路径分隔符或特殊字符")
    );
    Ok(())
}

fn named_snapshot_count(project: &Project) -> usize {
    project.photos.iter().map(|p| p.history.named_snapshots().len()).sum()
}

fn incomplete_recovery_message() -> &'static str {
    pick(
        "部分编辑无法恢复。当前工程已禁用保存和自动备份，可导出其余有效照片",
        "Some edits could not be restored. Saving and autosave are disabled for this project. You can export unaffected photos.",
    )
}

fn validate_photo_without_history(photo: &PhotoEntry) -> Result<()> {
    let context = || {
        if is_en() {
            format!("Invalid photo edit record: {}", photo.path.display())
        } else {
            format!("照片编辑记录无效 {}", photo.path.display())
        }
    };
    crate::render::recipe(photo)
        .validate()
        .with_context(context)?;
    crate::masks::document(photo).with_context(context)?;
    Ok(())
}

fn compute_missing_summary(project: &Project) -> (usize, Option<PathBuf>) {
    let mut count = 0usize;
    let mut first_dir = None;
    for photo in &project.photos {
        if !photo.path.is_file() {
            count += 1;
            if first_dir.is_none() {
                first_dir = photo.path.parent().map(Path::to_path_buf);
            }
        }
    }
    (count, first_dir)
}

pub(crate) fn record_recent_project(path: &Path) -> Result<()> {
    let root = project_root()?;
    if path.parent() == Some(root.as_path()) {
        return Ok(());
    }
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let mut list = recent_external_projects();
    list.retain(|p| p != &canon);
    list.insert(0, canon);
    list.truncate(20);
    let file = root.join(RECENT_PROJECTS_FILE);
    let mut tmp = NamedTempFile::new_in(&root)?;
    serde_json::to_writer(&mut tmp, &list)?;
    tmp.persist(&file)?;
    Ok(())
}

pub(crate) fn recent_external_projects() -> Vec<PathBuf> {
    let Ok(root) = project_root() else {
        return Vec::new();
    };
    let file = root.join(RECENT_PROJECTS_FILE);
    let Ok(bytes) = fs::read(&file) else {
        return Vec::new();
    };
    serde_json::from_slice::<Vec<PathBuf>>(&bytes)
        .unwrap_or_default()
        .into_iter()
        .filter(|p| is_project(p) && p.is_file())
        .collect()
}

fn check_file(path: &Path) -> Result<fs::Metadata> {
    ensure!(is_project(path), "{}", tr("请选择原生版 .pmn 工程文件"));
    let metadata = fs::symlink_metadata(path).with_context(|| {
        if is_en() {
            format!("Cannot access project {}", path.display())
        } else {
            format!("无法访问项目 {}", path.display())
        }
    })?;
    ensure!(
        metadata.is_file(),
        "{}",
        if is_en() {
            format!("Please select a regular project file: {}", path.display())
        } else {
            format!("请选择普通工程文件 {}", path.display())
        }
    );
    Ok(metadata)
}

impl FileStamp {
    pub(crate) fn check_project(&self, path: &Path) -> Result<fs::Permissions> {
        let meta = check_file(path)?;
        ensure!(
            Self::new(&meta)? == *self,
            "{}",
            if is_en() {
                format!(
                    "Project was modified or replaced externally; operation stopped: {}",
                    path.display()
                )
            } else {
                format!("工程已在外部修改或替换，已停止操作 {}", path.display())
            }
        );
        Ok(meta.permissions())
    }

    fn check_writable(&self, path: &Path) -> Result<fs::Permissions> {
        let permissions = self.check_project(path)?;
        ensure!(
            !permissions.readonly(),
            "{}",
            if is_en() {
                format!("Project file is read-only: {}", path.display())
            } else {
                format!("工程文件为只读 {}", path.display())
            }
        );
        Ok(permissions)
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = pm_cache::sha256_bytes(data);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}
