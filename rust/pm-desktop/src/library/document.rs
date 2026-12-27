use super::{import::supported_photo, FileStamp};
use crate::i18n::{is_en, tr};
use anyhow::{ensure, Context, Result};
use pm_engine::project::{
    history::{EditorSnapshot, PhotoHistory},
    project_root, PhotoEntry, Project,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    fs,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex},
    time::Instant,
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PMNATIVE";
const VERSION_V1: u32 = 1;
const VERSION: u32 = 2;
const MAX_BODY: u64 = 1 << 30;
const BLOB_REF_KEY: &str = "$pmBlob";
const BLOB_DEDUP_MIN_BYTES: usize = 4096;
const RELINK_SCAN_LIMIT: usize = 50_000;

struct LimitedWriter<W> {
    inner: W,
    remaining: u64,
}
impl<W: Write> Write for LimitedWriter<W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.len() as u64 > self.remaining {
            return Err(std::io::Error::other(tr(
                "项目内容超出 1 GiB 限制，未替换磁盘文件",
            )));
        }
        let count = self.inner.write(data)?;
        self.remaining -= count as u64;
        Ok(count)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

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
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Header {
    pub count: usize,
    pub cover: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    path: PathBuf,
    current: EditorSnapshot,
    history: PhotoHistory,
}

#[derive(Serialize, Deserialize)]
struct Body {
    current: i32,
    meta: Map<String, Value>,
    photos: Vec<Entry>,
    #[serde(default)]
    sxb_multiplicative: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    blobs: BTreeMap<String, String>,
}

fn sync_parent_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(dir_file) = fs::File::open(dir) {
        let _ = dir_file.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

pub(crate) fn autosave_path(project_path: &Path) -> PathBuf {
    let mut os = project_path.as_os_str().to_os_string();
    os.push(".autosave");
    PathBuf::from(os)
}

pub(crate) fn has_valid_autosave(project_path: &Path, project_stamp: &FileStamp) -> bool {
    let sidecar = autosave_path(project_path);
    let Ok(meta) = fs::symlink_metadata(&sidecar) else {
        return false;
    };
    if !meta.is_file() || meta.len() == 0 {
        return false;
    }
    if let Ok(modified) = meta.modified() {
        if modified < project_stamp.modified {
            return false;
        }
    }
    fs::File::open(&sidecar)
        .ok()
        .and_then(|file| header(BufReader::new(file)).ok())
        .is_some()
}

pub(crate) fn remove_autosave_for(project_path: &Path) -> Result<()> {
    let sidecar = autosave_path(project_path);
    match fs::remove_file(&sidecar) {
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

pub(crate) fn rename_autosave_for(old_path: &Path, new_path: &Path) {
    let old_sidecar = autosave_path(old_path);
    if !old_sidecar.is_file() {
        return;
    }
    let new_sidecar = autosave_path(new_path);
    if fs::rename(&old_sidecar, &new_sidecar).is_ok() {
        if let Some(dir) = new_sidecar.parent() {
            sync_parent_dir(dir);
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
        version == VERSION_V1 || version == VERSION,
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
        tr("工程内容超过 1 GiB 读取上限")
    );
    ensure!(
        sources.photos.len() == summary.count,
        "{}",
        tr("工程摘要不匹配")
    );
    Ok(sources.photos.into_iter().map(|photo| photo.path).collect())
}

fn decode_project_file(path: &Path) -> Result<(Project, Vec<String>)> {
    let file = fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let summary = header(&mut reader)?;
    let mut body = Vec::new();
    body_stream(reader)?.read_to_end(&mut body)?;
    ensure!(
        body.len() as u64 <= MAX_BODY,
        "{}",
        tr("工程内容超过 1 GiB 读取上限")
    );
    let data: Body = serde_json::from_slice(&body).with_context(|| tr("工程内容无效"))?;
    ensure!(
        summary.count == data.photos.len()
            && summary.cover.as_ref() == data.photos.first().map(|p| &p.path),
        "{}",
        tr("工程摘要不匹配")
    );

    let mut seen = HashSet::with_capacity(data.photos.len());
    let mut photos = Vec::with_capacity(data.photos.len());
    let mut warnings = Vec::new();
    let sxb_multiplicative = data.sxb_multiplicative;
    let blobs = data.blobs;
    let mut meta = data.meta;

    for mut entry in data.photos {
        let p = &entry.path;
        if p.file_name().is_none() || p.as_os_str().as_encoded_bytes().contains(&0) {
            warnings.push(if is_en() {
                format!("Skipped damaged path entry {}", p.display())
            } else {
                format!("已跳过工程中路径损坏的条目 {}", p.display())
            });
            continue;
        }
        if !seen.insert(p.clone()) {
            warnings.push(if is_en() {
                format!("Deduplicated duplicate photo {}", p.display())
            } else {
                format!("已自动去重工程中的重复照片 {}", p.display())
            });
            continue;
        }
        if let Some(key) = p.to_str() {
            if meta.get(key).is_some_and(|v| !v.is_object()) {
                meta.remove(key);
                warnings.push(if is_en() {
                    format!("Repaired corrupted photo metadata {}", p.display())
                } else {
                    format!("已修复损坏的照片元数据 {}", p.display())
                });
            }
        }

        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let current_ok = hydrate_tool_state(&mut entry.current.tool_state, &blobs).is_ok();
        if current_ok && !sxb_multiplicative && entry.current.params.retouch_double_chin_fold == 0.0 {
            entry.current.params.retouch_double_chin_fold = 100.0;
        }
        let mut history_ok = true;
        for step in entry.history.steps_mut() {
            if hydrate_tool_state(&mut step.snapshot.tool_state, &blobs).is_err() {
                history_ok = false;
                break;
            }
            if !sxb_multiplicative && step.snapshot.params.retouch_double_chin_fold == 0.0 {
                step.snapshot.params.retouch_double_chin_fold = 100.0;
            }
        }

        let mut photo = PhotoEntry::new(entry.path);
        if current_ok {
            photo.restore_snapshot(&entry.current);
            if history_ok {
                photo.history = entry.history;
            }
            if validate_photo(&mut photo, &entry.current).is_err() {
                // Tier 1 隔离：若当前参数与蒙版有效，仅重置损坏的历史游标，完整保留当前修图效果。
                photo.history = PhotoHistory::default();
                let current_valid = crate::render::recipe(&photo).validate().is_ok()
                    && crate::masks::document(&photo).is_ok();
                if current_valid {
                    warnings.push(if is_en() {
                        format!("Repaired history cursor for {name} (current edits preserved)")
                    } else {
                        format!("已修复 {name} 的历史记录游标（当前修图参数完整保留）")
                    });
                } else {
                    // Tier 2 隔离：仅重置这一张损坏照片，不让单张损坏锁死整套 2,000 张工程。
                    photo = PhotoEntry::new(photo.path);
                    warnings.push(if is_en() {
                        format!("Isolated and reset damaged edits on {name}")
                    } else {
                        format!("已隔离并重置编辑记录损坏的照片 {name}")
                    });
                }
            } else if !history_ok {
                warnings.push(if is_en() {
                    format!("Repaired partial history on {name} (current edits preserved)")
                } else {
                    format!("已修复 {name} 的部分历史块（当前修图参数完整保留）")
                });
            }
        } else {
            warnings.push(if is_en() {
                format!("Isolated and reset photo missing tool data block: {name}")
            } else {
                format!("已隔离并重置工具数据块缺失的照片 {name}")
            });
        }
        photos.push(photo);
    }

    let current = if photos.is_empty() {
        -1
    } else {
        data.current.clamp(0, photos.len().saturating_sub(1) as i32)
    };
    Ok((
        Project {
            version: VERSION,
            current,
            photos,
            meta,
            path: Some(path.to_owned()),
        },
        warnings,
    ))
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
        let sidecar = autosave_path(path);
        let sidecar_eligible = fs::symlink_metadata(&sidecar)
            .ok()
            .filter(|m| m.is_file() && m.len() > 0)
            .and_then(|m| m.modified().ok())
            .is_some_and(|m| m >= stamp.modified);

        let mut recovered_from_autosave = false;
        let recovered_warnings;
        let project = if sidecar_eligible {
            match decode_project_file(&sidecar) {
                Ok((mut proj, warnings)) => {
                    proj.path = Some(path.to_owned());
                    recovered_from_autosave = true;
                    recovered_warnings = warnings;
                    proj
                }
                Err(err) => {
                    eprintln!("[autosave] ignoring invalid recovery sidecar {}: {err:#}", sidecar.display());
                    if let Err(err) = remove_autosave_for(path) {
                        eprintln!("[autosave] {err:#}");
                    }
                    let (mut proj, mut warnings) = decode_project_file(path)?;
                    proj.path = Some(path.to_owned());
                    warnings.push(
                        tr("检测到不完整的自动恢复文件并已忽略，已加载上次正式保存的工程").into(),
                    );
                    recovered_warnings = warnings;
                    proj
                }
            }
        } else {
            let (mut proj, warnings) = decode_project_file(path)?;
            proj.path = Some(path.to_owned());
            recovered_warnings = warnings;
            proj
        };

        stamp.check_project(path)?;
        Ok(Self {
            disk: Arc::new(Mutex::new(DiskState {
                stamp,
                generation: 0,
            })),
            autosave: Arc::new(Mutex::new(AutosaveTracker::default())),
            recovered_from_autosave,
            recovered_warnings,
            project,
        })
    }

    // Called on the file worker with an owned snapshot. Never duplicate the undo stack.
    fn encode(project: &mut Project, dir: &Path) -> Result<NamedTempFile> {
        let mut tmp = NamedTempFile::new_in(dir)?;
        let header = serde_json::to_vec(&Header {
            count: project.photos.len(),
            cover: project.photos.first().map(|p| p.path.clone()),
        })?;
        ensure!(header.len() <= 65536, "{}", tr("工程摘要过长"));
        let mut out = BufWriter::new(tmp.as_file_mut());
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&(header.len() as u32).to_le_bytes())?;
        out.write_all(&header)?;
        let mut photos = Vec::with_capacity(project.photos.len());
        let mut blobs = BTreeMap::new();
        for p in &mut project.photos {
            let mut current = p.editor_snapshot();
            // 若单张历史游标与当前参数出现偏差但当前参数有效，自动自愈历史，避免整套工程无法保存。
            if p.history.validate(&current).is_err()
                && crate::render::recipe(p).validate().is_ok()
                && crate::masks::document(p).is_ok()
            {
                p.history = PhotoHistory::default();
            }
            validate_photo(p, &current)?;
            let mut history = std::mem::take(&mut p.history);
            dedup_tool_state(&mut current.tool_state, &mut blobs);
            for step in history.steps_mut() {
                dedup_tool_state(&mut step.snapshot.tool_state, &mut blobs);
            }
            photos.push(Entry {
                path: p.path.clone(),
                current,
                history,
            });
        }
        let body = Body {
            sxb_multiplicative: true,
            current: project.current,
            meta: std::mem::take(&mut project.meta),
            photos,
            blobs,
        };
        let mut compressor = zstd::Encoder::new(out, 3)?;
        compressor.include_checksum(true)?;
        let mut encoded = BufWriter::new(LimitedWriter {
            inner: &mut compressor,
            remaining: MAX_BODY,
        });
        serde_json::to_writer(&mut encoded, &body)?;
        encoded.flush()?;
        drop(encoded);
        {
            let mut writer = compressor.finish()?;
            writer.flush()?;
        }
        tmp.as_file().sync_all()?;
        Ok(tmp)
    }

    pub fn save(mut self) -> Result<()> {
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
        if let Some(path) = self.project.path.as_deref() {
            remove_autosave_for(path)?;
        }
        Ok(())
    }

    // Reserve before dispatch so even a worker that has not started yet can be cancelled.
    pub(crate) fn next_autosave_generation(&self) -> u64 {
        let mut disk = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        disk.generation += 1;
        disk.generation
    }

    /// 原子写入崩溃恢复备份 `<project>.pmn.autosave`（不触碰主 `.pmn` 的 `FileStamp`）。
    pub(crate) fn save_autosave(mut self, generation: u64) -> Result<bool> {
        let path = self
            .project
            .path
            .clone()
            .with_context(|| tr("项目缺少保存路径"))?;
        let dir = path.parent().with_context(|| tr("缺少项目目录"))?;
        let sidecar = autosave_path(&path);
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
        Ok(true)
    }

    pub(crate) fn missing_photos_summary(&self) -> (usize, Option<PathBuf>) {
        let mut count = 0usize;
        let mut first_dir = None;
        for photo in &self.project.photos {
            if !photo.path.is_file() {
                count += 1;
                if first_dir.is_none() {
                    first_dir = photo.path.parent().map(Path::to_path_buf);
                }
            }
        }
        (count, first_dir)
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

fn validate_photo(photo: &mut PhotoEntry, current: &EditorSnapshot) -> Result<()> {
    let context = || {
        if is_en() {
            format!("Invalid photo edit record: {}", photo.path.display())
        } else {
            format!("照片编辑记录无效 {}", photo.path.display())
        }
    };
    photo.history.validate(current).with_context(context)?;
    crate::render::recipe(photo)
        .validate()
        .with_context(context)?;
    crate::masks::document(photo).with_context(context)?;
    Ok(())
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

fn dedup_tool_state(state: &mut Value, blobs: &mut BTreeMap<String, String>) {
    let Some(map) = state.as_object_mut() else {
        return;
    };
    for value in map.values_mut() {
        let replace_key = match value {
            Value::String(s) if s.len() >= BLOB_DEDUP_MIN_BYTES => {
                let key = sha256_hex(s.as_bytes());
                blobs.entry(key.clone()).or_insert_with(|| std::mem::take(s));
                Some(key)
            }
            _ => None,
        };
        if let Some(key) = replace_key {
            let mut reference = Map::with_capacity(1);
            reference.insert(BLOB_REF_KEY.into(), Value::String(key));
            *value = Value::Object(reference);
        }
    }
}

fn hydrate_tool_state(state: &mut Value, blobs: &BTreeMap<String, String>) -> Result<()> {
    let Some(map) = state.as_object_mut() else {
        return Ok(());
    };
    for value in map.values_mut() {
        let key = value.as_object().and_then(|obj| {
            if obj.len() == 1 {
                obj.get(BLOB_REF_KEY).and_then(Value::as_str)
            } else {
                None
            }
        });
        if let Some(key) = key {
            let data = blobs.get(key).with_context(|| {
                if is_en() {
                    format!("Project missing shared tool data block {key}")
                } else {
                    format!("工程缺少共享工具数据块 {key}")
                }
            })?;
            *value = Value::String(data.clone());
        }
    }
    Ok(())
}

/// Self-contained FIPS 180-4 SHA-256 hex digest for content-addressed `.pmn` v2 blob deduplication.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let pad_len = (64 - (data.len() + 9) % 64) % 64;
    let total = data.len() + 1 + pad_len + 8;
    let mut block = [0u8; 64];
    let mut offset = 0usize;
    while offset < total {
        for (i, b) in block.iter_mut().enumerate() {
            let idx = offset + i;
            *b = if idx < data.len() {
                data[idx]
            } else if idx == data.len() {
                0x80
            } else if idx >= total - 8 {
                bit_len.to_be_bytes()[idx - (total - 8)]
            } else {
                0
            };
        }
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
        offset += 64;
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}
