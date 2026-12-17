use super::FileStamp;
use anyhow::{ensure, Context, Result};
use pm_engine::project::{
    history::{EditorSnapshot, PhotoHistory},
    project_root, PhotoEntry, Project,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::HashSet,
    fs,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PMNATIVE";
const VERSION: u32 = 1;
const MAX_BODY: u64 = 1 << 30;

struct LimitedWriter<W> {
    inner: W,
    remaining: u64,
}
impl<W: Write> Write for LimitedWriter<W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.len() as u64 > self.remaining {
            return Err(std::io::Error::other(
                "项目内容超出 1 GiB 限制，未替换磁盘文件",
            ));
        }
        let count = self.inner.write(data)?;
        self.remaining -= count as u64;
        Ok(count)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[derive(Clone)]
pub struct Document {
    pub project: Project,
    // The file worker saves a clone; only a successful replacement advances this stamp.
    disk: Arc<Mutex<FileStamp>>,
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
}

pub(super) fn header(mut input: impl Read) -> Result<Header> {
    let mut signature = [0; 8];
    input.read_exact(&mut signature)?;
    ensure!(&signature == MAGIC, "不是原生版工程");
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    ensure!(u32::from_le_bytes(bytes) == VERSION, "不支持的工程版本");
    input.read_exact(&mut bytes)?;
    let len = u32::from_le_bytes(bytes) as usize;
    ensure!(len <= 65536, "工程摘要过长");
    let mut data = vec![0; len];
    input.read_exact(&mut data)?;
    let summary: Header = serde_json::from_slice(&data)?;
    ensure!(
        (summary.count == 0) == summary.cover.is_none(),
        "工程封面和照片数量不匹配"
    );
    Ok(summary)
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
                    project.path = Some(path);
                    return Ok(Self {
                        project,
                        disk: Arc::new(Mutex::new(stamp)),
                    });
                }
                Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => tmp = e.file,
                Err(e) => return Err(e.error.into()),
            }
        }
        anyhow::bail!("无法分配工程名称")
    }
    pub fn open(path: &Path) -> Result<Self> {
        let stamp = FileStamp::new(&check_file(path)?)?;
        let file = fs::File::open(path)?;
        ensure!(
            FileStamp::new(&file.metadata()?)? == stamp,
            "工程已被替换，请重新打开"
        );
        let mut reader = BufReader::new(file);
        let summary = header(&mut reader)?;
        let mut stream = zstd::Decoder::new(reader)?;
        stream.window_log_max(27)?;
        let mut body = Vec::new();
        stream.take(MAX_BODY + 1).read_to_end(&mut body)?;
        ensure!(body.len() as u64 <= MAX_BODY, "工程内容超过 1 GiB 读取上限");
        let data: Body = serde_json::from_slice(&body).context("工程内容无效")?;
        ensure!(
            summary.count == data.photos.len()
                && summary.cover.as_ref() == data.photos.first().map(|p| &p.path),
            "工程摘要不匹配"
        );
        let mut seen = HashSet::new();
        for entry in &data.photos {
            let path = &entry.path;
            ensure!(
                path.file_name().is_some() && !path.as_os_str().as_encoded_bytes().contains(&0),
                "工程中的照片路径无效"
            );
            ensure!(seen.insert(path), "工程中有重复照片 {}", path.display());
            if let Some(meta) = path.to_str().and_then(|key| data.meta.get(key)) {
                ensure!(
                    meta.is_object(),
                    "照片评级和标记数据无效 {}",
                    path.display()
                );
            }
        }
        drop(seen);
        let mut photos = Vec::with_capacity(data.photos.len());
        for entry in data.photos {
            let mut photo = PhotoEntry::new(entry.path);
            photo.restore_snapshot(&entry.current);
            photo.history = entry.history;
            validate_photo(&mut photo, &entry.current)?;
            photos.push(photo);
        }
        stamp.check_project(path)?;
        Ok(Self {
            disk: Arc::new(Mutex::new(stamp)),
            project: Project {
                version: VERSION,
                current: data.current,
                photos,
                meta: data.meta,
                path: Some(path.to_owned()),
            },
        })
    }
    // Called on the file worker with an owned snapshot. Never duplicate the undo stack.
    fn encode(project: &mut Project, dir: &Path) -> Result<NamedTempFile> {
        let mut tmp = NamedTempFile::new_in(dir)?;
        let header = serde_json::to_vec(&Header {
            count: project.photos.len(),
            cover: project.photos.first().map(|p| p.path.clone()),
        })?;
        ensure!(header.len() <= 65536, "工程摘要过长");
        let mut out = BufWriter::new(tmp.as_file_mut());
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&(header.len() as u32).to_le_bytes())?;
        out.write_all(&header)?;
        let mut photos = Vec::with_capacity(project.photos.len());
        for p in &mut project.photos {
            let current = p.editor_snapshot();
            validate_photo(p, &current)?;
            photos.push(Entry {
                path: p.path.clone(),
                current,
                history: std::mem::take(&mut p.history),
            });
        }
        let body = Body {
            current: project.current,
            meta: std::mem::take(&mut project.meta),
            photos,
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
        let path = self.project.path.clone().context("项目缺少保存路径")?;
        let mut disk = self
            .disk
            .lock()
            .map_err(|_| anyhow::anyhow!("工程保存状态异常"))?;
        disk.check_writable(&path)?;
        let tmp = Self::encode(&mut self.project, path.parent().context("缺少项目目录")?)?;
        tmp.as_file().set_permissions(disk.check_writable(&path)?)?;
        let stamp = FileStamp::new(&tmp.as_file().metadata()?)?;
        tmp.persist(&path)
            .with_context(|| format!("替换项目失败 {}", path.display()))?;
        *disk = stamp;
        Ok(())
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

pub(super) fn is_project(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pmn"))
}

pub(super) fn validate_name(name: &str) -> Result<()> {
    let name = name.trim();
    ensure!(!name.is_empty(), "请输入项目名称");
    ensure!(
        !matches!(name, "." | "..")
            && !name.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|'])
            && !name.contains(char::is_control),
        "请输入文件名，不能包含路径分隔符或特殊字符"
    );
    Ok(())
}

fn validate_photo(photo: &mut PhotoEntry, current: &EditorSnapshot) -> Result<()> {
    let context = || format!("照片编辑记录无效 {}", photo.path.display());
    photo.history.validate(current).with_context(context)?;
    crate::render::recipe(photo)
        .validate()
        .with_context(context)?;
    crate::masks::document(photo).with_context(context)?;
    Ok(())
}

fn check_file(path: &Path) -> Result<fs::Metadata> {
    ensure!(is_project(path), "请选择原生版 .pmn 工程文件");
    let metadata =
        fs::symlink_metadata(path).with_context(|| format!("无法访问项目 {}", path.display()))?;
    ensure!(metadata.is_file(), "请选择普通工程文件 {}", path.display());
    Ok(metadata)
}

impl FileStamp {
    pub(crate) fn check_project(&self, path: &Path) -> Result<fs::Permissions> {
        let meta = check_file(path)?;
        ensure!(
            Self::new(&meta)? == *self,
            "工程已在外部修改或替换，已停止操作 {}",
            path.display()
        );
        Ok(meta.permissions())
    }

    fn check_writable(&self, path: &Path) -> Result<fs::Permissions> {
        let permissions = self.check_project(path)?;
        ensure!(!permissions.readonly(), "工程文件为只读 {}", path.display());
        Ok(permissions)
    }
}
