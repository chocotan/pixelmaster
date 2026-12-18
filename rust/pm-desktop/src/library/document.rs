use super::FileStamp;
use anyhow::{ensure, Context, Result};
use pm_engine::project::{
    history::{EditorSnapshot, PhotoHistory},
    project_root, PhotoEntry, Project,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PMNATIVE";
const VERSION_V1: u32 = 1;
const VERSION: u32 = 2;
const MAX_BODY: u64 = 1 << 30;
const BLOB_REF_KEY: &str = "$pmBlob";
const BLOB_DEDUP_MIN_BYTES: usize = 4096;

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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    blobs: BTreeMap<String, String>,
}

pub(super) fn header(mut input: impl Read) -> Result<Header> {
    let mut signature = [0; 8];
    input.read_exact(&mut signature)?;
    ensure!(&signature == MAGIC, "不是原生版工程");
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    let version = u32::from_le_bytes(bytes);
    ensure!(
        version == VERSION_V1 || version == VERSION,
        "不支持的工程版本"
    );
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
        let mut data: Body = serde_json::from_slice(&body).context("工程内容无效")?;
        ensure!(
            summary.count == data.photos.len()
                && summary.cover.as_ref() == data.photos.first().map(|p| &p.path),
            "工程摘要不匹配"
        );
        for entry in &mut data.photos {
            hydrate_tool_state(&mut entry.current.tool_state, &data.blobs)?;
            for step in entry.history.steps_mut() {
                hydrate_tool_state(&mut step.snapshot.tool_state, &data.blobs)?;
            }
        }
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
        let mut blobs = BTreeMap::new();
        for p in &mut project.photos {
            let mut current = p.editor_snapshot();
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
            let data = blobs
                .get(key)
                .with_context(|| format!("工程缺少共享工具数据块 {key}"))?;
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
