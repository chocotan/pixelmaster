//! The main file and crash recovery share the same compact snapshot format.
use super::{
    expanded_size_error, named_snapshot_count, sha256_hex, validate_photo_without_history,
    Document, Header, BLOB_DEDUP_MIN_BYTES, BLOB_REF_KEY, MAGIC, MAX_BODY, MAX_COMPRESSED_BODY,
    VERSION, VERSION_WITH_SNAPSHOTS,
};
use crate::i18n::tr;
use anyhow::{ensure, Result};
use pm_engine::project::{
    history::{EditorSnapshot, PhotoHistory},
    PhotoEntry, Project,
};
use serde::Serialize;
use serde_json::{Map, Value};
use std::{
    collections::BTreeMap,
    io::{BufWriter, Write},
    path::Path,
};
use tempfile::NamedTempFile;

struct LimitedWriter<W> {
    inner: W,
    remaining: u64,
    error: &'static str,
}

impl<W: Write> Write for LimitedWriter<W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.len() as u64 > self.remaining {
            return Err(std::io::Error::other(self.error));
        }
        let count = self.inner.write(data)?;
        self.remaining -= count as u64;
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[derive(Serialize)]
struct Body<'a> {
    current: i32,
    meta: &'a Map<String, Value>,
    photos: Vec<Entry<'a>>,
    sxb_multiplicative: bool,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    blobs: BTreeMap<String, &'a str>,
}

#[derive(Serialize)]
struct Entry<'a> {
    path: &'a Path,
    current: CompactSnapshot<'a>,
    history: History<'a>,
}

#[derive(Serialize)]
struct History<'a> {
    steps: Vec<Step<'a>>,
    cursor: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    snapshots: Vec<Named<'a>>,
}

#[derive(Serialize)]
struct Step<'a> {
    snapshot: CompactSnapshot<'a>,
    label: &'a str,
}

#[derive(Serialize)]
struct Named<'a> {
    id: u64,
    name: &'a str,
    snapshot: CompactSnapshot<'a>,
}

// Keep immutable snapshots shared with the editor. Only the current JSON
// record is materialized during serialization, never the whole undo stack.
struct CompactSnapshot<'a> {
    source: &'a EditorSnapshot,
    references: Vec<(&'a str, String)>,
}

impl<'a> CompactSnapshot<'a> {
    fn new(source: &'a EditorSnapshot, blobs: &mut BTreeMap<String, &'a str>) -> Self {
        let mut references = Vec::new();
        if let Some(state) = source.tool_state.as_object() {
            for (tool, value) in state {
                if let Some(text) = value.as_str().filter(|s| s.len() >= BLOB_DEDUP_MIN_BYTES) {
                    let key = sha256_hex(text.as_bytes());
                    blobs.entry(key.clone()).or_insert(text);
                    references.push((tool.as_str(), key));
                }
            }
        }
        Self { source, references }
    }
}

impl Serialize for CompactSnapshot<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value = serde_json::to_value(self.source).map_err(serde::ser::Error::custom)?;
        if let Some(params) = value.get_mut("params").and_then(Value::as_object_mut) {
            for key in ["ltAdjustmentBank", "ltHslBank", "ltCurveActive"] {
                if let Some(Value::Array(arr)) = params.get_mut(key) {
                    if arr.iter().all(|v| v.as_f64() == Some(0.0)) {
                        arr.clear();
                    }
                }
            }
        }
        for (tool, key) in &self.references {
            value["tool_state"][*tool] = serde_json::json!({(BLOB_REF_KEY): key});
        }
        value.serialize(serializer)
    }
}

impl<'a> Entry<'a> {
    fn prepare(
        photo: &'a mut PhotoEntry,
        current: &'a EditorSnapshot,
        blobs: &mut BTreeMap<String, &'a str>,
    ) -> Result<Self> {
        validate_photo_without_history(photo)?;
        let history = &mut photo.history;
        if history.validate(current).is_err() {
            // A save may observe an edit before its history entry. Repair the
            // cursor in this owned document, preserving all named snapshots.
            let (recovered, _) = PhotoHistory::from_persisted(
                history.steps().to_vec(),
                Some(history.cursor().saturating_add(1)),
                history.named_snapshots().to_vec(),
                current,
            )?;
            *history = recovered;
        }
        let steps = history
            .steps()
            .iter()
            .map(|step| Step {
                label: &step.label,
                snapshot: CompactSnapshot::new(&step.snapshot, blobs),
            })
            .collect();
        let snapshots = history
            .named_snapshots()
            .iter()
            .map(|named| Named {
                id: named.id,
                name: &named.name,
                snapshot: CompactSnapshot::new(&named.snapshot, blobs),
            })
            .collect();
        Ok(Self {
            path: &photo.path,
            current: CompactSnapshot::new(current, blobs),
            history: History {
                steps,
                cursor: history.cursor(),
                snapshots,
            },
        })
    }
}

impl Document {
    pub(super) fn encode(project: &mut Project, dir: &Path) -> Result<NamedTempFile> {
        let mut tmp = NamedTempFile::new_in(dir)?;
        let named_count = named_snapshot_count(project);
        let header = serde_json::to_vec(&Header {
            count: project.photos.len(),
            cover: project.photos.first().map(|p| p.path.clone()),
            named_snapshots: (named_count > 0).then_some(named_count),
        })?;
        ensure!(header.len() <= 65536, "{}", tr("工程摘要过长"));
        let current: Vec<_> = project
            .photos
            .iter()
            .map(PhotoEntry::editor_snapshot)
            .collect();
        let mut blobs = BTreeMap::new();
        let photos = project
            .photos
            .iter_mut()
            .zip(&current)
            .map(|(photo, state)| Entry::prepare(photo, state, &mut blobs))
            .collect::<Result<Vec<_>>>()?;
        let version = if named_count > 0 {
            VERSION_WITH_SNAPSHOTS
        } else {
            VERSION
        };
        let body = Body {
            sxb_multiplicative: true,
            current: project.current,
            meta: &project.meta,
            photos,
            blobs,
        };
        let mut out = BufWriter::new(LimitedWriter {
            inner: tmp.as_file_mut(),
            remaining: MAX_COMPRESSED_BODY,
            error: tr("项目内容超出 1 GiB 限制，未替换磁盘文件"),
        });
        out.write_all(MAGIC)?;
        out.write_all(&version.to_le_bytes())?;
        out.write_all(&(header.len() as u32).to_le_bytes())?;
        out.write_all(&header)?;
        let mut compressor = zstd::Encoder::new(out, 3)?;
        compressor.include_checksum(true)?;
        {
            // Do not save a compressed file whose expanded body cannot be reopened.
            let mut encoded = BufWriter::new(LimitedWriter {
                inner: &mut compressor,
                remaining: MAX_BODY,
                error: expanded_size_error(),
            });
            serde_json::to_writer(&mut encoded, &body)?;
            encoded.flush()?;
        }
        compressor.finish()?.flush()?;
        tmp.as_file().sync_all()?;
        Ok(tmp)
    }
}
