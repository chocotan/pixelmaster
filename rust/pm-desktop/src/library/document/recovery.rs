//! Read the container independently of the in-memory history representation.
//! A single malformed snapshot must not reject the entire multi-photo body.
use super::{
    body_stream, expanded_size_error, header, sha256_hex, validate_photo_without_history,
    BLOB_REF_KEY, MAX_BODY, VERSION,
};
use crate::i18n::{is_en, pick, tr};
use anyhow::{ensure, Context, Result};
use pm_engine::project::{
    history::{EditorSnapshot, HistoryStep, NamedSnapshot, PhotoHistory},
    PhotoEntry, Project,
};
use serde::{de::DeserializeOwned, Deserialize, Deserializer};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Deserialize)]
struct Body {
    current: i32,
    meta: Map<String, Value>,
    photos: Vec<Entry>,
    #[serde(default)]
    sxb_multiplicative: bool,
    #[serde(default)]
    blobs: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct Entry {
    path: PathBuf,
    #[serde(default)]
    current: Option<Record<EditorSnapshot>>,
    #[serde(default)]
    history: History,
}

#[derive(Default, Deserialize)]
struct History {
    #[serde(default)]
    steps: Vec<Record<HistoryStep>>,
    #[serde(default)]
    cursor: Value,
    #[serde(default)]
    snapshots: Vec<Record<NamedSnapshot>>,
}

// Consume a complete JSON item before decoding its fields. This leaves the
// reader positioned at the next item even on a type error inside a snapshot.
struct Record<T>(serde_json::Result<T>);

impl<'de, T: DeserializeOwned> Deserialize<'de> for Record<T> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        Ok(Self(serde_json::from_value(Value::deserialize(input)?)))
    }
}

#[derive(Default)]
pub(super) struct Recovery {
    pub warnings: Vec<String>,
    pub incomplete: bool,
}

impl Recovery {
    pub fn isolate(&mut self, message: String) {
        if !self.incomplete {
            // The first warning must identify the first unrecoverable record,
            // even if a previous photo only required a cursor repair.
            self.warnings.insert(0, message);
            self.incomplete = true;
        } else {
            self.warnings.push(message);
        }
    }
}

struct SnapshotReader {
    sxb_multiplicative: bool,
    blobs: BTreeMap<String, Value>,
}

impl SnapshotReader {
    fn migrate(&self, snapshot: &mut EditorSnapshot) {
        if !self.sxb_multiplicative && snapshot.params.retouch_double_chin_fold == 0.0 {
            snapshot.params.retouch_double_chin_fold = 100.0;
        }
    }

    fn restore_tools(&self, snapshot: &mut EditorSnapshot) -> Result<()> {
        let Some(state) = snapshot.tool_state.as_object_mut() else {
            return Ok(());
        };
        let mut missing = Vec::new();
        state.retain(|tool, value| {
            let Some(reference) = value
                .as_object()
                .filter(|obj| obj.len() == 1)
                .and_then(|obj| obj.get(BLOB_REF_KEY))
            else {
                return true;
            };
            if let Some(blob) = reference.as_str().and_then(|key| self.blobs.get(key)) {
                *value = blob.clone();
                true
            } else {
                missing.push(tool.clone());
                false
            }
        });
        ensure!(
            missing.is_empty(),
            "{} · {}",
            pick("工具数据块缺失或损坏", "Missing or corrupt tool data"),
            missing.join(", ")
        );
        Ok(())
    }

    fn restore_checked(
        &self,
        snapshot: &mut Arc<EditorSnapshot>,
        photo: &mut PhotoEntry,
    ) -> Result<()> {
        let snapshot = Arc::make_mut(snapshot);
        self.migrate(snapshot);
        // Validate parameters and geometry while large tool strings are
        // still references, avoiding an extra copy for each historic edit.
        photo.restore_snapshot(snapshot);
        validate_photo_without_history(photo)?;
        self.restore_tools(snapshot)
    }

    fn restore_named(
        &self,
        records: Vec<Record<NamedSnapshot>>,
        photo: &mut PhotoEntry,
        recovery: &mut Recovery,
    ) -> Vec<NamedSnapshot> {
        let mut ids = HashSet::new();
        let mut snapshots = Vec::with_capacity(records.len());
        for (index, record) in records.into_iter().enumerate() {
            let item = record.0.map_err(anyhow::Error::from).and_then(|mut item| {
                self.restore_checked(&mut item.snapshot, photo)
                    .with_context(|| format!("{} (#{})", item.name, item.id))?;
                ensure!(
                    item.id != 0 && ids.insert(item.id),
                    "{} #{}",
                    pick("快照编号为零或重复", "Zero or duplicate snapshot ID"),
                    item.id
                );
                Ok(item)
            });
            match item {
                Ok(item) => snapshots.push(item),
                Err(err) => recovery.isolate(format!(
                    "{} · history.snapshots[{index}] · {err:#}",
                    photo.path.display()
                )),
            }
        }
        snapshots
    }

    fn restore_current(
        &self,
        record: Option<Record<EditorSnapshot>>,
        photo: &mut PhotoEntry,
        recovery: &mut Recovery,
    ) -> Result<EditorSnapshot> {
        let mut current = record
            .context(pick("缺少当前编辑", "Missing current edits"))?
            .0?;
        self.migrate(&mut current);
        if let Err(err) = self.restore_tools(&mut current) {
            // Keep edits and all unrelated tool fields in the recovery view.
            recovery.isolate(format!("{} · current · {err:#}", photo.path.display()));
        }
        photo.restore_snapshot(&current);
        crate::render::recipe(photo).validate()?;
        if let Err(err) = crate::masks::document(photo) {
            // Preserve the original mask payload. Strict projection continues
            // to reject this photo for rendering/export.
            recovery.isolate(format!(
                "{} · current.local_masks · {err:#}",
                photo.path.display()
            ));
        }
        Ok(current)
    }

    fn photo(&self, entry: Entry, recovery: &mut Recovery) -> Result<PhotoEntry> {
        let mut photo = PhotoEntry::new(entry.path);
        let name = photo.path.display().to_string();
        let history = entry.history;
        let cursor = history
            .cursor
            .as_u64()
            .and_then(|v| usize::try_from(v).ok());
        let mut position = (history.steps.is_empty() && cursor.unwrap_or(0) == 0).then_some(0);
        let mut steps = Vec::with_capacity(history.steps.len());
        let mut fallback = None;
        for (index, record) in history.steps.into_iter().enumerate() {
            if Some(index) == cursor {
                position = Some(steps.len());
            }
            let step = record.0.map_err(anyhow::Error::from).and_then(|mut step| {
                self.restore_checked(&mut step.snapshot, &mut photo)?;
                Ok(step)
            });
            match step {
                Ok(step) => {
                    if Some(index) == cursor {
                        fallback = Some(step.snapshot.clone());
                    }
                    steps.push(step);
                }
                Err(err) => recovery.isolate(format!("{name} · history.steps[{index}] · {err:#}")),
            }
        }

        let snapshots = self.restore_named(history.snapshots, &mut photo, recovery);
        // Never promote an arbitrary undo step or named snapshot to current.
        // The cursor's exact step is the only backup for unreadable current data.
        let current = match self.restore_current(entry.current, &mut photo, recovery) {
            Ok(current) => current,
            Err(err) => {
                recovery.isolate(format!("{name} · current · {err:#}"));
                if let Some(step) = fallback {
                    photo.restore_snapshot(&step);
                } else {
                    photo = PhotoEntry::new(photo.path);
                }
                photo.editor_snapshot()
            }
        };
        let (restored, repaired) =
            PhotoHistory::from_persisted(steps, position, snapshots, &current)?;
        if repaired {
            recovery.warnings.push(if is_en() {
                format!("Repaired history cursor for {name} (current edits preserved)")
            } else {
                format!("已修复 {name} 的历史记录游标（当前修图参数完整保留）")
            });
        }
        photo.history = restored;
        Ok(photo)
    }
}

pub(super) fn decode_project_file(path: &Path) -> Result<(Project, Recovery)> {
    let mut file = BufReader::new(File::open(path)?);
    let summary = header(&mut file)?;
    let mut body = Vec::new();
    body_stream(file)?.read_to_end(&mut body)?;
    ensure!(body.len() as u64 <= MAX_BODY, "{}", expanded_size_error());
    let data: Body = serde_json::from_slice(&body).with_context(|| tr("工程内容无效"))?;
    drop(body);
    ensure!(
        summary.count == data.photos.len()
            && summary.cover.as_ref() == data.photos.first().map(|p| &p.path),
        "{}",
        tr("工程摘要不匹配")
    );

    let mut seen = HashSet::with_capacity(data.photos.len());
    let mut photos = Vec::with_capacity(data.photos.len());
    let mut recovery = Recovery::default();
    if let Some(expected) = summary.named_snapshots {
        let stored: usize = data.photos.iter().map(|p| p.history.snapshots.len()).sum();
        if stored != expected {
            recovery.isolate(format!(
                "{} · {stored}/{expected}",
                pick(
                    "工程命名快照数量与摘要不符",
                    "Named snapshot count does not match the project header"
                )
            ));
        }
    }
    let mut reader = SnapshotReader {
        sxb_multiplicative: data.sxb_multiplicative,
        blobs: data.blobs,
    };
    // Each shared payload is checked once, however many snapshots reference it.
    reader.blobs.retain(|key, data| {
        data.as_str()
            .is_some_and(|s| sha256_hex(s.as_bytes()) == *key)
    });
    let mut meta = data.meta;
    for entry in data.photos {
        let p = &entry.path;
        if p.file_name().is_none() || p.as_os_str().as_encoded_bytes().contains(&0) {
            recovery.isolate(if is_en() {
                format!("Skipped damaged path entry {}", p.display())
            } else {
                format!("已跳过工程中路径损坏的条目 {}", p.display())
            });
            continue;
        }
        if !seen.insert(p.clone()) {
            recovery.isolate(if is_en() {
                format!("Deduplicated duplicate photo {}", p.display())
            } else {
                format!("已自动去重工程中的重复照片 {}", p.display())
            });
            continue;
        }
        if let Some(key) = p.to_str() {
            if meta.get(key).is_some_and(|v| !v.is_object()) {
                meta.remove(key);
                recovery.isolate(if is_en() {
                    format!("Repaired corrupted photo metadata {}", p.display())
                } else {
                    format!("已修复损坏的照片元数据 {}", p.display())
                });
            }
        }
        photos.push(reader.photo(entry, &mut recovery)?);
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
        recovery,
    ))
}
