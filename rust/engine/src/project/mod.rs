use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{mpsc, Arc},
    thread,
    time::{Duration, SystemTime},
};

use anyhow::{bail, Context, Result};
use crate::{AdjustParams, LOCAL_ADJUSTMENT_RECORDS, LOCAL_ADJUSTMENT_VALUES};
use serde::{
    de::Error as DeError, ser::Error as SerError, Deserialize, Deserializer, Serialize, Serializer,
};
use serde_json::{Map, Value};

#[path = "../history.rs"]
pub mod history;
pub mod transfer;
use history::{EditorSnapshot, HistoryAction, PhotoHistory};

pub type Curve = Vec<(f32, f32)>;
pub type CurveBank = [Curve; 4];

pub fn identity_curves() -> CurveBank {
    std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)])
}

#[derive(Clone, Debug)]
pub struct PhotoEntry {
    pub path: PathBuf,
    pub params: AdjustParams,
    pub curves: CurveBank,
    pub local_curves: HashMap<u8, CurveBank>,
    pub local_masks: Value,
    /// Persisted at photo.toolState; crop/remove tools store their JSON here.
    pub tool_state: Value,
    pub history: PhotoHistory,
    extras: Map<String, Value>,
    photo_extras: Map<String, Value>,
    local_pro_grading_cache: Arc<crate::local_pro_grading::LocalProGradingBank>,
}

pub(crate) const RAW_COLOR_NOISE: f32 = 25.0;

/// Color-noise slider baseline, also used by the UI without building a full recipe.
pub const fn default_color_noise(is_raw: bool) -> f32 {
    if is_raw {
        RAW_COLOR_NOISE
    } else {
        0.0
    }
}

/// New project photos, edit comparisons and explicit resets share this baseline.
/// Saved edits (including a zero on RAW) and source-independent SDK defaults stay intact.
pub fn edit_baseline(is_raw: bool) -> AdjustParams {
    AdjustParams {
        color_noise: default_color_noise(is_raw),
        ..AdjustParams::default()
    }
}

impl PhotoEntry {
    pub fn new(path: PathBuf) -> Self {
        let params = edit_baseline(crate::decode::is_raw_path(&path));
        Self {
            path,
            params,
            curves: identity_curves(),
            local_curves: HashMap::new(),
            local_masks: Value::Object(Map::new()),
            tool_state: Value::Object(Map::new()),
            history: PhotoHistory::default(),
            extras: Map::new(),
            photo_extras: Map::new(),
            local_pro_grading_cache: Arc::new(crate::local_pro_grading::LocalProGradingBank::new()),
        }
    }

    // Parameter extras travel with both the current .pmn snapshot and each undo step.
    pub fn dcp_profile_path(&self) -> Option<&str> {
        let path = self.extras.get("dcpProfilePath")?.as_str()?;
        (!path.trim().is_empty() && crate::decode::is_raw_path(&self.path)).then_some(path)
    }

    pub fn set_dcp_profile_path(&mut self, path: Option<&str>) -> bool {
        let path = path.map(str::trim).filter(|s| !s.is_empty());
        if self.dcp_profile_path() == path {
            return false;
        }
        if let Some(path) = path {
            if !crate::decode::is_raw_path(&self.path) {
                return false;
            }
            self.extras.insert("dcpProfilePath".into(), path.into());
        } else {
            self.extras.remove("dcpProfilePath");
        }
        true
    }

    pub fn lens_profile_override(&self) -> Option<&str> {
        let name = self.extras.get("lensProfileOverride")?.as_str()?;
        let trimmed = name.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }

    pub fn set_lens_profile_override(&mut self, lens: Option<&str>) -> bool {
        let lens = lens.map(str::trim).filter(|s| !s.is_empty());
        if self.lens_profile_override() == lens {
            return false;
        }
        if let Some(lens) = lens {
            self.extras
                .insert("lensProfileOverride".into(), lens.into());
        } else {
            self.extras.remove("lensProfileOverride");
        }
        true
    }

    pub fn global_lut_path(&self) -> Option<&str> {
        let path = self.extras.get("globalLutPath")?.as_str()?;
        let trimmed = path.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }

    pub fn set_global_lut_path(&mut self, path: Option<&str>) -> bool {
        let path = path.map(str::trim).filter(|s| !s.is_empty());
        if self.global_lut_path() == path {
            return false;
        }
        if let Some(path) = path {
            self.extras.insert("globalLutPath".into(), path.into());
        } else {
            self.extras.remove("globalLutPath");
        }
        true
    }

    pub fn color_match_ref_path(&self) -> Option<&str> {
        let path = self.extras.get("colorMatchRefPath")?.as_str()?;
        let trimmed = path.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }

    pub fn set_color_match_ref_path(&mut self, path: Option<&str>) -> bool {
        let path = path.map(str::trim).filter(|s| !s.is_empty());
        if self.color_match_ref_path() == path {
            return false;
        }
        if let Some(path) = path {
            self.extras
                .insert("colorMatchRefPath".into(), path.into());
        } else {
            self.extras.remove("colorMatchRefPath");
        }
        true
    }

    /// Sparse advanced local grading bank (Local Point Color, Local 3D LUT, Local Detail)
    /// persisted in `photo.params.localProGrading` and included in every undo/redo snapshot.
    pub fn local_pro_grading_arc(&self) -> &Arc<crate::local_pro_grading::LocalProGradingBank> {
        &self.local_pro_grading_cache
    }

    pub fn local_pro_grading(&self) -> crate::local_pro_grading::LocalProGradingBank {
        (*self.local_pro_grading_cache).clone()
    }

    fn parse_local_pro_grading(
        extras: &Map<String, Value>,
    ) -> crate::local_pro_grading::LocalProGradingBank {
        extras
            .get("localProGrading")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default()
    }

    pub fn set_local_pro_grading(
        &mut self,
        mut bank: crate::local_pro_grading::LocalProGradingBank,
    ) -> bool {
        bank.retain(|&rec, val| {
            usize::from(rec) < LOCAL_ADJUSTMENT_RECORDS && val.has_any_state()
        });
        if *self.local_pro_grading_cache == bank {
            return false;
        }
        if bank.is_empty() {
            self.extras.remove("localProGrading");
        } else if let Ok(val) = serde_json::to_value(&bank) {
            self.extras.insert("localProGrading".into(), val);
        }
        self.local_pro_grading_cache = Arc::new(bank);
        true
    }

    pub fn local_pro_grading_for(
        &self,
        record: u8,
    ) -> crate::local_pro_grading::LocalProGradingRecord {
        self.local_pro_grading_cache
            .get(&record)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_local_pro_grading_for(
        &mut self,
        record: u8,
        entry: crate::local_pro_grading::LocalProGradingRecord,
    ) -> bool {
        let mut bank = self.local_pro_grading();
        if !entry.has_any_state() {
            bank.remove(&record);
        } else {
            bank.insert(record, entry);
        }
        self.set_local_pro_grading(bank)
    }

    pub fn set_editor_snapshot(
        &mut self,
        params: AdjustParams,
        curves: CurveBank,
        local_curves: &HashMap<u8, CurveBank>,
    ) {
        self.params = params;
        self.curves = curves;
        self.local_curves = local_curves.clone();
        merge_local_snapshot(&mut self.local_masks, &self.params, local_curves);
    }

    pub fn editor_snapshot(&self) -> EditorSnapshot {
        EditorSnapshot {
            params: self.params,
            curves: self.curves.clone(),
            local_curves: self.local_curves.clone(),
            local_masks: self.local_masks.clone(),
            tool_state: self.tool_state.clone(),
            param_extras: self.extras.clone(),
        }
    }

    pub fn restore_snapshot(&mut self, snapshot: &EditorSnapshot) {
        self.params = snapshot.params;
        self.curves = snapshot.curves.clone();
        self.local_curves = snapshot.local_curves.clone();
        self.local_masks = snapshot.local_masks.clone();
        self.tool_state = snapshot.tool_state.clone();
        self.extras = snapshot.param_extras.clone();
        self.local_pro_grading_cache = Arc::new(Self::parse_local_pro_grading(&self.extras));
    }

    pub fn apply_history(&mut self, action: HistoryAction) -> Option<EditorSnapshot> {
        let snapshot = self.history.apply(action)?;
        self.restore_snapshot(&snapshot);
        Some(snapshot)
    }
}

impl Serialize for PhotoEntry {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut document = Value::Object(self.extras.clone());
        crate::parameter_document::merge_json(
            &mut document,
            serde_json::to_value(self.params).map_err(S::Error::custom)?,
        );
        let Value::Object(mut params) = document else {
            return Err(S::Error::custom("AdjustParams did not serialize as an object"));
        };
        // Qt's ProjectStore reads these fields from photo.params, not from the
        // photo object. Keep both current and legacy UI data in that shape.
        params.insert(
            "curves".into(),
            serde_json::to_value(&self.curves).map_err(S::Error::custom)?,
        );
        // If a legacy photo-level copy exists, persist even an empty nested map.
        // Otherwise reload could resurrect the old slots after explicit deletion.
        if self.photo_extras.contains_key("localMasks")
            || (!self.local_masks.is_null()
                && !self.local_masks.as_object().is_some_and(Map::is_empty))
        {
            params.insert("localMasks".into(), self.local_masks.clone());
        }
        // Qt still uses these two historic names for the beauty controls.
        params.insert(
            "neutralGraySmooth".into(),
            Value::from(self.params.skin_smooth),
        );
        self.params.validate_skin_texture().map_err(S::Error::custom)?;
        params.insert("waterySmooth".into(), Value::from(self.params.skin_glow));
        params.insert("skinTexturePreset".into(),
            serde_json::to_value(self.params.selected_skin_texture().preset()).map_err(S::Error::custom)?);

        use serde::ser::SerializeMap;
        let extra_count = self
            .photo_extras
            .keys()
            .filter(|k| !matches!(k.as_str(), "path" | "params" | "toolState" | "history"))
            .count();
        let mut map = serializer.serialize_map(Some(extra_count + 4))?;
        for (key, value) in &self.photo_extras {
            if !matches!(key.as_str(), "path" | "params" | "toolState" | "history") {
                map.serialize_entry(key, value)?;
            }
        }
        map.serialize_entry("path", &self.path)?;
        map.serialize_entry("params", &params)?;
        map.serialize_entry("toolState", &self.tool_state)?;
        map.serialize_entry("history", &self.history)?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for PhotoEntry {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut photo = Map::<String, Value>::deserialize(deserializer)?;
        let path = photo
            .remove("path")
            .ok_or_else(|| D::Error::custom("photo is missing path"))
            .and_then(|value| serde_json::from_value(value).map_err(D::Error::custom))?;

        // Qt v2 stores params nested. v1 and early gpui snapshots also used
        // photo-level scalar/object fields, so merge those into the same map.
        let mut params = match photo.remove("params") {
            Some(Value::Object(map)) => map,
            Some(_) => return Err(D::Error::custom("photo.params must be an object")),
            None => Map::new(),
        };
        let top_curves = photo.remove("curves");
        let top_local_masks = photo.remove("localMasks");
        let tool_state = photo
            .remove("toolState")
            .unwrap_or_else(|| Value::Object(Map::new()));
        let mut history = photo
            .remove("history")
            .map(serde_json::from_value::<PhotoHistory>)
            .transpose()
            .map_err(D::Error::custom)?
            .unwrap_or_default();
        let mut photo_extras = Map::new();
        for (key, value) in photo {
            if is_legacy_param_key(&key) {
                params.entry(key).or_insert(value);
            } else {
                photo_extras.insert(key, value);
            }
        }

        let curves_value = params.remove("curves").or(top_curves.clone());
        let curves = parse_curve_bank(curves_value).unwrap_or_else(identity_curves);
        if let Some(value) = top_curves {
            photo_extras.insert("curves".into(), value);
        }
        if let Some(value) = top_local_masks.clone() {
            photo_extras.insert("localMasks".into(), value);
        }
        let local_masks = params
            .remove("localMasks")
            .or(top_local_masks)
            .unwrap_or_else(|| Value::Object(Map::new()));
        normalize_legacy_params(&mut params);
        let legacy_texture = !params.contains_key("skinTextureOverrides");
        // Selector is descriptive. The exact triple always wins, even for SkinTexture/00.
        params.remove("skinTexturePreset");
        // Qt 会给未触碰过的参数写显式 null；serde 的 default 只对缺失键生效，
        // null 会导致整个 params 解析失败（存量工程在画廊被静默跳过）。
        // 解析前剥掉 null 值键，让 AdjustParams::default() 兜底。
        params.retain(|_, value| !value.is_null());
        // Older Qt projects stored the all-person selection as an unsigned byte.
        if legacy_texture && params.get("activeFace").and_then(Value::as_f64) == Some(255.) {
            params.insert("activeFace".into(), Value::from(-1));
        }
        let mut adjusted = crate::parameter_document::typed_params(&Value::Object(params.clone()))
            .map_err(|error| D::Error::custom(format!("invalid photo params: {error}")))?;
        if legacy_texture {
            adjusted.migrate_legacy_skin_texture().map_err(D::Error::custom)?;
            for step in history.steps_mut() {
                std::sync::Arc::make_mut(&mut step.snapshot)
                    .params
                    .migrate_legacy_skin_texture()
                    .map_err(D::Error::custom)?;
            }
        }
        apply_local_masks(&mut adjusted, &local_masks);
        let local_curves = parse_local_curves(&local_masks);

        let crop_extras = params.get("crop").and_then(|crop| {
            crate::parameter_document::unknown_fields(
                crop, &serde_json::to_value(adjusted.crop).expect("validated crop"),
            )
        });
        let mut extras = params;
        extras.retain(|key, _| !is_legacy_param_key(key));
        if let Some(crop) = crop_extras {
            extras.insert("crop".into(), crop);
        }
        let local_pro_grading_cache = Arc::new(Self::parse_local_pro_grading(&extras));
        let mut entry = Self {
            path,
            params: adjusted,
            curves,
            local_curves,
            local_masks,
            tool_state,
            history,
            extras,
            photo_extras,
            local_pro_grading_cache,
        };
        entry
            .history
            .validate(&entry.editor_snapshot())
            .map_err(D::Error::custom)?;
        Ok(entry)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Project {
    pub version: u32,
    #[serde(default = "default_current")]
    pub current: i32,
    #[serde(default)]
    pub photos: Vec<PhotoEntry>,
    #[serde(default)]
    pub meta: Map<String, Value>,
    #[serde(skip)]
    pub path: Option<PathBuf>,
}

const PROJECT_WITH_PROCESS: u32 = 3;

impl Serialize for Project {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        if !(1..=PROJECT_WITH_PROCESS).contains(&self.version) {
            return Err(S::Error::custom(format!("unsupported .pmp version {}", self.version)));
        }
        let mut project = serializer.serialize_struct("Project", 3 + usize::from(!self.meta.is_empty()))?;
        project.serialize_field("version", &PROJECT_WITH_PROCESS)?;
        project.serialize_field("current", &self.current)?;
        project.serialize_field("photos", &self.photos)?;
        if !self.meta.is_empty() {
            project.serialize_field("meta", &self.meta)?;
        }
        project.end()
    }
}

fn default_current() -> i32 {
    -1
}

#[derive(Clone, Debug)]
pub struct ProjectSummary {
    pub path: PathBuf,
    pub name: String,
    pub photo_count: usize,
    pub modified: Option<SystemTime>,
    pub cover_path: Option<PathBuf>,
}

impl Project {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read project {}", path.display()))?;
        let mut project: Self = serde_json::from_slice(&bytes).context("parse .pmp")?;
        if !matches!(project.version, 1 | 2 | PROJECT_WITH_PROCESS) {
            bail!("unsupported .pmp version {}", project.version);
        }
        project.version = PROJECT_WITH_PROCESS;
        project.path = Some(path.to_path_buf());
        Ok(project)
    }

    pub fn save(&self) -> Result<()> {
        let path = self.path.as_ref().context("project has no path")?;
        let bytes = serde_json::to_vec_pretty(self).context("serialize .pmp")?;
        // UI 即时保存与防抖线程可能并发写：tmp 名加 pid+序号避免互相覆盖撕裂。
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let tmp = path.with_file_name(format!(
            "{}.tmp.{}.{}",
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("project.pmp"),
            std::process::id(),
            TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        ));
        {
            let mut file = fs::File::create(&tmp)?;
            use std::io::Write;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        fs::rename(&tmp, path).with_context(|| format!("replace project {}", path.display()))?;
        Ok(())
    }

    pub fn create(name: &str) -> Result<Self> {
        let root = project_root()?;
        let mut safe = name
            .trim()
            .replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
        if safe.is_empty() {
            safe = "未命名工程".into();
        }
        let mut path = root.join(format!("{safe}.pmp"));
        let mut suffix = 2;
        while path.exists() {
            path = root.join(format!("{safe}-{suffix}.pmp"));
            suffix += 1;
        }
        let project = Self {
            version: PROJECT_WITH_PROCESS,
            current: -1,
            photos: Vec::new(),
            meta: Map::new(),
            path: Some(path),
        };
        project.save()?;
        Ok(project)
    }

    pub fn append_photos<I>(&mut self, paths: I) -> usize
    where
        I: IntoIterator<Item = PathBuf>,
    {
        let mut seen: HashSet<PathBuf> = self.photos.iter().map(|photo| photo.path.clone()).collect();
        let mut added = 0;
        for path in paths {
            if !path.is_file() || !seen.insert(path.clone()) {
                continue;
            }
            self.photos.push(PhotoEntry::new(path));
            added += 1;
        }
        if self.current < 0 && !self.photos.is_empty() {
            self.current = 0;
        }
        added
    }

    pub fn sync_photo(
        &mut self,
        index: usize,
        params: AdjustParams,
        curves: CurveBank,
        local_curves: &HashMap<u8, CurveBank>,
    ) {
        if let Err(error) = self.edit_photo(index, None, |photo| {
            photo.set_editor_snapshot(params, curves, local_curves);
        }) {
            eprintln!("[pixelmaster] history capture failed: {error:#}");
        }
    }

    /// Common transaction for editor, mask and tool JSON changes. Named edits are discrete.
    pub fn edit_photo(
        &mut self,
        index: usize,
        label: Option<&str>,
        edit: impl FnOnce(&mut PhotoEntry),
    ) -> Result<bool> {
        let photo = self
            .photos
            .get_mut(index)
            .context("photo index is out of range")?;
        let before = photo.editor_snapshot();
        edit(photo);
        let after = photo.editor_snapshot();
        match photo.history.record(before.clone(), after, label) {
            Ok(changed) => Ok(changed),
            Err(error) => {
                photo.restore_snapshot(&before);
                Err(error)
            }
        }
    }
}

enum SaveMessage {
    Schedule(Project),
    Flush(mpsc::Sender<Result<()>>),
}

pub struct SaveDebouncer {
    tx: mpsc::Sender<SaveMessage>,
}

fn save_pending(pending: &mut HashMap<PathBuf, Project>) -> Result<()> {
    let mut errors = Vec::new();
    pending.retain(|_, project| match project.save() {
        Ok(()) => false,
        Err(error) => {
            errors.push(format!("{error:#}"));
            true
        }
    });
    if !errors.is_empty() {
        bail!("{}", errors.join("; "));
    }
    Ok(())
}

impl SaveDebouncer {
    pub fn new() -> Arc<Self> {
        let (tx, rx) = mpsc::channel::<SaveMessage>();
        thread::Builder::new()
            .name("pixelmaster-project-save".into())
            .spawn(move || {
                let mut pending = HashMap::new();
                loop {
                    match rx.recv_timeout(Duration::from_millis(500)) {
                        Ok(SaveMessage::Schedule(project)) => {
                            if let Some(path) = project.path.clone() {
                                pending.insert(path, project);
                            }
                        }
                        Ok(SaveMessage::Flush(reply)) => {
                            let _ = reply.send(save_pending(&mut pending));
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if let Err(error) = save_pending(&mut pending) {
                                eprintln!("[pixelmaster] project save failed: {error:#}");
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            let _ = save_pending(&mut pending);
                            return;
                        }
                    }
                }
            })
            .expect("failed to start project save thread");
        Arc::new(Self { tx })
    }

    pub fn schedule(&self, project: &Project) {
        let _ = self.tx.send(SaveMessage::Schedule(project.clone()));
    }

    pub fn flush(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(SaveMessage::Flush(tx))
            .map_err(|_| anyhow::anyhow!("save thread stopped"))?;
        rx.recv().context("save thread stopped before flush")?
    }
}

impl Drop for SaveDebouncer {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

pub fn project_root() -> Result<PathBuf> {
    let root = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("PixelMaster Native");
    fs::create_dir_all(&root)?;
    Ok(root)
}

pub fn list_projects() -> Result<Vec<ProjectSummary>> {
    let root = project_root()?;
    let mut projects = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if path
            .extension()
            .and_then(|value| value.to_str())
            .map(|value| value.eq_ignore_ascii_case("pmp"))
            != Some(true)
        {
            continue;
        }
        let Ok(project) = Project::load(&path) else {
            continue;
        };
        projects.push(ProjectSummary {
            path: path.clone(),
            name: path
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("Project")
                .into(),
            photo_count: project.photos.len(),
            modified: entry
                .metadata()
                .ok()
                .and_then(|metadata| metadata.modified().ok()),
            cover_path: project.photos.first().map(|photo| photo.path.clone()),
        });
    }
    projects.sort_by(|a, b| b.modified.cmp(&a.modified));
    Ok(projects)
}

pub fn rename_project(path: &Path, new_name: &str) -> Result<PathBuf> {
    let file = path.canonicalize()?;
    if file
        .extension()
        .and_then(|v| v.to_str())
        .map(|v| v.eq_ignore_ascii_case("pmn"))
        != Some(true)
    {
        bail!("only .pmn project files may be renamed");
    }
    let dir = file
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or(project_root()?.canonicalize()?);
    let safe = new_name
        .trim()
        .replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
    if safe.is_empty() {
        bail!("project name must not be empty");
    }
    let current_stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if safe == current_stem {
        return Ok(file);
    }
    let mut target = dir.join(format!("{safe}.pmn"));
    let mut suffix = 2;
    while target.exists() && target.canonicalize().ok().as_ref() != Some(&file) {
        target = dir.join(format!("{safe}-{suffix}.pmn"));
        suffix += 1;
    }
    fs::rename(&file, &target)?;
    Ok(target)
}

pub fn remove_project(path: &Path) -> Result<()> {
    let root = project_root()?.canonicalize()?;
    let file = path.canonicalize()?;
    if file.parent() != Some(root.as_path())
        || file
            .extension()
            .and_then(|v| v.to_str())
            .map(|v| v.eq_ignore_ascii_case("pmn"))
            != Some(true)
    {
        bail!("only .pmn files inside ~/PixelMaster Native may be deleted");
    }
    fs::remove_file(file)?;
    Ok(())
}

fn is_legacy_param_key(key: &str) -> bool {
    matches!(key, "neutralGraySmooth" | "waterySmooth" | "processVersion")
        || crate::render_types::fields::is_parameter(key)
}

fn normalize_legacy_params(params: &mut Map<String, Value>) {
    for (legacy, current) in [
        ("neutralGraySmooth", "skinSmooth"),
        ("waterySmooth", "skinGlow"),
    ] {
        if !params.contains_key(current) {
            if let Some(value) = params.get(legacy).cloned() {
                params.insert(current.into(), value);
            }
        }
    }
}

fn parse_curve_bank(value: Option<Value>) -> Option<CurveBank> {
    let Value::Array(rows) = value? else {
        return None;
    };
    let mut bank = identity_curves();
    for (channel, row) in rows.into_iter().take(4).enumerate() {
        let Ok(points) = serde_json::from_value::<Curve>(row) else {
            continue;
        };
        if points.len() >= 2 {
            bank[channel] = points;
        }
    }
    Some(bank)
}

fn parse_local_curves(value: &Value) -> HashMap<u8, CurveBank> {
    let Some(map) = value.as_object() else {
        return HashMap::new();
    };
    let mut result = HashMap::new();
    for (key, slot) in map {
        let Some(record) = local_record(key) else {
            continue;
        };
        let Some(slot) = slot.as_object() else {
            continue;
        };
        if let Some(bank) = parse_curve_bank(slot.get("curves").cloned()) {
            result.insert(record, bank);
        }
    }
    result
}

/// Only canonical, executable keys own a bank row. Old reserved background rows and
/// extension keys remain in the document without aliasing the active row on save.
pub fn local_record(key: &str) -> Option<u8> {
    fn number(part: &str) -> Option<u8> {
        // Reject aliases such as +1 and 01 as well as trailing separators.
        if !part.as_bytes().first()?.is_ascii_digit() || (part.len() > 1 && part.starts_with('0')) {
            return None;
        }
        part.parse().ok()
    }
    let (kind, part) = key.split_once(':')?;
    let channel = number(part)?;
    let index = if kind == "custom" {
        let slot = usize::from(channel);
        if slot >= pm_render_contract::CUSTOM_MASK_SLOTS {
            return None;
        }
        pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS + slot
    } else {
        let index = pm_render_contract::local_adjustment_record(number(kind)?, channel)?;
        if index >= pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS {
            return None;
        }
        index
    };
    u8::try_from(index).ok()
}

fn active_address(record: usize) -> Option<(u8, u8)> {
    let (mask, semantic) = pm_render_contract::local_adjustment_address(record)?;
    (pm_render_contract::local_adjustment_record(mask, semantic) == Some(record))
        .then_some((mask, semantic))
}

fn apply_local_masks(params: &mut AdjustParams, value: &Value) {
    let Some(map) = value.as_object() else { return };
    for (key, slot) in map {
        let Some(record) = local_record(key).map(usize::from) else {
            continue;
        };
        let Some(slot) = slot.as_object() else {
            continue;
        };
        let offset = record * LOCAL_ADJUSTMENT_VALUES;
        if offset + LOCAL_ADJUSTMENT_VALUES <= params.lt_adjustment_bank.len() {
            for (index, name) in LOCAL_KEYS.into_iter().enumerate() {
                if let Some(value) = slot.get(name).and_then(Value::as_f64) {
                    params.lt_adjustment_bank[offset + index] = value as f32;
                }
            }
        }
        if let Some(Value::Array(rows)) = slot.get("hsl") {
            let base = record * 24;
            for (sector, row) in rows.iter().take(8).enumerate() {
                if let Some(row) = row.as_array() {
                    for (component, value) in row.iter().take(3).enumerate() {
                        if let Some(value) = value.as_f64() {
                            params.lt_hsl_bank[base + sector * 3 + component] = value as f32;
                        }
                    }
                }
            }
        }
        if slot.get("curves").is_some() {
            params.lt_curve_active[record] = 1;
        }
    }
}

fn merge_local_snapshot(value: &mut Value, params: &AdjustParams, curves: &HashMap<u8, CurveBank>) {
    if value.is_null() {
        *value = Value::Object(Map::new());
    }
    let Some(map) = value.as_object_mut() else {
        return;
    };
    for record in 0..LOCAL_ADJUSTMENT_RECORDS {
        if active_address(record).is_none() {
            continue;
        }
        let hsl_offset = record * 24;
        let offset = record * LOCAL_ADJUSTMENT_VALUES;
        let bank = &params.lt_adjustment_bank[offset..offset + LOCAL_ADJUSTMENT_VALUES];
        let hsl = &params.lt_hsl_bank[hsl_offset..hsl_offset + 24];
        let has_curve = curves.contains_key(&(record as u8)) || params.lt_curve_active[record] != 0;
        let key = record_key(record);
        if bank.iter().all(|v| v.abs() <= f32::EPSILON)
            && hsl.iter().all(|v| v.abs() <= f32::EPSILON)
            && !has_curve
        {
            // Zeroed records must not resurrect from an older snapshot on reload.
            if let Some(slot) = map.get_mut(&key).and_then(Value::as_object_mut) {
                // Keep the empty slot: its presence means this target was created.
                // Resetting its values must not delete the user's mask template.
                for name in LOCAL_KEYS.iter().chain(["hsl", "curves"].iter()) {
                    slot.remove(*name);
                }
            }
            continue;
        }
        let slot = map.entry(key).or_insert_with(|| Value::Object(Map::new()));
        let Some(slot) = slot.as_object_mut() else {
            continue;
        };
        for (name, value) in LOCAL_KEYS.into_iter().zip(bank) {
            if value.abs() > f32::EPSILON {
                slot.insert(name.into(), Value::from(*value));
            } else {
                slot.remove(name);
            }
        }
        let hsl_rows: Vec<Value> = hsl
            .chunks_exact(3)
            .map(|row| Value::Array(row.iter().map(|v| Value::from(*v)).collect()))
            .collect();
        if hsl.iter().any(|v| v.abs() > f32::EPSILON) {
            slot.insert("hsl".into(), Value::Array(hsl_rows));
        } else {
            slot.remove("hsl");
        }
        if let Some(curve) = curves.get(&(record as u8)) {
            slot.insert("curves".into(), serde_json::to_value(curve).unwrap());
        } else {
            slot.remove("curves");
        }
    }
}

const LOCAL_KEYS: [&str; crate::LOCAL_ADJUSTMENT_VALUES] = [
    "ltExposure",
    "ltContrast",
    "ltBrightness",
    "ltHighlights",
    "ltShadows",
    "ltWhites",
    "ltBlacks",
    "ltTexture",
    "ltClarity",
    "ltDehaze",
    "ltVibrance",
    "ltSaturation",
    "ltTemperature",
    "ltTint",
];

pub fn record_key(record: usize) -> String {
    use pm_render_contract::{LOCAL_ADJUSTMENT_AI_RECORDS, LOCAL_ADJUSTMENT_SEMANTICS};
    if record < LOCAL_ADJUSTMENT_AI_RECORDS {
        let group = record / LOCAL_ADJUSTMENT_SEMANTICS + 1;
        let channel = record % LOCAL_ADJUSTMENT_SEMANTICS;
        format!("{group}:{channel}")
    } else {
        format!("custom:{}", record - LOCAL_ADJUSTMENT_AI_RECORDS)
    }
}

pub use pm_render_contract::MaskSyncMode;

/// Structured outcome of syncing local masks from a source photo onto a target photo.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalMaskSyncReport {
    /// AI semantic mask records (`AllPeople`, `Background`) copied into destination.
    pub synced_ai_records: usize,
    /// Custom mask slots copied (pure semantic / gradient / range / AI Subject / Sky / SceneClasses).
    pub synced_custom_slots: usize,
    /// Hand-brushed, pixel-modified (`!semantic_intact`), or photo-bound (`SmartObject`) masks skipped.
    pub skipped_brushed_slots: usize,
    /// Hybrid masks (`Subject + Brush`) whose photo-bound brush strokes were stripped to sync the semantic base.
    #[serde(default)]
    pub stripped_hybrid_slots: usize,
    /// Display names of skipped masks for user-facing feedback.
    pub skipped_names: Vec<String>,
    /// Eligible custom masks dropped because destination reached the 32-slot cap in `Append` mode.
    pub dropped_capacity_slots: usize,
    /// Photo-specific single-person (`Person 1..4`) AI records skipped.
    pub skipped_person_specific: usize,
    /// Destination custom slots containing recomputable AI raster origins (`Subject`, `Background`, `Sky`, `SceneClasses`)
    /// that must be recomputed on the target photo before rendering.
    pub recompute_origins: Vec<(usize, pm_render_contract::RasterMaskOrigin)>,
}

impl LocalMaskSyncReport {
    /// Local edits that were copied or will be recomputed on this target.
    pub fn syncable_count(&self) -> usize {
        self.synced_ai_records + self.synced_custom_slots
    }

    /// Photo-bound edits excluded by policy, independent of destination capacity.
    pub fn skipped_photo_bound_count(&self) -> usize {
        self.skipped_brushed_slots + self.skipped_person_specific
    }
}

fn record_has_local_edits(photo: &PhotoEntry, record: usize) -> bool {
    let offset = record * LOCAL_ADJUSTMENT_VALUES;
    let hsl_offset = record * 24;
    photo.params.lt_adjustment_bank[offset..offset + LOCAL_ADJUSTMENT_VALUES]
        .iter()
        .any(|v| v.abs() > f32::EPSILON)
        || photo.params.lt_hsl_bank[hsl_offset..hsl_offset + 24]
            .iter()
            .any(|v| v.abs() > f32::EPSILON)
        || photo.params.lt_curve_active[record] != 0
        || photo.local_curves.contains_key(&(record as u8))
        || !photo.local_pro_grading_for(record as u8).is_neutral()
}

fn clear_local_record(photo: &mut PhotoEntry, record: usize) {
    let offset = record * LOCAL_ADJUSTMENT_VALUES;
    let hsl_offset = record * 24;
    photo.params.lt_adjustment_bank[offset..offset + LOCAL_ADJUSTMENT_VALUES].fill(0.0);
    photo.params.lt_hsl_bank[hsl_offset..hsl_offset + 24].fill(0.0);
    photo.params.lt_curve_active[record] = 0;
    photo.local_curves.remove(&(record as u8));
    photo.set_local_pro_grading_for(
        record as u8,
        crate::local_pro_grading::LocalProGradingRecord::default(),
    );
    if let Some(map) = photo.local_masks.as_object_mut() {
        map.remove(&record_key(record));
    }
}

fn copy_local_record_params(src: &PhotoEntry, src_rec: usize, dst: &mut PhotoEntry, dst_rec: usize) {
    let so = src_rec * LOCAL_ADJUSTMENT_VALUES;
    let doff = dst_rec * LOCAL_ADJUSTMENT_VALUES;
    dst.params.lt_adjustment_bank[doff..doff + LOCAL_ADJUSTMENT_VALUES]
        .copy_from_slice(&src.params.lt_adjustment_bank[so..so + LOCAL_ADJUSTMENT_VALUES]);
    let sho = src_rec * 24;
    let dho = dst_rec * 24;
    dst.params.lt_hsl_bank[dho..dho + 24]
        .copy_from_slice(&src.params.lt_hsl_bank[sho..sho + 24]);
    dst.params.lt_curve_active[dst_rec] = src.params.lt_curve_active[src_rec];
    if let Some(curve) = src.local_curves.get(&(src_rec as u8)) {
        dst.local_curves.insert(dst_rec as u8, curve.clone());
    } else {
        dst.local_curves.remove(&(dst_rec as u8));
    }
    dst.set_local_pro_grading_for(dst_rec as u8, src.local_pro_grading_for(src_rec as u8));
}

/// Batch-sync local masks and their adjustments from `src` onto `dst` under `Replace` or `Append` mode.
/// Pure semantic (`AllPeople`/`Background`), normalized geometric (Linear/Radial), range (Luminance/Color),
/// and recomputable AI raster (`Subject`/`Background`/`Sky`) masks sync cleanly; hand-brushed,
/// pixel-erased (`!semantic_intact`), and click-selected (`SmartObject`) masks are safely skipped.
pub fn sync_local_masks(
    src: &PhotoEntry,
    dst: &mut PhotoEntry,
    mode: MaskSyncMode,
) -> LocalMaskSyncReport {
    use pm_render_contract::{
        CustomMaskGeometry, CustomMaskSlot, CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_AI_RECORDS,
    };

    let mut report = LocalMaskSyncReport::default();

    if mode == MaskSyncMode::Replace {
        for rec in 0..LOCAL_ADJUSTMENT_RECORDS {
            if active_address(rec).is_some() {
                clear_local_record(dst, rec);
            }
        }
        dst.params.lt_mask = 0.0;
        dst.params.lt_semantic = 0.0;
    }
    if dst.local_masks.is_null() {
        dst.local_masks = Value::Object(Map::new());
    }

    // 1. Sync AI semantic records (AllPeople: mask=1 sem 0..17 -> records 0..17; Background: mask=2 sem 0 -> record 17).
    // Skip per-person records (mask=3..=6 -> records 34..102) so photo-specific person indices never cross-contaminate.
    for rec in 0..LOCAL_ADJUSTMENT_AI_RECORDS {
        let Some((mask_id, _)) = active_address(rec) else {
            continue;
        };
        let key = record_key(rec);
        let present = record_has_local_edits(src, rec)
            || src.local_masks.get(&key).is_some();
        if !present {
            continue;
        }
        if mask_id >= 3 {
            report.skipped_person_specific += 1;
            continue;
        }
        copy_local_record_params(src, rec, dst, rec);
        if let Some(entry) = src.local_masks.get(&key) {
            if let Some(map) = dst.local_masks.as_object_mut() {
                map.insert(key, entry.clone());
            }
        }
        report.synced_ai_records += 1;
    }

    // 2. Sync eligible custom mask slots (0..CUSTOM_MASK_SLOTS).
    for src_slot in 0..CUSTOM_MASK_SLOTS {
        let src_rec = LOCAL_ADJUSTMENT_AI_RECORDS + src_slot;
        let src_key = record_key(src_slot + LOCAL_ADJUSTMENT_AI_RECORDS);
        let Some(entry) = src.local_masks.get(&src_key) else {
            continue;
        };
        let label = entry
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("蒙版 {}", src_slot + 1));

        let slot_opt = entry
            .get("mask")
            .and_then(|v| serde_json::from_value::<CustomMaskSlot>(v.clone()).ok());
        let Some(slot_doc) = slot_opt else {
            continue;
        };
        let Some((mut slot_doc, stripped)) = slot_doc.extract_syncable_base() else {
            report.skipped_brushed_slots += 1;
            report.skipped_names.push(label);
            continue;
        };
        if stripped {
            report.stripped_hybrid_slots += 1;
        }

        // Choose destination slot: same index if Replace (or free in Append), otherwise first free slot.
        let dst_slot = if mode == MaskSyncMode::Replace {
            Some(src_slot)
        } else {
            (0..CUSTOM_MASK_SLOTS).find(|&i| {
                let k = record_key(LOCAL_ADJUSTMENT_AI_RECORDS + i);
                dst.local_masks.get(&k).is_none()
                    && !record_has_local_edits(dst, LOCAL_ADJUSTMENT_AI_RECORDS + i)
            })
        };
        let Some(dst_slot) = dst_slot else {
            report.dropped_capacity_slots += 1;
            continue;
        };

        // Record any recomputable AI raster origins (`Subject`/`Background`/`Sky`/`SceneClasses`) so target photo regenerates them.
        for comp in &mut slot_doc.components {
            if let CustomMaskGeometry::Raster {
                semantic_origin: Some(origin),
                ..
            } = &mut comp.geometry
            {
                if origin.is_recomputable_on_sync() {
                    report.recompute_origins.push((dst_slot, *origin));
                }
            }
        }

        let dst_rec = LOCAL_ADJUSTMENT_AI_RECORDS + dst_slot;
        let dst_key = record_key(dst_rec);
        copy_local_record_params(src, src_rec, dst, dst_rec);
        let mut cloned_entry = entry.clone();
        if let Some(obj) = cloned_entry.as_object_mut() {
            obj.remove("smartPrompt");
            if let Ok(val) = serde_json::to_value(&slot_doc) {
                obj.insert("mask".into(), val);
            }
        }
        if let Some(map) = dst.local_masks.as_object_mut() {
            map.insert(dst_key, cloned_entry);
        }
        report.synced_custom_slots += 1;
    }

    report
}


#[cfg(test)]
mod tests;
