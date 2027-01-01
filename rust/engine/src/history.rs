//! Per-photo editor history. A gesture is explicit; independent edits never merge by time.
use std::{collections::HashMap, sync::Arc};

use anyhow::{bail, Result};
use crate::AdjustParams;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use super::CurveBank;

/// Includes the baseline; at most 199 undoable edits remain after eviction.
pub const HISTORY_LIMIT: usize = 200;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditorSnapshot {
    pub params: AdjustParams,
    pub curves: CurveBank,
    pub local_curves: HashMap<u8, CurveBank>,
    pub local_masks: Value,
    #[serde(default)]
    pub tool_state: Value,
    #[serde(default)]
    pub param_extras: Map<String, Value>,
}

impl EditorSnapshot {
    /// Fast structural equality avoiding full `serde_json::to_value` DOM serialization.
    pub fn semantic_eq(&self, other: &Self) -> bool {
        self.params == other.params
            && self.curves == other.curves
            && self.local_curves == other.local_curves
            && self.local_masks == other.local_masks
            && self.tool_state == other.tool_state
            && self.param_extras == other.param_extras
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoryStep {
    // Earlier compact project writers omitted empty labels.
    #[serde(default)]
    pub label: String,
    #[serde(with = "serde_snapshot_arc")]
    pub snapshot: Arc<EditorSnapshot>,
}

/// User-named checkpoint snapshot within a photo's edit history (#26).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NamedSnapshot {
    pub id: u64,
    pub name: String,
    #[serde(with = "serde_snapshot_arc")]
    pub snapshot: Arc<EditorSnapshot>,
}

#[derive(Clone, Copy, Debug)]
pub enum HistoryAction {
    Undo,
    Redo,
    Jump(usize),
    Clear,
}

mod serde_snapshot_arc {
    use super::*;
    pub fn serialize<S: Serializer>(snapshot: &Arc<EditorSnapshot>, s: S) -> Result<S::Ok, S::Error> {
        snapshot.as_ref().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<EditorSnapshot>, D::Error> {
        EditorSnapshot::deserialize(d).map(Arc::new)
    }
}

mod serde_steps {
    use super::*;
    pub fn serialize<S: Serializer>(steps: &Arc<Vec<HistoryStep>>, s: S) -> Result<S::Ok, S::Error> {
        steps.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<Vec<HistoryStep>>, D::Error> {
        Vec::<HistoryStep>::deserialize(d).map(Arc::new)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PhotoHistory {
    #[serde(with = "serde_steps")]
    steps: Arc<Vec<HistoryStep>>,
    cursor: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    snapshots: Vec<NamedSnapshot>,
    #[serde(skip)]
    gesture: bool,
    #[serde(skip)]
    merge_paths: Option<Vec<String>>,
}

impl PhotoHistory {
    pub fn steps(&self) -> &[HistoryStep] {
        &self.steps
    }
    pub fn steps_mut(&mut self) -> &mut [HistoryStep] {
        Arc::make_mut(&mut self.steps).as_mut_slice()
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }
    pub fn named_snapshots(&self) -> &[NamedSnapshot] {
        &self.snapshots
    }
    /// Restore independently decoded records. A damaged cursor must never discard
    /// valid snapshots or select a different edit as the current photo.
    pub fn from_persisted(
        mut steps: Vec<HistoryStep>,
        cursor: Option<usize>,
        snapshots: Vec<NamedSnapshot>,
        current: &EditorSnapshot,
    ) -> Result<(Self, bool)> {
        let mut resolved = cursor.unwrap_or(steps.len());
        let repaired = if steps.is_empty() {
            resolved = 0;
            cursor != Some(0)
        } else if steps.get(resolved).is_some_and(|step| step.snapshot.semantic_eq(current)) {
            false
        } else {
            // The matching step may itself have been isolated. Keep the
            // surrounding undo/redo records and insert the current edit at
            // its original position when that position is known.
            if let Some((index, _)) = steps.iter().enumerate()
                .filter(|(_, step)| step.snapshot.semantic_eq(current))
                .min_by_key(|(index, _)| index.abs_diff(resolved))
            {
                resolved = index;
            } else {
                resolved = resolved.min(steps.len());
                steps.insert(resolved, HistoryStep {
                    label: "恢复当前状态".into(),
                    snapshot: Arc::new(current.clone()),
                });
            }
            true
        };
        let mut history = Self {
            steps: Arc::new(steps),
            cursor: resolved,
            snapshots,
            ..Self::default()
        };
        history.validate(current)?;
        Ok((history, repaired))
    }
    pub fn save_named_snapshot(&mut self, name: String, snapshot: EditorSnapshot) -> u64 {
        let trimmed = name.trim();
        let label = if trimmed.is_empty() {
            format!("快照 {}", self.snapshots.len() + 1)
        } else {
            trimmed.to_string()
        };
        // A restored ID may already be u64::MAX. Keep zero reserved.
        let mut next_id = self.snapshots.iter().map(|s| s.id).max().unwrap_or(0);
        loop {
            next_id = next_id.wrapping_add(1).max(1);
            if self.snapshots.iter().all(|s| s.id != next_id) {
                break;
            }
        }
        self.snapshots.push(NamedSnapshot {
            id: next_id,
            name: label,
            snapshot: Arc::new(snapshot),
        });
        next_id
    }
    pub fn delete_named_snapshot(&mut self, id: u64) -> bool {
        let before = self.snapshots.len();
        self.snapshots.retain(|s| s.id != id);
        self.snapshots.len() != before
    }
    pub fn apply_named_snapshot(&mut self, id: u64) -> Option<EditorSnapshot> {
        let found = self.snapshots.iter().find(|s| s.id == id)?.snapshot.clone();
        self.end_gesture();
        Some((*found).clone())
    }
    pub fn can_undo(&self) -> bool {
        self.cursor > 0 && !self.steps.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        self.cursor + 1 < self.steps.len()
    }

    /// Call once on pointer down in the common editor container, before values change.
    pub fn begin_gesture(&mut self) {
        self.gesture = true;
        self.merge_paths = None;
    }

    /// Call on pointer release/cancel, focus loss and photo switches.
    pub fn end_gesture(&mut self) {
        self.gesture = false;
        self.merge_paths = None;
    }

    pub fn record(
        &mut self,
        before: EditorSnapshot,
        after: EditorSnapshot,
        label: Option<&str>,
    ) -> Result<bool> {
        after.params.validate_skin_texture()?;
        if before.semantic_eq(&after) {
            return Ok(false);
        }
        // Only compute JSON diff paths when we need auto-labelling or gesture merging.
        let paths = if label.is_none() || self.gesture {
            let before_json = serde_json::to_value(&before)?;
            let after_json = serde_json::to_value(&after)?;
            if before_json == after_json {
                return Ok(false);
            }
            let mut paths = Vec::new();
            changed_paths("", &before_json, &after_json, &mut paths);
            // localMasks mirrors engine banks/curves; its newly created slots are not another action.
            if paths
                .iter()
                .any(|p| p.starts_with("/params/lt") || p.starts_with("/local_curves/"))
            {
                paths.retain(|p| !p.starts_with("/local_masks/"));
            }
            if paths.iter().any(|p| p.starts_with("/local_curves/")) {
                paths.retain(|p| !p.starts_with("/params/ltCurveActive/"));
            }
            // A curve point changes x/y together and insertion changes the array length.
            for path in &mut paths {
                if path.starts_with("/curves/") || path.starts_with("/local_curves/") {
                    *path = path.split('/').take(3).collect::<Vec<_>>().join("/");
                }
                if path.starts_with("/params/colorGrading/") {
                    *path = path.split('/').take(4).collect::<Vec<_>>().join("/");
                }
            }
            paths.sort();
            paths.dedup();
            paths
        } else {
            Vec::new()
        };
        let steps = Arc::make_mut(&mut self.steps);
        if steps.is_empty() {
            steps.push(HistoryStep {
                label: "初始状态".into(),
                snapshot: Arc::new(before),
            });
            self.cursor = 0;
        }
        // Truncating first ensures an edit after undo always creates a new branch.
        steps.truncate(self.cursor + 1);
        let merge = label.is_none()
            && self.gesture
            && self.merge_paths.as_ref() == Some(&paths)
            && self.cursor > 0;
        if merge {
            let returned_to_start = steps
                .get(self.cursor - 1)
                .is_some_and(|step| step.snapshot.semantic_eq(&after));
            if returned_to_start {
                steps.pop();
                self.cursor -= 1;
                self.merge_paths = None;
                return Ok(true);
            }
            if let Some(step) = steps.get_mut(self.cursor) {
                step.snapshot = Arc::new(after);
            }
        } else {
            steps.push(HistoryStep {
                label: label
                    .map(str::to_owned)
                    .unwrap_or_else(|| edit_label(&paths)),
                snapshot: Arc::new(after),
            });
            self.cursor = steps.len() - 1;
        }
        self.merge_paths = if self.gesture && label.is_none() {
            Some(paths)
        } else {
            None
        };
        self.enforce_limit();
        Ok(true)
    }

    pub fn apply(&mut self, action: HistoryAction) -> Option<EditorSnapshot> {
        if matches!(action, HistoryAction::Clear) {
            let current = self.steps.get(self.cursor)?.snapshot.clone();
            self.steps = Arc::new(vec![HistoryStep {
                label: "清空历史".into(),
                snapshot: current.clone(),
            }]);
            self.cursor = 0;
            self.end_gesture();
            return Some((*current).clone());
        }
        self.end_gesture();
        let index = match action {
            HistoryAction::Undo if self.can_undo() => self.cursor - 1,
            HistoryAction::Redo if self.can_redo() => self.cursor + 1,
            HistoryAction::Jump(index) if index < self.steps.len() && index != self.cursor => index,
            _ => return None,
        };
        let snapshot = self.steps.get(index)?.snapshot.clone();
        self.cursor = index;
        Some((*snapshot).clone())
    }

    /// Validate persisted cursor/state before accepting a project from disk.
    pub fn validate(&mut self, current: &EditorSnapshot) -> Result<()> {
        current.params.validate_skin_texture()?;
        for step in self.steps.iter() {
            step.snapshot.params.validate_skin_texture()?;
        }
        if self.steps.is_empty() {
            if self.cursor != 0 {
                bail!("empty history has an invalid cursor");
            }
            return Ok(());
        }
        let Some(step) = self.steps.get(self.cursor) else {
            bail!("history cursor is out of range");
        };
        if !step.snapshot.semantic_eq(current)
            && serde_json::to_value(&*step.snapshot)? != serde_json::to_value(current)?
        {
            bail!("history current snapshot does not match photo state");
        }
        self.enforce_limit();
        self.end_gesture();
        Ok(())
    }

    fn enforce_limit(&mut self) {
        if self.steps.len() <= HISTORY_LIMIT {
            return;
        }
        // Keep the current step even when loading a larger history with an early cursor.
        let steps = Arc::make_mut(&mut self.steps);
        let front = (steps.len() - HISTORY_LIMIT).min(self.cursor);
        steps.drain(..front);
        self.cursor -= front;
        steps.truncate(HISTORY_LIMIT);
    }
}

fn changed_paths(path: &str, before: &Value, after: &Value, out: &mut Vec<String>) {
    if before == after {
        return;
    }
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let mut keys: Vec<_> = a.keys().chain(b.keys()).collect();
            keys.sort();
            keys.dedup();
            for key in keys {
                changed_paths(
                    &format!("{path}/{key}"),
                    a.get(key).unwrap_or(&Value::Null),
                    b.get(key).unwrap_or(&Value::Null),
                    out,
                );
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (index, (a, b)) in a.iter().zip(b).enumerate() {
                changed_paths(&format!("{path}/{index}"), a, b, out);
            }
        }
        _ => out.push(path.into()),
    }
}

fn edit_label(paths: &[String]) -> String {
    let first = paths.first().map(String::as_str).unwrap_or("");
    if paths.iter().all(|p| p.starts_with("/curves/")) {
        return "主曲线".into();
    }
    if first.starts_with("/local_curves/") {
        return "局部曲线".into();
    }
    if first.starts_with("/local_masks/") {
        return "局部蒙版".into();
    }
    if first.starts_with("/tool_state/") {
        return "工具编辑".into();
    }
    if paths.iter().all(|p| {
        matches!(
            p.as_str(),
            "/param_extras/dcpProfilePath" | "/params/profileId" | "/params/profileAmount"
        )
    }) {
        return "相机配置文件".into();
    }
    if paths.iter().all(|p| {
        matches!(
            p.as_str(),
            "/param_extras/lensProfileOverride"
                | "/params/lensProfileMode"
                | "/params/lensDistortionAmount"
                | "/params/lensTcaAmount"
                | "/params/lensVignetteAmount"
                | "/params/lensAutoCrop"
        )
    }) {
        return "镜头配置文件".into();
    }
    if paths.len() != 1 {
        return "综合调整".into();
    }
    let name = first.strip_prefix("/params/").unwrap_or(first);
    match name {
        "exposure" => "曝光",
        "contrast" => "对比度",
        "highlights" => "高光",
        "shadows" => "阴影",
        "whites" => "白色",
        "blacks" => "黑色",
        "brightness" => "亮度",
        "saturation" => "饱和度",
        "vibrance" => "自然饱和度",
        "kelvin" => "色温",
        "tint" => "色调",
        "texture" => "纹理",
        "clarity" => "清晰度",
        "dehaze" => "祛雾",
        "sharpness" => "锐化",
        "skinSmooth" => "磨皮",
        "skinGlow" => "光泽度",
        "skinTexture" => "纹理度",
        "skinClarity" => "皮肤清晰度",
        _ if name.starts_with("skinTextureOverrides") => "皮肤质感",
        "skinWhiten" => "美白",
        _ if name.starts_with("hsl/") => "HSL 调整",
        _ if name.starts_with("lt") => "局部调整",
        _ => "参数调整",
    }
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(exposure: f32) -> EditorSnapshot {
        let mut params = AdjustParams::default();
        params.exposure = exposure;
        EditorSnapshot {
            params,
            curves: std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]),
            local_curves: HashMap::new(),
            local_masks: serde_json::json!({}),
            tool_state: serde_json::json!({}),
            param_extras: Map::new(),
        }
    }

    #[test]
    fn undo_redo_jump_branch_and_noop() {
        let mut h = PhotoHistory::default();
        assert!(!h.record(snapshot(0.0), snapshot(0.0), None).unwrap());
        h.record(snapshot(0.0), snapshot(1.0), None).unwrap();
        h.record(snapshot(1.0), snapshot(2.0), None).unwrap();
        assert_eq!(h.apply(HistoryAction::Undo).unwrap().params.exposure, 1.0);
        assert_eq!(h.apply(HistoryAction::Redo).unwrap().params.exposure, 2.0);
        assert_eq!(
            h.apply(HistoryAction::Jump(0)).unwrap().params.exposure,
            0.0
        );
        assert!(h.apply(HistoryAction::Jump(999)).is_none());
        h.record(snapshot(0.0), snapshot(3.0), None).unwrap();
        assert!(!h.can_redo());
        assert_eq!(h.steps().len(), 2);
        assert_eq!(h.apply(HistoryAction::Undo).unwrap().params.exposure, 0.0);
    }

    #[test]
    fn drag_merges_only_same_changed_fields_within_one_gesture() {
        let mut h = PhotoHistory::default();
        h.begin_gesture();
        h.record(snapshot(0.0), snapshot(1.0), None).unwrap();
        h.record(snapshot(1.0), snapshot(2.0), None).unwrap();
        assert_eq!(h.steps().len(), 2);
        let mut other = snapshot(2.0);
        other.params.contrast = 12.0;
        h.record(snapshot(2.0), other.clone(), None).unwrap();
        assert_eq!(h.steps().len(), 3);
        h.end_gesture();
        let mut next = other.clone();
        next.params.contrast = 24.0;
        h.record(other, next, None).unwrap();
        assert_eq!(h.steps().len(), 4);
        h.apply(HistoryAction::Jump(1));
        assert_eq!(h.apply(HistoryAction::Undo).unwrap().params.exposure, 0.0);
    }

    #[test]
    fn history_capacity_and_invalid_saved_cursor() {
        let mut h = PhotoHistory::default();
        for n in 0..HISTORY_LIMIT + 5 {
            h.record(snapshot(n as f32), snapshot((n + 1) as f32), None)
                .unwrap();
        }
        assert_eq!(h.steps().len(), HISTORY_LIMIT);
        assert_eq!(h.cursor(), HISTORY_LIMIT - 1);
        h.cursor = usize::MAX;
        assert!(h.validate(&snapshot(0.0)).is_err());
    }

    #[test]
    fn drag_returning_to_start_leaves_no_undo_step_and_curve_drag_merges() {
        let mut h = PhotoHistory::default();
        h.begin_gesture();
        h.record(snapshot(0.0), snapshot(1.0), None).unwrap();
        h.record(snapshot(1.0), snapshot(0.0), None).unwrap();
        assert!(!h.can_undo());
        let before = snapshot(0.0);
        let mut after = before.clone();
        after.curves[0].insert(1, (0.5, 0.6));
        h.record(before, after.clone(), None).unwrap();
        let mut moved = after.clone();
        moved.curves[0][1] = (0.6, 0.7);
        h.record(after, moved, None).unwrap();
        assert_eq!(h.steps().len(), 2);
        assert_eq!(h.apply(HistoryAction::Undo).unwrap().curves[0].len(), 2);
    }

    #[test]
    fn named_snapshots_and_photo_entry_streaming_roundtrip() {
        let mut h = PhotoHistory::default();
        let mut s1 = snapshot(0.75);
        s1.params.contrast = 18.0;
        let id1 = h.save_named_snapshot("Warm Tone".into(), s1.clone());
        let id2 = h.save_named_snapshot(String::new(), snapshot(-0.5));
        assert_eq!(h.named_snapshots().len(), 2);
        assert_eq!(h.named_snapshots()[1].name, "快照 2");
        assert_eq!(h.apply_named_snapshot(id1).unwrap().params.contrast, 18.0);
        assert!(h.delete_named_snapshot(id2));
        assert_eq!(h.named_snapshots().len(), 1);

        let mut entry = super::super::PhotoEntry::new(std::path::PathBuf::from("test.arw"));
        entry.history = h;
        let json = serde_json::to_string(&entry).unwrap();
        let restored: super::super::PhotoEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.history.named_snapshots().len(), 1);
        assert_eq!(restored.history.named_snapshots()[0].name, "Warm Tone");
    }
}
