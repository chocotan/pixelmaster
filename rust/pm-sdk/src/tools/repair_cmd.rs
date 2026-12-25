//! Repair, clone-stamp, spot-heal, and engine remove-operation command bridges.

use std::sync::atomic::Ordering;

use anyhow::{Context, Result};
use pm_engine::crop::CropSettings;

use crate::{repair, Session};

const REPAIR_REFERENCE_MAX_EDGE: u32 = 1536;
const FALLBACK_SPOT_RADIUS: f32 = 0.025;
const FALLBACK_SPOT_FEATHER: f32 = 0.35;
const FALLBACK_SPOT_OPACITY: f32 = 0.95;

#[derive(serde::Deserialize)]
#[serde(tag = "action", rename_all = "camelCase")]
enum RepairCmd {
    AddStroke {
        stroke: repair::RepairStroke,
        #[serde(default)]
        crop: Option<CropSettings>,
    },
    Undo,
    Redo,
    Clear,
    ExportState,
    ImportState {
        state: Option<String>,
    },
    Status,
}

impl Session {
    pub fn apply_remove_operation(&mut self, json: &str) -> Result<u64> {
        let _lease = self.cancel.enter(None)?;
        if let Ok(op) = serde_json::from_str::<pm_render_contract::RemoveOperation>(json) {
            let revision = self
                .engine
                .as_ref()
                .context("no photo loaded")?
                .apply_remove_operation(&op)?;
            let mut fold = [0u8; 64];
            fold[..32].copy_from_slice(&self.doc.remove_ops_digest);
            fold[32..].copy_from_slice(&pm_cache::sha256_bytes(json.as_bytes()));
            self.doc.remove_ops_digest = pm_cache::sha256_bytes(&fold);
            self.retouch_revision.fetch_add(1, Ordering::AcqRel);
            self.sync.base_preview_cache = None;
            self.invalidate_global_histogram();
            return Ok(revision);
        }
        let stroke = parse_fallback_repair_stroke(json)?;
        let ref_buf = self.cropped_reference_rgba(REPAIR_REFERENCE_MAX_EDGE, None)?;
        let ref_slice = ref_buf.as_ref().map(|(b, w, h)| (b.as_slice(), *w, *h));
        if self.tools.repair.push_stroke(stroke, ref_slice) {
            self.invalidate_global_histogram();
        }
        Ok(self.tools.repair.revision())
    }

    pub fn repair_command(&mut self, json: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        let cmd: RepairCmd = serde_json::from_str(json).context("parse repair command")?;
        let revision = self.tools.repair.revision();
        let mut exported_state: Option<Option<String>> = None;
        let mut applied: Option<bool> = None;
        match cmd {
            RepairCmd::AddStroke { stroke, crop } => {
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
                let mut ref_buf = if stroke.source_offset.is_none() {
                    self.cropped_reference_rgba(REPAIR_REFERENCE_MAX_EDGE, crop)?
                } else {
                    None
                };
                if let Some((ref mut buf, w, h)) = ref_buf {
                    self.tools.repair.apply_full(buf, w, h);
                }
                let ref_slice = ref_buf.as_ref().map(|(b, w, h)| (b.as_slice(), *w, *h));
                self.tools.repair.push_stroke(stroke, ref_slice);
            }
            RepairCmd::Undo => {
                applied = Some(self.tools.repair.undo());
            }
            RepairCmd::Redo => {
                applied = Some(self.tools.repair.redo());
            }
            RepairCmd::Clear => {
                self.tools.repair.clear();
            }
            RepairCmd::ExportState => {
                exported_state = Some(self.tools.repair.export_state_json());
            }
            RepairCmd::ImportState { state } => {
                self.tools.repair.import_state_json(state.as_deref())?;
            }
            RepairCmd::Status => {}
        }
        if revision != self.tools.repair.revision() {
            self.invalidate_global_histogram();
        }
        self.build_repair_status_payload(applied, exported_state)
    }

    fn build_repair_status_payload(
        &self,
        applied: Option<bool>,
        exported_state: Option<Option<String>>,
    ) -> Result<String> {
        let mut payload = serde_json::json!({
            "active": self.tools.repair.is_active(),
            "count": self.tools.repair.count(),
            "canUndo": self.tools.repair.can_undo(),
            "canRedo": self.tools.repair.can_redo(),
            "undoDepth": self.tools.repair.undo_depth(),
            "redoDepth": self.tools.repair.redo_depth(),
            "revision": self.tools.repair.revision(),
        });
        if let Some(v) = applied {
            payload["applied"] = serde_json::Value::Bool(v);
        }
        if let Some(st) = exported_state {
            payload["state"] = serde_json::to_value(st)?;
        }
        Ok(payload.to_string())
    }
}

/// Friendly fallback for `{ kind: "spotHeal", source: [nx, ny], radius }` or `RepairStroke`.
fn parse_fallback_repair_stroke(json: &str) -> Result<repair::RepairStroke> {
    let val: serde_json::Value = serde_json::from_str(json)?;
    if let Ok(s) = serde_json::from_value::<repair::RepairStroke>(val.clone()) {
        return Ok(s);
    }
    let src = val
        .get("source")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() >= 2)
        .context("invalid remove operation JSON")?;
    let nx = src[0].as_f64().context("invalid x")? as f32;
    let ny = src[1].as_f64().context("invalid y")? as f32;
    let radius = val
        .get("radius")
        .and_then(|v| v.as_f64())
        .unwrap_or(f64::from(FALLBACK_SPOT_RADIUS)) as f32;
    Ok(repair::RepairStroke {
        mode: repair::RepairMode::Spot,
        blend_mode: repair::CloneBlendMode::Normal,
        points: vec![[nx, ny]],
        radius,
        feather: FALLBACK_SPOT_FEATHER,
        opacity: FALLBACK_SPOT_OPACITY,
        source_offset: None,
    })
}
