use super::{Action, Sample, Tool, Tools};
use crate::i18n::{is_en, tr};
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use egui::{self, lerp, vec2, Vec2};
use pm_engine::{crop::CropSettings, project::PhotoEntry};
use pm_sdk::{repair::RepairStroke, Session};
use serde::Serialize;
use serde_json::Value;

const LIQUIFY: &str = "manualLiquify";
pub const REPAIR_KEY: &str = "manualRepair";
const REPAIR: &str = REPAIR_KEY;
const EXPORT: &str = r#"{"action":"exportState"}"#;

// Compress once when the worker finishes a stroke. History reuses the compact value.
const MAX_STATE: usize = 64 << 20;
fn unpack(value: &Value) -> Result<Option<String>> {
    let Some(text) = value.as_str() else {
        return Ok(None);
    };
    let compressed = STANDARD.decode(text).with_context(|| tr("工具快照编码损坏"))?;
    let raw = zstd::bulk::decompress(&compressed, MAX_STATE).with_context(|| tr("无法解压工具状态"))?;
    let raw = String::from_utf8(raw)?;
    ensure!(!raw.trim().is_empty(), "{}", tr("工具快照为空"));
    Ok(Some(raw))
}

// Count restored operations (total ops, AI patch batches) without decoding patch images.
pub fn repair_counts(value: &Value) -> Result<(usize, usize)> {
    use serde::de::IgnoredAny;
    #[derive(serde::Deserialize)]
    struct OpKind {
        #[serde(default)]
        kind: String,
    }
    #[derive(serde::Deserialize)]
    struct Saved {
        #[serde(alias = "strokes")]
        ops: Vec<OpKind>,
    }
    let Some(raw) = unpack(value)? else {
        return Ok((0, 0));
    };
    if raw.trim_start().starts_with('[') {
        return Ok((serde_json::from_str::<Vec<IgnoredAny>>(&raw)?.len(), 0));
    }
    let saved: Saved = serde_json::from_str(&raw)?;
    let ai_count = saved.ops.iter().filter(|op| op.kind == "aiPatches").count();
    Ok((saved.ops.len(), ai_count))
}

fn repair_count(value: &Value) -> Result<usize> {
    Ok(repair_counts(value)?.0)
}

/// Pack an exported `manualRepair` JSON payload (or `None` when cleared) into an updated
/// `PhotoEntry::tool_state` map using the exact zstd + Base64 envelope shared with manual tools.
pub fn pack_repair_state(tools: &Value, state_json: Option<String>) -> Result<Value> {
    ensure!(
        tools.is_object() || tools.is_null(),
        "{}",
        tr("照片工具状态格式无效")
    );
    let state = if let Some(text) = state_json {
        ensure!(
            text.len() <= MAX_STATE,
            "{}",
            tr("工具快照过大，操作未应用")
        );
        Value::String(STANDARD.encode(zstd::bulk::compress(text.as_bytes(), 1)?))
    } else {
        Value::Null
    };
    let mut updated: serde_json::Map<_, _> = tools
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(name, _)| *name != REPAIR)
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    if !state.is_null() || tools.get(REPAIR).is_some() {
        updated.insert(REPAIR.into(), state);
    }
    Ok(Value::Object(updated))
}

/// Restore the `manualRepair` field inside `state` back to the snapshot taken in `before`.
pub fn cancel_repair_state(state: &mut Value, mut before: Value) -> bool {
    if state.get(REPAIR) == before.get(REPAIR) || !(state.is_object() || state.is_null()) {
        return false;
    }
    if let Some(saved) = before.get_mut(REPAIR) {
        state[REPAIR] = saved.take();
    } else if let Some(map) = state.as_object_mut() {
        map.remove(REPAIR);
        if map.is_empty() && before.is_null() {
            *state = Value::Null;
        }
    }
    true
}

/// Call after loading the source, including when a history step has no manual edits.
pub fn restore(session: &mut Session, photo: &PhotoEntry) -> Result<()> {
    let tools = &photo.tool_state;
    ensure!(
        tools.is_object() || tools.is_null(),
        "{}",
        tr("照片工具状态格式无效")
    );
    for key in [LIQUIFY, REPAIR] {
        ensure!(
            tools[key].is_null() || tools[key].is_string(),
            "{}",
            if is_en() {
                format!("{key} must be a string or null")
            } else {
                format!("{key} 必须是字符串或 null")
            }
        );
    }
    let liquify = unpack(&tools[LIQUIFY]).with_context(|| tr("读取液化快照失败"))?;
    let repair = unpack(&tools[REPAIR]).with_context(|| tr("读取图章和修复快照失败"))?;
    session.restore_manual_tools(photo.params.crop, liquify.as_deref(), repair.as_deref())
}

impl Tool {
    /// History can change other layers while this panel is open.
    pub fn cancel(self, state: &mut Value, mut before: Value) -> bool {
        let key = match self {
            Self::Liquify => LIQUIFY,
            Self::Repair | Self::Stamp => REPAIR,
        };
        if state.get(key) == before.get(key) || !(state.is_object() || state.is_null()) {
            return false;
        }
        if let Some(saved) = before.get_mut(key) {
            state[key] = saved.take();
        } else if let Some(map) = state.as_object_mut() {
            map.remove(key);
            if map.is_empty() && before.is_null() {
                *state = Value::Null;
            }
        }
        true
    }
}

fn interpolate(w: usize, h: usize, uv: Vec2, read: impl Fn(usize) -> Vec2) -> Vec2 {
    let size = vec2(w as f32, h as f32);
    let xy = (uv * size - Vec2::splat(0.5)).clamp(Vec2::ZERO, size - Vec2::splat(1.0));
    let (x, y) = (xy.x as usize, xy.y as usize);
    let right = (x + 1).min(w - 1);
    let row = |j: usize| lerp(read(j * w + x)..=read(j * w + right), xy.x.fract());
    lerp(row(y)..=row((y + 1).min(h - 1)), xy.y.fract())
}

impl Tools {
    /// Rebuild or update the ruby freeze-mask preview texture directly from `self.liquify`.
    pub(super) fn refresh_freeze_texture(&mut self, ctx: &egui::Context) {
        self.mask_dirty = false;
        let Some((w, h, rgba)) = self.liquify.freeze_overlay_rgba() else {
            self.mask = None;
            return;
        };
        let mut image = egui::ColorImage::new([w as usize, h as usize], egui::Color32::TRANSPARENT);
        for (px, chunk) in image.pixels.iter_mut().zip(rgba.chunks_exact(4)) {
            let a = chunk[3];
            if a > 0 {
                let premul = |c: u8| ((u16::from(c) * u16::from(a) + 127) / 255) as u8;
                *px = egui::Color32::from_rgba_premultiplied(
                    premul(chunk[0]),
                    premul(chunk[1]),
                    premul(chunk[2]),
                    a,
                );
            }
        }
        if let Some(existing) = &mut self.mask {
            existing.set(image, egui::TextureOptions::LINEAR);
        } else {
            self.mask = Some(ctx.load_texture(
                "liquify-freeze",
                image,
                egui::TextureOptions::LINEAR,
            ));
        }
    }

    /// Call after a photo or accepted tool state changes, not every frame.
    pub fn sync_photo(&mut self, ctx: &egui::Context, photo: &PhotoEntry) -> Result<()> {
        if self.photo != photo.path {
            self.photo.clone_from(&photo.path);
            self.stamp = Sample::default();
            self.patch = Sample::default();
            self.picking = false;
            self.drag = None;
            self.message = "";
        }
        self.can_undo = photo.history.can_undo();
        self.can_redo = photo.history.can_redo();
        self.repair_count = 0;
        self.pin_edges = true;
        self.mask = None;
        self.mask_dirty = false;
        self.repair_count =
            repair_count(&photo.tool_state[REPAIR]).with_context(|| tr("读取修复笔画数失败"))?;
        let Some(raw) = unpack(&photo.tool_state[LIQUIFY])? else {
            if self.canvas_size.0 > 0 && self.canvas_size.1 > 0 {
                self.liquify
                    .reset_for_source(self.canvas_size.0, self.canvas_size.1);
            } else {
                self.liquify = Default::default();
            }
            self.liquify.set_pin_edges(self.pin_edges);
            return Ok(());
        };
        let (target_w, target_h) = if self.canvas_size.0 > 0 && self.canvas_size.1 > 0 {
            self.canvas_size
        } else {
            let header: Value =
                serde_json::from_str(&raw).with_context(|| tr("读取液化网格失败"))?;
            let w = header["width"].as_u64().unwrap_or(512).clamp(1, 512) as u32;
            let h = header["height"].as_u64().unwrap_or(512).clamp(1, 512) as u32;
            (w, h)
        };
        self.liquify
            .import_state_json(target_w, target_h, Some(&raw))
            .with_context(|| tr("读取液化网格失败"))?;
        self.pin_edges = self.liquify.pin_edges();
        self.refresh_freeze_texture(ctx);
        Ok(())
    }
}

/// The SDK composites repair before liquify. Map both brush and sample into that space.
fn map_repair(session: &Session, stroke: &mut RepairStroke) -> Result<()> {
    let Some((w, h, field)) = session.liquify_warp_grid(512)? else {
        return Ok(());
    };
    let map = |uv: Vec2| {
        let delta = interpolate(w as usize, h as usize, uv, |i| {
            vec2(field[2 * i], field[2 * i + 1])
        });
        (uv + delta).clamp(Vec2::ZERO, Vec2::splat(1.0))
    };
    // A RepairStroke has one source offset for the entire polyline.
    if let Some(offset) = stroke.source_offset {
        let start = Vec2::from(stroke.points[0]);
        stroke.source_offset = Some((map(start + Vec2::from(offset)) - map(start)).into());
    }
    for point in &mut stroke.points {
        *point = map(Vec2::from(*point)).into();
    }
    Ok(())
}

/// Apply one gesture to the already restored session. Project history owns undo/redo.
pub fn execute(session: &mut Session, photo: &PhotoEntry, mut action: Action) -> Result<Value> {
    #[derive(Serialize)]
    struct Edit {
        #[serde(flatten)]
        action: Action,
        crop: CropSettings,
    }

    let tools = &photo.tool_state;
    ensure!(
        tools.is_object() || tools.is_null(),
        "{}",
        tr("照片工具状态格式无效")
    );
    let key = if let Action::AddStroke { stroke } = &mut action {
        ensure!(!stroke.points.is_empty(), "{}", tr("修复笔画为空"));
        // RepairState evicts the oldest operation when the SDK limit is exceeded.
        let status: Value =
            serde_json::from_str(&session.repair_command(r#"{"action":"status"}"#)?)?;
        ensure!(
            status["count"].as_u64().with_context(|| tr("无法读取修复笔画数"))? < 256,
            "{}",
            tr("图章和修复已达 256 笔，继续将丢失最早的笔画")
        );
        if tools[LIQUIFY].is_string() {
            map_repair(session, stroke)?;
        }
        REPAIR
    } else if matches!(action, Action::ClearRepair) {
        REPAIR
    } else {
        LIQUIFY
    };
    let edit = if matches!(
        action,
        Action::FreezeFace | Action::FreezeOrgans | Action::FreezePerson | Action::FreezeBackground
    ) {
        let mut request = serde_json::to_value(action)?;
        request["params"] = serde_json::to_value(photo.params)?;
        // The SDK opens a canonical path, but an existing project can use a relative path.
        request["sourcePath"] = serde_json::to_value(photo.path.canonicalize()?)?;
        serde_json::to_string(&request)?
    } else {
        serde_json::to_string(&Edit {
            action,
            crop: photo.params.crop,
        })?
    };
    let raw = if key == REPAIR {
        session
            .repair_command(&edit)
            .with_context(|| tr("应用图章或修复失败"))?;
        session.repair_command(EXPORT)?
    } else {
        let status = session
            .liquify_command(&edit)
            .with_context(|| tr("应用液化失败"))?;
        if let Some(warning) = serde_json::from_str::<Value>(&status)?["warning"].as_str() {
            anyhow::bail!("{warning}");
        }
        session.liquify_command(EXPORT)?
    };
    let mut reply: Value = serde_json::from_str(&raw)?;
    let state = reply
        .get_mut("state")
        .with_context(|| tr("工具未返回保存状态"))?
        .take();
    ensure!(
        state.is_string() || state.is_null(),
        "{}",
        if is_en() {
            format!("Invalid saved state format for {key}")
        } else {
            format!("{key} 保存状态格式无效")
        }
    );
    let state = if let Some(text) = state.as_str() {
        ensure!(
            text.len() <= MAX_STATE,
            "{}",
            tr("工具快照过大，笔触未应用")
        );
        Value::String(STANDARD.encode(zstd::bulk::compress(text.as_bytes(), 1)?))
    } else {
        Value::Null
    };
    let mut updated: serde_json::Map<_, _> = tools
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(name, _)| *name != key)
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    if !state.is_null() || tools.get(key).is_some() {
        updated.insert(key.into(), state);
    }
    Ok(Value::Object(updated))
}
