//! Project records retain fields owned by other editor versions. Only the nested
//! geometry is a render contract, so editing one member must not rebuild its siblings.
use super::{default_name, key, CustomMaskDocument, CustomMaskSlot, Geometry, RasterMaskOrigin};
use crate::i18n::{is_en, tr};
use anyhow::{ensure, Context, Result};
use pm_engine::project::{local_record, PhotoEntry};
use serde::Deserialize;
use serde_json::{Map, Value};

pub(super) fn name(photo: &PhotoEntry, slot: usize) -> &str {
    photo
        .local_masks
        .get(key(slot))
        .and_then(|record| record.get("name"))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| default_name(slot))
}

pub(super) fn geometry(photo: &PhotoEntry, slot: usize) -> Option<&Value> {
    photo.local_masks.get(key(slot))?.get("mask")
}

pub(super) fn location(photo: &PhotoEntry, slot: usize) -> String {
    let file = photo.path.file_name().unwrap_or_default().to_string_lossy();
    if is_en() {
        format!("{file} · Mask {} ({})", slot + 1, key(slot))
    } else {
        format!("{file} · 蒙版 {} ({})", slot + 1, key(slot))
    }
}

pub(super) fn set_name(photo: &mut PhotoEntry, slot: usize, name: &str) -> Result<()> {
    let record = photo
        .local_masks
        .get_mut(key(slot))
        .and_then(Value::as_object_mut)
        .with_context(|| tr("局部蒙版数据格式错误"))?;
    record.insert("name".into(), Value::from(name));
    Ok(())
}

pub(super) fn save(photo: &mut PhotoEntry, slot: usize, layer: &CustomMaskSlot) -> Result<()> {
    let value = serde_json::to_value(layer)?;
    let record = photo
        .local_masks
        .get_mut(key(slot))
        .and_then(Value::as_object_mut)
        .with_context(|| tr("局部蒙版数据格式错误"))?;
    record.insert("mask".into(), value);
    // A geometry edit owns only the nested mask. Orphaned prompt metadata is
    // inert unless a smart component is present and can be removed with its slot.
    Ok(())
}

pub(super) fn insert(
    photo: &mut PhotoEntry,
    slot: usize,
    mut entry: Value,
    layer: &CustomMaskSlot,
) -> Result<()> {
    let fields = entry
        .as_object_mut()
        .with_context(|| tr("局部蒙版数据格式错误"))?;
    fields.insert("mask".into(), serde_json::to_value(layer)?);
    if photo.local_masks.is_null() {
        photo.local_masks = Value::Object(Map::new());
    }
    let records = photo
        .local_masks
        .as_object_mut()
        .with_context(|| tr("局部蒙版数据格式错误"))?;
    ensure!(
        !records.contains_key(key(slot)),
        "{}",
        tr("局部蒙版数据格式错误")
    );
    records.insert(key(slot).into(), entry);
    Ok(())
}

pub(super) fn read_document(
    photo: &PhotoEntry,
    mut visit: impl FnMut(usize, bool),
) -> Result<CustomMaskDocument> {
    let records = &photo.local_masks;
    ensure!(
        records.is_object() || records.is_null(),
        "{} · {}",
        photo.path.display(),
        tr("局部蒙版数据格式错误")
    );
    if let Some(entries) = records.as_object() {
        // An unknown outer extension can be kept verbatim. An active geometric
        // slot outside this version's address space cannot be rendered faithfully.
        for (address, entry) in entries {
            if !address.starts_with("custom:") || local_record(address).is_some() {
                continue;
            }
            if let Some(mask) = entry.get("mask") {
                let inactive = mask.get("visible").and_then(Value::as_bool) == Some(false)
                    || mask.get("amount").and_then(Value::as_f64) == Some(0.)
                    || (mask
                        .get("components")
                        .and_then(Value::as_array)
                        .is_some_and(Vec::is_empty)
                        && mask.get("invert").and_then(Value::as_bool) == Some(false));
                ensure!(
                    inactive,
                    "{} · {address} · {}",
                    photo.path.display(),
                    tr("蒙版编号超出范围")
                );
            }
        }
    }
    let mut doc = CustomMaskDocument::default();
    for (i, slot) in doc.slots.iter_mut().enumerate() {
        let record = records.get(key(i));
        visit(i, record.is_some());
        let Some(record) = record else { continue };
        ensure!(
            record.is_object(),
            "{} · {}",
            location(photo, i),
            tr("局部蒙版数据格式错误")
        );
        // An entry without geometry is an empty template, distinct from deletion.
        if let Some(mask) = record.get("mask") {
            *slot = CustomMaskSlot::deserialize(mask).with_context(|| location(photo, i))?;
            if has_smart_object(slot) {
                SmartObjectPromptMeta::read(photo, i)?;
            }
        }
    }
    if let Err(error) = doc.validate() {
        // Keep validation centralized. Only the error path needs to locate the
        // first slot that breaks the per-component or aggregate document limits.
        let mut prefix = CustomMaskDocument::default();
        for (i, slot) in doc.slots.into_iter().enumerate() {
            prefix.slots[i] = slot;
            if prefix.validate().is_err() {
                return Err(error).with_context(|| {
                    format!("{} · {}", location(photo, i), tr("蒙版几何或范围无效"))
                });
            }
        }
        return Err(error).with_context(|| tr("蒙版几何或范围无效"));
    }
    Ok(doc)
}

pub(super) fn raster_component(slot: &CustomMaskSlot, origin: RasterMaskOrigin) -> Option<usize> {
    slot.components.iter().position(|component| {
        matches!(
            component.geometry,
            Geometry::Raster { semantic_origin: Some(actual), .. } if actual == origin
        )
    })
}

pub(super) fn raster_slot(doc: &CustomMaskDocument, origin: RasterMaskOrigin) -> Option<usize> {
    doc.slots
        .iter()
        .position(|slot| raster_component(slot, origin).is_some())
}

fn has_smart_object(slot: &CustomMaskSlot) -> bool {
    raster_component(slot, RasterMaskOrigin::SmartObject).is_some()
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(super) struct SmartObjectPromptMeta {
    #[serde(default)]
    pub pos_points: Vec<[f32; 2]>,
    #[serde(default)]
    pub neg_points: Vec<[f32; 2]>,
    #[serde(default)]
    pub box_norm: Option<[f32; 4]>,
}

/// Identity of the smart component before an edit. Names, paint strokes and
/// display controls can change while its selection is being computed.
#[derive(PartialEq)]
struct SmartTarget {
    slot: usize,
    component: usize,
    plane_id: u16,
    prompt: SmartObjectPromptMeta,
}

impl SmartTarget {
    fn read(photo: &PhotoEntry, slot: usize) -> Result<Self> {
        let raw = geometry(photo, slot).with_context(|| location(photo, slot))?;
        let layer = CustomMaskSlot::deserialize(raw).with_context(|| location(photo, slot))?;
        let component = raster_component(&layer, RasterMaskOrigin::SmartObject)
            .with_context(|| location(photo, slot))?;
        let Geometry::Raster { plane_id, .. } = layer.components[component].geometry else {
            anyhow::bail!("{}", location(photo, slot));
        };
        Ok(Self {
            slot,
            component,
            plane_id,
            prompt: SmartObjectPromptMeta::read(photo, slot)?,
        })
    }
}

/// Separate the pending click from the last committed selection. Restoring
/// history or switching slots must not turn a late update into a new mask.
pub(super) struct SmartRequest {
    photo: std::path::PathBuf,
    target: Option<SmartTarget>,
    pending: SmartObjectPromptMeta,
}

impl SmartRequest {
    pub(super) fn capture(photo: &PhotoEntry, state: &super::SmartSelectState) -> Result<Self> {
        Ok(Self {
            photo: photo.path.clone(),
            target: state.slot.map(|i| SmartTarget::read(photo, i)).transpose()?,
            pending: SmartObjectPromptMeta::from_selection(state),
        })
    }

    pub(super) fn owns_draft(&self, photo: &PhotoEntry, state: &super::SmartSelectState) -> bool {
        self.photo == photo.path
            && self.target.as_ref().map(|t| t.slot) == state.slot
            && self.pending == SmartObjectPromptMeta::from_selection(state)
    }

    pub(super) fn target_matches(&self, photo: &PhotoEntry) -> bool {
        self.target.as_ref().is_none_or(|target| {
            SmartTarget::read(photo, target.slot).is_ok_and(|current| current == *target)
        })
    }

    /// Slot changes do not have a PhotoEntry available. Drop the uncommitted
    /// input immediately, leaving the user's current feather, density and invert.
    pub(super) fn cancel_draft(self, state: &mut super::SmartSelectState) {
        if self.target.as_ref().map(|t| t.slot) != state.slot
            || self.pending != SmartObjectPromptMeta::from_selection(state)
        {
            return;
        }
        if let Some(target) = self.target {
            state.points = target.prompt.restore_points(&state.points);
            state.box_norm = target.prompt.box_norm;
            state.box_drag = None;
        } else {
            state.clear_prompts();
        }
    }
}

impl SmartObjectPromptMeta {
    /// The file stores signs separately. Keep the chronological prefix for "undo one
    /// point", then use the SDK's positive/negative order for any remaining points.
    fn restore_points(&self, previous: &[pm_sdk::Sam2Point]) -> Vec<pm_sdk::Sam2Point> {
        let mut positive = self.pos_points.iter().copied().peekable();
        let mut negative = self.neg_points.iter().copied().peekable();
        let mut points = Vec::with_capacity(self.pos_points.len() + self.neg_points.len());
        for p in previous {
            let next = if p.positive {
                &mut positive
            } else {
                &mut negative
            };
            if next.next_if_eq(&[p.x, p.y]).is_none() {
                break;
            }
            points.push(*p);
        }
        for (positive, remaining) in [(true, positive), (false, negative)] {
            points.extend(remaining.map(|[x, y]| pm_sdk::Sam2Point { x, y, positive }));
        }
        points
    }

    pub(super) fn from_selection(state: &super::SmartSelectState) -> Self {
        let points = |positive| {
            state
                .points
                .iter()
                .filter(|p| p.positive == positive)
                .map(|p| [p.x, p.y])
                .collect()
        };
        Self {
            pos_points: points(true),
            neg_points: points(false),
            box_norm: state.box_norm,
        }
    }

    pub(super) fn read(photo: &PhotoEntry, slot: usize) -> Result<Self> {
        let prompt = photo
            .local_masks
            .get(key(slot))
            .and_then(|record| record.get("smartPrompt"))
            .with_context(|| format!("{} · smartPrompt", location(photo, slot)))?;
        let prompt = Self::deserialize(prompt)
            .with_context(|| format!("{} · smartPrompt", location(photo, slot)))?;
        ensure!(
            prompt.valid(),
            "{} · smartPrompt · {}",
            location(photo, slot),
            tr("蒙版几何或范围无效")
        );
        Ok(prompt)
    }

    fn valid(&self) -> bool {
        let normalized = |v: &f32| (0.0..=1.).contains(v);
        (!self.pos_points.is_empty() || !self.neg_points.is_empty() || self.box_norm.is_some())
            && self
                .pos_points
                .iter()
                .chain(&self.neg_points)
                .flatten()
                .all(normalized)
            && self
                .box_norm
                .is_none_or(|b| b.iter().all(normalized) && b[0] <= b[2] && b[1] <= b[3])
    }

    pub(super) fn commit(
        &self,
        photo: &mut PhotoEntry,
        slot: usize,
        layer: &CustomMaskSlot,
        new_label: Option<String>,
    ) -> Result<()> {
        ensure!(
            self.valid(),
            "{} · smartPrompt · {}",
            location(photo, slot),
            tr("蒙版几何或范围无效")
        );
        // Stage both fields before touching the record. A malformed prompt must
        // not leave a raster with no usable reconstruction data in history.
        let mut prompt = match photo
            .local_masks
            .get(key(slot))
            .and_then(|r| r.get("smartPrompt"))
        {
            None => Map::new(),
            Some(raw) => raw
                .as_object()
                .cloned()
                .with_context(|| location(photo, slot))?,
        };
        prompt.insert("posPoints".into(), serde_json::to_value(&self.pos_points)?);
        prompt.insert("negPoints".into(), serde_json::to_value(&self.neg_points)?);
        prompt.insert("boxNorm".into(), serde_json::to_value(self.box_norm)?);
        if let Some(label) = new_label {
            return insert(
                photo,
                slot,
                serde_json::json!({"name": label, "smartPrompt": prompt}),
                layer,
            );
        }
        let record = photo
            .local_masks
            .get_mut(key(slot))
            .and_then(Value::as_object_mut)
            .with_context(|| tr("局部蒙版数据格式错误"))?;
        record.insert("mask".into(), serde_json::to_value(layer)?);
        record.insert("smartPrompt".into(), Value::Object(prompt));
        Ok(())
    }
}

impl super::Masks {
    /// History can replace a smart prompt without replacing its slot. Rebind the
    /// editor as well as the renderer, so the next click cannot revive an undone point.
    pub(crate) fn restore_edit_state(&mut self, photo: &PhotoEntry) {
        self.clear_pending_live();
        self.panel_document = None;
        self.ai_mask_job = None;
        self.restore_smart_selection(photo);
    }

    /// Failure of a single selection must not clear another tool's live edit.
    pub(super) fn restore_smart_selection(&mut self, photo: &PhotoEntry) {
        let state = &mut self.smart_select;
        let Some(slot) = state.slot.or(state.resume_slot) else {
            state.reset_all();
            return;
        };
        let layer = match geometry(photo, slot)
            .map(CustomMaskSlot::deserialize)
            .transpose()
        {
            Ok(layer) => layer,
            Err(error) => {
                self.error = Some(format!("{} · {error}", location(photo, slot)));
                state.reset_all();
                return;
            }
        };
        let component = layer.as_ref().and_then(|layer| {
            raster_component(layer, RasterMaskOrigin::SmartObject).map(|index| (layer, index))
        });
        let Some((layer, index)) = component else {
            state.reset_all();
            state.resume_slot = Some(slot);
            return;
        };
        let prompt = match SmartObjectPromptMeta::read(photo, slot) {
            Ok(prompt) => prompt,
            Err(error) => {
                self.error = Some(format!("{error:#}"));
                state.reset_all();
                return;
            }
        };
        let Geometry::Raster {
            plane_id,
            feather,
            density,
            ..
        } = layer.components[index].geometry
        else {
            return;
        };
        if prompt != SmartObjectPromptMeta::from_selection(state)
            || state.plane_id != Some(plane_id)
        {
            state.points = prompt.restore_points(&state.points);
            state.box_norm = prompt.box_norm;
            state.coverage = None;
            state.live_overlay = None;
        }
        state.slot = Some(slot);
        state.resume_slot = None;
        state.plane_id = Some(plane_id);
        state.feather = feather;
        state.density = density;
        state.invert = layer.invert;
        state.box_drag = None;
        self.refresh_overlay_state(photo);
    }
}
