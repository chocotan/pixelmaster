use super::{
    adjustments, custom_record, key, name, record_key, targets, CustomMaskComponent,
    CustomMaskDocument, CustomMaskSlot, Geometry, Masks, Operation, Scope, Tool, AI_RECORDS,
    RECORDS, SLOTS,
};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_render_contract::{MAX_CUSTOM_MASK_COMPONENTS, MAX_CUSTOM_MASK_POINTS};
use serde_json::Value;
use std::sync::LazyLock;

pub(super) static LIMIT: LazyLock<String> = LazyLock::new(|| format!("已达到 {SLOTS} 个蒙版上限"));

pub(super) enum Edit {
    AddSemantic(usize),
    Convert(usize),
    Create(Tool),
    Region(&'static str, Geometry),
    Copy(usize, bool),
    Remove(usize),
    RemoveAll,
    Save(usize),
    Append(Geometry),
}

pub(super) fn save(photo: &mut PhotoEntry, i: usize, layer: &CustomMaskSlot) -> Result<()> {
    photo.local_masks[key(i)]["mask"] = serde_json::to_value(layer)?;
    Ok(())
}

fn copy_record(photo: &PhotoEntry, src: usize, invert: bool) -> Result<Value> {
    let fields = photo.local_masks[key(src)]
        .as_object()
        .context("局部蒙版数据格式错误")?;
    let mut entry = serde_json::json!({});
    for (field, value) in fields {
        // Keep field order without cloning the geometry that will be replaced.
        entry[field] = match field.as_str() {
            "mask" | "name" => Value::Null,
            _ => value.clone(),
        };
    }
    let suffix = if invert { " (反相)" } else { " 副本" };
    entry["name"] = format!("{}{suffix}", name(photo, src)).into();
    Ok(entry)
}

impl Masks {
    pub(super) fn select_component(&mut self, layer: &CustomMaskSlot, index: usize) {
        let Some(component) = layer.components.get(index) else {
            return;
        };
        self.cancel();
        self.active_component = Some(index);
        self.tool = Self::tool_for_geometry(&component.geometry).unwrap_or(Tool::None);
        if let Geometry::ColorRange { rgb, .. } = component.geometry {
            self.color =
                rgb.map(|v| (pm_engine::linear_to_srgb(v.clamp(0., 1.)) * 255.).round() as u8);
        }
        self.sync_from_geometry(&component.geometry);
    }

    pub(super) fn remove_component(&mut self, layer: &mut CustomMaskSlot, index: usize) -> bool {
        if index >= layer.components.len() {
            return false;
        }
        self.cancel();
        layer.components.remove(index);
        // Restore the layer flag when its previously frozen inversion is once again last.
        if matches!(
            layer.components.last().map(|c| &c.geometry),
            Some(Geometry::InvertPrevious)
        ) {
            layer.components.pop();
            layer.invert = !layer.invert;
        }
        self.active_component = match self.active_component {
            Some(a) if a == index => None,
            Some(a) if a > index => Some(a - 1),
            other => other,
        }
        .filter(|&i| i < layer.components.len());
        if layer.components.is_empty() {
            self.operation = Operation::Add;
        }
        true
    }

    pub fn has_selected_component(&self) -> bool {
        self.drawable()
            && self.active_component.is_some()
            && !self.dragging()
            && self.pick.is_none()
    }

    /// The caller records the same history step as a removal from the component list.
    pub fn delete_selected_component(&mut self, photo: &mut PhotoEntry) -> Result<bool> {
        self.sync_selection(photo);
        if !self.has_selected_component() {
            return Ok(false);
        }
        let (Some(slot), Some(index)) = (self.selected, self.active_component) else {
            return Ok(false);
        };
        let mut doc = super::document(photo)?;
        if !self.remove_component(&mut doc.slots[slot], index) {
            self.active_component = None;
            return Ok(false);
        }
        self.panel_document = None;
        save(photo, slot, &doc.slots[slot])?;
        Ok(true)
    }

    pub(super) fn apply_edit(
        &mut self,
        photo: &mut PhotoEntry,
        mut doc: CustomMaskDocument,
        free: Option<usize>,
        edit: Edit,
    ) -> Result<()> {
        let adding_range = matches!(edit, Edit::Region(..));
        let (dst, mut entry, source, tool) = match edit {
            Edit::AddSemantic(record) => {
                // An empty project record is a selected template, not a custom geometry slot.
                let key = record_key(record);
                if photo.local_masks.get(key).is_none() {
                    photo.local_masks[key] = serde_json::json!({});
                }
                return Ok(());
            }
            Edit::Create(tool) => (
                free.context(LIMIT.as_str())?,
                serde_json::json!({}),
                None,
                tool,
            ),
            Edit::Region(title, geometry) => {
                let dst = free.context(LIMIT.as_str())?;
                doc.slots[dst].components.push(CustomMaskComponent {
                    operation: Operation::Add,
                    geometry,
                });
                (dst, serde_json::json!({"name": title}), None, Tool::None)
            }
            Edit::Convert(record) => {
                let dst = free.context(LIMIT.as_str())?;
                ensure!(
                    record < AI_RECORDS && adjustments::active(photo, record),
                    "未找到 AI 蒙版"
                );
                let mut entry = photo
                    .local_masks
                    .get(record_key(record))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                ensure!(entry.is_object(), "局部蒙版数据格式错误");
                entry["name"] = targets::title(photo, record).into();
                doc.slots[dst].components.push(CustomMaskComponent {
                    operation: Operation::Add,
                    geometry: targets::semantic_geometry(record),
                });
                (dst, entry, Some(record), Tool::None)
            }
            Edit::Copy(src, invert) => {
                let dst = free.context(LIMIT.as_str())?;
                doc.slots[dst] = doc.slots[src].clone();
                doc.slots[dst].invert ^= invert;
                (
                    dst,
                    copy_record(photo, src, invert)?,
                    Some(custom_record(src)),
                    Tool::None,
                )
            }
            Edit::Remove(_) | Edit::RemoveAll => {
                let records = if let Edit::Remove(i) = edit {
                    i..i + 1
                } else {
                    0..RECORDS
                };
                if self.active_record().is_some_and(|r| records.contains(&r)) {
                    self.tool = Tool::None;
                    if self.scope != Scope::Custom {
                        self.overlay = false;
                    }
                }
                for record in records {
                    if let Some(map) = photo.local_masks.as_object_mut() {
                        map.remove(record_key(record));
                    }
                    adjustments::clear(photo, record);
                }
                self.sync_selection(photo);
                self.preview = None;
                return Ok(());
            }
            Edit::Save(i) => return save(photo, i, &doc.slots[i]),
            Edit::Append(g) => {
                return self.append(
                    photo,
                    doc,
                    self.selected.context("请先选择蒙版")?,
                    self.operation,
                    g,
                )
            }
        };
        doc.validate().context("蒙版组件或画笔点数已达上限")?;
        entry["mask"] = serde_json::to_value(&doc.slots[dst])?;
        photo.local_masks[key(dst)] = entry;
        if let Some(src) = source {
            adjustments::duplicate(photo, src, custom_record(dst));
            if src < AI_RECORDS {
                // Conversion moves the adjustment only after the custom slot has validated.
                adjustments::clear(photo, src);
                if let Some(map) = photo.local_masks.as_object_mut() {
                    map.remove(record_key(src));
                }
                adjustments::sync_snapshot(photo);
                self.layers = false;
                self.operation = Operation::Add;
            }
        } else {
            adjustments::clear(photo, custom_record(dst));
            self.operation = Operation::Add;
        }
        if adding_range {
            self.range = Some(dst);
        } else {
            self.scope = Scope::Custom;
        }
        self.tool = tool;
        self.select(Some(dst));
        self.active_component = doc.slots[dst].components.len().checked_sub(1);
        Ok(())
    }

    pub(super) fn append(
        &mut self,
        photo: &mut PhotoEntry,
        mut doc: CustomMaskDocument,
        i: usize,
        operation: Operation,
        geometry: Geometry,
    ) -> Result<()> {
        let layer = &mut doc.slots[i];
        ensure!(
            operation == Operation::Add || layer.invert || !layer.components.is_empty(),
            "请先添加区域，再擦除或取交集。"
        );
        // Freeze inversion before the next operation so erasing still removes coverage.
        if layer.invert {
            layer.components.push(CustomMaskComponent {
                operation: Operation::Add,
                geometry: Geometry::InvertPrevious,
            });
            layer.invert = false;
        }
        layer.components.push(CustomMaskComponent {
            operation,
            geometry,
        });
        doc.validate().with_context(|| format!("无法添加区域，请检查形状或移除部分笔迹。最多 {MAX_CUSTOM_MASK_COMPONENTS} 个区域、{MAX_CUSTOM_MASK_POINTS} 个笔点"))?;
        save(photo, i, &doc.slots[i])?;
        self.active_component = Some(doc.slots[i].components.len() - 1);
        self.error = None;
        Ok(())
    }
}
