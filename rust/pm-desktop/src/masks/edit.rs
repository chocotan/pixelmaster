use super::{
    adjustments, custom_record, key, name, record_key, targets, CustomMaskComponent,
    CustomMaskDocument, CustomMaskSlot, Geometry, Masks, Operation, Scope, Tool, AI_RECORDS,
    RECORDS, SLOTS,
};
use crate::i18n::{is_en, tr};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_render_contract::{MAX_CUSTOM_MASK_COMPONENTS, MAX_CUSTOM_MASK_POINTS};
use serde_json::Value;

pub(super) fn limit_text() -> String {
    if is_en() {
        format!("Reached limit of {SLOTS} masks")
    } else {
        format!("已达到 {SLOTS} 个蒙版上限")
    }
}

pub(super) enum Edit {
    Convert(usize),
    ConvertAndEdit {
        record: usize,
        operation: Operation,
        tool: Tool,
        invert: bool,
    },
    Create(Tool),
    Region(&'static str, Geometry),
    Sky {
        exclude_people: bool,
    },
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
        .with_context(|| tr("局部蒙版数据格式错误"))?;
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
        self.editing_stroke = matches!(component.geometry, Geometry::Brush { .. });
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
        let was_selected = self.active_component == Some(index);
        self.active_component = match self.active_component {
            Some(a) if a == index => None,
            Some(a) if a > index => Some(a - 1),
            other => other,
        }
        .filter(|&i| i < layer.components.len());
        if was_selected || self.active_component.is_none() {
            self.editing_stroke = false;
        }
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
        let mut next_operation = Operation::Add;
        let (dst, mut entry, source, tool, edit_label) = match edit {
            Edit::Create(tool) => (
                free.with_context(limit_text)?,
                serde_json::json!({}),
                None,
                tool,
                "新建自定义蒙版",
            ),
            Edit::Region(title, geometry) => {
                let dst = free.with_context(limit_text)?;
                doc.slots[dst].components.push(CustomMaskComponent {
                    operation: Operation::Add,
                    geometry,
                });
                (
                    dst,
                    serde_json::json!({"name": title}),
                    None,
                    Tool::None,
                    "添加范围蒙版",
                )
            }
            Edit::Sky { exclude_people } => {
                let dst = free.with_context(limit_text)?;
                doc.slots[dst].components.push(CustomMaskComponent {
                    operation: Operation::Add,
                    geometry: Geometry::Linear {
                        start: [0.5, 0.04],
                        end: [0.5, 0.60],
                        feather: 0.58,
                        density: 1.0,
                    },
                });
                if exclude_people {
                    doc.slots[dst].components.push(CustomMaskComponent {
                        operation: Operation::Intersect,
                        geometry: Geometry::Semantic {
                            mask: 1,
                            semantic: 11,
                        },
                    });
                }
                (
                    dst,
                    serde_json::json!({"name": "天空区域"}),
                    None,
                    Tool::Linear,
                    "新建天空蒙版",
                )
            }
            Edit::Convert(record) => {
                let dst = free.with_context(limit_text)?;
                ensure!(
                    record < AI_RECORDS
                        && (adjustments::active(photo, record) || self.analysis.available(record)),
                    "{}",
                    tr("未找到可用的 AI 蒙版")
                );
                let mut entry = photo
                    .local_masks
                    .get(record_key(record))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                ensure!(entry.is_object(), "{}", tr("局部蒙版数据格式错误"));
                entry["name"] = targets::title(photo, record).into();
                doc.slots[dst].components.push(CustomMaskComponent {
                    operation: Operation::Add,
                    geometry: targets::semantic_geometry(record),
                });
                (dst, entry, Some(record), Tool::None, "转换 AI 蒙版")
            }
            Edit::ConvertAndEdit {
                record,
                operation,
                tool,
                invert,
            } => {
                let dst = free.with_context(limit_text)?;
                ensure!(
                    record < AI_RECORDS
                        && (adjustments::active(photo, record) || self.analysis.available(record)),
                    "{}",
                    tr("当前未识别到该 AI 蒙版区域")
                );
                let mut entry = photo
                    .local_masks
                    .get(record_key(record))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                ensure!(entry.is_object(), "{}", tr("局部蒙版数据格式错误"));
                let suffix = if invert { " (反相)" } else { "" };
                entry["name"] = format!("{}{suffix}", targets::title(photo, record)).into();
                doc.slots[dst].components.push(CustomMaskComponent {
                    operation: Operation::Add,
                    geometry: targets::semantic_geometry(record),
                });
                doc.slots[dst].invert = invert;
                next_operation = operation;
                (
                    dst,
                    entry,
                    Some(record),
                    tool,
                    if invert {
                        "反相 AI 蒙版"
                    } else {
                        "精修 AI 蒙版"
                    },
                )
            }
            Edit::Copy(src, invert) => {
                let dst = free.with_context(limit_text)?;
                doc.slots[dst] = doc.slots[src].clone();
                doc.slots[dst].invert ^= invert;
                (
                    dst,
                    copy_record(photo, src, invert)?,
                    Some(custom_record(src)),
                    Tool::None,
                    if invert {
                        "复制并反相蒙版"
                    } else {
                        "复制局部蒙版"
                    },
                )
            }
            Edit::Remove(_) | Edit::RemoveAll => {
                let is_all = matches!(edit, Edit::RemoveAll);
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
                adjustments::sync_snapshot(photo);
                self.sync_selection(photo);
                self.preview = None;
                self.last_edit_label = Some(if is_all {
                    "删除全部局部蒙版"
                } else {
                    "删除局部蒙版"
                });
                return Ok(());
            }
            Edit::Save(i) => {
                self.last_edit_label = Some("编辑局部蒙版");
                let res = save(photo, i, &doc.slots[i]);
                self.refresh_overlay_state(photo);
                return res;
            }
            Edit::Append(g) => {
                self.last_edit_label = Some("添加蒙版区域");
                return self.append(
                    photo,
                    doc,
                    self.selected.with_context(|| tr("请先选择蒙版"))?,
                    self.operation,
                    g,
                );
            }
        };
        doc.validate().with_context(|| tr("蒙版组件或画笔点数已达上限"))?;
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
            }
        } else {
            adjustments::clear(photo, custom_record(dst));
        }
        self.operation = next_operation;
        self.editing_stroke = false;
        if !self.overlay {
            self.overlay_auto = true;
        }
        if adding_range {
            self.range = Some(dst);
        } else {
            self.scope = Scope::Custom;
        }
        self.tool = tool;
        self.select(Some(dst));
        // For Sky mask, select the horizon Linear Gradient (#0) so its handle is immediately draggable.
        self.active_component = if doc.slots[dst]
            .components
            .first()
            .is_some_and(|c| matches!(c.geometry, Geometry::Linear { .. }))
            && tool == Tool::Linear
        {
            Some(0)
        } else {
            doc.slots[dst].components.len().checked_sub(1)
        };
        self.refresh_overlay_state(photo);
        self.last_edit_label = Some(edit_label);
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
            "{}",
            tr("请先添加区域，再擦除或取交集。")
        );
        // Freeze inversion before the next operation so erasing still removes coverage.
        if layer.invert {
            layer.components.push(CustomMaskComponent {
                operation: Operation::Add,
                geometry: Geometry::InvertPrevious,
            });
            layer.invert = false;
        }
        let is_brush = matches!(geometry, Geometry::Brush { .. });
        layer.components.push(CustomMaskComponent {
            operation,
            geometry,
        });
        doc.validate().with_context(|| {
            if is_en() {
                format!("Failed to add mask region (max {MAX_CUSTOM_MASK_COMPONENTS} components, {MAX_CUSTOM_MASK_POINTS} stroke points)")
            } else {
                format!("无法添加区域，请检查形状或移除部分笔迹。最多 {MAX_CUSTOM_MASK_COMPONENTS} 个区域、{MAX_CUSTOM_MASK_POINTS} 个笔点")
            }
        })?;
        save(photo, i, &doc.slots[i])?;
        self.active_component = Some(doc.slots[i].components.len() - 1);
        if is_brush {
            // Keep brush controls decoupled for the next stroke unless user clicks the component row.
            self.editing_stroke = false;
        }
        self.refresh_overlay_state(photo);
        self.last_edit_label = Some("绘制局部蒙版");
        self.error = None;
        Ok(())
    }
}
