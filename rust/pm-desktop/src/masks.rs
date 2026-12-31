mod adjustments;
mod canvas;
mod card;
mod controls;
mod edit;
mod layers;
mod panel;
mod pro_grading;
mod sample;
mod targets;
mod widgets;

use std::{path::PathBuf, sync::LazyLock};

use crate::i18n::{is_en, tr};
use anyhow::{ensure, Context, Result};
pub(crate) use canvas::Projection;
use pm_engine::project::{self, PhotoEntry};
use pm_render_contract::{
    CustomMaskColorSpace, CustomMaskComponent, CustomMaskDocument, CustomMaskGeometry as Geometry,
    CustomMaskOperation as Operation, CustomMaskSlot, RasterMaskOrigin, CUSTOM_MASK_SLOTS as SLOTS,
    LOCAL_ADJUSTMENT_AI_RECORDS as AI_RECORDS, LOCAL_ADJUSTMENT_RECORDS as RECORDS,
    LOCAL_ADJUSTMENT_SEMANTICS as SEMANTICS,
};
use pm_sdk::{OverlayFrame, Session};
use serde::Deserialize;
use targets::Analysis;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OverlayTarget {
    Custom(u32),
    Semantic { mask: u32, semantic: u32 },
}

const BACKGROUND: usize = SEMANTICS;

pub enum PanelAction {
    None,
    Changed,
    Global,
}

fn custom_record(slot: usize) -> usize {
    AI_RECORDS + slot
}

fn record_key(record: usize) -> &'static str {
    static KEYS: LazyLock<[String; RECORDS]> =
        LazyLock::new(|| std::array::from_fn(project::record_key));
    &KEYS[record]
}

fn key(slot: usize) -> &'static str {
    record_key(custom_record(slot))
}

fn default_name(slot: usize) -> &'static str {
    static NAMES: LazyLock<[String; SLOTS]> =
        LazyLock::new(|| std::array::from_fn(|i| format!("蒙版 {}", i + 1)));
    &NAMES[slot]
}

fn name(photo: &PhotoEntry, i: usize) -> &str {
    photo.local_masks[key(i)]["name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_name(i))
}

// The project owns the adjustment fields alongside the strict SDK slot in custom:N.mask.
pub fn document(photo: &PhotoEntry) -> Result<CustomMaskDocument> {
    read_document(photo, |_, _| {})
}

fn read_document(
    photo: &PhotoEntry,
    mut visit: impl FnMut(usize, bool),
) -> Result<CustomMaskDocument> {
    ensure!(
        photo.local_masks.is_object() || photo.local_masks.is_null(),
        "{}",
        tr("局部蒙版数据格式错误")
    );
    let mut doc = CustomMaskDocument::default();
    for (i, slot) in doc.slots.iter_mut().enumerate() {
        let record = photo.local_masks.get(key(i));
        visit(i, record.is_some());
        if let Some(record) = record {
            ensure!(
                record.is_object(),
                "{}",
                if is_en() {
                    format!("Invalid record format for Mask {}", i + 1)
                } else {
                    format!("蒙版 {} 的记录格式错误", i + 1)
                }
            );
            if let Some(mask) = record.get("mask") {
                *slot = CustomMaskSlot::deserialize(mask).with_context(|| {
                    if is_en() {
                        format!("Failed to read Mask {}", i + 1)
                    } else {
                        format!("无法读取蒙版 {}", i + 1)
                    }
                })?;
            }
        }
    }
    doc.validate().with_context(|| tr("蒙版几何或范围无效"))?;
    Ok(doc)
}

#[derive(Clone, Debug, Default, Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SmartObjectPromptMeta {
    #[serde(default)]
    pub pos_points: Vec<[f32; 2]>,
    #[serde(default)]
    pub neg_points: Vec<[f32; 2]>,
    #[serde(default)]
    pub box_norm: Option<[f32; 4]>,
}

pub fn apply(
    session: &mut Session,
    photo: &PhotoEntry,
    doc: &CustomMaskDocument,
) -> Result<CustomMaskDocument> {
    // Submitting the empty document also clears the previous bank after delete or undo.
    let mut resolved = doc.clone();
    for (slot_idx, slot) in resolved.slots.iter().enumerate() {
        for comp in &slot.components {
            if let Geometry::Raster {
                plane_id,
                semantic_origin: Some(RasterMaskOrigin::SmartObject),
                ..
            } = comp.geometry
            {
                if !session.has_custom_raster_plane(plane_id) {
                    if let Ok(prompt) = serde_json::from_value::<SmartObjectPromptMeta>(
                        photo.local_masks[key(slot_idx)]["smartPrompt"].clone(),
                    ) {
                        session
                            .restore_smart_object_plane(
                                plane_id,
                                &prompt.pos_points,
                                &prompt.neg_points,
                                prompt.box_norm,
                            )
                            .with_context(|| tr("恢复 SAM 2 智能选区失败"))?;
                    }
                }
            }
        }
    }
    if resolved.requires_raster_planes() {
        let _ = session
            .recompute_synced_custom_masks(&mut resolved)
            .with_context(|| tr("重算同步 AI 蒙版失败"))?;
    }
    let json = serde_json::to_string(&resolved)?;
    let crop = serde_json::to_string(&photo.params.crop)?;
    ensure!(
        session
            .apply_custom_masks(&json, Some(&crop))
            .with_context(|| tr("应用局部蒙版失败"))?,
        "{}",
        tr("未能应用局部蒙版")
    );
    Ok(resolved)
}

pub fn overlay(
    session: &Session,
    photo: &PhotoEntry,
    doc: &CustomMaskDocument,
    slot: u32,
) -> Result<Option<OverlayFrame>> {
    let layer = doc
        .slots
        .get(slot as usize)
        .with_context(|| tr("蒙版编号超出范围"))?;
    if !layer.visible || layer.amount == 0.0 || (layer.components.is_empty() && !layer.invert) {
        return Ok(None);
    }
    session
        .custom_mask_overlay_for_params(
            &serde_json::to_string(&doc)?,
            slot as u8,
            &photo.params,
            Some(&photo.path),
        )
        .with_context(|| tr("生成蒙版叠加预览失败"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    AiSelect = 0,
    Subjects = 1,
    Custom = 2,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SubjectSelection {
    Semantic(usize),
    Slot(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingAiMaskKind {
    Subject,
    Background,
    Sky,
    SmartObject,
    ScenePet(pm_sdk::SceneClass),
}

pub(super) struct SmartSelectState {
    pub points: Vec<pm_sdk::Sam2Point>,
    pub box_norm: Option<[f32; 4]>,
    pub plane_id: Option<u16>,
    pub slot: Option<usize>,
    pub coverage: f32,
    pub feather: f32,
    pub density: f32,
    pub invert: bool,
    pub live_overlay: Option<egui::TextureHandle>,
    pub box_drag: Option<(egui::Pos2, egui::Pos2)>,
}

impl Default for SmartSelectState {
    fn default() -> Self {
        Self {
            points: Vec::new(),
            box_norm: None,
            plane_id: None,
            slot: None,
            coverage: 0.0,
            feather: 0.0,
            density: 1.0,
            invert: false,
            live_overlay: None,
            box_drag: None,
        }
    }
}

impl SmartSelectState {
    pub(super) fn clear_prompts(&mut self) {
        self.points.clear();
        self.box_norm = None;
        self.plane_id = None;
        self.coverage = 0.0;
        self.live_overlay = None;
        self.box_drag = None;
    }

    pub(super) fn reset_all(&mut self) {
        self.clear_prompts();
        self.slot = None;
        self.feather = 0.0;
        self.density = 1.0;
        self.invert = false;
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    None,
    Brush,
    Linear,
    Radial,
    Luminance,
    Color,
    Semantic,
}

pub(super) fn is_editing_text(ctx: &egui::Context) -> bool {
    ctx.memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some())
}

pub(super) struct PendingLiveStroke {
    pub(super) slot: usize,
    pub(super) stroke: crate::stroke_preview::LiveStroke,
    pub(super) canvas_rect: egui::Rect,
    pub(super) min_edit: u64,
    pub(super) needs_overlay: bool,
    pub(super) prev_overlay_rev: u64,
    pub(super) min_overlay_rev: Option<u64>,
}

pub struct Masks {
    photo: PathBuf,
    panel_document: Option<(u64, CustomMaskDocument)>,
    scope: Scope,
    analysis: Analysis,
    person_record: usize,
    subject_sel: SubjectSelection,
    subject_note: Option<String>,
    smart_select: SmartSelectState,
    ai_mask_job: Option<(PendingAiMaskKind, crate::render::LocalAiMaskJob)>,
    selected: Option<usize>,
    active_component: Option<usize>,
    editing_stroke: bool,
    preview: Option<usize>,
    draft: Option<String>,
    layers: bool,
    overlay: bool,
    overlay_auto: bool,
    active_unadjusted: bool,
    last_edit_label: Option<&'static str>,
    tool: Tool,
    operation: Operation,
    radius: f32,
    feather: f32,
    density: f32,
    lower: f32,
    upper: f32,
    color: [u8; 3],
    tolerance: f32,
    semantic_mask: usize,
    semantic_part: usize,
    hsl_axis: usize,
    open: [bool; 7],
    drag: Option<canvas::Drag>,
    pending_live: Option<PendingLiveStroke>,
    projection: Option<Projection>,
    projection_stale: bool,
    pick: Option<crate::render::Sample>,
    hovering_handle: bool,
    error: Option<String>,
}

impl Drop for Masks {
    fn drop(&mut self) {
        if let Analysis::Running(token) = &self.analysis {
            token.cancel();
        }
    }
}

impl Default for Masks {
    fn default() -> Self {
        Self {
            photo: PathBuf::new(),
            panel_document: None,
            scope: Scope::Subjects,
            analysis: Analysis::Idle,
            person_record: 0,
            subject_sel: SubjectSelection::Semantic(0),
            subject_note: None,
            smart_select: SmartSelectState::default(),
            ai_mask_job: None,
            selected: None,
            active_component: None,
            editing_stroke: false,
            preview: None,
            draft: None,
            layers: false,
            overlay: false,
            overlay_auto: true,
            active_unadjusted: false,
            last_edit_label: None,
            tool: Tool::Brush,
            operation: Operation::Add,
            radius: 0.04,
            feather: 0.5,
            density: 1.0,
            lower: 0.0,
            upper: 0.35,
            color: [210, 85, 55],
            tolerance: 0.25,
            semantic_mask: 0,
            semantic_part: 3,
            hsl_axis: 0,
            open: [true, true, false, false, false, false, false],
            drag: None,
            pending_live: None,
            projection: None,
            projection_stale: false,
            pick: None,
            hovering_handle: false,
            error: None,
        }
    }
}

impl Masks {
    pub fn invalidate_projection(&mut self) {
        // An analysis update may arrive before button-up. Finish the gesture
        // with its original inverse map; switching photos cancels it separately.
        self.projection_stale = true;
        self.hovering_handle = false;
    }

    pub fn dragging(&self) -> bool {
        self.drag.is_some() || self.smart_select.box_drag.is_some()
    }

    pub fn layers_open(&self) -> bool {
        self.layers
    }

    pub fn handles_canvas(&self) -> bool {
        self.drawable() || self.smart_selectable()
    }

    pub fn captures_canvas_drag(&self) -> bool {
        self.smart_selectable()
            || (self.drawable()
                && (!matches!(self.tool, Tool::None | Tool::Semantic)
                    || self.drag.is_some()
                    || self.pick.is_some()
                    || self.hovering_handle))
    }

    pub(super) fn smart_selectable(&self) -> bool {
        self.scope == Scope::AiSelect && !self.layers && self.draft.is_none()
    }

    pub(super) fn ai_mask_busy(&self) -> Option<PendingAiMaskKind> {
        self.ai_mask_job.as_ref().map(|(kind, _)| *kind)
    }

    pub(crate) fn ai_mask_busy_any(&self) -> bool {
        self.ai_mask_job.is_some()
    }

    pub(crate) fn analysis_settled(&self) -> bool {
        matches!(self.analysis, targets::Analysis::Ready(..))
    }

    pub(super) fn request_ai_mask(
        &mut self,
        photo: &PhotoEntry,
        worker: &crate::render::Worker,
        kind: PendingAiMaskKind,
        request: crate::render::LocalAiMaskRequest,
    ) {
        self.error = None;
        match worker.compute_local_ai_mask(photo, request) {
            Ok(job) => {
                self.ai_mask_job = Some((kind, job));
            }
            Err(err) => {
                self.error = Some(format!("{err:#}"));
            }
        }
    }

    pub(super) fn poll_ai_mask(&mut self, ctx: &egui::Context, photo: &mut PhotoEntry) -> bool {
        let Some((kind, job)) = self.ai_mask_job.take() else {
            return false;
        };
        match job.result() {
            Ok(None) => {
                self.ai_mask_job = Some((kind, job));
                ctx.request_repaint_after(std::time::Duration::from_millis(32));
                false
            }
            Ok(Some(delivery)) => {
                // If Subject/Background/Sky recovered or completed portrait analysis on the
                // render thread, sync the panel's Analysis state & person avatars immediately.
                if let Some((_, summary, snapshot)) = delivery.installed_analysis {
                    if !matches!(self.analysis, Analysis::Ready(..)) {
                        self.set_analysis(Ok(summary));
                        self.set_person_previews(ctx, &snapshot.person_previews);
                    }
                }
                if kind == PendingAiMaskKind::SmartObject {
                    self.smart_select.live_overlay = delivery.overlay.map(|img| {
                        ctx.load_texture("smart-select-overlay", img, egui::TextureOptions::LINEAR)
                    });
                }
                match self.commit_ai_mask_delivery(photo, kind, delivery.result) {
                    Ok(()) => {
                        ctx.request_repaint();
                        true
                    }
                    Err(err) => {
                        self.error = Some(format!("{err:#}"));
                        ctx.request_repaint();
                        false
                    }
                }
            }
            Err(err) => {
                let msg = format!("{err:#}");
                if matches!(
                    kind,
                    PendingAiMaskKind::Subject
                        | PendingAiMaskKind::Background
                        | PendingAiMaskKind::Sky
                ) && !matches!(self.analysis, Analysis::Ready(..))
                {
                    self.set_analysis(Err(msg.clone()));
                }
                self.error = Some(msg);
                ctx.request_repaint();
                false
            }
        }
    }

    fn commit_ai_mask_delivery(
        &mut self,
        photo: &mut PhotoEntry,
        kind: PendingAiMaskKind,
        res: pm_sdk::LocalAiMaskResult,
    ) -> Result<()> {
        let mut free = None;
        let mut doc = read_document(photo, |i, occupied| {
            if !occupied && free.is_none() {
                free = Some(i);
            }
        })?;
        match kind {
            PendingAiMaskKind::SmartObject => {
                let target_slot = self
                    .smart_select
                    .slot
                    .filter(|&i| photo.local_masks.get(key(i)).is_some());
                let (dst, is_new) = match target_slot {
                    Some(i) => (i, false),
                    None => (free.with_context(edit::limit_text)?, true),
                };
                let geom = Geometry::Raster {
                    plane_id: res.plane_id,
                    feather: self.smart_select.feather,
                    density: self.smart_select.density,
                    semantic_origin: Some(RasterMaskOrigin::SmartObject),
                };
                if is_new {
                    let existing_smart = (0..SLOTS)
                        .filter(|&i| {
                            photo.local_masks.get(key(i)).is_some()
                                && name(photo, i).starts_with("AI 选区")
                        })
                        .count();
                    let label = if existing_smart == 0 {
                        "AI 选区".to_owned()
                    } else {
                        format!("AI 选区 {}", existing_smart + 1)
                    };
                    doc.slots[dst] = CustomMaskSlot {
                        visible: true,
                        invert: self.smart_select.invert,
                        amount: 1.0,
                        components: vec![CustomMaskComponent {
                            operation: Operation::Add,
                            geometry: geom,
                        }],
                        semantic_intact: false,
                    };
                    doc.validate()?;
                    let mut entry = serde_json::json!({ "name": label });
                    entry["mask"] = serde_json::to_value(&doc.slots[dst])?;
                    photo.local_masks[key(dst)] = entry;
                    adjustments::clear(photo, custom_record(dst));
                } else {
                    if let Some(comp) = doc.slots[dst].components.iter_mut().find(|c| {
                        matches!(
                            c.geometry,
                            Geometry::Raster {
                                semantic_origin: Some(RasterMaskOrigin::SmartObject),
                                ..
                            }
                        )
                    }) {
                        comp.geometry = geom;
                    } else {
                        doc.slots[dst].components.insert(
                            0,
                            CustomMaskComponent {
                                operation: Operation::Add,
                                geometry: geom,
                            },
                        );
                    }
                    doc.slots[dst].invert = self.smart_select.invert;
                    doc.slots[dst].semantic_intact = false;
                    doc.validate()?;
                    edit::save(photo, dst, &doc.slots[dst])?;
                }
                let prompt_meta = SmartObjectPromptMeta {
                    pos_points: self
                        .smart_select
                        .points
                        .iter()
                        .filter(|p| p.positive)
                        .map(|p| [p.x, p.y])
                        .collect(),
                    neg_points: self
                        .smart_select
                        .points
                        .iter()
                        .filter(|p| !p.positive)
                        .map(|p| [p.x, p.y])
                        .collect(),
                    box_norm: self.smart_select.box_norm,
                };
                if let Some(obj) = photo.local_masks[key(dst)].as_object_mut() {
                    obj.insert("smartPrompt".into(), serde_json::to_value(&prompt_meta)?);
                }
                self.smart_select.slot = Some(dst);
                self.smart_select.plane_id = Some(res.plane_id);
                self.smart_select.coverage = res.coverage;
                self.selected = Some(dst);
                self.active_component = Some(0);
                if !self.overlay {
                    self.overlay_auto = true;
                }
                self.panel_document = None;
                self.refresh_overlay_state(photo);
                self.last_edit_label = Some("AI 智能点选蒙版");
                Ok(())
            }
            PendingAiMaskKind::Subject
            | PendingAiMaskKind::Background
            | PendingAiMaskKind::Sky
            | PendingAiMaskKind::ScenePet(_) => {
                let (origin, title, edit_label) = match kind {
                    PendingAiMaskKind::Subject => (
                        RasterMaskOrigin::Subject,
                        "一键主体".to_owned(),
                        "新建一键主体蒙版",
                    ),
                    PendingAiMaskKind::Background => (
                        RasterMaskOrigin::Background,
                        "背景 (AI)".to_owned(),
                        "新建背景 (AI) 蒙版",
                    ),
                    PendingAiMaskKind::Sky => (
                        RasterMaskOrigin::Sky,
                        "天空 (AI)".to_owned(),
                        "新建天空 (AI) 蒙版",
                    ),
                    PendingAiMaskKind::ScenePet(cls) => (
                        RasterMaskOrigin::SceneClasses(1u16 << (cls.as_usize() as u32)),
                        format!("{} (AI)", targets::scene_class_short_zh(cls)),
                        "新建场景与宠物蒙版",
                    ),
                    PendingAiMaskKind::SmartObject => unreachable!(),
                };
                let existing = (0..SLOTS).find(|&i| {
                    photo.local_masks.get(key(i)).is_some()
                        && (name(photo, i) == title
                            || (!matches!(kind, PendingAiMaskKind::ScenePet(_))
                                && doc.slots[i].components.iter().any(|c| {
                                    matches!(
                                        c.geometry,
                                        Geometry::Raster {
                                            semantic_origin: Some(o),
                                            ..
                                        } if o == origin
                                    )
                                })))
                });
                let (dst, is_new) = match existing {
                    Some(i) => (i, false),
                    None => (free.with_context(edit::limit_text)?, true),
                };
                let geom = Geometry::Raster {
                    plane_id: res.plane_id,
                    feather: 0.0,
                    density: 1.0,
                    semantic_origin: Some(origin),
                };
                if is_new {
                    doc.slots[dst] = CustomMaskSlot {
                        visible: true,
                        invert: false,
                        amount: 1.0,
                        components: vec![CustomMaskComponent {
                            operation: Operation::Add,
                            geometry: geom,
                        }],
                        semantic_intact: true,
                    };
                    doc.validate()?;
                    let mut entry = serde_json::json!({ "name": title });
                    entry["mask"] = serde_json::to_value(&doc.slots[dst])?;
                    photo.local_masks[key(dst)] = entry;
                    adjustments::clear(photo, custom_record(dst));
                } else {
                    if let Some(comp) = doc.slots[dst].components.iter_mut().find(|c| {
                        matches!(
                            c.geometry,
                            Geometry::Raster {
                                semantic_origin: Some(o),
                                ..
                            } if o == origin
                        )
                    }) {
                        comp.geometry = geom;
                    } else {
                        doc.slots[dst].components.clear();
                        doc.slots[dst].components.push(CustomMaskComponent {
                            operation: Operation::Add,
                            geometry: geom,
                        });
                    }
                    doc.validate()?;
                    edit::save(photo, dst, &doc.slots[dst])?;
                }
                self.subject_note = match kind {
                    PendingAiMaskKind::Subject if res.used_depth_sam2 => {
                        Some(tr("已通过通用景深 + AI 分割识别非人像主体").into())
                    }
                    PendingAiMaskKind::Background if res.used_depth_sam2 => {
                        Some(tr("已自动生成非人像反向背景蒙版 (1 − 主体)").into())
                    }
                    PendingAiMaskKind::Sky if res.coverage < 0.005 => {
                        Some(tr("当前画面未检测到明显天空，可结合画笔补充微调").into())
                    }
                    _ => None,
                };
                self.subject_sel = SubjectSelection::Slot(dst);
                self.selected = Some(dst);
                self.active_component = Some(0);
                self.scope = Scope::Subjects;
                if !self.overlay {
                    self.overlay_auto = true;
                }
                self.panel_document = None;
                self.refresh_overlay_state(photo);
                self.last_edit_label = Some(edit_label);
                Ok(())
            }
        }
    }

    /// Circular 64x64 person portrait texture for semantic slot `0..4`, if decoded.
    pub fn person_preview(&self, slot: usize) -> Option<egui::TextureId> {
        let Analysis::Ready(_, textures) = &self.analysis else {
            return None;
        };
        textures.get(slot)?.as_ref().map(egui::TextureHandle::id)
    }

    /// Circular 64x64 face avatar texture for detected `face_id`, shared with Beauty UI.
    pub fn face_preview(&self, face_id: u32) -> Option<egui::TextureId> {
        let Analysis::Ready(summary, textures) = &self.analysis else {
            return None;
        };
        let slot = summary
            .slot_faces
            .iter()
            .position(|&id| id == face_id as i32)?;
        textures.get(slot)?.as_ref().map(egui::TextureHandle::id)
    }

    pub fn take_last_edit_label(&mut self) -> Option<&'static str> {
        self.last_edit_label.take()
    }

    pub(super) fn effective_overlay(&self) -> bool {
        self.overlay || (self.overlay_auto && self.active_unadjusted)
    }

    pub fn toggle_overlay(&mut self) {
        self.overlay = !self.effective_overlay();
        self.overlay_auto = false;
        if !self.effective_overlay() {
            self.pending_live = None;
        }
    }

    /// Reset all active local mask adjustments, or remove all custom/AI local masks when called
    /// from the top-right inspector Reset button in Local mode.
    pub fn reset_local_all(&mut self, photo: &mut PhotoEntry) -> bool {
        self.sync_selection(photo);
        let mut changed = false;
        if let Some(map) = photo.local_masks.as_object_mut() {
            if !map.is_empty() {
                map.clear();
                changed = true;
            }
        }
        for record in 0..RECORDS {
            if adjustments::has_adjustments(photo, record) {
                adjustments::clear(photo, record);
                changed = true;
            }
        }
        if changed {
            adjustments::sync_snapshot(photo);
            self.selected = None;
            self.active_component = None;
            self.editing_stroke = false;
            self.person_record = 0;
            self.subject_sel = SubjectSelection::Semantic(0);
            self.subject_note = None;
            self.smart_select.reset_all();
            self.ai_mask_job = None;
            self.preview = None;
            self.panel_document = None;
            self.active_unadjusted = false;
            self.last_edit_label = Some("重置全部局部蒙版");
            self.cancel();
        }
        changed
    }

    /// Global/folded-safe keyboard shortcuts for Local Masks (`O`, `[ / ]`, `Shift+[ / ]`, `E`, `Delete`/`Backspace`).
    /// Gated strictly on actual `TextEdit` focus so focused sliders never hijack canvas keys.
    pub fn handle_shortcuts(
        &mut self,
        ctx: &egui::Context,
        photo: &mut PhotoEntry,
    ) -> Option<&'static str> {
        self.sync_selection(photo);
        if self.draft.is_some()
            || self.dragging()
            || is_editing_text(ctx)
            || ctx.memory(|m| m.any_popup_open() || m.top_modal_layer().is_some())
        {
            return None;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::O)) {
            self.toggle_overlay();
            ctx.request_repaint();
            return None;
        }
        if self.has_selected_component()
            && ctx.input_mut(|i| {
                i.consume_key(egui::Modifiers::NONE, egui::Key::Delete)
                    || i.consume_key(egui::Modifiers::NONE, egui::Key::Backspace)
            })
        {
            match self.delete_selected_component(photo) {
                Ok(true) => {
                    self.last_edit_label = Some("删除蒙版组件");
                    ctx.request_repaint();
                    return Some("删除蒙版组件");
                }
                Ok(false) => {}
                Err(err) => {
                    self.error = Some(if is_en() {
                        format!("Failed to delete mask component · {err:#}")
                    } else {
                        format!("删除蒙版组件失败 · {err:#}")
                    });
                    ctx.request_repaint();
                }
            }
            return None;
        }
        if !self.drawable() {
            return None;
        }
        if !matches!(self.tool, Tool::None | Tool::Semantic)
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::E))
        {
            self.operation = match self.operation {
                Operation::Subtract => Operation::Add,
                _ => Operation::Subtract,
            };
            ctx.request_repaint();
            return None;
        }
        let mut edited_component = false;
        if !matches!(self.tool, Tool::None | Tool::Semantic) {
            let feather_delta = ctx.input_mut(|i| {
                let mut d = 0.0;
                if i.consume_key(egui::Modifiers::SHIFT, egui::Key::OpenBracket) {
                    d -= 0.05;
                }
                if i.consume_key(egui::Modifiers::SHIFT, egui::Key::CloseBracket) {
                    d += 0.05;
                }
                d
            });
            if feather_delta != 0.0 {
                self.feather = (self.feather + feather_delta).clamp(0.0, 1.0);
                edited_component = true;
                ctx.request_repaint();
            }
        }
        if self.tool == Tool::Brush {
            let size_delta = ctx.input_mut(|i| {
                let mut d = 0.0;
                if i.consume_key(egui::Modifiers::NONE, egui::Key::OpenBracket) {
                    d -= 1.0;
                }
                if i.consume_key(egui::Modifiers::NONE, egui::Key::CloseBracket) {
                    d += 1.0;
                }
                d
            });
            if size_delta != 0.0 {
                let next_px = crate::stroke_preview::step_brush_size(
                    (self.radius * 1000.0).round(),
                    size_delta,
                    5.0,
                    150.0,
                );
                self.radius = (next_px / 1000.0).clamp(0.005, 0.15);
                if self.editing_stroke {
                    edited_component = true;
                }
                ctx.request_repaint();
            }
        }
        if edited_component {
            if let Some(slot) = self.selected {
                if let Ok(mut doc) = document(photo) {
                    if let Some(idx) = self.editable_component(&doc.slots[slot]) {
                        if self.apply_params_to_geometry(&mut doc.slots[slot].components[idx].geometry)
                            && edit::save(photo, slot, &doc.slots[slot]).is_ok()
                        {
                            self.panel_document = None;
                            self.last_edit_label = Some("调整蒙版参数");
                            return Some("调整蒙版参数");
                        }
                    }
                }
            }
        }
        None
    }

    pub fn leave_local(&mut self) {
        // Let in-flight same-photo portrait recognition finish in the background instead of
        // cancelling at 90% completion on tab switch; photo switches cancel via select_source.
        self.hide_local_controls();
    }

    // Switching directly from local masks to beauty keeps the same Base subscriber.
    pub fn hide_local_controls(&mut self) {
        self.layers = false;
        self.preview = None;
        self.overlay = false;
        self.hovering_handle = false;
        self.pending_live = None;
    }

    pub fn portrait_counts(&mut self) -> Option<Result<(u32, u32, Vec<i32>), &str>> {
        self.analysis.request();
        match &self.analysis {
            Analysis::Ready(summary, _) => {
                Some(Ok((summary.faces_count, summary.poses_count, summary.slot_faces.clone())))
            }
            Analysis::Failed(message) => Some(Err(message)),
            _ => None,
        }
    }

    pub fn retry_portrait(&mut self) {
        if matches!(self.analysis, Analysis::Failed(_)) {
            self.analysis = Analysis::Queued(false);
        }
    }

    pub fn reanalyze_portrait(&mut self) {
        if !matches!(self.analysis, Analysis::Running(_) | Analysis::Queued(_)) {
            self.analysis = Analysis::Queued(true);
        }
    }

    pub fn toggle_layers(&mut self, photo: &PhotoEntry) {
        self.sync_selection(photo);
        self.layers = !self.layers;
        self.preview = None;
        self.draft = None;
        self.cancel();
    }

    pub fn analysis_status_name(&self) -> &'static str {
        match &self.analysis {
            Analysis::Idle => "idle",
            Analysis::Queued(_) | Analysis::Running(_) => "pending",
            Analysis::Ready(..) => "ready",
            Analysis::Failed(_) => "failed",
        }
    }

    pub fn take_analysis_request(&mut self) -> Option<(bool, pm_sdk::CancellationToken)> {
        let Analysis::Queued(force) = self.analysis else {
            return None;
        };
        let interest = pm_sdk::CancellationToken::default();
        self.analysis = Analysis::Running(interest.clone());
        Some((force, interest))
    }

    pub fn set_analysis(&mut self, result: Result<pm_sdk::AnalysisSummary, String>) {
        if let Analysis::Running(token) = &self.analysis {
            token.cancel();
        }
        self.analysis = match result {
            Ok(summary) if summary.has_masks => Analysis::Ready(summary, Default::default()),
            Ok(_) => Analysis::Failed(tr("未生成可用的语义蒙版").into()),
            Err(message) => Analysis::Failed(message),
        };
        if !self.analysis.available(self.person_record) {
            self.person_record = 0;
            if matches!(self.subject_sel, SubjectSelection::Semantic(r) if !self.analysis.available(r)) {
                self.subject_sel = SubjectSelection::Semantic(0);
            }
        }
    }

    pub fn can_accept_frame_summary(&self) -> bool {
        matches!(self.analysis, Analysis::Idle | Analysis::Queued(false))
    }

    pub fn overlay_slot(&self) -> Option<OverlayTarget> {
        // A handle drag changes one component, never the user's overlay preference.
        let show = self.effective_overlay();
        if self.scope == Scope::AiSelect
            && !self.layers
            && self.preview.is_none()
            && self.smart_select.live_overlay.is_some()
            && self.smart_select.slot.is_none()
        {
            return None;
        }
        let record = self
            .preview
            .or_else(|| self.active_record().filter(|_| show))?;
        if record >= AI_RECORDS {
            return Some(OverlayTarget::Custom((record - AI_RECORDS) as u32));
        }
        // SDK masks are zero-based; project keys and render addresses are one-based.
        self.analysis
            .available(record)
            .then_some(OverlayTarget::Semantic {
                mask: (record / SEMANTICS) as u32,
                semantic: (record % SEMANTICS) as u32,
            })
    }

    fn active_record(&self) -> Option<usize> {
        match self.scope {
            Scope::AiSelect => self.smart_select.slot.map(custom_record),
            Scope::Subjects => match self.subject_sel {
                SubjectSelection::Semantic(r) => Some(r),
                SubjectSelection::Slot(slot) => Some(custom_record(slot)),
            },
            Scope::Custom => self.selected.map(custom_record),
        }
    }

    fn drawable(&self) -> bool {
        self.scope == Scope::Custom
            && !self.layers
            && self.selected.is_some()
            && self.draft.is_none()
    }

    fn switch_scope(&mut self, scope: Scope) {
        self.scope = scope;
        self.layers = false;
        self.select(self.selected);
    }

    fn select_record(&mut self, record: usize) {
        if record >= AI_RECORDS {
            self.scope = Scope::Custom;
            self.layers = false;
            self.select(Some(record - AI_RECORDS));
        } else {
            if record != BACKGROUND {
                self.person_record = record;
            }
            self.subject_sel = SubjectSelection::Semantic(record);
            self.switch_scope(Scope::Subjects);
        }
    }

    fn select(&mut self, slot: Option<usize>) {
        if self.selected != slot {
            self.active_component = None;
            self.editing_stroke = false;
        }
        self.selected = slot;
        self.preview = None;
        self.draft = None;
        self.cancel();
    }

    fn tool_for_geometry(geometry: &Geometry) -> Option<Tool> {
        match geometry {
            Geometry::Brush { .. } => Some(Tool::Brush),
            Geometry::Linear { .. } => Some(Tool::Linear),
            Geometry::Radial { .. } | Geometry::RotatedRadial { .. } => Some(Tool::Radial),
            Geometry::LuminanceRange { .. } => Some(Tool::Luminance),
            Geometry::ColorRange { .. } => Some(Tool::Color),
            Geometry::Semantic { .. } => Some(Tool::Semantic),
            Geometry::InvertPrevious | Geometry::Raster { .. } => None,
        }
    }

    pub(super) fn editable_component(&self, layer: &CustomMaskSlot) -> Option<usize> {
        let editable_tool = matches!(
            self.tool,
            Tool::Linear | Tool::Radial | Tool::Luminance | Tool::Color
        ) || (self.tool == Tool::Brush && self.editing_stroke);
        if !editable_tool {
            return None;
        }
        self.active_component.filter(|&idx| {
            layer
                .components
                .get(idx)
                .and_then(|c| Self::tool_for_geometry(&c.geometry))
                == Some(self.tool)
        })
    }

    pub(super) fn sync_from_geometry(&mut self, geometry: &Geometry) {
        match *geometry {
            Geometry::Brush {
                radius,
                feather,
                density,
                ..
            } => {
                self.radius = radius.clamp(0.005, 0.15);
                self.feather = feather;
                self.density = density;
            }
            Geometry::Linear {
                feather, density, ..
            }
            | Geometry::Radial {
                feather, density, ..
            }
            | Geometry::RotatedRadial {
                feather, density, ..
            } => {
                self.feather = feather;
                self.density = density;
            }
            Geometry::LuminanceRange {
                lower,
                upper,
                feather,
                density,
            } => {
                self.lower = lower;
                self.upper = upper;
                self.feather = feather;
                self.density = density;
            }
            Geometry::ColorRange {
                tolerance,
                feather,
                density,
                ..
            } => {
                self.tolerance = tolerance;
                self.feather = feather;
                self.density = density;
            }
            Geometry::Raster {
                feather, density, ..
            } => {
                self.feather = feather;
                self.density = density;
            }
            _ => {}
        }
    }

    pub(super) fn apply_params_to_geometry(&self, geometry: &mut Geometry) -> bool {
        let mut changed = false;
        match geometry {
            Geometry::Brush {
                radius,
                feather,
                density,
                ..
            } => {
                if (*radius - self.radius).abs() > 1e-6 {
                    *radius = self.radius;
                    changed = true;
                }
                if (*feather - self.feather).abs() > 1e-6 {
                    *feather = self.feather;
                    changed = true;
                }
                if (*density - self.density).abs() > 1e-6 {
                    *density = self.density;
                    changed = true;
                }
            }
            Geometry::Linear {
                feather, density, ..
            }
            | Geometry::Radial {
                feather, density, ..
            }
            | Geometry::RotatedRadial {
                feather, density, ..
            } => {
                if (*feather - self.feather).abs() > 1e-6 {
                    *feather = self.feather;
                    changed = true;
                }
                if (*density - self.density).abs() > 1e-6 {
                    *density = self.density;
                    changed = true;
                }
            }
            Geometry::LuminanceRange {
                lower,
                upper,
                feather,
                density,
            } => {
                if (*lower - self.lower).abs() > 1e-6 {
                    *lower = self.lower;
                    changed = true;
                }
                if (*upper - self.upper).abs() > 1e-6 {
                    *upper = self.upper;
                    changed = true;
                }
                if (*feather - self.feather).abs() > 1e-6 {
                    *feather = self.feather;
                    changed = true;
                }
                if (*density - self.density).abs() > 1e-6 {
                    *density = self.density;
                    changed = true;
                }
            }
            Geometry::ColorRange {
                tolerance,
                feather,
                density,
                ..
            } => {
                if (*tolerance - self.tolerance).abs() > 1e-6 {
                    *tolerance = self.tolerance;
                    changed = true;
                }
                if (*feather - self.feather).abs() > 1e-6 {
                    *feather = self.feather;
                    changed = true;
                }
                if (*density - self.density).abs() > 1e-6 {
                    *density = self.density;
                    changed = true;
                }
            }
            Geometry::Raster {
                feather, density, ..
            } => {
                if (*feather - self.feather).abs() > 1e-6 {
                    *feather = self.feather;
                    changed = true;
                }
                if (*density - self.density).abs() > 1e-6 {
                    *density = self.density;
                    changed = true;
                }
            }
            _ => {}
        }
        changed
    }

    pub(crate) fn clear_pending_live(&mut self) {
        self.pending_live = None;
    }

    /// Reconcile a released brush stroke's temporary preview against the latest async
    /// overlay / rendered frame so the stroke never blinks out between pointer-up and arrival.
    pub(crate) fn reconcile_pending_live(
        &mut self,
        source: u64,
        displayed: Option<crate::render::Target>,
        overlay_shown: Option<OverlayTarget>,
        overlay_cache: &std::collections::HashMap<OverlayTarget, Option<egui::TextureHandle>>,
        overlay_requested: Option<crate::render::OverlayKey>,
        overlay_rev: u64,
    ) {
        let drawable = self.drawable();
        let effective_overlay = self.effective_overlay();
        let selected = self.selected;
        let Some(pending) = &mut self.pending_live else {
            return;
        };
        if selected != Some(pending.slot) || !drawable {
            self.pending_live = None;
            return;
        }
        if pending.needs_overlay {
            if !effective_overlay {
                self.pending_live = None;
                return;
            }
            if overlay_rev > pending.prev_overlay_rev && pending.min_overlay_rev.is_none() {
                pending.min_overlay_rev = Some(overlay_rev);
            }
            let target_slot = OverlayTarget::Custom(pending.slot as u32);
            let ready = pending
                .min_overlay_rev
                .is_some_and(|min_rev| overlay_rev >= min_rev)
                && overlay_rev > pending.prev_overlay_rev
                && overlay_shown == Some(target_slot)
                && overlay_cache.contains_key(&target_slot)
                && overlay_requested.is_none();
            if ready {
                self.pending_live = None;
            }
        } else {
            let ready = displayed.is_some_and(|t| {
                t.source == source && t.edit >= pending.min_edit && !t.original
            });
            if ready {
                self.pending_live = None;
            }
        }
    }

    pub(crate) fn cancel(&mut self) {
        self.drag = None;
        self.pending_live = None;
        self.pick = None;
        self.smart_select.box_drag = None;
        self.hovering_handle = false;
        self.error = None;
    }

    pub(super) fn refresh_overlay_state(&mut self, photo: &PhotoEntry) {
        self.active_unadjusted = match self.active_record() {
            Some(record) if record >= AI_RECORDS => {
                let slot = record - AI_RECORDS;
                let has_geometry = photo
                    .local_masks
                    .get(key(slot))
                    .and_then(|r| r.get("mask"))
                    .is_some_and(|m| {
                        m.get("invert").and_then(|v| v.as_bool()).unwrap_or(false)
                            || m.get("components")
                                .and_then(|c| c.as_array())
                                .is_some_and(|a| !a.is_empty())
                    });
                has_geometry && !adjustments::has_adjustments(photo, record)
            }
            _ => false,
        };
        if !self.active_unadjusted
            && self
                .active_record()
                .is_some_and(|r| r >= AI_RECORDS && adjustments::has_adjustments(photo, r))
        {
            self.overlay_auto = false;
        }
    }

    fn sync_selection(&mut self, photo: &PhotoEntry) {
        if self.photo != photo.path {
            // A fresh session may already have received a cached summary before its first panel.
            if !self.photo.as_os_str().is_empty() {
                self.analysis = Analysis::Idle;
            }
            self.photo.clone_from(&photo.path);
            self.projection = None;
            self.panel_document = None;
            self.select(None);
            self.layers = false;
            self.person_record = 0;
            self.subject_sel = SubjectSelection::Semantic(0);
            self.subject_note = None;
            self.smart_select.reset_all();
            self.ai_mask_job = None;
            self.overlay_auto = true;
            self.active_unadjusted = false;
        }
        if let SubjectSelection::Slot(i) = self.subject_sel {
            if photo.local_masks.get(key(i)).is_none() {
                self.subject_sel = SubjectSelection::Semantic(self.person_record);
            }
        }
        if let Some(i) = self.smart_select.slot {
            if photo.local_masks.get(key(i)).is_none() {
                self.smart_select.reset_all();
            }
        }
        if self.selected.is_none() && photo.local_masks.as_object().is_none_or(|m| m.is_empty()) {
            self.refresh_overlay_state(photo);
            return;
        }
        if self
            .selected
            .is_none_or(|i| photo.local_masks.get(key(i)).is_none())
        {
            let first = (0..SLOTS).find(|&i| photo.local_masks.get(key(i)).is_some());
            if self.selected != first {
                self.select(first);
            }
        }
        // History can undo a newly drawn shape without going through remove_component.
        // Do not let its old selection attach to a later component at the same index.
        if let (Some(slot), Some(index)) = (self.selected, self.active_component) {
            if photo.local_masks[key(slot)]["mask"]["components"]
                .get(index)
                .is_none()
            {
                self.active_component = None;
                self.editing_stroke = false;
                self.cancel();
            }
        }
        self.refresh_overlay_state(photo);
    }

    fn color_range(&self, rgb: [f32; 3]) -> Geometry {
        Geometry::ColorRange {
            color_space: CustomMaskColorSpace::LinearSrgb,
            rgb,
            tolerance: self.tolerance,
            feather: self.feather,
            density: self.density,
        }
    }

    fn luminance_range(&self) -> Geometry {
        Geometry::LuminanceRange {
            lower: self.lower,
            upper: self.upper,
            feather: self.feather,
            density: self.density,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{OverlayKey, Target};
    use std::collections::HashMap;

    fn test_live_stroke() -> crate::stroke_preview::LiveStroke {
        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_size(egui::pos2(0., 0.), egui::vec2(128., 128.));
        crate::stroke_preview::LiveStroke::tinted(
            &ctx,
            rect,
            egui::pos2(64., 64.),
            12.,
            0.5,
            [crate::style::ACCENT.r(), crate::style::ACCENT.g(), crate::style::ACCENT.b()],
            148.,
        )
    }

    fn masks_with_pending(needs_overlay: bool, prev_overlay_rev: u64, min_edit: u64) -> Masks {
        let rect = egui::Rect::from_min_size(egui::pos2(0., 0.), egui::vec2(128., 128.));
        let mut masks = Masks::default();
        masks.scope = Scope::Custom;
        masks.selected = Some(0);
        masks.overlay = needs_overlay;
        masks.overlay_auto = false;
        masks.pending_live = Some(PendingLiveStroke {
            slot: 0,
            stroke: test_live_stroke(),
            canvas_rect: rect,
            min_edit,
            needs_overlay,
            prev_overlay_rev,
            min_overlay_rev: None,
        });
        masks
    }

    #[test]
    fn pending_live_retained_until_new_overlay_rev_lands() {
        let mut masks = masks_with_pending(true, 4, 2);
        let slot = OverlayTarget::Custom(0);
        let mut cache = HashMap::new();
        cache.insert(slot, None);

        // Before sync_overlay_revision bumps overlay_rev past 4, old cached overlay must NOT clear it.
        masks.reconcile_pending_live(1, None, Some(slot), &cache, None, 4);
        assert!(masks.pending_live.is_some());
        assert_eq!(masks.pending_live.as_ref().unwrap().min_overlay_rev, None);

        // sync_overlay_revision bumped overlay_rev to 5, evicted slot from cache, and submitted Overlay.
        cache.remove(&slot);
        let in_flight = Some(OverlayKey {
            source: 1,
            revision: 5,
            slot,
        });
        masks.reconcile_pending_live(1, None, Some(slot), &cache, in_flight, 5);
        assert!(masks.pending_live.is_some());
        assert_eq!(masks.pending_live.as_ref().unwrap().min_overlay_rev, Some(5));

        // Still in flight even if cache had an entry -> must retain.
        cache.insert(slot, None);
        masks.reconcile_pending_live(1, None, Some(slot), &cache, in_flight, 5);
        assert!(masks.pending_live.is_some());

        // Overlay returns: overlay_requested is None, slot is shown and cached, rev >= min_overlay_rev.
        masks.reconcile_pending_live(1, None, Some(slot), &cache, None, 5);
        assert!(masks.pending_live.is_none());
    }

    #[test]
    fn pending_live_without_overlay_waits_for_matching_non_original_edit() {
        let mut masks = masks_with_pending(false, 2, 7);
        let cache = HashMap::new();
        let make_target = |source, edit, original| Target {
            source,
            edit,
            region: None,
            edge: 1024,
            original,
            liquify_compare: false,
            split: false,
            interactive: false,
        };

        // Older edit does not clear.
        masks.reconcile_pending_live(1, Some(make_target(1, 6, false)), None, &cache, None, 2);
        assert!(masks.pending_live.is_some());

        // Original comparison frame at edit >= min_edit does not clear.
        masks.reconcile_pending_live(1, Some(make_target(1, 7, true)), None, &cache, None, 2);
        assert!(masks.pending_live.is_some());

        // Different photo source does not clear.
        masks.reconcile_pending_live(1, Some(make_target(2, 7, false)), None, &cache, None, 2);
        assert!(masks.pending_live.is_some());

        // Rendered frame for source 1 with edit >= 7 and !original clears immediately.
        masks.reconcile_pending_live(1, Some(make_target(1, 7, false)), None, &cache, None, 2);
        assert!(masks.pending_live.is_none());
    }

    #[test]
    fn pending_live_clears_on_cancel_slot_switch_undo_and_overlay_off() {
        let mut m1 = masks_with_pending(true, 1, 2);
        m1.cancel();
        assert!(m1.pending_live.is_none());

        let mut m2 = masks_with_pending(true, 1, 2);
        m2.select(Some(1));
        assert!(m2.pending_live.is_none());

        let mut m3 = masks_with_pending(true, 1, 2);
        m3.clear_pending_live();
        assert!(m3.pending_live.is_none());

        let mut m4 = masks_with_pending(true, 1, 2);
        m4.toggle_overlay();
        assert!(!m4.effective_overlay());
        assert!(m4.pending_live.is_none());
    }

    #[test]
    fn frame_analysis_clears_queued_or_running_analysis_request() {
        let mut masks = Masks::default();
        let summary = pm_sdk::AnalysisSummary {
            source_width: 1000,
            source_height: 1500,
            proxy_width: 500,
            proxy_height: 750,
            faces_count: 1,
            poses_count: 1,
            has_masks: true,
            from_cache: false,
            has_retouch_patches: false,
            warnings: Vec::new(),
            slot_faces: vec![0, -1, -1, -1],
            face_roles: Vec::new(),
            active_relight_anchor: None,
        };
        // Queued request (e.g. from beauty panel while PreliminaryRender ran) is cleared by set_analysis.
        assert!(masks.portrait_counts().is_none());
        assert!(masks.can_accept_frame_summary());
        masks.set_analysis(Ok(summary.clone()));
        assert!(masks.take_analysis_request().is_none());
        assert!(!masks.can_accept_frame_summary());

        // An already-running request token is cancelled if a frame delivers analysis first.
        let mut masks2 = Masks::default();
        masks2.portrait_counts();
        let (_, token) = masks2.take_analysis_request().expect("queued request");
        assert!(!token.is_cancelled());
        masks2.set_analysis(Ok(summary));
        assert!(token.is_cancelled());
        assert!(masks2.take_analysis_request().is_none());
    }
}
