mod adjustments;
mod canvas;
mod card;
mod controls;
mod edit;
mod layers;
mod panel;
mod sample;
mod targets;
mod widgets;

use std::{path::PathBuf, sync::LazyLock};

use anyhow::{ensure, Context, Result};
pub(crate) use canvas::Projection;
use pm_engine::project::{self, PhotoEntry};
use pm_render_contract::{
    CustomMaskColorSpace, CustomMaskComponent, CustomMaskDocument, CustomMaskGeometry as Geometry,
    CustomMaskOperation as Operation, CustomMaskSlot, CUSTOM_MASK_SLOTS as SLOTS,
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
        "局部蒙版数据格式错误"
    );
    let mut doc = CustomMaskDocument::default();
    for (i, slot) in doc.slots.iter_mut().enumerate() {
        let record = photo.local_masks.get(key(i));
        visit(i, record.is_some());
        if let Some(record) = record {
            ensure!(record.is_object(), "蒙版 {} 的记录格式错误", i + 1);
            if let Some(mask) = record.get("mask") {
                *slot = CustomMaskSlot::deserialize(mask)
                    .with_context(|| format!("无法读取蒙版 {}", i + 1))?;
            }
        }
    }
    doc.validate().context("蒙版几何或范围无效")?;
    Ok(doc)
}

pub fn apply(session: &Session, photo: &PhotoEntry, doc: &CustomMaskDocument) -> Result<()> {
    // Submitting the empty document also clears the previous bank after delete or undo.
    let json = serde_json::to_string(doc)?;
    let crop = serde_json::to_string(&photo.params.crop)?;
    ensure!(
        session
            .apply_custom_masks(&json, Some(&crop))
            .context("应用局部蒙版失败")?,
        "未能应用局部蒙版"
    );
    Ok(())
}

pub fn overlay(
    session: &Session,
    photo: &PhotoEntry,
    doc: &CustomMaskDocument,
    slot: u32,
) -> Result<Option<OverlayFrame>> {
    let layer = doc.slots.get(slot as usize).context("蒙版编号超出范围")?;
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
        .context("生成蒙版叠加预览失败")
}

#[derive(Clone, Copy, PartialEq)]
enum Scope {
    People,
    Other,
    Custom,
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

pub struct Masks {
    photo: PathBuf,
    panel_document: Option<(u64, CustomMaskDocument)>,
    scope: Scope,
    analysis: Analysis,
    subject: usize,
    range: Option<usize>,
    selected: Option<usize>,
    active_component: Option<usize>,
    preview: Option<usize>,
    draft: Option<String>,
    layers: bool,
    overlay: bool,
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
    open: [bool; 4],
    drag: Option<canvas::Drag>,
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
            scope: Scope::People,
            analysis: Analysis::Idle,
            subject: 0,
            range: None,
            selected: None,
            active_component: None,
            preview: None,
            draft: None,
            layers: false,
            overlay: false,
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
            open: [true, true, false, false],
            drag: None,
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
        self.drag.is_some()
    }

    pub fn layers_open(&self) -> bool {
        self.layers
    }

    pub fn handles_canvas(&self) -> bool {
        self.drawable()
    }

    pub fn captures_canvas_drag(&self) -> bool {
        self.drawable()
            && (!matches!(self.tool, Tool::None | Tool::Semantic)
                || self.drag.is_some()
                || self.pick.is_some()
                || self.hovering_handle)
    }

    pub fn leave_local(&mut self) {
        if let Analysis::Running(token) = &self.analysis {
            token.cancel();
        }
        if matches!(self.analysis, Analysis::Running(_) | Analysis::Queued(_)) {
            self.analysis = Analysis::Idle;
        }
        self.hide_local_controls();
    }

    // Switching directly from local masks to beauty keeps the same Base subscriber.
    pub fn hide_local_controls(&mut self) {
        self.layers = false;
        self.preview = None;
        self.overlay = false;
        self.hovering_handle = false;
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

    pub fn take_analysis_request(&mut self) -> Option<(bool, pm_sdk::CancellationToken)> {
        let Analysis::Queued(force) = self.analysis else {
            return None;
        };
        let interest = pm_sdk::CancellationToken::default();
        self.analysis = Analysis::Running(interest.clone());
        Some((force, interest))
    }

    pub fn set_analysis(&mut self, result: Result<pm_sdk::AnalysisSummary, String>) {
        self.analysis = match result {
            Ok(summary) if summary.has_masks => Analysis::Ready(summary, Default::default()),
            Ok(_) => Analysis::Failed("未生成可用的语义蒙版".into()),
            Err(message) => Analysis::Failed(message),
        };
        if !self.analysis.available(self.subject) {
            self.subject = 0;
        }
    }

    pub fn overlay_slot(&self) -> Option<OverlayTarget> {
        // A handle drag changes one component, never the user's overlay preference.
        let record = self
            .preview
            .or_else(|| self.active_record().filter(|_| self.overlay))?;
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
            Scope::People => Some(self.subject),
            Scope::Other => Some(self.range.map_or(BACKGROUND, custom_record)),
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
        } else if record == BACKGROUND {
            self.range = None;
            self.switch_scope(Scope::Other);
        } else {
            self.subject = record;
            self.switch_scope(Scope::People);
        }
    }

    fn select(&mut self, slot: Option<usize>) {
        if self.selected != slot {
            self.active_component = None;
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
            Geometry::InvertPrevious => None,
        }
    }

    pub(super) fn editable_component(&self, layer: &CustomMaskSlot) -> Option<usize> {
        if !matches!(
            self.tool,
            Tool::Linear | Tool::Radial | Tool::Luminance | Tool::Color
        ) {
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
            _ => {}
        }
    }

    pub(super) fn apply_params_to_geometry(&self, geometry: &mut Geometry) -> bool {
        let mut changed = false;
        match geometry {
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
            _ => {}
        }
        changed
    }

    pub(crate) fn cancel(&mut self) {
        self.drag = None;
        self.pick = None;
        self.hovering_handle = false;
        self.error = None;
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
            self.subject = 0;
            self.range = None;
        }
        if self
            .range
            .is_some_and(|i| !targets::is_range(name(photo, i)))
        {
            self.range = None;
        }
        if self.selected.is_none() && photo.local_masks.as_object().is_none_or(|m| m.is_empty()) {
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
                self.cancel();
            }
        }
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
