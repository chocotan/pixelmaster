//! Native AI Object Removal & One-Click Passerby Removal state, Strategy interactions,
//! direct canvas overlays, and right-hand inspector panel.

mod interaction;
mod overlay;
mod panel;

use crate::{
    i18n::{is_en, tr},
    models::AiRemoveAvailability,
    render::{AiRemoveDelivery, Command, Worker},
    stroke_preview::LiveStroke,
    tools,
};
use anyhow::Result;
use pm_engine::project::PhotoEntry;
use pm_sdk::{
    AiRemoveEngine, AiRemoveRequest, CancellationToken, MaskTarget, Sam2Point, ScoredPerson,
    SubjectProtectMode,
};
use std::{
    collections::VecDeque,
    sync::mpsc,
    time::{Duration, Instant},
};

const PREVIEW_DEBOUNCE_MS: u64 = 60;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SubMode {
    #[default]
    Object,
    Passerby,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjectTool {
    #[default]
    Select,
    Brush,
    Eraser,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PasserbyTool {
    Pick,
    Brush,
    Protect,
}

/// Decoupled commands emitted by the AI Remove panel or canvas interaction back to `Desktop`.
pub enum PanelEvent {
    Submit(SubmitSpec),
    CancelTask,
    RecheckModels,
    RequestAnalysis,
    RequestClose,
    Apply,
    Compare,
    Reprocess,
    ClearSelection,
    ClearPasserbyBrush,
    UndoMask,
    RedoMask,
}

pub struct SubmitSpec {
    pub request: AiRemoveRequest,
    pub busy_label: &'static str,
    pub history_label: Option<&'static str>,
    pub auto_erase_after: bool,
    pub clears_object_prompts: bool,
    pub marks_passerby_applied: bool,
    pub is_passerby_detect: bool,
    pub record_in_mask_edits: bool,
    pub is_redo: bool,
    pub clears_target_mask: Option<MaskTarget>,
}

impl SubmitSpec {
    pub fn new(request: AiRemoveRequest, busy_label: &'static str) -> Self {
        Self {
            request,
            busy_label,
            history_label: None,
            auto_erase_after: false,
            clears_object_prompts: false,
            marks_passerby_applied: false,
            is_passerby_detect: false,
            record_in_mask_edits: true,
            is_redo: false,
            clears_target_mask: None,
        }
    }

    pub fn is_heavy(&self) -> bool {
        self.auto_erase_after
            || matches!(
                self.request,
                AiRemoveRequest::DetectPassersby { .. }
                    | AiRemoveRequest::SegmentObject { .. }
                    | AiRemoveRequest::EraseObject { .. }
                    | AiRemoveRequest::ErasePassersby { .. }
            )
    }
}

pub struct DeliveryEffect {
    pub error: Option<String>,
    pub commit_repair: Option<(serde_json::Value, &'static str)>,
    pub follow_up: Option<SubmitSpec>,
}

struct PendingTask {
    mask_edit: Option<AiRemoveRequest>,
    record_in_mask_edits: bool,
    is_redo: bool,
    is_heavy: bool,
    has_inflight_preview: bool,
    clears_target_mask: Option<MaskTarget>,
    seq: u64,
    label: &'static str,
    history_label: Option<&'static str>,
    cancel: CancellationToken,
    auto_erase_after: bool,
    clears_object_prompts: bool,
    marks_passerby_applied: bool,
    is_passerby_detect: bool,
}

pub struct AiRemove {
    pub mode: SubMode,
    pub object_tool: ObjectTool,
    pub object_additive_select: bool,
    pub engine: AiRemoveEngine,
    pub auto_erase_after_stroke: bool,
    pub show_overlay: bool,

    pub brush_size: f32,
    pub dilate_px: f32,
    pub feather_px: f32,

    pub passerby_dilate_px: f32,
    pub passerby_feather_px: f32,
    pub passerby_edit_mask: bool,
    pub passerby_brush_add: bool,

    pub erase_back: bool,
    pub erase_back_size: f32,
    pub erase_back_feather: f32,
    pub erase_back_opacity: f32,

    pub protect_enabled: bool,
    pub protect_scope: SubjectProtectMode,
    pub protect_outer_edge: bool,
    pub protect_open: bool,

    pub analysis_ready: bool,
    pub analysis_pending: bool,

    pub points: Vec<Sam2Point>,
    pub box_norm: Option<[f32; 4]>,
    pub object_iou: Option<f32>,
    pub has_mask: bool,

    pub candidates: Vec<ScoredPerson>,
    passerby_hits: Option<pm_sdk::PasserbyHitMap>,
    pub selected_ids: Vec<usize>,
    pub passerby_scanned: bool,
    pub passerby_applied: bool,
    pub depth_used: Option<bool>,
    pub overlay: Option<egui::TextureHandle>,

    pub repair_count: usize,
    pub ai_patch_count: usize,
    pub has_recent_ai_patch: bool,
    pub object_has_brush_edits: bool,
    pub object_multi_part: bool,
    pub passerby_has_brush_edits: bool,

    // The SDK consumes its mask on success. Keep current selection edits (for Undo/Redo)
    // and the latest committed selection edits (for Reprocess).
    mask_edits: Vec<AiRemoveRequest>,
    mask_redo: Vec<AiRemoveRequest>,
    last_mask: Vec<AiRemoveRequest>,
    replay: Vec<AiRemoveRequest>,
    replay_index: Option<usize>,
    replay_is_undo: bool,
    queued_specs: VecDeque<SubmitSpec>,
    inflight_previews: VecDeque<LiveStroke>,

    pub status_note: String,

    next_seq: u64,
    pending: Option<PendingTask>,
    preview_debounce_at: Option<Instant>,
    availability: Option<AiRemoveAvailability>,
    availability_rx: Option<mpsc::Receiver<AiRemoveAvailability>>,
    gesture: interaction::GestureState,
    editing_text: bool,
}

impl Default for AiRemove {
    fn default() -> Self {
        Self {
            mode: SubMode::Object,
            object_tool: ObjectTool::Select,
            object_additive_select: false,
            engine: AiRemoveEngine::Deep,
            auto_erase_after_stroke: false,
            show_overlay: true,
            brush_size: 36.0,
            dilate_px: 12.0,
            feather_px: 8.0,
            passerby_dilate_px: 14.0,
            passerby_feather_px: 8.0,
            // Default to Add Brush in Passerby mode so users can paint immediately even before scanning.
            passerby_edit_mask: true,
            passerby_brush_add: true,
            erase_back: false,
            erase_back_size: 40.0,
            erase_back_feather: 65.0,
            erase_back_opacity: 85.0,
            protect_enabled: false,
            protect_scope: SubjectProtectMode::Subject,
            protect_outer_edge: true,
            protect_open: false,
            analysis_ready: false,
            analysis_pending: false,
            points: Vec::new(),
            box_norm: None,
            object_iou: None,
            has_mask: false,
            candidates: Vec::new(),
            passerby_hits: None,
            selected_ids: Vec::new(),
            passerby_scanned: false,
            passerby_applied: false,
            depth_used: None,
            overlay: None,
            repair_count: 0,
            ai_patch_count: 0,
            has_recent_ai_patch: false,
            object_has_brush_edits: false,
            object_multi_part: false,
            passerby_has_brush_edits: false,
            mask_edits: Vec::new(),
            mask_redo: Vec::new(),
            last_mask: Vec::new(),
            replay: Vec::new(),
            replay_index: None,
            replay_is_undo: false,
            queued_specs: VecDeque::new(),
            inflight_previews: VecDeque::new(),
            status_note: String::new(),
            next_seq: 1,
            pending: None,
            preview_debounce_at: None,
            availability: None,
            availability_rx: None,
            gesture: interaction::GestureState::default(),
            editing_text: false,
        }
    }
}

impl AiRemove {
    pub fn is_busy(&self) -> bool {
        self.pending.is_some() || self.replay_index.is_some() || !self.queued_specs.is_empty()
    }

    /// True only while a blocking ONNX inference or full selection replay is running.
    /// Lightweight manual brush strokes stay non-blocking so users can paint continuously.
    pub fn is_heavy_busy(&self) -> bool {
        self.pending.as_ref().is_some_and(|t| t.is_heavy)
            || (self.replay_index.is_some() && !self.replay_is_undo)
            || self.queued_specs.iter().any(SubmitSpec::is_heavy)
    }

    pub fn task_running(&self) -> bool {
        self.pending.is_some()
    }

    pub fn busy_label(&self) -> Option<&'static str> {
        self.pending
            .as_ref()
            .map(|p| p.label)
            .or_else(|| self.queued_specs.front().map(|s| s.busy_label))
            .or_else(|| {
                self.replay_index.map(|_| {
                    if self.replay_is_undo {
                        "更新选区…"
                    } else {
                        "恢复选区…"
                    }
                })
            })
    }

    pub fn availability(&self) -> Option<&AiRemoveAvailability> {
        self.availability.as_ref()
    }

    pub fn passerby_tool(&self) -> PasserbyTool {
        if !self.passerby_edit_mask && !self.candidates.is_empty() {
            PasserbyTool::Pick
        } else if self.passerby_brush_add {
            PasserbyTool::Brush
        } else {
            PasserbyTool::Protect
        }
    }

    pub fn set_passerby_tool(&mut self, tool: PasserbyTool) {
        self.erase_back = false;
        match tool {
            PasserbyTool::Pick => {
                if !self.candidates.is_empty() {
                    self.passerby_edit_mask = false;
                }
            }
            PasserbyTool::Brush => {
                self.passerby_edit_mask = true;
                self.passerby_brush_add = true;
            }
            PasserbyTool::Protect => {
                self.passerby_edit_mask = true;
                self.passerby_brush_add = false;
            }
        }
    }

    pub fn effective_protect_mode(&self) -> SubjectProtectMode {
        if self.protect_enabled && self.analysis_ready {
            self.protect_scope
        } else {
            SubjectProtectMode::None
        }
    }

    pub fn on_enter(&mut self, worker: &Worker, photo: &PhotoEntry) {
        self.cancel_active_silent();
        self.erase_back = false;
        self.passerby_applied = false;
        self.status_note.clear();
        if self.mode == SubMode::Passerby && self.candidates.is_empty() {
            self.passerby_edit_mask = true;
            self.passerby_brush_add = true;
        }
        self.sync_photo(photo);
        if self.availability.is_none() && self.availability_rx.is_none() {
            self.recheck_models(worker);
        }
    }

    pub fn recheck_models(&mut self, worker: &Worker) {
        let (tx, rx) = mpsc::channel();
        if worker.submit(Command::CheckAiRemove(tx)).is_ok() {
            self.availability_rx = Some(rx);
        }
    }

    pub fn poll_availability(&mut self) {
        let Some(rx) = &self.availability_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(avail) => {
                self.availability_rx = None;
                if !avail.deep_ready() {
                    self.engine = AiRemoveEngine::Fast;
                }
                if !avail.sam2_ready() && self.object_tool == ObjectTool::Select {
                    self.object_tool = ObjectTool::Brush;
                }
                if !avail.passerby_ready() && self.candidates.is_empty() {
                    self.passerby_edit_mask = true;
                    self.passerby_brush_add = true;
                }
                self.availability = Some(avail);
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.availability_rx = None;
            }
        }
    }

    pub fn sync_photo(&mut self, photo: &PhotoEntry) {
        if let Ok((total, ai)) = tools::repair_counts(&photo.tool_state[tools::REPAIR_KEY]) {
            self.repair_count = total;
            self.ai_patch_count = ai;
            self.has_recent_ai_patch = ai > 0;
            if ai == 0 {
                self.erase_back = false;
                self.passerby_applied = false;
            }
        }
    }

    pub fn reset_photo(&mut self) {
        self.cancel_active_silent();
        let avail = self.availability.clone();
        let rx = self.availability_rx.take();
        *self = Self {
            availability: avail,
            availability_rx: rx,
            ..Self::default()
        };
    }

    pub fn cancel_gesture(&mut self) {
        self.gesture.cancel();
    }

    pub fn enqueue_spec(&mut self, spec: SubmitSpec) {
        // Coalesce queued PreviewMask updates so slider drags never build up a backlog.
        if matches!(spec.request, AiRemoveRequest::PreviewMask { .. }) {
            self.queued_specs
                .retain(|s| !matches!(s.request, AiRemoveRequest::PreviewMask { .. }));
        }
        self.queued_specs.push_back(spec);
    }

    pub fn next_queued_spec(&mut self) -> Option<SubmitSpec> {
        if self.pending.is_some() || self.replay_index.is_some() {
            return None;
        }
        self.queued_specs.pop_front()
    }

    pub fn push_inflight_preview(&mut self, preview: LiveStroke) {
        self.inflight_previews.push_back(preview);
    }

    pub fn cancel_active(&mut self) -> bool {
        if self.replay_index.is_some() {
            if self.replay_is_undo {
                self.replay.clear();
                self.replay_index = None;
                self.replay_is_undo = false;
            } else {
                self.pause_replay();
                return true;
            }
        }
        let reset_worker = self
            .pending
            .as_ref()
            .is_some_and(|task| task.history_label.is_some() || task.mask_edit.is_some());
        self.cancel_active_silent();
        if reset_worker {
            // Cancellation can race with a worker consuming or changing the mask.
            let mut edits = std::mem::take(&mut self.mask_edits);
            if !edits.is_empty() {
                if let Some(preview) = self.build_preview_spec() {
                    edits.push(preview.request);
                }
                self.restore_mask(edits);
            } else {
                self.discard_selection();
            }
        }
        self.status_note = "已取消当前操作".into();
        reset_worker
    }

    pub fn replay_paused(&self) -> bool {
        !self.replay.is_empty() && self.replay_index.is_none() && !self.replay_is_undo
    }

    pub fn resume_replay(&mut self) {
        self.replay_is_undo = false;
        self.replay_index = Some(0);
        self.status_note.clear();
    }

    fn pause_replay(&mut self) {
        let edits = std::mem::take(&mut self.replay);
        self.cancel_active_silent();
        self.discard_selection();
        self.replay = edits;
        self.replay_is_undo = false;
        self.status_note = "选区恢复已暂停，可重新恢复或放弃选区。".into();
    }

    pub fn cancel_active_silent(&mut self) {
        self.replay.clear();
        self.replay_index = None;
        self.replay_is_undo = false;
        self.queued_specs.clear();
        self.inflight_previews.clear();
        self.cancel_gesture();
        self.preview_debounce_at = None;
        if let Some(task) = self.pending.take() {
            task.cancel.cancel();
        }
    }

    pub fn begin_task(&mut self, spec: &SubmitSpec) -> (u64, CancellationToken) {
        if let Some(prev) = self.pending.take() {
            prev.cancel.cancel();
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let cancel = CancellationToken::default();
        let mask_edit = match &spec.request {
            AiRemoveRequest::BrushMaskStroke { .. }
            | AiRemoveRequest::SegmentObject { .. }
            | AiRemoveRequest::InvertMask { .. }
            | AiRemoveRequest::DetectPassersby { .. } => Some(spec.request.clone()),
            _ => None,
        };
        let has_inflight_preview = matches!(spec.request, AiRemoveRequest::BrushMaskStroke { .. })
            && !self.inflight_previews.is_empty();
        self.pending = Some(PendingTask {
            mask_edit,
            record_in_mask_edits: spec.record_in_mask_edits,
            is_redo: spec.is_redo,
            is_heavy: spec.is_heavy(),
            has_inflight_preview,
            clears_target_mask: spec.clears_target_mask,
            seq,
            label: spec.busy_label,
            history_label: spec.history_label,
            cancel: cancel.clone(),
            auto_erase_after: spec.auto_erase_after,
            clears_object_prompts: spec.clears_object_prompts,
            marks_passerby_applied: spec.marks_passerby_applied,
            is_passerby_detect: spec.is_passerby_detect,
        });
        (seq, cancel)
    }

    pub fn schedule_preview_debounce(&mut self) {
        self.preview_debounce_at =
            Some(Instant::now() + Duration::from_millis(PREVIEW_DEBOUNCE_MS));
    }

    pub fn take_debounced_preview(&mut self) -> Option<SubmitSpec> {
        let at = self.preview_debounce_at?;
        if Instant::now() < at || self.is_busy() || self.gesture.active() {
            return None;
        }
        self.preview_debounce_at = None;
        self.build_preview_spec()
    }

    pub fn next_repaint_delay(&self) -> Option<Duration> {
        self.preview_debounce_at
            .map(|at| at.saturating_duration_since(Instant::now()))
    }

    pub fn build_preview_spec(&self) -> Option<SubmitSpec> {
        match self.mode {
            SubMode::Object => {
                if !self.has_mask {
                    return None;
                }
                Some(SubmitSpec::new(
                    AiRemoveRequest::PreviewMask {
                        target: MaskTarget::Object,
                        dilate_px: self.dilate_px.round() as u32,
                        candidate_ids: Vec::new(),
                        subject_protect: self.effective_protect_mode(),
                        outer_edge_optimize: self.protect_outer_edge,
                    },
                    "更新选区预览…",
                ))
            }
            SubMode::Passerby => {
                if (!self.passerby_scanned && !self.has_mask && !self.passerby_has_brush_edits)
                    || self.passerby_applied
                {
                    return None;
                }
                Some(SubmitSpec::new(
                    AiRemoveRequest::PreviewMask {
                        target: MaskTarget::Passerby,
                        dilate_px: self.passerby_dilate_px.round() as u32,
                        candidate_ids: self.selected_ids.clone(),
                        subject_protect: SubjectProtectMode::None,
                        outer_edge_optimize: true,
                    },
                    "更新路人选区…",
                ))
            }
        }
    }

    pub fn build_erase_object_spec(&self) -> SubmitSpec {
        let mut spec = SubmitSpec::new(
            AiRemoveRequest::EraseObject {
                engine: self.engine,
                dilate_px: self.dilate_px.round() as u32,
                feather_px: Some(self.feather_px.round() as u32),
                subject_protect: self.effective_protect_mode(),
                outer_edge_optimize: self.protect_outer_edge,
            },
            match self.engine {
                AiRemoveEngine::Deep => "AI 深度消除中…",
                AiRemoveEngine::Fast => "快速消除中…",
            },
        );
        spec.history_label = Some("AI 去杂物");
        spec.clears_object_prompts = true;
        spec
    }

    pub fn build_erase_passersby_spec(&self) -> SubmitSpec {
        let mut spec = SubmitSpec::new(
            AiRemoveRequest::ErasePassersby {
                candidate_ids: self.selected_ids.clone(),
                dilate_px: self.passerby_dilate_px.round() as u32,
                feather_px: Some(self.passerby_feather_px.round() as u32),
            },
            "AI 祛路人中…",
        );
        spec.history_label = Some("AI 祛路人");
        spec.marks_passerby_applied = true;
        spec
    }

    pub fn build_detect_passersby_spec(&self) -> SubmitSpec {
        let mut spec = SubmitSpec::new(
            AiRemoveRequest::DetectPassersby {
                dilate_px: self.passerby_dilate_px.round() as u32,
            },
            "识别画面人物与路人…",
        );
        spec.is_passerby_detect = true;
        spec
    }

    pub fn gesture_active(&self) -> bool {
        self.gesture.active()
    }

    fn has_pending_add_stroke(&self) -> bool {
        let pending_add = self.pending.as_ref().is_some_and(|t| {
            matches!(
                t.mask_edit,
                Some(AiRemoveRequest::BrushMaskStroke { add: true, .. })
            )
        });
        let queued_add = self.queued_specs.iter().any(|s| {
            matches!(
                s.request,
                AiRemoveRequest::BrushMaskStroke { add: true, .. }
            )
        });
        pending_add || queued_add
    }

    pub fn has_selection(&self) -> bool {
        self.replay_paused()
            || self.has_mask
            || self.has_pending_add_stroke()
            || !self.points.is_empty()
            || self.box_norm.is_some()
            || self.passerby_has_brush_edits
            || (!self.passerby_applied && !self.selected_ids.is_empty())
    }

    pub fn can_undo_mask(&self) -> bool {
        !self.is_busy()
            && !self.replay_paused()
            && self
                .mask_edits
                .last()
                .is_some_and(|e| !matches!(e, AiRemoveRequest::DetectPassersby { .. }))
    }

    pub fn can_redo_mask(&self) -> bool {
        !self.is_busy() && !self.replay_paused() && !self.mask_redo.is_empty()
    }

    pub fn cancel_lightweight_pending(&mut self) {
        if self.pending.as_ref().is_some_and(|t| !t.is_heavy) {
            if let Some(prev) = self.pending.take() {
                prev.cancel.cancel();
            }
        }
        self.queued_specs.clear();
        self.inflight_previews.clear();
    }

    /// Undo the most recent mask stroke / SAM 2 step / invert without re-running Passerby detection.
    pub fn undo_mask_edit(&mut self) -> Option<SubmitSpec> {
        if !self.can_undo_mask() {
            return None;
        }
        let popped = self.mask_edits.pop()?;
        self.mask_redo.push(popped);
        self.queued_specs.clear();
        self.inflight_previews.clear();
        self.preview_debounce_at = None;
        self.sync_mask_edit_flags();

        let target = match self.mode {
            SubMode::Object => MaskTarget::Object,
            SubMode::Passerby => MaskTarget::Passerby,
        };
        let mut steps = vec![AiRemoveRequest::ClearMask { target }];
        match self.mode {
            SubMode::Object => {
                for edit in &self.mask_edits {
                    steps.push(self.refresh_mask_request(edit.clone()));
                }
            }
            SubMode::Passerby => {
                let mut replayed_any = false;
                for edit in &self.mask_edits {
                    if !matches!(edit, AiRemoveRequest::DetectPassersby { .. }) {
                        steps.push(self.refresh_mask_request(edit.clone()));
                        replayed_any = true;
                    }
                }
                if !replayed_any && self.passerby_scanned {
                    steps.push(AiRemoveRequest::PreviewMask {
                        target: MaskTarget::Passerby,
                        dilate_px: self.passerby_dilate_px.round() as u32,
                        candidate_ids: self.selected_ids.clone(),
                        subject_protect: SubjectProtectMode::None,
                        outer_edge_optimize: true,
                    });
                }
            }
        }

        if steps.len() == 1 {
            // Only ClearMask is needed (mask is now empty).
            self.has_mask = false;
            self.overlay = None;
            self.status_note = "已撤销上一笔选区".into();
            let mut spec = SubmitSpec::new(steps.pop().unwrap(), "撤销选区…");
            spec.record_in_mask_edits = false;
            spec.clears_target_mask = Some(target);
            return Some(spec);
        }

        self.replay = steps;
        self.replay_is_undo = true;
        self.replay_index = Some(0);
        self.status_note = "已撤销上一笔选区".into();
        self.next_mask_edit()
    }

    /// Redo the most recently undone mask edit as a single incremental step.
    pub fn redo_mask_edit(&mut self) -> Option<SubmitSpec> {
        if !self.can_redo_mask() {
            return None;
        }
        let next = self.mask_redo.pop()?;
        let req = self.refresh_mask_request(next);
        let mut spec = SubmitSpec::new(req, "重做选区…");
        spec.record_in_mask_edits = true;
        spec.is_redo = true;
        self.status_note = "已重做选区操作".into();
        Some(spec)
    }

    /// Context-free mask undo entry point for `Desktop::history` (`Ctrl+Z` / top bar).
    #[allow(dead_code)]
    pub fn queue_mask_undo(&mut self) -> bool {
        let Some(spec) = self.undo_mask_edit() else {
            return false;
        };
        if self.replay_index.is_none() {
            self.enqueue_spec(spec);
        }
        true
    }

    /// Context-free mask redo entry point for `Desktop::history` (`Ctrl+Shift+Z` / `Ctrl+Y`).
    #[allow(dead_code)]
    pub fn queue_mask_redo(&mut self) -> bool {
        let Some(spec) = self.redo_mask_edit() else {
            return false;
        };
        self.enqueue_spec(spec);
        true
    }

    /// Immediately clear the active selection for the current sub-mode (1-click, no exit modal).
    pub fn clear_current_selection_spec(&mut self) -> SubmitSpec {
        self.cancel_lightweight_pending();
        self.cancel_gesture();
        self.preview_debounce_at = None;
        self.mask_redo.clear();
        match self.mode {
            SubMode::Object => {
                self.mask_edits.clear();
                self.points.clear();
                self.box_norm = None;
                self.object_iou = None;
                self.has_mask = false;
                self.overlay = None;
                self.sync_mask_edit_flags();
                self.status_note = "已清空当前选区".into();
                let mut spec = SubmitSpec::new(
                    AiRemoveRequest::ClearMask {
                        target: MaskTarget::Object,
                    },
                    "清空选区…",
                );
                spec.record_in_mask_edits = false;
                spec.clears_target_mask = Some(MaskTarget::Object);
                spec
            }
            SubMode::Passerby => {
                self.selected_ids.clear();
                self.mask_edits
                    .retain(|e| matches!(e, AiRemoveRequest::DetectPassersby { .. }));
                self.has_mask = false;
                self.sync_mask_edit_flags();
                self.status_note = "已清空路人选区".into();
                let mut clear_spec = SubmitSpec::new(
                    AiRemoveRequest::ClearMask {
                        target: MaskTarget::Passerby,
                    },
                    "清空路人选区…",
                );
                clear_spec.record_in_mask_edits = false;
                clear_spec.clears_target_mask = Some(MaskTarget::Passerby);
                if self.passerby_scanned {
                    // Re-render green hero protection overlays for scanned candidates.
                    let mut preview = SubmitSpec::new(
                        AiRemoveRequest::PreviewMask {
                            target: MaskTarget::Passerby,
                            dilate_px: self.passerby_dilate_px.round() as u32,
                            candidate_ids: Vec::new(),
                            subject_protect: SubjectProtectMode::None,
                            outer_edge_optimize: true,
                        },
                        "更新路人选区…",
                    );
                    preview.record_in_mask_edits = false;
                    self.enqueue_spec(preview);
                } else {
                    self.overlay = None;
                }
                clear_spec
            }
        }
    }

    /// Clear ONLY manual brush strokes in Passerby mode while preserving scanned candidates & selections.
    pub fn clear_passerby_brush_spec(&mut self) -> SubmitSpec {
        self.cancel_lightweight_pending();
        self.cancel_gesture();
        self.preview_debounce_at = None;
        self.mask_redo.clear();
        self.mask_edits
            .retain(|e| matches!(e, AiRemoveRequest::DetectPassersby { .. }));
        self.sync_mask_edit_flags();
        self.status_note = "已清除手动涂抹，保留智能识别结果".into();
        let mut clear_spec = SubmitSpec::new(
            AiRemoveRequest::ClearMask {
                target: MaskTarget::Passerby,
            },
            "清除手涂选区…",
        );
        clear_spec.record_in_mask_edits = false;
        clear_spec.clears_target_mask = Some(MaskTarget::Passerby);
        if self.passerby_scanned {
            let mut preview = SubmitSpec::new(
                AiRemoveRequest::PreviewMask {
                    target: MaskTarget::Passerby,
                    dilate_px: self.passerby_dilate_px.round() as u32,
                    candidate_ids: self.selected_ids.clone(),
                    subject_protect: SubjectProtectMode::None,
                    outer_edge_optimize: true,
                },
                "更新路人选区…",
            );
            preview.record_in_mask_edits = false;
            self.enqueue_spec(preview);
        } else {
            self.has_mask = false;
            self.overlay = None;
        }
        clear_spec
    }

    fn refresh_mask_request(&self, req: AiRemoveRequest) -> AiRemoveRequest {
        match req {
            AiRemoveRequest::BrushMaskStroke {
                target,
                points,
                radius,
                add,
                ..
            } => AiRemoveRequest::BrushMaskStroke {
                target,
                points,
                radius,
                add,
                dilate_px: match target {
                    MaskTarget::Object => self.dilate_px.round() as u32,
                    MaskTarget::Passerby => self.passerby_dilate_px.round() as u32,
                },
                candidate_ids: self.selected_ids.clone(),
                subject_protect: self.effective_protect_mode(),
                outer_edge_optimize: self.protect_outer_edge,
            },
            AiRemoveRequest::InvertMask { target, .. } => AiRemoveRequest::InvertMask {
                target,
                dilate_px: match target {
                    MaskTarget::Object => self.dilate_px.round() as u32,
                    MaskTarget::Passerby => self.passerby_dilate_px.round() as u32,
                },
                candidate_ids: self.selected_ids.clone(),
                subject_protect: self.effective_protect_mode(),
                outer_edge_optimize: self.protect_outer_edge,
            },
            AiRemoveRequest::SegmentObject {
                points,
                box_norm,
                additive,
                ..
            } => AiRemoveRequest::SegmentObject {
                points,
                box_norm,
                dilate_px: self.dilate_px.round() as u32,
                subject_protect: self.effective_protect_mode(),
                outer_edge_optimize: self.protect_outer_edge,
                additive,
            },
            other => other,
        }
    }

    fn sync_mask_edit_flags(&mut self) {
        self.object_has_brush_edits = self.mask_edits.iter().any(|e| {
            matches!(
                e,
                AiRemoveRequest::BrushMaskStroke {
                    target: MaskTarget::Object,
                    ..
                } | AiRemoveRequest::InvertMask {
                    target: MaskTarget::Object,
                    ..
                }
            )
        });
        self.passerby_has_brush_edits = self.mask_edits.iter().any(|e| {
            matches!(
                e,
                AiRemoveRequest::BrushMaskStroke {
                    target: MaskTarget::Passerby,
                    ..
                } | AiRemoveRequest::InvertMask {
                    target: MaskTarget::Passerby,
                    ..
                }
            )
        });
        self.object_multi_part = self.object_has_brush_edits
            || self.mask_edits.iter().any(|e| {
                matches!(
                    e,
                    AiRemoveRequest::SegmentObject { additive: true, .. }
                )
            });
        if let Some(AiRemoveRequest::SegmentObject {
            points, box_norm, ..
        }) = self
            .mask_edits
            .iter()
            .rev()
            .find(|e| matches!(e, AiRemoveRequest::SegmentObject { .. }))
        {
            self.points = points.clone();
            self.box_norm = *box_norm;
        } else {
            self.points.clear();
            self.box_norm = None;
            self.object_iou = None;
        }
    }

    pub fn can_reprocess(&self) -> bool {
        !self.last_mask.is_empty()
            && self.has_recent_ai_patch
            && !self.has_selection()
            && !self.is_busy()
    }

    pub fn take_last_mask(&mut self) -> Vec<AiRemoveRequest> {
        std::mem::take(&mut self.last_mask)
    }

    pub fn restore_mask(&mut self, edits: Vec<AiRemoveRequest>) {
        self.clear_selection();
        self.erase_back = false;
        self.mode = if matches!(
            edits.first(),
            Some(
                AiRemoveRequest::DetectPassersby { .. }
                    | AiRemoveRequest::BrushMaskStroke {
                        target: MaskTarget::Passerby,
                        ..
                    }
                    | AiRemoveRequest::InvertMask {
                        target: MaskTarget::Passerby,
                        ..
                    }
                    | AiRemoveRequest::PreviewMask {
                        target: MaskTarget::Passerby,
                        ..
                    }
            )
        ) {
            SubMode::Passerby
        } else {
            SubMode::Object
        };
        self.replay = edits;
        self.resume_replay();
    }

    pub fn next_mask_edit(&mut self) -> Option<SubmitSpec> {
        if self.pending.is_some() {
            return None;
        }
        let index = self.replay_index?;
        let request = self.replay.get(index)?.clone();
        match &request {
            AiRemoveRequest::SegmentObject {
                points, box_norm, ..
            } => {
                self.points.clone_from(points);
                self.box_norm = *box_norm;
            }
            AiRemoveRequest::PreviewMask {
                target: MaskTarget::Passerby,
                candidate_ids,
                ..
            } => self.selected_ids.clone_from(candidate_ids),
            _ => (),
        }
        let label = if self.replay_is_undo {
            "更新选区…"
        } else {
            "恢复选区…"
        };
        let mut spec = SubmitSpec::new(request, label);
        spec.is_passerby_detect = matches!(spec.request, AiRemoveRequest::DetectPassersby { .. });
        spec.record_in_mask_edits = !self.replay_is_undo;
        Some(spec)
    }

    pub fn can_erase(&self) -> bool {
        (self.has_mask || self.has_pending_add_stroke())
            && !self.is_heavy_busy()
            && match self.mode {
                SubMode::Object => {
                    self.engine == AiRemoveEngine::Fast
                        || self.availability().is_none_or(|a| a.deep_ready())
                }
                // Erasing a passerby mask (auto or manually brushed) only requires LaMa.
                SubMode::Passerby => self.availability().is_none_or(|a| a.deep_ready()),
            }
    }

    pub fn erase_label(&self) -> &'static str {
        if self.replay_paused() {
            return "恢复选区";
        }
        match self.mode {
            SubMode::Object => "开始消除",
            SubMode::Passerby => "开始祛除",
        }
    }

    pub fn erase_selection(&mut self) -> Option<SubmitSpec> {
        if !self.can_erase() || self.gesture.active() {
            return None;
        }
        self.erase_back = false;
        self.preview_debounce_at = None;
        Some(match self.mode {
            SubMode::Object => self.build_erase_object_spec(),
            SubMode::Passerby => self.build_erase_passersby_spec(),
        })
    }

    pub fn clear_selection(&mut self) {
        self.last_mask.clear();
        self.discard_selection();
    }

    pub fn discard_selection(&mut self) {
        self.mask_edits.clear();
        self.mask_redo.clear();
        self.replay.clear();
        self.replay_index = None;
        self.replay_is_undo = false;
        self.queued_specs.clear();
        self.inflight_previews.clear();
        self.cancel_gesture();
        self.preview_debounce_at = None;
        self.points.clear();
        self.box_norm = None;
        self.object_iou = None;
        self.has_mask = false;
        self.overlay = None;
        // Keep Add Brush armed when candidates are cleared so manual Passerby painting stays ready.
        self.passerby_edit_mask = true;
        self.passerby_brush_add = true;
        self.candidates.clear();
        self.passerby_hits = None;
        self.selected_ids.clear();
        self.passerby_scanned = false;
        self.passerby_applied = false;
        self.depth_used = None;
        self.object_has_brush_edits = false;
        self.object_multi_part = false;
        self.passerby_has_brush_edits = false;
        self.status_note.clear();
    }

    pub fn apply_delivery(
        &mut self,
        ctx: &egui::Context,
        seq: u64,
        result: Result<AiRemoveDelivery>,
    ) -> DeliveryEffect {
        if !self.pending.as_ref().is_some_and(|t| t.seq == seq) {
            return DeliveryEffect {
                error: None,
                commit_repair: None,
                follow_up: None,
            };
        }
        let task = self.pending.take().unwrap();
        if task.has_inflight_preview {
            self.inflight_previews.pop_front();
        }
        match result {
            Ok(delivery) => {
                if let Some(index) = &mut self.replay_index {
                    *index += 1;
                    if *index >= self.replay.len() {
                        let was_undo = self.replay_is_undo;
                        self.replay_index = None;
                        self.replay.clear();
                        self.replay_is_undo = false;
                        if !was_undo {
                            self.status_note = "选区已恢复，可继续调整。".into();
                        }
                    }
                }
                if task.record_in_mask_edits {
                    if let Some(edit) = task.mask_edit {
                        if matches!(
                            edit,
                            AiRemoveRequest::DetectPassersby { .. }
                                | AiRemoveRequest::SegmentObject {
                                    additive: false,
                                    ..
                                }
                        ) {
                            self.mask_edits.clear();
                        }
                        self.mask_edits.push(edit);
                        if !task.is_redo {
                            self.mask_redo.clear();
                        }
                        self.sync_mask_edit_flags();
                    }
                }
                if task.clears_object_prompts || task.marks_passerby_applied {
                    if !delivery.repair_changed || delivery.updated_tool_state.is_none() {
                        self.status_note = "未生成有效消除结果，请检查选区。".into();
                        return DeliveryEffect {
                            error: Some(self.status_note.clone()),
                            commit_repair: None,
                            follow_up: None,
                        };
                    }
                    let mut edits = std::mem::take(&mut self.mask_edits);
                    if let Some(preview) = self.build_preview_spec() {
                        edits.push(preview.request);
                    }
                    self.clear_selection();
                    self.last_mask = edits;
                }
                if let Some(img) = delivery.overlay {
                    self.overlay = Some(ctx.load_texture(
                        "ai-remove-overlay",
                        img,
                        egui::TextureOptions::LINEAR,
                    ));
                } else if !delivery.repair_changed
                    || task.clears_object_prompts
                    || task.marks_passerby_applied
                {
                    // Avoid blanking an existing scanned overlay on intermediate ClearMask when a PreviewMask is queued right behind it.
                    let preview_follows = task.clears_target_mask == Some(MaskTarget::Passerby)
                        && self.passerby_scanned
                        && (self.replay_index.is_some() || !self.queued_specs.is_empty());
                    if !preview_follows {
                        self.overlay = None;
                    }
                }
                if let Some(iou) = delivery.object_iou {
                    self.object_iou = Some(iou);
                }
                if task.clears_object_prompts {
                    self.status_note = "已完成物体消除，可开启「擦回原图」精修边缘".into();
                } else if task.is_passerby_detect {
                    let candidates = delivery.candidates.unwrap_or_default();
                    self.selected_ids = candidates
                        .iter()
                        .filter(|p| p.is_passerby)
                        .map(|p| p.id)
                        .collect();
                    self.depth_used = delivery.depth_used;
                    self.passerby_scanned = true;
                    self.passerby_applied = false;
                    // If auto-detection missed blurred passersby (0 selected), automatically arm Add Brush!
                    if self.selected_ids.is_empty() {
                        self.passerby_edit_mask = true;
                        self.passerby_brush_add = true;
                    } else {
                        self.passerby_edit_mask = false;
                    }
                    self.status_note = if candidates.is_empty() {
                        tr("未检测到人物，已开启「添加画笔」可直接涂抹漏检路人").into()
                    } else if self.selected_ids.is_empty() {
                        if is_en() {
                            format!(
                                "Found {} subject(s) (0 passersby); Add Brush ready for blurred passersby",
                                candidates.len()
                            )
                        } else {
                            format!(
                                "识别到 {} 位主角（0 位路人），已开启「添加画笔」可涂抹虚化路人",
                                candidates.len()
                            )
                        }
                    } else if is_en() {
                        format!(
                            "Found {} people, {} passerby(s) selected; use Add Brush to refine",
                            candidates.len(),
                            self.selected_ids.len()
                        )
                    } else {
                        format!(
                            "识别到 {} 位人物，默认选中 {} 位路人；可用「添加画笔」补充漏选区域",
                            candidates.len(),
                            self.selected_ids.len()
                        )
                    };
                    self.candidates = candidates;
                    self.passerby_hits = delivery.passerby_hits;
                    self.has_mask = delivery.has_mask;
                } else if task.marks_passerby_applied {
                    self.passerby_applied = true;
                    self.status_note =
                        "已完成祛路人，可继续用「添加画笔」补消或开启「擦回原图」精修".into();
                } else if !delivery.repair_changed {
                    self.has_mask = delivery.has_mask;
                    if self.mode == SubMode::Passerby
                        && (self.has_mask || self.passerby_has_brush_edits)
                    {
                        self.passerby_applied = false;
                    }
                    if !self.has_selection()
                        && !self.passerby_scanned
                        && self.replay.is_empty()
                        && self.queued_specs.is_empty()
                    {
                        self.mask_edits.clear();
                        self.sync_mask_edit_flags();
                    }
                }

                let mut commit_repair = None;
                if delivery.repair_changed {
                    if !task.clears_object_prompts && !task.marks_passerby_applied {
                        self.last_mask.clear();
                    }
                    self.repair_count = delivery.repair_count;
                    self.ai_patch_count = delivery.ai_patch_count;
                    self.has_recent_ai_patch = delivery.has_recent_ai_patch;
                    if self.ai_patch_count == 0 {
                        self.erase_back = false;
                        self.passerby_applied = false;
                        self.status_note.clear();
                    }
                    if let Some(state) = delivery.updated_tool_state {
                        commit_repair = Some((state, task.history_label.unwrap_or("AI 消除")));
                    }
                }

                let follow_up = if task.auto_erase_after && self.has_mask {
                    Some(self.build_erase_object_spec())
                } else {
                    None
                };

                if self.queued_specs.is_empty() && self.pending.is_none() {
                    self.inflight_previews.clear();
                }

                DeliveryEffect {
                    error: None,
                    commit_repair,
                    follow_up,
                }
            }
            Err(err) => {
                self.queued_specs.clear();
                self.inflight_previews.clear();
                if self.replay_index.is_some() {
                    if self.replay_is_undo {
                        self.replay.clear();
                        self.replay_index = None;
                        self.replay_is_undo = false;
                    } else {
                        self.pause_replay();
                    }
                } else {
                    self.status_note.clear();
                }
                DeliveryEffect {
                    error: Some(if is_en() {
                        format!("AI Remove failed · {err:#}")
                    } else {
                        format!("AI 消除失败 · {err:#}")
                    }),
                    commit_repair: None,
                    follow_up: None,
                }
            }
        }
    }
}
