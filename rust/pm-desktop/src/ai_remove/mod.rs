//! Native AI Object Removal & One-Click Passerby Removal state, Strategy interactions,
//! direct canvas overlays, and right-hand inspector panel.

mod interaction;
mod overlay;
mod panel;

use crate::{
    models::AiRemoveAvailability,
    render::{AiRemoveDelivery, Command, Worker},
    tools,
};
use anyhow::Result;
use pm_engine::project::{history::HistoryAction, PhotoEntry};
use pm_sdk::{
    AiRemoveEngine, AiRemoveRequest, CancellationToken, MaskTarget, Sam2Point, ScoredPerson,
    SubjectProtectMode,
};
use std::{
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

/// Decoupled commands emitted by the AI Remove panel or canvas interaction back to `Desktop`.
pub enum PanelEvent {
    Submit(SubmitSpec),
    CancelTask,
    RecheckModels,
    RequestAnalysis,
    History(HistoryAction),
    Close(bool),
}

pub struct SubmitSpec {
    pub request: AiRemoveRequest,
    pub busy_label: &'static str,
    pub history_label: Option<&'static str>,
    pub auto_erase_after: bool,
    pub clears_object_prompts: bool,
    pub marks_passerby_applied: bool,
    pub is_passerby_detect: bool,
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
        }
    }
}

pub struct DeliveryEffect {
    pub error: Option<String>,
    pub commit_repair: Option<(serde_json::Value, &'static str)>,
    pub follow_up: Option<SubmitSpec>,
}

struct PendingTask {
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
    pub selected_ids: Vec<usize>,
    pub passerby_scanned: bool,
    pub passerby_applied: bool,
    pub depth_used: Option<bool>,
    pub overlay: Option<egui::TextureHandle>,

    pub repair_count: usize,
    pub ai_patch_count: usize,
    pub has_recent_ai_patch: bool,
    pub can_undo: bool,
    pub can_redo: bool,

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
            engine: AiRemoveEngine::Deep,
            auto_erase_after_stroke: false,
            show_overlay: true,
            brush_size: 36.0,
            dilate_px: 12.0,
            feather_px: 8.0,
            passerby_dilate_px: 14.0,
            passerby_feather_px: 8.0,
            passerby_edit_mask: false,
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
            selected_ids: Vec::new(),
            passerby_scanned: false,
            passerby_applied: false,
            depth_used: None,
            overlay: None,
            repair_count: 0,
            ai_patch_count: 0,
            has_recent_ai_patch: false,
            can_undo: false,
            can_redo: false,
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
        self.pending.is_some()
    }

    pub fn busy_label(&self) -> Option<&'static str> {
        self.pending.as_ref().map(|p| p.label)
    }

    pub fn availability(&self) -> Option<&AiRemoveAvailability> {
        self.availability.as_ref()
    }

    pub fn effective_protect_mode(&self) -> SubjectProtectMode {
        if self.protect_enabled && self.analysis_ready {
            self.protect_scope
        } else {
            SubjectProtectMode::None
        }
    }

    pub fn on_enter(&mut self, worker: &Worker, photo: &PhotoEntry) {
        self.cancel_gesture();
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
                self.availability = Some(avail);
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.availability_rx = None;
            }
        }
    }

    pub fn sync_photo(&mut self, photo: &PhotoEntry) {
        self.can_undo = photo.history.can_undo();
        self.can_redo = photo.history.can_redo();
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

    pub fn cancel_active(&mut self) {
        self.cancel_gesture();
        self.preview_debounce_at = None;
        if let Some(task) = self.pending.take() {
            task.cancel.cancel();
            self.status_note = "已取消当前操作".into();
        }
    }

    pub fn cancel_active_silent(&mut self) {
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
        self.pending = Some(PendingTask {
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
        self.preview_debounce_at = Some(Instant::now() + Duration::from_millis(PREVIEW_DEBOUNCE_MS));
    }

    pub fn take_debounced_preview(&mut self) -> Option<SubmitSpec> {
        let at = self.preview_debounce_at?;
        if Instant::now() < at || self.is_busy() {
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
                if !self.has_mask && !self.protect_enabled {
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
                if !self.passerby_scanned {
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

    pub fn build_clear_selection_spec(&mut self) -> SubmitSpec {
        self.points.clear();
        self.box_norm = None;
        self.object_iou = None;
        self.has_mask = false;
        self.overlay = None;
        self.passerby_edit_mask = false;
        SubmitSpec::new(AiRemoveRequest::ClearSelection, "清空选区…")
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
        match result {
            Ok(delivery) => {
                if let Some(img) = delivery.overlay {
                    self.overlay = Some(ctx.load_texture(
                        "ai-remove-overlay",
                        img,
                        egui::TextureOptions::LINEAR,
                    ));
                } else if task.clears_object_prompts || task.marks_passerby_applied {
                    self.overlay = None;
                }
                if let Some(iou) = delivery.object_iou {
                    self.object_iou = Some(iou);
                }
                if task.clears_object_prompts {
                    self.points.clear();
                    self.box_norm = None;
                    self.object_iou = None;
                    self.has_mask = false;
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
                    self.passerby_edit_mask = false;
                    self.passerby_applied = false;
                    self.status_note = if candidates.is_empty() {
                        "未检测到人物".into()
                    } else {
                        format!(
                            "识别到 {} 位人物，默认选中 {} 位路人",
                            candidates.len(),
                            self.selected_ids.len()
                        )
                    };
                    self.candidates = candidates;
                    self.has_mask = delivery.has_mask;
                } else if task.marks_passerby_applied {
                    self.passerby_applied = true;
                    self.passerby_edit_mask = false;
                    self.has_mask = false;
                    self.status_note = "已完成祛路人，可开启「擦回原图」精修细节".into();
                } else if !delivery.repair_changed {
                    self.has_mask = delivery.has_mask;
                }

                let mut commit_repair = None;
                if delivery.repair_changed {
                    self.repair_count = delivery.repair_count;
                    self.ai_patch_count = delivery.ai_patch_count;
                    self.has_recent_ai_patch = delivery.has_recent_ai_patch;
                    if self.ai_patch_count == 0 {
                        self.erase_back = false;
                        self.passerby_applied = false;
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

                DeliveryEffect {
                    error: None,
                    commit_repair,
                    follow_up,
                }
            }
            Err(err) => {
                self.status_note.clear();
                DeliveryEffect {
                    error: Some(format!("AI 消除失败 · {err:#}")),
                    commit_repair: None,
                    follow_up: None,
                }
            }
        }
    }
}
