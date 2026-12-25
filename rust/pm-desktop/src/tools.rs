mod canvas;
mod overlay;
mod panel;
mod sdk;

use egui::{self, Vec2};
use pm_engine::project::history::HistoryAction;
use pm_sdk::{
    liquify::{LiquifyBrushMode as Mode, LiquifyDab},
    repair::{CloneBlendMode as Blend, RepairMode, RepairStroke},
};
use std::time::{Duration, Instant};

pub use sdk::{cancel_repair_state, execute, pack_repair_state, repair_counts, restore, REPAIR_KEY};

#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum Tool {
    Liquify,
    Stamp,
    Repair,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum PendingManualExit {
    Apply,
    Cancel,
    SwitchTool(Tool),
}

struct ToolSpec {
    icon: &'static str,
    label: &'static str,
    panel: fn(&mut Tools, &mut egui::Ui, Tool, bool, bool) -> Option<Action>,
    needs_sync: bool,
}

// Keep toolbar order and the exhaustive lookup in a single declaration.
macro_rules! register_tools {
    ($($tool:ident => $spec:expr),+ $(,)?) => {
        pub const ALL: [Self; [$(Self::$tool),+].len()] = [$(Self::$tool),+];

        const fn spec(self) -> &'static ToolSpec {
            match self {
                $(Self::$tool => &$spec),+
            }
        }
    };
}

impl Tool {
    register_tools! {
        Liquify => ToolSpec {
            icon: "droplet",
            label: "液化",
            panel: Tools::liquify_panel,
            needs_sync: true,
        },
        Repair => ToolSpec {
            icon: "eraser",
            label: "修复",
            panel: Tools::repair_panel,
            needs_sync: false,
        },
        Stamp => ToolSpec {
            icon: "stamp",
            label: "图章",
            panel: Tools::repair_panel,
            needs_sync: false,
        },
    }

    pub const fn icon(self) -> &'static str {
        self.spec().icon
    }

    pub const fn label(self) -> &'static str {
        self.spec().label
    }

    pub const fn needs_sync(self) -> bool {
        self.spec().needs_sync
    }
}

#[derive(Debug, serde::Serialize)]
#[serde(
    tag = "action",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum Action {
    Dabs {
        dabs: Vec<LiquifyDab>,
    },
    SetPinEdges {
        pin_edges: bool,
    },
    FreezeFace,
    FreezeOrgans,
    FreezePerson,
    FreezeBackground,
    InvertFreeze,
    ClearFreeze,
    ScaleWarp {
        factor: f32,
    },
    Reset,
    AddStroke {
        stroke: RepairStroke,
    },
    #[serde(rename = "clear")]
    ClearRepair,
}

#[derive(Default, Copy, Clone)]
struct Sample {
    source: Option<Vec2>,
    offset: Option<Vec2>,
}

#[derive(Copy, Clone)]
struct LiquifyModeParams {
    density: f32,
    pressure: f32,
    rate: f32,
}

fn mode_index(mode: Mode) -> usize {
    match mode {
        Mode::Push => 0,
        Mode::PushLeft => 1,
        Mode::Reconstruct => 2,
        Mode::Smooth => 3,
        Mode::Twirl => 4,
        Mode::Pucker => 5,
        Mode::Bloat => 6,
        Mode::Freeze => 7,
        Mode::Thaw => 8,
    }
}

fn default_mode_params(mode: Mode) -> LiquifyModeParams {
    match mode {
        Mode::Push | Mode::PushLeft => LiquifyModeParams {
            density: 25.0,
            pressure: 25.0,
            rate: 80.0,
        },
        Mode::Freeze | Mode::Thaw => LiquifyModeParams {
            density: 50.0,
            pressure: 100.0,
            rate: 80.0,
        },
        Mode::Bloat | Mode::Pucker | Mode::Twirl | Mode::Reconstruct | Mode::Smooth => {
            LiquifyModeParams {
                density: 50.0,
                pressure: 25.0,
                rate: 80.0,
            }
        }
    }
}

pub struct Tools {
    /// The editor owns history and before/after rendering. Read after panel().
    pub history_request: Option<HistoryAction>,
    /// Hide only the manual displacement for this viewport, not the recipe.
    pub comparing: bool,
    /// Same-photo background recognition outlives switching manual tools.
    pub local_masks_pending: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub repair_count: usize,
    editing_text: bool,
    photo: std::path::PathBuf,
    canvas_size: (u32, u32),
    short_edge: u32,
    mask: Option<egui::TextureHandle>,
    mask_dirty: bool,
    liquify: pm_sdk::liquify::LiquifyState,
    show_mask: bool,
    show_mesh: bool,
    mode: Mode,
    mode_params: [LiquifyModeParams; 9],
    size: f32,
    density: f32,
    pressure: f32,
    rate: f32,
    pin_edges: bool,
    repair: RepairMode,
    repair_size: f32,
    hardness: f32,
    opacity: f32,
    blend: Blend,
    stamp: Sample,
    patch: Sample,
    aligned: bool,
    picking: bool,
    guides: bool,
    preview: bool,
    preview_opacity: f32,
    drag: Option<canvas::Drag>,
    alt_resize: Option<(egui::Pos2, f32)>,
    deferred_press: Option<(egui::Pos2, bool)>,
    pending_liquify_dabs: Vec<LiquifyDab>,
    pending_exit: Option<PendingManualExit>,
    pending_since: Option<Instant>,
    pending_label: Option<&'static str>,
    pending_slow: bool,
    pending_allows_liquify_queue: bool,
    message: &'static str,
}

impl Default for Tools {
    fn default() -> Self {
        let mode_params = [
            default_mode_params(Mode::Push),
            default_mode_params(Mode::PushLeft),
            default_mode_params(Mode::Reconstruct),
            default_mode_params(Mode::Smooth),
            default_mode_params(Mode::Twirl),
            default_mode_params(Mode::Pucker),
            default_mode_params(Mode::Bloat),
            default_mode_params(Mode::Freeze),
            default_mode_params(Mode::Thaw),
        ];
        let push = mode_params[0];
        Self {
            history_request: None,
            comparing: false,
            local_masks_pending: false,
            can_undo: false,
            can_redo: false,
            repair_count: 0,
            editing_text: false,
            photo: Default::default(),
            canvas_size: (0, 0),
            short_edge: 0,
            mask: None,
            mask_dirty: false,
            liquify: Default::default(),
            show_mask: true,
            show_mesh: false,
            mode: Mode::Push,
            mode_params,
            size: 200.0,
            density: push.density,
            pressure: push.pressure,
            rate: push.rate,
            pin_edges: true,
            repair: RepairMode::Spot,
            repair_size: 16.0,
            hardness: 65.0,
            opacity: 85.0,
            blend: Blend::Normal,
            stamp: Sample::default(),
            patch: Sample::default(),
            aligned: true,
            picking: false,
            guides: true,
            preview: true,
            preview_opacity: 55.0,
            drag: None,
            alt_resize: None,
            deferred_press: None,
            pending_liquify_dabs: Vec::new(),
            pending_exit: None,
            pending_since: None,
            pending_label: None,
            pending_slow: false,
            pending_allows_liquify_queue: false,
            message: "",
        }
    }
}

impl Tools {
    /// The full edited image size, independent of the current preview or viewport.
    pub fn set_size(&mut self, width: u32, height: u32) {
        self.canvas_size = (width, height);
        self.short_edge = width.min(height);
    }

    pub fn liquify_state(&self) -> &pm_sdk::liquify::LiquifyState {
        &self.liquify
    }

    pub fn liquify_dragging(&self) -> bool {
        self.drag.as_ref().is_some_and(canvas::Drag::is_liquify)
    }

    pub fn liquify_has_active_warp(&self) -> bool {
        self.liquify.is_active()
    }

    pub(super) fn set_liquify_mode(&mut self, next: Mode) {
        if self.mode == next {
            return;
        }
        let cur = mode_index(self.mode);
        self.mode_params[cur] = LiquifyModeParams {
            density: self.density,
            pressure: self.pressure,
            rate: self.rate,
        };
        self.mode = next;
        let saved = self.mode_params[mode_index(next)];
        self.density = saved.density;
        self.pressure = saved.pressure;
        self.rate = saved.rate;
    }

    pub(super) fn liquify_default_density(&self) -> f32 {
        default_mode_params(self.mode).density
    }

    pub(super) fn liquify_default_pressure(&self) -> f32 {
        default_mode_params(self.mode).pressure
    }

    pub(super) fn liquify_max_size(&self) -> f32 {
        (self.short_edge as f32).max(2500.0)
    }

    /// Image-space brush radius (invariant to viewport zoom).
    fn liquify_normalized_radius(&self) -> f32 {
        let min_img = if self.short_edge > 0 {
            self.short_edge as f32
        } else {
            2000.0
        };
        ((self.size * 0.5) / min_img).clamp(0.0005, 0.5)
    }

    /// Image-space repair/stamp radius (invariant to viewport zoom, matching Liquify & Local Masks).
    fn repair_normalized_radius(&self) -> f32 {
        ((self.repair_size * 0.5) / 1000.0).clamp(0.0005, 0.35)
    }

    /// Screen-space cursor radius: scales 1:1 with viewport zoom across Liquify, Repair, and Stamp.
    fn screen_radius(&self, tool: Tool, rect: egui::Rect) -> f32 {
        let min_rect = rect.size().min_elem().max(1.0);
        let norm = match tool {
            Tool::Liquify => self.liquify_normalized_radius(),
            Tool::Stamp | Tool::Repair => self.repair_normalized_radius(),
        };
        (norm * min_rect).max(1.5)
    }

    fn normalized_radius(&self, tool: Tool, _rect: egui::Rect) -> f32 {
        match tool {
            Tool::Liquify => self.liquify_normalized_radius(),
            Tool::Stamp | Tool::Repair => self.repair_normalized_radius(),
        }
    }

    pub fn queue_liquify_dabs(&mut self, dabs: Vec<LiquifyDab>) {
        self.pending_liquify_dabs.extend(dabs);
    }

    pub fn take_queued_liquify_dabs(&mut self) -> Vec<LiquifyDab> {
        std::mem::take(&mut self.pending_liquify_dabs)
    }

    pub fn clear_queued_liquify_dabs(&mut self) {
        self.pending_liquify_dabs.clear();
    }

    pub fn begin_pending(&mut self, action: &Action) {
        self.pending_since = Some(Instant::now());
        self.pending_slow = matches!(
            action,
            Action::FreezeFace
                | Action::FreezeOrgans
                | Action::FreezePerson
                | Action::FreezeBackground
        );
        self.pending_allows_liquify_queue =
            matches!(action, Action::Dabs { .. } | Action::SetPinEdges { .. });
        self.pending_label = match action {
            Action::FreezeFace
            | Action::FreezeOrgans
            | Action::FreezePerson
            | Action::FreezeBackground => Some("正在识别保护区域…"),
            Action::Reset => Some("正在重置液化…"),
            Action::ClearRepair => Some("正在清空记录…"),
            Action::ScaleWarp { .. } => Some("正在调整变形…"),
            _ => None,
        };
    }

    pub fn clear_pending(&mut self) {
        self.pending_since = None;
        self.pending_label = None;
        self.pending_slow = false;
        self.pending_allows_liquify_queue = false;
    }

    pub fn queue_exit(&mut self, exit: PendingManualExit) {
        self.pending_exit = Some(exit);
    }

    pub fn pending_exit(&self) -> Option<PendingManualExit> {
        self.pending_exit
    }

    pub fn take_pending_exit(&mut self) -> Option<PendingManualExit> {
        self.pending_exit.take()
    }

    pub fn clear_pending_exit(&mut self) {
        self.pending_exit = None;
    }

    pub fn pending_status(&self, tool_pending: bool) -> Option<&'static str> {
        if let Some(exit) = self.pending_exit {
            return Some(match exit {
                PendingManualExit::Apply => "正在应用…",
                PendingManualExit::Cancel => "正在取消…",
                PendingManualExit::SwitchTool(_) => "正在切换工具…",
            });
        }
        if !tool_pending {
            return None;
        }
        if self.pending_slow {
            return self.pending_label.or(Some("处理中…"));
        }
        if self
            .pending_since
            .is_some_and(|t| t.elapsed() >= Duration::from_millis(180))
        {
            return self.pending_label.or(Some("正在提交…"));
        }
        None
    }

    pub fn is_visibly_busy(&self, tool_pending: bool) -> bool {
        self.pending_status(tool_pending).is_some()
    }

    pub fn is_freeze_pending(&self, tool_pending: bool) -> bool {
        tool_pending && self.pending_slow
    }

    pub fn allows_liquify_queue(&self) -> bool {
        self.pending_allows_liquify_queue
    }

    /// Abort only an active pointer drag without discarding picking mode or deferred press.
    pub(super) fn abort_drag_only(&mut self) {
        if let Some(drag) = self.drag.take() {
            if let Some(prev) = drag.into_pre_stroke_liquify() {
                self.liquify = prev;
                self.mask_dirty = true;
            }
        }
    }

    /// Drop transient pointer state without losing the chosen source or alignment.
    pub fn cancel_stroke(&mut self) {
        self.abort_drag_only();
        self.alt_resize = None;
        self.deferred_press = None;
        self.picking = false;
        self.comparing = false;
        self.editing_text = false;
        self.history_request = None;
        self.message = "";
    }

    /// Call on tool entry and exit. Keep brush settings and sampled source points.
    pub fn reset_interaction(&mut self) {
        self.cancel_stroke();
        self.pending_exit = None;
        self.pending_liquify_dabs.clear();
        self.stamp.offset = None;
        self.patch.offset = None;
    }

    /// Clear per-photo state when switching photos while preserving user brush settings.
    pub fn reset_photo(&mut self) {
        self.reset_interaction();
        self.clear_pending();
        self.photo.clear();
        self.canvas_size = (0, 0);
        self.short_edge = 0;
        self.mask = None;
        self.mask_dirty = false;
        self.liquify = Default::default();
        self.pin_edges = true;
        self.repair_count = 0;
        self.can_undo = false;
        self.can_redo = false;
        self.local_masks_pending = false;
        self.stamp = Sample::default();
        self.patch = Sample::default();
    }

    fn sample(&mut self, tool: Tool) -> Option<&mut Sample> {
        match tool {
            Tool::Stamp => Some(&mut self.stamp),
            Tool::Repair if self.repair == RepairMode::Patch => Some(&mut self.patch),
            _ => None,
        }
    }
}
