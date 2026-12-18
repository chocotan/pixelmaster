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

pub use sdk::{cancel_repair_state, execute, pack_repair_state, repair_counts, restore, REPAIR_KEY};

#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum Tool {
    Liquify,
    Stamp,
    Repair,
}

struct ToolSpec {
    icon: &'static str,
    label: &'static str,
    panel: fn(&mut Tools, &mut egui::Ui, Tool) -> Option<Action>,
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
    size: f32,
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
    message: &'static str,
}

impl Default for Tools {
    fn default() -> Self {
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
            size: 32.0,
            pressure: 65.0,
            rate: 60.0,
            pin_edges: false,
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

    // Keep brush size fixed in logical screen pixels regardless of viewport zoom.
    fn screen_radius(&self, tool: Tool) -> f32 {
        match tool {
            Tool::Liquify => self.size * 0.5,
            Tool::Stamp | Tool::Repair => self.repair_size * 0.5,
        }
    }

    fn normalized_radius(&self, tool: Tool, rect: egui::Rect) -> f32 {
        let short = rect.size().min_elem().max(1.0);
        let raw = self.screen_radius(tool) / short;
        match tool {
            Tool::Liquify => raw.clamp(0.0002, 0.5),
            Tool::Stamp | Tool::Repair => raw.clamp(0.0001, 0.35),
        }
    }

    /// Drop transient pointer state without losing the chosen source or alignment.
    pub fn cancel_stroke(&mut self) {
        if let Some(drag) = self.drag.take() {
            if let Some(prev) = drag.into_pre_stroke_liquify() {
                self.liquify = prev;
                self.mask_dirty = true;
            }
        }
        self.picking = false;
        self.comparing = false;
        self.editing_text = false;
        self.history_request = None;
        self.message = "";
    }

    /// Call on tool entry and exit. Keep brush settings and sampled source points.
    pub fn reset_interaction(&mut self) {
        self.cancel_stroke();
        self.stamp.offset = None;
        self.patch.offset = None;
    }

    fn sample(&mut self, tool: Tool) -> Option<&mut Sample> {
        match tool {
            Tool::Stamp => Some(&mut self.stamp),
            Tool::Repair if self.repair == RepairMode::Patch => Some(&mut self.patch),
            _ => None,
        }
    }
}
