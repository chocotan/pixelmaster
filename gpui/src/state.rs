use std::{collections::HashMap, path::PathBuf, sync::Arc};

use gpui_kit::{Entity, Image, RenderImage};
use pm_engine::{AdjustParams, SourceRgbStatistics};

use crate::project::{CurveBank, Project, ProjectSummary, SaveDebouncer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppMode {
    Library,
    Develop,
    AiRetouch,
    Export,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorTab {
    Adjust,
    Curve,
    Hsl,
    Portrait,
    LocalTone,
}

#[derive(Clone, Debug)]
pub enum EngineStatus {
    Empty,
    Loading,
    Ready,
    WorkerDown(String),
}

impl EngineStatus {
    pub fn record_error(&mut self, message: String) {
        // A failed load queues dependent commands; keep its cause until the next load.
        if !matches!(self, Self::WorkerDown(_)) {
            *self = Self::WorkerDown(message);
        }
    }
}

#[derive(Clone, Debug)]
pub enum AnalysisStatus {
    Idle,
    Analyzing,
    Ready { person_count: u32 },
    Degraded(String),
    Unavailable(String),
}

pub struct ProjectState {
    pub store: Option<Project>,
    pub summaries: Vec<ProjectSummary>,
    pub source_path: Option<PathBuf>,
    pub current: Option<usize>,
    pub save_debouncer: Arc<SaveDebouncer>,
}

impl Default for ProjectState {
    fn default() -> Self {
        Self {
            store: None,
            summaries: Vec::new(),
            source_path: None,
            current: None,
            save_debouncer: SaveDebouncer::new(),
        }
    }
}

impl ProjectState {
    pub fn sync_from_editor(&mut self, index: usize, editor: &EditorState) {
        if let Some(project) = self.store.as_mut() {
            project.sync_photo(
                index,
                editor.params,
                editor.curves.clone(),
                &editor.local_curves,
            );
            self.save_debouncer.schedule(project);
        }
    }
}

pub struct EditorState {
    pub params: AdjustParams,
    pub curves: CurveBank,
    pub local_curves: HashMap<u8, CurveBank>,
    pub mode: AppMode,
    pub mask_overlay: Option<Arc<RenderImage>>,
    pub mask_overlay_enabled: bool,
    /// Temporary mask preview while hovering a mask entry; never persisted.
    pub mask_hover: Option<(u8, u8)>,
    pub inspector_tab: InspectorTab,
    /// Camera white-balance temperature for the current source, used only for UI display.
    pub source_as_shot_kelvin: Option<f32>,
}

impl EditorState {
    pub fn set_mode(&mut self, mode: AppMode) {
        self.set_tool(mode, None);
    }

    pub fn set_tool(&mut self, mode: AppMode, tab: Option<InspectorTab>) {
        self.mode = mode;
        if let Some(tab) = tab {
            self.inspector_tab = tab;
        }
        self.inspector_tab = match (mode, self.inspector_tab) {
            (AppMode::Develop, InspectorTab::Portrait | InspectorTab::LocalTone) => {
                InspectorTab::Adjust
            }
            (
                AppMode::AiRetouch,
                InspectorTab::Adjust | InspectorTab::Curve | InspectorTab::Hsl,
            ) => InspectorTab::Portrait,
            (_, tab) => tab,
        };
        if !self.shows_mask_overlay() {
            // The overlay's only control lives in the local-mask tool; never keep it visible elsewhere.
            self.mask_overlay_enabled = false;
            self.mask_hover = None;
        }
    }

    pub fn editing(&self) -> bool {
        matches!(self.mode, AppMode::Develop | AppMode::AiRetouch)
    }

    pub fn shows_mask_overlay(&self) -> bool {
        self.mode == AppMode::AiRetouch && self.inspector_tab == InspectorTab::LocalTone
    }
}

impl Default for EditorState {
    fn default() -> Self {
        Self {
            params: AdjustParams::default(),
            curves: std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]),
            local_curves: HashMap::new(),
            // Nothing is loaded at startup; begin in the library rather than an empty editor.
            mode: AppMode::Library,
            mask_overlay: None,
            mask_overlay_enabled: false,
            mask_hover: None,
            inspector_tab: InspectorTab::Adjust,
            source_as_shot_kelvin: None,
        }
    }
}

pub struct RenderState {
    pub frame: Option<Arc<RenderImage>>,
    pub source_frame: Option<Arc<RenderImage>>,
    pub frame_size: (u32, u32),
    pub source_frame_size: (u32, u32),
    pub source_size: (u32, u32),
    pub hires: Option<Arc<RenderImage>>,
    pub hires_rect: [u32; 4],
    pub hires_source: Option<Arc<RenderImage>>,
    pub hires_source_rect: [u32; 4],
    pub histogram: Option<SourceRgbStatistics>,
    pub histogram_bins: Option<[[u32; 256]; 3]>,
    pub engine_status: EngineStatus,
    pub analysis_status: AnalysisStatus,
    pub last_gpu_ms: Option<f64>,
    pub frame_at: Option<std::time::Instant>,
    pub person_previews: [Option<Arc<Image>>; 4],
}

impl Default for RenderState {
    fn default() -> Self {
        Self {
            frame: None,
            source_frame: None,
            frame_size: (0, 0),
            source_frame_size: (0, 0),
            source_size: (0, 0),
            hires: None,
            hires_rect: [0; 4],
            hires_source: None,
            hires_source_rect: [0; 4],
            histogram: None,
            histogram_bins: None,
            engine_status: EngineStatus::Empty,
            analysis_status: AnalysisStatus::Idle,
            last_gpu_ms: None,
            frame_at: None,
            person_previews: [None, None, None, None],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportJob {
    pub path: PathBuf,
    pub output: PathBuf,
    pub progress: f32,
    pub started: bool,
    pub ok: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportBatch {
    pub project: PathBuf,
    pub name: String,
    pub output_root: PathBuf,
}

#[derive(Default)]
pub struct ExportState {
    pub batch: Option<ExportBatch>,
    pub jobs: Vec<ExportJob>,
    pub running: bool,
}

pub struct AppEntities {
    pub project: Entity<ProjectState>,
    pub editor: Entity<EditorState>,
    pub render: Entity<RenderState>,
    pub export: Entity<ExportState>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dependent_errors_do_not_replace_the_load_failure() {
        let mut status = EngineStatus::Loading;
        status.record_error("no usable Halide backend".into());
        status.record_error("no source loaded".into());
        assert!(
            matches!(&status, EngineStatus::WorkerDown(message) if message == "no usable Halide backend")
        );
        status = EngineStatus::Loading;
        status.record_error("decode failed".into());
        assert!(matches!(&status, EngineStatus::WorkerDown(message) if message == "decode failed"));
    }

    #[test]
    fn workspace_switch_keeps_inspector_in_its_workspace() {
        let mut editor = EditorState::default();
        editor.inspector_tab = InspectorTab::Hsl;
        editor.set_mode(AppMode::Library);
        editor.set_mode(AppMode::Develop);
        assert_eq!(editor.inspector_tab, InspectorTab::Hsl);
        editor.set_mode(AppMode::AiRetouch);
        assert_eq!(editor.inspector_tab, InspectorTab::Portrait);
        editor.inspector_tab = InspectorTab::LocalTone;
        editor.set_mode(AppMode::Export);
        editor.set_mode(AppMode::AiRetouch);
        assert_eq!(editor.inspector_tab, InspectorTab::LocalTone);
        editor.set_mode(AppMode::Develop);
        assert_eq!(editor.inspector_tab, InspectorTab::Adjust);
    }

    #[test]
    fn mask_overlay_only_survives_inside_the_local_tool() {
        let mut editor = EditorState::default();
        editor.set_mode(AppMode::AiRetouch);
        editor.inspector_tab = InspectorTab::LocalTone;
        editor.mask_overlay_enabled = true;
        editor.set_mode(AppMode::AiRetouch);
        assert!(editor.mask_overlay_enabled);
        editor.set_mode(AppMode::Develop);
        assert!(!editor.mask_overlay_enabled);
        editor.set_mode(AppMode::AiRetouch);
        assert_eq!(editor.inspector_tab, InspectorTab::Portrait);
        assert!(!editor.mask_overlay_enabled);
    }
}
