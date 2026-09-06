use std::{collections::HashMap, path::PathBuf, sync::Arc};

use gpui_kit::{Entity, RenderImage};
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
    pub inspector_tab: InspectorTab,
}

impl Default for EditorState {
    fn default() -> Self {
        Self {
            params: AdjustParams::default(),
            curves: std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]),
            local_curves: HashMap::new(),
            mode: AppMode::Develop,
            mask_overlay: None,
            mask_overlay_enabled: false,
            inspector_tab: InspectorTab::Adjust,
        }
    }
}

pub struct RenderState {
    pub frame: Option<Arc<RenderImage>>,
    pub frame_size: (u32, u32),
    pub source_size: (u32, u32),
    pub histogram: Option<SourceRgbStatistics>,
    pub histogram_bins: Option<[[u32; 256]; 3]>,
    pub engine_status: EngineStatus,
    pub analysis_status: AnalysisStatus,
    pub last_gpu_ms: Option<f64>,
}

impl Default for RenderState {
    fn default() -> Self {
        Self {
            frame: None,
            frame_size: (0, 0),
            source_size: (0, 0),
            histogram: None,
            histogram_bins: None,
            engine_status: EngineStatus::Empty,
            analysis_status: AnalysisStatus::Idle,
            last_gpu_ms: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportJob {
    pub path: PathBuf,
    pub output: PathBuf,
    pub progress: f32,
    pub ok: bool,
    pub reason: Option<String>,
}

pub struct ExportState {
    pub jobs: Vec<ExportJob>,
    pub running: bool,
}

impl Default for ExportState {
    fn default() -> Self {
        Self {
            jobs: Vec::new(),
            running: false,
        }
    }
}

pub struct AppEntities {
    pub project: Entity<ProjectState>,
    pub editor: Entity<EditorState>,
    pub render: Entity<RenderState>,
    pub export: Entity<ExportState>,
}
