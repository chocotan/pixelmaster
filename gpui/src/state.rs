use std::{collections::HashMap, path::PathBuf, sync::Arc};

use gpui_kit::{Entity, Image, RenderImage};
use pm_engine::{AdjustParams, SourceRgbStatistics};

use crate::project::{
    history::{EditorSnapshot, HistoryAction, PhotoHistory},
    CurveBank, PhotoEntry, Project, ProjectSummary, SaveDebouncer,
};

#[path = "panels/history.rs"]
pub mod history_panel;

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
    Crop,
    History,
    Remove,
    Curve,
    Hsl,
    Portrait,
    LocalTone,
    CustomMasks,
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
        self.sync_from_editor_named(index, editor, None);
    }

    /// Use a Chinese label for discrete reset/preset/tool commands; ordinary controls use None.
    pub fn sync_from_editor_named(
        &mut self,
        index: usize,
        editor: &EditorState,
        label: Option<&str>,
    ) {
        if let Some(project) = self.store.as_mut() {
            let result = project.edit_photo(index, label, |photo| {
                if let Some(masks) = &editor.local_masks {
                    photo.local_masks = masks.clone();
                }
                if let Some(tools) = &editor.tool_state {
                    photo.tool_state = tools.clone();
                }
                photo.set_editor_snapshot(
                    editor.params,
                    editor.curves.clone(),
                    &editor.local_curves,
                );
            });
            if let Err(error) = result {
                eprintln!("[pixelmaster] history capture failed: {error:#}");
                return;
            }
            self.save_debouncer.schedule(project);
        }
    }

    pub fn current_history(&self) -> Option<&PhotoHistory> {
        Some(&self.store.as_ref()?.photos.get(self.current?)?.history)
    }

    /// Ends every photo's pending gesture before starting the current one.
    pub fn begin_history_gesture(&mut self) {
        self.end_history_gesture();
        if let Some(photo) = self
            .store
            .as_mut()
            .and_then(|p| self.current.and_then(|i| p.photos.get_mut(i)))
        {
            photo.history.begin_gesture();
        }
    }

    pub fn end_history_gesture(&mut self) {
        if let Some(project) = &mut self.store {
            for photo in &mut project.photos {
                photo.history.end_gesture();
            }
        }
    }

    /// Returns the full restored snapshot for bridge/tool refresh; does not record an edit.
    pub fn apply_history(
        &mut self,
        editor: &mut EditorState,
        action: HistoryAction,
    ) -> Option<EditorSnapshot> {
        self.end_history_gesture();
        let project = self.store.as_mut()?;
        let snapshot = project
            .photos
            .get_mut(self.current?)?
            .apply_history(action)?;
        editor.restore_snapshot(&snapshot);
        self.save_debouncer.schedule(project);
        Some(snapshot)
    }
}

pub struct EditorState {
    pub point_picker: bool,
    pub auto_crop_result: Option<Result<f64, String>>,
    pub params: AdjustParams,
    pub curves: CurveBank,
    pub local_curves: HashMap<u8, CurveBank>,
    /// None preserves loaded metadata until the main photo-loading path calls restore_photo.
    pub local_masks: Option<serde_json::Value>,
    pub tool_state: Option<serde_json::Value>,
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
    pub fn restore_photo(&mut self, photo: &PhotoEntry) {
        self.restore_snapshot(&photo.editor_snapshot());
    }

    pub fn restore_snapshot(&mut self, snapshot: &EditorSnapshot) {
        self.point_picker = false;
        self.auto_crop_result = None;
        self.params = snapshot.params;
        self.curves = snapshot.curves.clone();
        self.local_curves = snapshot.local_curves.clone();
        self.local_masks = Some(snapshot.local_masks.clone());
        self.tool_state = Some(snapshot.tool_state.clone());
        self.mask_overlay = None;
        self.mask_overlay_enabled = false;
        self.mask_hover = None;
    }

    pub fn set_mode(&mut self, mode: AppMode) {
        self.set_tool(mode, None);
    }

    pub fn set_tool(&mut self, mode: AppMode, tab: Option<InspectorTab>) {
        self.point_picker = false;
        self.mode = mode;
        if let Some(tab) = tab {
            self.inspector_tab = tab;
        }
        self.inspector_tab = match (mode, self.inspector_tab) {
            (AppMode::Develop, InspectorTab::Portrait | InspectorTab::LocalTone | InspectorTab::CustomMasks) => {
                InspectorTab::Adjust
            }
            (
                AppMode::AiRetouch,
                InspectorTab::Adjust
                | InspectorTab::Curve
                | InspectorTab::Hsl
                | InspectorTab::Crop
                | InspectorTab::History,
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
        self.mode == AppMode::AiRetouch && matches!(self.inspector_tab,InspectorTab::LocalTone|InspectorTab::CustomMasks)
    }
}

impl Default for EditorState {
    fn default() -> Self {
        Self {
            point_picker: false,
            auto_crop_result: None,
            params: AdjustParams::default(),
            curves: std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]),
            local_curves: HashMap::new(),
            local_masks: None,
            tool_state: None,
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
    pub frame_crop: pm_engine::crop::CropSettings,
    pub source_frame_crop: pm_engine::crop::CropSettings,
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
    pub remove_diagnostic: bool,
    pub person_previews: [Option<Arc<Image>>; 4],
    pub portrait_mask_faces: [i32; 4],
}

impl Default for RenderState {
    fn default() -> Self {
        Self {
            frame_crop: Default::default(),
            source_frame_crop: Default::default(),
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
            remove_diagnostic: false,
            person_previews: [None, None, None, None],
            portrait_mask_faces: [-1; 4],
        }
    }
}

impl RenderState {
    /// LightCraft render.rs::stage_trim_order (MIT, b70ae174): preserve
    /// on-screen Main; only a runaway >4x stage budget evicts view caches,
    /// in RegionBefore, Before, Region order. PixelMaster holds no Hover/Second.
    pub fn trim_view_stages(&mut self,cx:&mut gpui_kit::App) {
        let bytes=|image:&Option<Arc<RenderImage>>|image.as_ref()
            .and_then(|image|image.as_bytes(0)).map_or(0,|bytes|bytes.len());
        let mut held=[&self.frame,&self.source_frame,&self.hires,&self.hires_source]
            .into_iter().fold(0usize,|sum,image|sum.saturating_add(bytes(image)));
        let hard=pm_render_contract::memory::stage_share(pm_render_contract::memory::budget()).saturating_mul(4);
        for image in [&mut self.hires_source,&mut self.source_frame,&mut self.hires] {
            if held<=hard {break;}
            held=held.saturating_sub(bytes(image));
            if let Some(previous)=image.take() {cx.drop_image(previous,None);}
        }
    }
    pub fn output_source_size(&self) -> (u32, u32) {
        self.frame_crop
            .frame(pm_engine::crop::SourceSize {
                width: self.source_size.0,
                height: self.source_size.1,
            })
            .map(|frame| frame.native_size())
            .unwrap_or(self.source_size)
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
    fn history_state_restore_does_not_record_again_and_tool_metadata_round_trips() {
        let mut state = ProjectState::default();
        state.store = Some(Project {
            version: 2,
            current: 0,
            path: None,
            photos: vec![
                PhotoEntry::new("a.ARW".into()),
                PhotoEntry::new("b.ARW".into()),
            ],
        });
        state.current = Some(0);
        let mut editor = EditorState::default();
        editor.restore_photo(&state.store.as_ref().unwrap().photos[0]);
        state.begin_history_gesture();
        editor.params.exposure = 1.0;
        state.sync_from_editor(0, &editor);
        editor.params.exposure = 2.0;
        state.sync_from_editor(0, &editor);
        state.end_history_gesture();
        editor.tool_state =
            Some(serde_json::json!({"crop":{"angle":5},"remove":{"strokes":[1,2]}}));
        editor.local_masks = Some(serde_json::json!({"custom:0":{"brush":[[0.2,0.3]]}}));
        state.sync_from_editor_named(0, &editor, Some("工具与蒙版"));
        assert_eq!(state.current_history().unwrap().steps().len(), 3);
        state
            .apply_history(&mut editor, HistoryAction::Undo)
            .unwrap();
        assert_eq!(editor.params.exposure, 2.0);
        assert_eq!(editor.tool_state, Some(serde_json::json!({})));
        state.sync_from_editor(0, &editor);
        assert_eq!(state.current_history().unwrap().steps().len(), 3);
        assert!(state.current_history().unwrap().can_redo());
        let restored = state
            .apply_history(&mut editor, HistoryAction::Redo)
            .unwrap();
        assert_eq!(restored.tool_state["crop"]["angle"], 5);
        assert!(restored.local_masks["custom:0"]["brush"].is_array());
        state.current = Some(1);
        editor.restore_photo(&state.store.as_ref().unwrap().photos[1]);
        assert!(!state.current_history().unwrap().can_undo());
        assert_eq!(editor.params.exposure, 0.0);
        assert_eq!(editor.tool_state, Some(serde_json::json!({})));
    }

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
