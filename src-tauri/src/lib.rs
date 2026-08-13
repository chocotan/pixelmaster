// PixelMaster app entry — Tauri commands bridge the React UI to pm-engine.
// Hard constraint (docs/02 §1): pixel data never crosses JSON IPC; only
// params go down and encoded frames come back as binary responses.

mod commands;
mod core;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tauri::Manager;

use core::analysis_scheduler::AnalysisScheduler;
use core::region_repository::{RegionArtifactDependencies, RegionRepository};
pub use core::regions::RuntimeMasks;
use core::regions::RuntimeRegionStore;

pub struct PhotoEntry {
    pub path: String,
    pub name: String,
    pub params: pm_engine::AdjustParams,
    /// 0=master(RGB) 1=R 2=G 3=B
    pub curves: [Vec<(f32, f32)>; 4],
    /// AI 分析结果（选中时产出并缓存）
    pub ai: Option<pm_ai::AIContext>,
    /// Stable face target. Runtime resolution maps it to the current legacy face index.
    pub active_instance_id: Option<pm_domain::InstanceId>,
    /// User mutation epoch used to reject delayed background completion events.
    pub region_revision: u64,
}

pub fn linear_curves() -> [Vec<(f32, f32)>; 4] {
    [
        vec![(0.0, 0.0), (1.0, 1.0)],
        vec![(0.0, 0.0), (1.0, 1.0)],
        vec![(0.0, 0.0), (1.0, 1.0)],
        vec![(0.0, 0.0), (1.0, 1.0)],
    ]
}

#[derive(Default)]
pub struct Library {
    pub entries: Vec<PhotoEntry>,
    pub current: Option<usize>,
}

#[derive(Clone)]
pub struct RuntimeInpaintAsset {
    pub id: String,
    pub rect: [u32; 4],
    pub stroke_count: usize,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Default)]
pub struct RuntimeInpaintAssets {
    pub assets: Vec<RuntimeInpaintAsset>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSourceIdentity {
    pub absolute_path: String,
    pub source_key: String,
}

pub struct AppState {
    /// Product preview/export/source/sidecar owner (Halide-only after U7).
    pub product: Arc<pm_engine::ProductHalideEngine>,
    /// Source currently materialized in the product Halide owner. Mutated only under selection_lock.
    pub engine_source: Mutex<Option<EngineSourceIdentity>>,
    pub library: Mutex<Library>,
    /// lazily loaded SCRFD detector (models/ dir, PM_MODELS override)
    pub scrfd: Arc<Mutex<Option<Arc<Mutex<pm_ai::scrfd::Scrfd>>>>>,
    pub landmark: Arc<Mutex<Option<Arc<Mutex<pm_ai::landmark::Landmark106>>>>>,
    pub parser: Arc<Mutex<Option<Arc<Mutex<pm_ai::parser::FaceParser>>>>>,
    pub body_parser: Arc<Mutex<Option<Arc<Mutex<pm_ai::body_parser::BodyParser>>>>>,
    pub pose: Arc<Mutex<Option<Arc<Mutex<pm_ai::pose::PoseEstimator>>>>>,
    pub lama: Arc<Mutex<Option<Arc<Mutex<pm_ai::inpaint::LamaInpaint>>>>>,
    /// 最近照片的运行时区域；唯一的 128 MiB MRU/LRU 所有者，不进入工程 JSON。
    pub region_store: Mutex<RuntimeRegionStore>,
    /// 全局内容寻址仓库，固定在 ~/PixelMaster/.cache/regions-v1。
    pub region_repository: Arc<RegionRepository>,
    pub region_dependencies: Arc<RegionArtifactDependencies>,
    /// 有界优先队列；由唯一 blocking analysis worker 串行消费。
    pub analysis_scheduler: Arc<Mutex<AnalysisScheduler>>,
    /// LaMa patch 只在 Rust 运行时缓存；重启后需重新生成。
    pub inpaint_cache: Mutex<VecDeque<(String, Arc<RuntimeInpaintAssets>)>>,
    pub inpaint_sequence: std::sync::atomic::AtomicU64,
    /// 序列化产品 source/sidecar 解码/分析/上传事务，防止快速选图交叉污染。
    pub selection_lock: tokio::sync::Mutex<()>,
    /// LaMa session 单实例串行，不能阻塞选图事务。
    pub inpaint_lock: tokio::sync::Mutex<()>,
}

fn build_region_dependencies() -> anyhow::Result<RegionArtifactDependencies> {
    use pm_ai::model_manifest::artifact_dependency_digest;
    Ok(RegionArtifactDependencies {
        geometry_digest: artifact_dependency_digest(
            &[
                "scrfd_2.5g_bnkps.onnx",
                "landmark_2d106.onnx",
                "yolov8n_pose.onnx",
            ],
            "geometry-person-association-v5+geometry-bijection-v1",
            "region-geometry-schema-v2",
        )?,
        face_digest: artifact_dependency_digest(
            &["face_parsing_resnet18.onnx"],
            "face-semantic-rgba-v3",
            "legacy-face-mask-schema-v1",
        )?,
        body_digest: artifact_dependency_digest(
            &[
                "schp_atr18_int8.onnx",
                "scrfd_2.5g_bnkps.onnx",
                "yolov8n_pose.onnx",
            ],
            "body-instance-split-v5-hierarchical-local-tone",
            "legacy-body-mask-schema-v2",
        )?,
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            // Engine creation is async; block once at startup (spike).
            // M0 proper will show a splash with decode progress instead.
            let worker = pm_engine::ProductHalideEngine::resolve_worker()
                .map_err(|e| format!("halide worker resolve failed: {e:#}"))?;
            let product = pm_engine::ProductHalideEngine::spawn_resolved(worker)
                .map_err(|e| format!("halide product engine init failed: {e:#}"))?;
            let home = app
                .path()
                .home_dir()
                .map_err(|error| format!("resolve home directory failed: {error}"))?;
            let region_repository = RegionRepository::open_global(&home)
                .map_err(|error| format!("region repository init failed: {error:#}"))?;
            let region_dependencies = build_region_dependencies()
                .map_err(|error| format!("region dependency init failed: {error:#}"))?;
            app.manage(AppState {
                product: Arc::new(product),
                engine_source: Mutex::new(None),
                library: Mutex::new(Library::default()),
                scrfd: Arc::new(Mutex::new(None)),
                landmark: Arc::new(Mutex::new(None)),
                parser: Arc::new(Mutex::new(None)),
                body_parser: Arc::new(Mutex::new(None)),
                pose: Arc::new(Mutex::new(None)),
                lama: Arc::new(Mutex::new(None)),
                region_store: Mutex::new(RuntimeRegionStore::default()),
                region_repository: Arc::new(region_repository),
                region_dependencies: Arc::new(region_dependencies),
                analysis_scheduler: Arc::new(Mutex::new(AnalysisScheduler::default())),
                inpaint_cache: Mutex::new(VecDeque::new()),
                inpaint_sequence: std::sync::atomic::AtomicU64::new(1),
                selection_lock: tokio::sync::Mutex::new(()),
                inpaint_lock: tokio::sync::Mutex::new(()),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::import_files,
            commands::select_photo,
            commands::get_thumbnail,
            commands::set_curve,
            commands::set_curve_points,
            commands::render_frame,
            commands::source_rgb_statistics,
            commands::renderer_status,
            commands::retry_renderer,
            commands::startup_file,
            commands::startup_set,
            commands::startup_tab,
            commands::startup_export,
            commands::startup_save,
            commands::save_project,
            commands::load_project,
            commands::list_projects,
            commands::new_project,
            commands::expand_paths,
            commands::remove_photo,
            commands::delete_face,
            commands::confirm_region_analysis_event,
            commands::inpaint_prepare,
            commands::inpaint_list,
            commands::inpaint_remove,
            commands::inpaint_clear,
            commands::export_current,
        ])
        .run(tauri::generate_context!())
        .expect("error while running PixelMaster");
}
