// PixelMaster app entry — Tauri commands bridge the React UI to pm-engine.
// Hard constraint (docs/02 §1): pixel data never crosses JSON IPC; only
// params go down and encoded frames come back as binary responses.

mod commands;
mod core;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tauri::Manager;

pub struct PhotoEntry {
    pub path: String,
    pub name: String,
    pub params: pm_engine::AdjustParams,
    /// 0=master(RGB) 1=R 2=G 3=B
    pub curves: [Vec<(f32, f32)>; 4],
    /// AI 分析结果（选中时产出并缓存）
    pub ai: Option<pm_ai::AIContext>,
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
pub struct RuntimeMasks {
    pub width: u32,
    pub height: u32,
    pub face_rgba: Option<Vec<u8>>,
    /// RGBA contains legacy union in R (mode=1) or four person instances (mode=2).
    pub body_rgba: Option<Vec<u8>>,
    pub body_mode: u8,
    pub body_slot_face_indices: [i32; 4],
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

pub struct AppState {
    pub engine: Arc<pm_engine::Engine>,
    pub library: Mutex<Library>,
    /// lazily loaded SCRFD detector (models/ dir, PM_MODELS override)
    pub scrfd: Arc<Mutex<Option<Arc<Mutex<pm_ai::scrfd::Scrfd>>>>>,
    pub landmark: Arc<Mutex<Option<Arc<Mutex<pm_ai::landmark::Landmark106>>>>>,
    pub parser: Arc<Mutex<Option<Arc<Mutex<pm_ai::parser::FaceParser>>>>>,
    pub body_parser: Arc<Mutex<Option<Arc<Mutex<pm_ai::body_parser::BodyParser>>>>>,
    pub pose: Arc<Mutex<Option<Arc<Mutex<pm_ai::pose::PoseEstimator>>>>>,
    pub lama: Arc<Mutex<Option<Arc<Mutex<pm_ai::inpaint::LamaInpaint>>>>>,
    /// 最近照片的运行时像素 mask；按 128 MiB 字节预算淘汰且不进入工程 JSON。
    pub mask_cache: Mutex<VecDeque<(String, Arc<RuntimeMasks>)>>,
    /// LaMa patch 只在 Rust 运行时缓存；重启后需重新生成。
    pub inpaint_cache: Mutex<VecDeque<(String, Arc<RuntimeInpaintAssets>)>>,
    pub inpaint_sequence: std::sync::atomic::AtomicU64,
    /// 序列化共享 Engine 的解码/分析/上传事务，防止快速选图交叉污染。
    pub selection_lock: tokio::sync::Mutex<()>,
    /// LaMa session 单实例串行，不能阻塞选图事务。
    pub inpaint_lock: tokio::sync::Mutex<()>,
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            // Engine creation is async; block once at startup (spike).
            // M0 proper will show a splash with decode progress instead.
            let engine = tauri::async_runtime::block_on(pm_engine::Engine::new())
                .map_err(|e| format!("engine init failed: {e}"))?;
            app.manage(AppState {
                engine: Arc::new(engine),
                library: Mutex::new(Library::default()),
                scrfd: Arc::new(Mutex::new(None)),
                landmark: Arc::new(Mutex::new(None)),
                parser: Arc::new(Mutex::new(None)),
                body_parser: Arc::new(Mutex::new(None)),
                pose: Arc::new(Mutex::new(None)),
                lama: Arc::new(Mutex::new(None)),
                mask_cache: Mutex::new(VecDeque::new()),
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
            commands::set_face_data,
            commands::inpaint_prepare,
            commands::inpaint_list,
            commands::inpaint_remove,
            commands::inpaint_clear,
            commands::export_current,
        ])
        .run(tauri::generate_context!())
        .expect("error while running PixelMaster");
}
