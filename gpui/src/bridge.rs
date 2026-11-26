use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::Duration,
};

use anyhow::{Context as _, Result};
use gpui_kit::{App, AppContext, AsyncApp, Entity, Image, ImageFormat, RenderImage};
use image::{Frame as ImageFrame, GrayImage, Luma, RgbaImage};
use pm_ai::analyzer::{NativePhotoAnalyzer, PhotoAnalysis};
use pm_ai::inpaint::LamaInpaint;
use pm_ai::tensor_boundary::PreparedModelExecutor;
use pm_engine::{
    encode_jpeg_turbo, AdjustParams, HalideAiArtifactPayload, ProductHalideEngine,
    SourceRgbStatisticsRegion,
};
use pm_render_contract::{
    AiArtifactKind, AiArtifactPayloadDescriptor, AiDiscardReason, AiTransform, TensorModel,
};

use crate::{project::CurveBank, state::ExportState};

const SHARP_PREVIEW_EDGE: u32 = 4096;

pub enum Cmd {
    PrepareDenoise {path:PathBuf,epoch:u64,cancelled:Arc<AtomicBool>,reply:mpsc::SyncSender<Result<()>>},
    PickMaskColor {source_point:[f32;2],epoch:u64,reply:mpsc::SyncSender<Result<[f32;3]>>},
    ApplyCustomMasks {
        document:pm_render_contract::CustomMaskDocument,
        diagnostic_slot:Option<u8>,
        crop:pm_engine::crop::CropSettings,
        epoch:u64,
        reply:mpsc::SyncSender<Result<Option<Arc<RenderImage>>>>,
    },
    ApplyRemoveChecked {
        document: crate::remove::RemoveDocument,
        epoch: u64,
        reply: mpsc::SyncSender<(crate::remove::RemoveDocument, Option<String>)>,
    },
    FindRemoveDust {
        sensitivity: u8,
        reply: mpsc::SyncSender<Result<Vec<crate::remove::Spot>>>,
    },
    VisualizeRemove {
        threshold: Option<u8>,
        params: AdjustParams,
    },
    ApplyRemove {
        document: crate::remove::RemoveDocument,
    },
    RefreshRemoveSource {
        document: crate::remove::RemoveDocument,
        index: usize,
        avoid: Option<crate::remove::Point>,
        reply: mpsc::SyncSender<Result<Vec<crate::remove::Point>>>,
    },
    AutoStraighten {
        params: AdjustParams,
        epoch: u64,
    },
    PickPointColor {
        x: f32,
        y: f32,
        params: AdjustParams,
        epoch: u64,
    },
    ClearSource {
        epoch: u64,
    },
    LoadSource {
        path: PathBuf,
        epoch: u64,
    },
    Render(u64),
    RenderSource {
        width: u32,
        height: u32,
        crop: pm_engine::crop::CropSettings,
        epoch: u64,
    },
    RenderHiRes {
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        params: AdjustParams,
        identity: bool,
        epoch: u64,
    },
    SetCurve {
        channel: u8,
        points: Vec<(f32, f32)>,
    },
    SetLocalCurve {
        record: u8,
        channel: u8,
        points: Vec<(f32, f32)>,
    },
    SetFaceMask {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    },
    SetLocalMaskBank {
        width: u32,
        height: u32,
        channels: u16,
        data: Vec<u8>,
    },
    SetInpaintPatches {
        patches: Vec<([u32; 4], Vec<u8>)>,
    },
    SetGeometryAnchors {
        faces: Vec<[[f32; 4]; 64]>,
    },
    RefreshGeometry {
        params: AdjustParams,
    },
    RefreshLocalOverlay {
        mask: u8,
        semantic: u8,
    },
    RefreshFaceMask {
        active_face: f32,
    },
    ApplyAnalysis {
        epoch: u64,
        analysis: PhotoAnalysis,
    },
    AnalysisFailed {
        epoch: u64,
        message: String,
    },
    Export {
        input: PathBuf,
        output: PathBuf,
        params: AdjustParams,
        curves: CurveBank,
        local_curves: HashMap<u8, CurveBank>,
        remove: crate::remove::RemoveDocument,
        custom_masks:pm_render_contract::CustomMaskDocument,
        index: usize,
        total: usize,
    },
}

#[derive(Clone)]
pub struct RenderRequest {
    pub id: u64,
    pub command_stage: u64,
    pub params: Arc<AdjustParams>,
    pub width: u32,
    pub height: u32,
    pub epoch: u64,
}

pub enum BridgeEvent {
    AutoStraighten {
        result: std::result::Result<f64, String>,
        epoch: u64,
    },
    PointColor {
        sample: pm_engine::point_color::PointColor,
        epoch: u64,
    },
    Cleared {
        epoch: u64,
    },
    Loading {
        epoch: u64,
    },
    SourceLoaded {
        size: (u32, u32),
        histogram: Option<pm_engine::SourceRgbStatistics>,
        as_shot_kelvin: Option<f32>,
        epoch: u64,
    },
    AnalysisReady {
        person_count: u32,
        mask_faces: [i32; 4],
        person_previews: [Option<Vec<u8>>; 4],
        epoch: u64,
    },
    AnalysisFailed {
        message: String,
        epoch: u64,
    },
    SidecarDegraded {
        failed: String,
    },
    Frame {
        image: Arc<RenderImage>,
        gpu_ms: f64,
        width: u32,
        height: u32,
        crop: pm_engine::crop::CropSettings,
        epoch: u64,
        diagnostic: bool,
    },
    SourceFrame {
        image: Arc<RenderImage>,
        width: u32,
        height: u32,
        crop: pm_engine::crop::CropSettings,
        epoch: u64,
    },
    HiResFrame {
        image: Arc<RenderImage>,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        identity: bool,
        epoch: u64,
    },
    Error(String),
    MaskOverlay(Arc<RenderImage>),
    ExportProgress {
        index: usize,
        total: usize,
        path: PathBuf,
        output: PathBuf,
        progress: f32,
        ok: bool,
        reason: Option<String>,
    },
}

struct LoadedEngine {
    product: ProductHalideEngine,
    source_epoch: u64,
    remove_visualize: Option<u8>,
    accepted_remove: Mutex<crate::remove::RemoveDocument>,
    accepted_custom_masks:Mutex<pm_render_contract::CustomMaskDocument>,
    semantic_masks_ready:AtomicBool,
    source_path:Mutex<Option<PathBuf>>,
    denoise_ready:Mutex<Option<(u64,u64)>>,
}

struct ViewedExport {
    path:PathBuf,
    epoch:u64,
    remove:crate::remove::RemoveDocument,
    request:Option<RenderRequest>,
    custom_masks:pm_render_contract::CustomMaskDocument,
    curves:CurveBank,
    local_curves:Vec<(u8,CurveBank)>,
}

impl LoadedEngine {
    fn spawn() -> Result<Self> {
        Ok(Self {
            product: ProductHalideEngine::spawn_resolved(ProductHalideEngine::resolve_worker()?)?,
            source_epoch: 0,
            remove_visualize: None,
            accepted_remove: Mutex::new(Default::default()),
            accepted_custom_masks:Mutex::new(Default::default()),
            semantic_masks_ready:AtomicBool::new(false),
            source_path:Mutex::new(None),denoise_ready:Mutex::new(None),
        })
    }
}

impl std::ops::Deref for LoadedEngine {
    type Target = ProductHalideEngine;
    fn deref(&self) -> &Self::Target {
        &self.product
    }
}

fn take_render_request(
    latest: &Mutex<Option<RenderRequest>>,
    source_epoch: u64,
    command_stage: u64,
) -> Option<RenderRequest> {
    let mut slot = latest.lock().expect("latest render lock");
    if slot.as_ref().is_some_and(|request| {
        request.epoch == source_epoch && request.command_stage == command_stage
    }) {
        slot.take()
    } else {
        None
    }
}

pub struct RenderBridge {
    request_id: AtomicU64,
    command_stage: AtomicU64,
    tx: mpsc::Sender<Cmd>,
    latest: Arc<Mutex<Option<RenderRequest>>>,
    epoch: Arc<AtomicU64>,
    denoise_cancel:Mutex<Option<Arc<AtomicBool>>>,
    events: Option<mpsc::Receiver<BridgeEvent>>,
}

#[derive(Clone)]
pub struct ExportItem {
    pub input: PathBuf,
    pub output: PathBuf,
    pub params: AdjustParams,
    pub curves: CurveBank,
    pub local_curves: HashMap<u8, CurveBank>,
    pub remove: crate::remove::RemoveDocument,
    pub custom_masks:pm_render_contract::CustomMaskDocument,
}

impl RenderBridge {
    pub fn new() -> Self {
        let (tx, cmd_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let (analysis_tx, analysis_rx) = mpsc::channel();
        let latest = Arc::new(Mutex::new(None));
        let epoch = Arc::new(AtomicU64::new(0));
        let worker_latest = latest.clone();
        let worker_epoch = epoch.clone();
        let analysis_epoch = epoch.clone();
        let analysis_command_tx = tx.clone();
        thread::Builder::new()
            .name("pixelmaster-analysis".into())
            .spawn(move || {
                analysis_loop(
                    analysis_rx,
                    analysis_command_tx,
                    analysis_epoch,
                    models_directory(),
                )
            })
            .expect("failed to start PixelMaster analysis thread");
        thread::Builder::new()
            .name("pixelmaster-render".into())
            .spawn(move || render_loop(cmd_rx, event_tx, worker_latest, worker_epoch, analysis_tx))
            .expect("failed to start PixelMaster render thread");
        Self {
            request_id: AtomicU64::new(0),
            command_stage: AtomicU64::new(0),
            tx,
            latest,
            epoch,
            denoise_cancel:Mutex::new(None),
            events: Some(event_rx),
        }
    }

    pub fn take_events(&mut self) -> mpsc::Receiver<BridgeEvent> {
        self.events
            .take()
            .expect("render bridge events already taken")
    }

    pub fn clear_source(&self) -> Result<()> {
        self.cancel_denoise();
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.latest.lock().expect("latest render lock").take();
        self.tx
            .send(Cmd::ClearSource { epoch })
            .context("render thread stopped")
    }

    pub fn load_source(&self, path: PathBuf) -> Result<()> {
        self.cancel_denoise();
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        eprintln!(
            "[pixelmaster] load source epoch={epoch} path={}",
            path.display()
        );
        self.latest.lock().expect("latest render lock").take();
        self.tx
            .send(Cmd::LoadSource { path, epoch })
            .context("render thread stopped")
    }

    pub fn set_curve_points(&self, channel: u8, points: Vec<(f32, f32)>) -> Result<()> {
        eprintln!(
            "[pixelmaster] set_curve channel={channel} points={}",
            points.len()
        );
        self.send_barrier(Cmd::SetCurve { channel, points })
    }

    pub fn set_local_curve_points(
        &self,
        record: u8,
        channel: u8,
        points: Vec<(f32, f32)>,
    ) -> Result<()> {
        eprintln!(
            "[pixelmaster] set_local_curve record={record} channel={channel} points={}",
            points.len()
        );
        self.send_barrier(Cmd::SetLocalCurve {
            record,
            channel,
            points,
        })
    }

    pub fn set_face_mask_rgba(&self, width: u32, height: u32, rgba: Vec<u8>) -> Result<()> {
        self.send_barrier(Cmd::SetFaceMask {
            width,
            height,
            rgba,
        })
    }

    pub fn set_local_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u16,
        data: Vec<u8>,
    ) -> Result<()> {
        self.send_barrier(Cmd::SetLocalMaskBank {
            width,
            height,
            channels,
            data,
        })
    }

    pub fn refresh_geometry(&self, params: AdjustParams) -> Result<()> {
        self.send_barrier(Cmd::RefreshGeometry { params })
    }

    pub fn refresh_local_overlay(&self, mask: u8, semantic: u8) -> Result<()> {
        self.tx
            .send(Cmd::RefreshLocalOverlay { mask, semantic })
            .context("render thread stopped")
    }

    pub fn refresh_face_mask(&self, active_face: f32) -> Result<()> {
        self.send_barrier(Cmd::RefreshFaceMask { active_face })
    }
    pub fn export_queue(&self, items: Vec<ExportItem>) -> Result<()> {
        let total = items.len();
        for (index, item) in items.into_iter().enumerate() {
            self.tx
                .send(Cmd::Export {
                    input: item.input,
                    output: item.output,
                    params: item.params,
                    curves: item.curves,
                    local_curves: item.local_curves,
                    remove: item.remove,
                    custom_masks:item.custom_masks,
                    index,
                    total,
                })
                .context("render thread stopped")?;
        }
        Ok(())
    }

    /// 换照片/开工程时使用：先把曲线 sidecar 恢复进引擎（mpsc FIFO + 渲染线程串行
    /// 保证在随后的 Render 之前生效），再提交渲染。引擎 load_source 后曲线回到默认，
    /// 不补这一步会出现「UI 显示旧曲线点但渲染用默认曲线」的静默不一致。
    pub fn restore_editor(
        &self,
        params: AdjustParams,
        curves: &crate::project::CurveBank,
        local_curves: &std::collections::HashMap<u8, crate::project::CurveBank>,
    ) -> Result<()> {
        for (channel, points) in curves.iter().enumerate() {
            self.send_barrier(Cmd::SetCurve {
                channel: channel as u8,
                points: points.clone(),
            })?;
        }
        for (record, bank) in local_curves {
            for (channel, points) in bank.iter().enumerate() {
                self.send_barrier(Cmd::SetLocalCurve {
                    record: *record,
                    channel: channel as u8,
                    points: points.clone(),
                })?;
            }
        }
        self.submit_render(params, 1536, 1024)
    }

    /// Restore a persisted Remove document after the source and editor state
    /// have been queued. The second render is intentional: `restore_editor`
    /// already queues a source render, while Remove is applied afterwards and
    /// must be visible in the restored frame as well.
    pub fn restore_remove(
        &self,
        document: crate::remove::RemoveDocument,
        params: AdjustParams,
    ) -> Result<()> {
        self.tx
            .send(Cmd::ApplyRemove { document })
            .context("render thread stopped")?;
        self.submit_render(params, 1536, 1024)
    }

    pub fn submit_render(&self, params: AdjustParams, width: u32, height: u32) -> Result<()> {
        let id = self.request_id.fetch_add(1, Ordering::Relaxed) + 1;
        eprintln!("[pixelmaster] render request id={id}");
        let mut latest = self.latest.lock().expect("latest render lock");
        let command_stage = self.command_stage.load(Ordering::Relaxed);
        // Interaction and final frames share one resolution. A small hint must
        // never replace an already sharp picture with an upscaled draft.
        let edge = width.max(height).max(SHARP_PREVIEW_EDGE);
        let wake = latest
            .as_ref()
            .is_none_or(|request| request.command_stage != command_stage);
        *latest = Some(RenderRequest {
            id,
            command_stage,
            params: Arc::new(params),
            width: edge,
            height: edge,
            epoch: self.epoch.load(Ordering::Acquire),
        });
        if wake {
            if let Err(error) = self.tx.send(Cmd::Render(command_stage)) {
                latest.take();
                return Err(error).context("render thread stopped");
            }
        }
        Ok(())
    }

    // Sidecar mutations end a coalescing group. Its older wakeup must not
    // consume parameters that require a curve/mask still queued behind it.
    fn send_barrier(&self, command: Cmd) -> Result<()> {
        let _latest = self.latest.lock().expect("latest render lock");
        self.command_stage.fetch_add(1, Ordering::Relaxed);
        self.tx.send(command).context("render thread stopped")
    }

    pub fn request_source_frame(
        &self,
        width: u32,
        height: u32,
        crop: pm_engine::crop::CropSettings,
    ) -> Result<()> {
        self.tx
            .send(Cmd::RenderSource {
                width: width.max(1),
                height: height.max(1),
                crop,
                epoch: self.epoch.load(Ordering::Acquire),
            })
            .context("render thread stopped")
    }

    pub fn pick_point_color(&self, x: f32, y: f32, params: AdjustParams) -> Result<()> {
        anyhow::ensure!(
            x.is_finite() && y.is_finite() && (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y),
            "point color coordinate outside photo"
        );
        self.tx
            .send(Cmd::PickPointColor {
                x,
                y,
                params,
                epoch: self.epoch.load(Ordering::Acquire),
            })
            .context("render thread stopped")
    }

    pub fn auto_straighten(&self, params: AdjustParams) -> Result<()> {
        self.tx
            .send(Cmd::AutoStraighten {
                params,
                epoch: self.epoch.load(Ordering::Acquire),
            })
            .context("render thread stopped")
    }

    pub fn apply_remove(&self, document: crate::remove::RemoveDocument) -> Result<()> {
        self.tx
            .send(Cmd::ApplyRemove { document })
            .context("render thread stopped")
    }

    pub fn apply_remove_checked(&self, document: crate::remove::RemoveDocument) -> Result<mpsc::Receiver<(crate::remove::RemoveDocument, Option<String>)>> {
        let (reply,receiver)=mpsc::sync_channel(1);
        self.tx.send(Cmd::ApplyRemoveChecked { document,epoch:self.current_epoch(),reply }).context("render thread stopped")?;
        Ok(receiver)
    }

    pub fn find_remove_dust(&self, sensitivity: u8) -> Result<mpsc::Receiver<Result<Vec<crate::remove::Spot>>>> {
        let (reply,receiver)=mpsc::sync_channel(1);
        self.tx.send(Cmd::FindRemoveDust { sensitivity,reply }).context("render thread stopped")?;
        Ok(receiver)
    }

    pub fn current_epoch(&self) -> u64 { self.epoch.load(Ordering::Acquire) }
    pub fn cancel_denoise(&self) {
        if let Ok(mut active)=self.denoise_cancel.lock() {if let Some(cancel)=active.take() {cancel.store(true,Ordering::Release);}}
    }
    pub fn prepare_denoise(&self,path:PathBuf)->Result<mpsc::Receiver<Result<()>>> {
        self.cancel_denoise();
        let cancelled=Arc::new(AtomicBool::new(false));
        *self.denoise_cancel.lock().map_err(|_|anyhow::anyhow!("denoise cancellation lock poisoned"))?=Some(cancelled.clone());
        let (reply,receiver)=mpsc::sync_channel(1);
        self.tx.send(Cmd::PrepareDenoise {path,epoch:self.current_epoch(),cancelled,reply}).context("render thread stopped")?;Ok(receiver)
    }
    pub fn apply_custom_masks(&self,document:pm_render_contract::CustomMaskDocument,diagnostic_slot:Option<u8>,crop:pm_engine::crop::CropSettings)->Result<mpsc::Receiver<Result<Option<Arc<RenderImage>>>>> {
        document.validate()?;
        let (reply,receiver)=mpsc::sync_channel(1);
        self.tx.send(Cmd::ApplyCustomMasks {document,diagnostic_slot,crop,epoch:self.current_epoch(),reply}).context("render thread stopped")?;
        Ok(receiver)
    }
    pub fn pick_mask_color(&self,source_point:[f32;2])->Result<mpsc::Receiver<Result<[f32;3]>>> {
        let (reply,receiver)=mpsc::sync_channel(1);
        self.tx.send(Cmd::PickMaskColor {source_point,epoch:self.current_epoch(),reply}).context("render thread stopped")?;Ok(receiver)
    }
    pub fn restore_custom_masks(&self,local_masks:&serde_json::Value,params:AdjustParams)->Result<()> {
        let document=custom_mask_document(local_masks)?;
        let _=self.apply_custom_masks(document,None,params.crop)?;
        self.submit_render(params,4096,4096)
    }


    pub fn visualize_remove(&self, threshold: Option<u8>, params: AdjustParams) -> Result<()> {
        self.tx.send(Cmd::VisualizeRemove { threshold,params }).context("render thread stopped")
    }

    pub fn refresh_remove_source(
        &self,
        document: crate::remove::RemoveDocument,
        index: usize,
        avoid: Option<crate::remove::Point>,
    ) -> Result<Vec<crate::remove::Point>> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .send(Cmd::RefreshRemoveSource {
                document,
                index,
                avoid,
                reply: reply_tx,
            })
            .context("render thread stopped")?;
        reply_rx.recv().context("render thread stopped")?
    }

    pub fn request_hires_region(
        &self,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        params: AdjustParams,
        identity: bool,
    ) -> Result<()> {
        self.tx
            .send(Cmd::RenderHiRes {
                origin_x,
                origin_y,
                width: width.max(1),
                height: height.max(1),
                params,
                identity,
                epoch: self.epoch.load(Ordering::Acquire),
            })
            .context("render thread stopped")
    }

    pub fn start_event_pump(
        &mut self,
        project_state: Entity<crate::state::ProjectState>,
        render_state: Entity<crate::state::RenderState>,
        editor_state: Entity<crate::state::EditorState>,
        export_state: Entity<ExportState>,
        cx: &mut App,
        grab_path: Option<PathBuf>,
    ) {
        let receiver = self.take_events();
        let command_tx = self.tx.clone();
        let current_source_epoch = self.epoch.clone();
        cx.spawn(async move |cx: &mut AsyncApp| {
            let mut epoch = 0;
            let mut final_edge = 4096;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                while let Ok(event) = receiver.try_recv() {
                    match event {
                        BridgeEvent::AutoStraighten {
                            result,
                            epoch: result_epoch,
                        } if result_epoch == epoch
                            && result_epoch == current_source_epoch.load(Ordering::Acquire) =>
                        {
                            cx.update_entity(&editor_state, |editor, cx| {
                                editor.auto_crop_result = Some(result);
                                cx.notify();
                            });
                        }
                        BridgeEvent::PointColor {
                            sample,
                            epoch: sample_epoch,
                        } if sample_epoch == epoch
                            && sample_epoch == current_source_epoch.load(Ordering::Acquire) =>
                        {
                            cx.update_entity(&editor_state, |editor, cx| {
                                let index = editor.params.point_count.clamp(0.0, 8.0) as usize;
                                if let Some(slot) = editor.params.point_colors.get_mut(index) {
                                    *slot = sample;
                                    editor.params.point_count = (index + 1) as f32;
                                    cx.notify();
                                }
                            });
                            cx.update_entity(&project_state, |project, cx| {
                                if let Some(index) = project.current {
                                    project.sync_from_editor_named(
                                        index,
                                        editor_state.read(cx),
                                        Some("点颜色采样"),
                                    );
                                }
                                cx.notify();
                            });
                            // The neutral sample changes metadata only; its first slider edit
                            // goes through the normal ordered sharp-render request slot.
                        }
                        BridgeEvent::Cleared { epoch: next } => {
                            epoch = next;
                            cx.update_entity(&render_state, |state, cx| {
                                if let Some(previous) = state.frame.take() {
                                    cx.drop_image(previous, None);
                                }
                                if let Some(previous) = state.source_frame.take() {
                                    cx.drop_image(previous, None);
                                }
                                for previous in [state.hires.take(), state.hires_source.take()]
                                    .into_iter()
                                    .flatten()
                                {
                                    cx.drop_image(previous, None);
                                }
                                *state = crate::state::RenderState::default();
                                cx.notify();
                            });
                            cx.update_entity(&editor_state, |state, cx| {
                                if let Some(previous) = state.mask_overlay.take() {
                                    cx.drop_image(previous, None);
                                }
                                state.mask_overlay_enabled = false;
                                state.mask_hover = None;
                                state.source_as_shot_kelvin = None;
                                cx.notify();
                            });
                        }
                        BridgeEvent::Loading { epoch: next } => {
                            epoch = next;
                            cx.update_entity(&render_state, |state, cx| {
                                if let Some(previous) = state.frame.take() {
                                    cx.drop_image(previous, None);
                                }
                                if let Some(previous) = state.source_frame.take() {
                                    cx.drop_image(previous, None);
                                }
                                for previous in [state.hires.take(), state.hires_source.take()]
                                    .into_iter()
                                    .flatten()
                                {
                                    cx.drop_image(previous, None);
                                }
                                state.frame_size = (0, 0);
                                state.source_frame_size = (0, 0);
                                state.last_gpu_ms = None;
                                state.engine_status = crate::state::EngineStatus::Loading;
                                state.analysis_status = crate::state::AnalysisStatus::Analyzing;
                                state.portrait_mask_faces = [-1; 4];
                                state.person_previews = [None, None, None, None];
                                cx.notify();
                            });
                            cx.update_entity(&editor_state, |editor, cx| {
                                if editor.inspector_tab == crate::state::InspectorTab::Crop {
                                    editor.inspector_tab = crate::state::InspectorTab::Adjust;
                                    cx.notify();
                                }
                            });
                        }
                        BridgeEvent::SourceLoaded {
                            size,
                            histogram,
                            as_shot_kelvin,
                            epoch: next,
                        } => {
                            epoch = next;
                            final_edge = size.0.max(size.1).clamp(1, 4096);
                            cx.update_entity(&render_state, |state, cx| {
                                state.source_size = size;
                                state.histogram = histogram;
                                state.engine_status = crate::state::EngineStatus::Loading;
                                state.analysis_status = crate::state::AnalysisStatus::Analyzing;
                                state.portrait_mask_faces = [-1; 4];
                                cx.notify();
                            });
                            cx.update_entity(&editor_state, |state, cx| {
                                state.source_as_shot_kelvin = as_shot_kelvin;
                                cx.notify();
                            });
                        }
                        BridgeEvent::AnalysisReady {
                            person_count,
                            mask_faces,
                            person_previews,
                            epoch: next,
                        } if next == epoch => {
                            let previews = person_previews.map(|bytes| {
                                bytes.map(|bytes| {
                                    Arc::new(Image::from_bytes(ImageFormat::Jpeg, bytes))
                                })
                            });
                            cx.update_entity(&render_state, |state, cx| {
                                state.analysis_status =
                                    crate::state::AnalysisStatus::Ready { person_count };
                                state.portrait_mask_faces = mask_faces;
                                state.person_previews = previews;
                                cx.notify();
                            });
                        }
                        BridgeEvent::AnalysisFailed {
                            message,
                            epoch: next,
                        } if next == epoch => {
                            eprintln!("[pixelmaster] analysis unavailable: {message}");
                            cx.update_entity(&render_state, |state, cx| {
                                state.analysis_status =
                                    crate::state::AnalysisStatus::Unavailable(message);
                                state.portrait_mask_faces = [-1; 4];
                                state.person_previews = [None, None, None, None];
                                cx.notify();
                            });
                        }
                        BridgeEvent::SidecarDegraded { failed } => {
                            eprintln!("[pixelmaster] analysis degraded, sidecars failed: {failed}");
                            cx.update_entity(&render_state, |state, cx| {
                                state.analysis_status =
                                    crate::state::AnalysisStatus::Degraded(failed.clone());
                                cx.notify();
                            });
                        }
                        BridgeEvent::Frame {
                            image,
                            gpu_ms,
                            width,
                            height,
                            crop,
                            epoch: frame_epoch,
                            diagnostic,
                        } if frame_epoch == epoch => {
                            if let Some(path) = grab_path.as_ref() {
                                if width.max(height) >= final_edge {
                                    match grab_png(&image, width, height, path) {
                                        Ok(()) => {
                                            eprintln!(
                                                "[pixelmaster] grab saved {}",
                                                path.display()
                                            );
                                            std::process::exit(0);
                                        }
                                        Err(error) => {
                                            eprintln!("[pixelmaster] grab failed: {error}");
                                            std::process::exit(2);
                                        }
                                    }
                                }
                            }
                            let histogram_bins = image
                                .as_bytes(0)
                                .map(|bytes| histogram_bins(bytes, width, height));
                            cx.update_entity(&render_state, |state, cx| {
                                if let Some(previous) = state.frame.replace(image) {
                                    cx.drop_image(previous, None);
                                }
                                state.frame_size = (width, height);
                                state.remove_diagnostic = diagnostic;
                                if state.frame_crop != crop {
                                    for previous in [state.hires.take(), state.hires_source.take()]
                                        .into_iter()
                                        .flatten()
                                    {
                                        cx.drop_image(previous, None);
                                    }
                                }
                                state.frame_crop = crop;
                                state.histogram_bins = histogram_bins;
                                state.last_gpu_ms = Some(gpu_ms);
                                state.engine_status = crate::state::EngineStatus::Ready;
                                state.frame_at = Some(std::time::Instant::now());
                                state.trim_view_stages(cx);
                                // Keep the existing native-resolution window while
                                // its replacement renders; never flash the softer base.
                                // 只在完全没有原图层时取一次；尺寸变化的 identity
                                // 预览由画布按需（按住对比）取，避免每次 settle
                                // 后白白多渲一张 4096。
                                let need_source =
                                    state.source_frame.is_none() || state.source_frame_crop != crop;
                                cx.refresh_windows();
                                cx.notify();
                                if need_source {
                                    let _ = command_tx.send(Cmd::RenderSource {
                                        width,
                                        height,
                                        crop,
                                        epoch: frame_epoch,
                                    });
                                }
                            });
                        }
                        BridgeEvent::SourceFrame {
                            image,
                            width,
                            height,
                            crop,
                            epoch: frame_epoch,
                        } if frame_epoch == epoch => {
                            cx.update_entity(&render_state, |state, cx| {
                                if crop != state.frame_crop {
                                    return;
                                }
                                if let Some(previous) = state.source_frame.replace(image) {
                                    cx.drop_image(previous, None);
                                }
                                state.source_frame_size = (width, height);
                                state.source_frame_crop = crop;
                                if let Some(previous) = state.hires_source.take() {
                                    cx.drop_image(previous, None);
                                }
                                state.trim_view_stages(cx);
                                cx.refresh_windows();
                                cx.notify();
                            });
                        }
                        BridgeEvent::HiResFrame {
                            image,
                            origin_x,
                            origin_y,
                            width,
                            height,
                            identity,
                            epoch: frame_epoch,
                        } if frame_epoch == epoch => {
                            cx.update_entity(&render_state, |state, cx| {
                                if identity {
                                    if let Some(previous) = state.hires_source.replace(image) {
                                        cx.drop_image(previous, None);
                                    }
                                    state.hires_source_rect = [origin_x, origin_y, width, height];
                                } else {
                                    if let Some(previous) = state.hires.replace(image) {
                                        cx.drop_image(previous, None);
                                    }
                                    state.hires_rect = [origin_x, origin_y, width, height];
                                }
                                state.trim_view_stages(cx);
                                cx.refresh_windows();
                                cx.notify();
                            });
                        }
                        BridgeEvent::HiResFrame { .. } => {}
                        BridgeEvent::MaskOverlay(image) => {
                            cx.update_entity(&editor_state, |state, cx| {
                                if state.inspector_tab==crate::state::InspectorTab::CustomMasks {return;}
                                if let Some(previous) = state.mask_overlay.replace(image) {
                                    cx.drop_image(previous, None);
                                }
                                cx.refresh_windows();
                                cx.notify();
                            });
                        }
                        BridgeEvent::Error(message) => {
                            eprintln!("[pixelmaster] render error: {message}");
                            cx.update_entity(&render_state, |state, cx| {
                                state.engine_status.record_error(message);
                                cx.notify();
                            });
                        }
                        BridgeEvent::ExportProgress {
                            index,
                            total,
                            path,
                            output,
                            progress,
                            ok,
                            reason,
                        } => {
                            cx.update_entity(&export_state, |state, cx| {
                                if let Some(job) = state.jobs.get_mut(index) {
                                    job.progress = progress;
                                    job.started = true;
                                    job.ok = ok;
                                    job.reason = reason;
                                    job.output = output;
                                } else {
                                    state.jobs.push(crate::state::ExportJob {
                                        path,
                                        output,
                                        progress,
                                        started: true,
                                        ok,
                                        reason,
                                    });
                                }
                                state.running = !(index + 1 == total && progress >= 1.0);
                                cx.notify();
                            });
                        }
                        BridgeEvent::AnalysisReady { .. }
                        | BridgeEvent::AutoStraighten { .. }
                        | BridgeEvent::PointColor { .. }
                        | BridgeEvent::AnalysisFailed { .. }
                        | BridgeEvent::Frame { .. }
                        | BridgeEvent::SourceFrame { .. } => {}
                    }
                }
            }
        })
        .detach();
    }
}

fn render_loop(
    command_rx: mpsc::Receiver<Cmd>,
    event_tx: mpsc::Sender<BridgeEvent>,
    latest: Arc<Mutex<Option<RenderRequest>>>,
    epoch: Arc<AtomicU64>,
    analysis_tx: mpsc::Sender<AnalysisRequest>,
) {
    let mut engine: Option<LoadedEngine> = None;
    let mut last_request: Option<RenderRequest> = None;
    let mut last_loaded: Option<PathBuf> = None;
    let mut last_analysis: Option<PhotoAnalysis> = None;
    let mut export_viewed:Option<ViewedExport>=None;
    while let Ok(command) = command_rx.recv() {
        match command {
            Cmd::PrepareDenoise {path,epoch,cancelled,reply}=>{let _=reply.send(prepare_denoise(engine.as_ref(),&path,epoch,&cancelled));}
            Cmd::PickMaskColor {source_point,epoch,reply}=>{let _=reply.send(pick_mask_color(engine.as_ref(),source_point,epoch));}
            Cmd::ApplyCustomMasks {document,diagnostic_slot,crop,epoch:request_epoch,reply}=>{
                let _=reply.send(apply_custom_masks(engine.as_ref(),document,diagnostic_slot,crop,request_epoch));
            }
            Cmd::ApplyRemoveChecked { document,epoch: request_epoch,reply } => {
                replay_remove_checked(engine.as_ref(),document,request_epoch,reply);
            }
            Cmd::FindRemoveDust { sensitivity,reply } => {
                let _=reply.send(find_remove_dust(engine.as_ref(),sensitivity));
            }
            Cmd::VisualizeRemove { threshold,params } => {
                set_remove_visualization(&mut engine,&event_tx,&epoch,threshold,params);
            }
            Cmd::AutoStraighten {
                mut params,
                epoch: result_epoch,
            } => {
                if result_epoch == epoch.load(Ordering::Acquire) {
                    if let Some(product) =
                        engine.as_ref().filter(|e| e.source_epoch == result_epoch)
                    {
                        params.crop = Default::default();
                        params.grain_amount = 0.0;
                        params.vignette = 0.0;
                        params.apply_curve = 0.0;
                        let result = (|| -> Result<f64> {
                            let (w, h) = preview_dimensions(
                                product.source_size().context("no source")?,
                                384,
                            );
                            let frame = product.render_rgba(w, h, &params)?;
                            pm_engine::auto_geometry::straighten_angle(&frame.rgba, w, h)
                        })()
                        .map_err(|error| format!("{error:#}"));
                        if result_epoch == epoch.load(Ordering::Acquire) {
                            let _ = event_tx.send(BridgeEvent::AutoStraighten {
                                result,
                                epoch: result_epoch,
                            });
                        }
                    }
                }
            }
            Cmd::PickPointColor {
                x,
                y,
                params,
                epoch: sample_epoch,
            } => {
                if sample_epoch == epoch.load(Ordering::Acquire) {
                    if let Some(product) =
                        engine.as_ref().filter(|e| e.source_epoch == sample_epoch)
                    {
                        match point_color_probe(product, x, y, params) {
                            Ok(sample) if sample_epoch == epoch.load(Ordering::Acquire) => {
                                let _ = event_tx.send(BridgeEvent::PointColor {
                                    sample,
                                    epoch: sample_epoch,
                                });
                            }
                            Ok(_) => {}
                            Err(error) => {
                                let _ = event_tx
                                    .send(BridgeEvent::Error(format!("point color: {error:#}")));
                            }
                        }
                    }
                }
            }
            Cmd::ClearSource { epoch } => {
                engine = None;
                last_request = None;
                last_loaded = None;
                last_analysis = None;
                let _ = event_tx.send(BridgeEvent::Cleared { epoch });
            }
            Cmd::LoadSource {
                path,
                epoch: source_epoch,
            } => {
                last_analysis = None;
                // 不清 latest 槽：UI 侧 load_source() 已清；此处再清会与随后的
                // submit_render 写槽竞争，把新源首帧请求抹掉。旧 epoch 请求由
                // render_one 的 epoch guard 丢弃。
                let _ = event_tx.send(BridgeEvent::Loading {
                    epoch: source_epoch,
                });
                let result = load_source(&mut engine, &event_tx, &path, source_epoch, &analysis_tx);
                if let Err(error) = result {
                    engine = None;
                    last_loaded = None;
                    last_request = None;
                    let _ = event_tx.send(BridgeEvent::Error(format!("{error:#}")));
                } else {
                    last_loaded = Some(path);
                }
            }
            Cmd::RenderSource {
                width,
                height,
                crop,
                epoch: source_epoch,
            } => {
                render_source(
                    &engine,
                    &event_tx,
                    &epoch,
                    width,
                    height,
                    crop,
                    source_epoch,
                );
            }
            Cmd::RenderHiRes {
                origin_x,
                origin_y,
                width,
                height,
                params,
                identity,
                epoch: source_epoch,
            } => {
                render_hires(
                    &engine,
                    &event_tx,
                    &epoch,
                    origin_x,
                    origin_y,
                    width,
                    height,
                    &params,
                    identity,
                    source_epoch,
                );
            }
            Cmd::SetCurve { channel, points } => {
                let Some(product) = engine.as_ref() else {
                    let _ = event_tx.send(BridgeEvent::Error("no source loaded".into()));
                    continue;
                };
                if let Err(error) = product.set_curve_points(channel, &points) {
                    let _ = event_tx.send(BridgeEvent::Error(format!("set curve: {error}")));
                }
            }
            Cmd::ApplyRemove { document } => {
                if let Err(error) = apply_remove_document(engine.as_ref(), &document) {
                    let _ = event_tx.send(BridgeEvent::Error(format!("移除修复: {error:#}")));
                }
            }
            Cmd::RefreshRemoveSource {
                document,
                index,
                avoid,
                reply,
            } => {
                let result = (|| -> Result<Vec<crate::remove::Point>> {
                    let product = engine.as_ref().context("no source loaded")?;
                    let spot = document.spots.get(index).context("移除操作不存在")?;
                    let (source_id, source_revision, inpaint_revision) = product.repair_state()?;
                    let (width, height) = product.source_size().context("no source loaded")?;
                    let rect = spot.target_roi([width, height], 4.0)?;
                    let points = spot
                        .points
                        .iter()
                        .map(|p| [p.x * width as f32, p.y * height as f32])
                        .collect();
                    let op = pm_render_contract::RemoveOperation {
                        source_id,
                        source_revision,
                        inpaint_revision,
                        rect,
                        points,
                        mode: 2,
                        radius: (spot.radius * width.max(height) as f32).max(1.0),
                        feather: spot.feather / 100.0,
                        opacity: spot.opacity / 100.0,
                        offset: [0.0, 0.0],
                        eye: None,
                    };
                    let scores = product.remove_scores(&op)?;
                    crate::remove::ranked_source_offsets(&scores, spot, [width, height], avoid)
                })();
                let _ = reply.send(result);
            }
            Cmd::SetLocalCurve {
                record,
                channel,
                points,
            } => {
                let Some(product) = engine.as_ref() else {
                    let _ = event_tx.send(BridgeEvent::Error("no source loaded".into()));
                    continue;
                };
                if let Err(error) = product.set_local_curve_points(record, channel, &points) {
                    let _ = event_tx.send(BridgeEvent::Error(format!("set local curve: {error}")));
                }
            }
            Cmd::SetFaceMask {
                width,
                height,
                rgba,
            } => {
                let Some(product) = engine.as_ref() else {
                    let _ = event_tx.send(BridgeEvent::Error("no source loaded".into()));
                    continue;
                };
                if let Err(error) = product.set_face_mask_rgba(width, height, &rgba) {
                    let _ = event_tx.send(BridgeEvent::Error(format!("set face mask: {error}")));
                } else {
                    let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(mask_render_image(
                        rgba, width, height,
                    ))));
                }
            }
            Cmd::SetLocalMaskBank {
                width,
                height,
                channels,
                data,
            } => {
                let Some(product) = engine.as_ref() else {
                    let _ = event_tx.send(BridgeEvent::Error("no source loaded".into()));
                    continue;
                };
                if let Err(error) = product.set_local_mask_bank(width, height, channels, &data) {
                    let _ = event_tx.send(BridgeEvent::Error(format!("set local mask: {error}")));
                }
            }
            Cmd::SetInpaintPatches { patches } => {
                let Some(product) = engine.as_ref() else {
                    let _ = event_tx.send(BridgeEvent::Error("no source loaded".into()));
                    continue;
                };
                let refs = patches
                    .iter()
                    .map(|(rect, rgba)| (*rect, rgba.as_slice()))
                    .collect::<Vec<_>>();
                if let Err(error) = replace_automatic_inpaint_patches(product, &refs) {
                    let _ =
                        event_tx.send(BridgeEvent::Error(format!("set inpaint patches: {error}")));
                }
            }
            Cmd::SetGeometryAnchors { faces } => {
                let Some(product) = engine.as_ref() else {
                    let _ = event_tx.send(BridgeEvent::Error("no source loaded".into()));
                    continue;
                };
                if let Err(error) = product.set_geometry_anchors(&faces) {
                    let _ =
                        event_tx.send(BridgeEvent::Error(format!("set geometry anchors: {error}")));
                }
            }
            Cmd::RefreshGeometry { params } => {
                if let Some(analysis) = last_analysis.as_ref() {
                    if let Some(product) = engine.as_ref() {
                        if let Err(error) = upload_geometry(product, analysis, &params) {
                            let _ = event_tx
                                .send(BridgeEvent::Error(format!("set geometry anchors: {error}")));
                        }
                        settle_render(&engine, &event_tx, &epoch, &latest, &mut last_request);
                    }
                }
            }
            Cmd::RefreshLocalOverlay { mask, semantic } => {
                if let Some(analysis) = last_analysis.as_ref() {
                    publish_local_overlay(analysis, mask, semantic, &event_tx);
                }
            }
            Cmd::RefreshFaceMask { active_face } => {
                if let (Some(analysis), Some(product)) = (last_analysis.as_ref(), engine.as_ref()) {
                    if let Some((width, height, rgba)) = portrait_mask(analysis, active_face) {
                        if let Err(error) = product.set_face_mask_rgba(width, height, &rgba) {
                            let _ = event_tx
                                .send(BridgeEvent::Error(format!("set face mask: {error}")));
                        } else {
                            let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(
                                mask_render_image(rgba, width, height),
                            )));
                            eprintln!(
                                "[pixelmaster] sidecar upload face_mask_rgba {}x{}",
                                width, height
                            );
                            settle_render(&engine, &event_tx, &epoch, &latest, &mut last_request);
                        }
                    }
                }
            }
            Cmd::ApplyAnalysis {
                epoch: result_epoch,
                analysis,
            } => {
                apply_analysis_command(
                    result_epoch,
                    analysis,
                    &engine,
                    &event_tx,
                    &epoch,
                    &latest,
                    &mut last_request,
                    &mut last_analysis,
                );
            }
            Cmd::AnalysisFailed {
                epoch: result_epoch,
                message,
            } => {
                if result_epoch == epoch.load(Ordering::Acquire) {
                    eprintln!("[pixelmaster] analysis failed epoch={result_epoch}: {message}");
                    let _ = event_tx.send(BridgeEvent::AnalysisFailed {
                        message,
                        epoch: result_epoch,
                    });
                }
            }
            Cmd::Export {
                input,
                output,
                params,
                curves,
                local_curves,
                remove,
                custom_masks,
                index,
                total,
            } => {
                process_export(
                    input,
                    output,
                    params,
                    curves,
                    local_curves,
                    remove,
                    custom_masks,
                    index,
                    total,
                    &event_tx,
                    &mut engine,
                    &epoch,
                    &latest,
                    &mut last_loaded,
                    &mut last_request,
                    &analysis_tx,
                    &mut export_viewed,
                );
            }
            Cmd::Render(command_stage) => {
                let pending = take_render_request(
                    &latest,
                    engine.as_ref().map_or(0, |engine| engine.source_epoch),
                    command_stage,
                );
                // Render commands are wakeups; a newer request may have consumed their slot.
                if let Some(request) = pending {
                    last_request = Some(request.clone());
                    render_one(&engine, &event_tx, &epoch, request);
                }
            }
        }
    }
}

fn process_export(
    input: PathBuf,
    output: PathBuf,
    params: AdjustParams,
    curves: CurveBank,
    local_curves: HashMap<u8, CurveBank>,
    remove: crate::remove::RemoveDocument,
    custom_masks:pm_render_contract::CustomMaskDocument,
    index: usize,
    total: usize,
    event_tx: &mpsc::Sender<BridgeEvent>,
    engine: &mut Option<LoadedEngine>,
    epoch: &Arc<AtomicU64>,
    latest: &Arc<Mutex<Option<RenderRequest>>>,
    last_loaded: &mut Option<PathBuf>,
    last_request: &mut Option<RenderRequest>,
    analysis_tx: &mpsc::Sender<AnalysisRequest>,
    export_viewed:&mut Option<ViewedExport>,
) {
    if index == 0 {
        // 队列首项：记录用户正在查看的照片（而非任一被导出的照片）。
        *export_viewed = last_loaded.clone().map(|path| {
            ViewedExport {path,
                epoch:engine.as_ref().map_or(0,|engine|engine.source_epoch),
                remove:engine.as_ref().and_then(|e|e.accepted_remove.lock().ok().map(|d|d.clone())).unwrap_or_default(),
                request:last_request.clone(),
                custom_masks:engine.as_ref().and_then(|e|e.accepted_custom_masks.lock().ok().map(|m|m.clone())).unwrap_or_default(),
                curves:std::array::from_fn(|channel|engine.as_ref().map(|e|e.get_curve_points(channel as u8)).unwrap_or_else(||vec![(0.0,0.0),(1.0,1.0)])),
                local_curves:engine.as_ref().and_then(|e|e.local_curve_points_snapshot().ok()).unwrap_or_default(),
            }
        });
    }
    if let Some(viewed) = export_viewed.as_mut() {
        if viewed.path == input {
            viewed.remove=remove.clone();
            viewed.custom_masks=custom_masks.clone();
        }
    }
    let _ = event_tx.send(BridgeEvent::ExportProgress {
        index,
        total,
        path: input.clone(),
        output: output.clone(),
        progress: 0.0,
        ok: true,
        reason: None,
    });
    let result = export_one(
        engine,
        &input,
        &output,
        &params,
        &curves,
        &local_curves,
        &remove,
        &custom_masks,
        last_loaded,
        analysis_tx,
        epoch.load(Ordering::Acquire),
    );
    let ok = result.is_ok();
    let reason = result.as_ref().err().map(|error| format!("{error:#}"));
    if let Some(error) = result.as_ref().err() {
        eprintln!("[pixelmaster] export failed: {error:#}");
    } else {
        eprintln!(
            "[pixelmaster] export complete index={index} output={}",
            output.display()
        );
    }
    let _ = event_tx.send(BridgeEvent::ExportProgress {
        index,
        total,
        path: input,
        output,
        progress: 1.0,
        ok,
        reason,
    });
    if index + 1 != total {
        return;
    }
    let Some(viewed) = export_viewed.take() else {
        return;
    };
    let current_epoch = epoch.load(Ordering::Acquire);
    if current_epoch != viewed.epoch {
        return;
    }
    if load_source(engine, event_tx, &viewed.path, current_epoch, analysis_tx).is_ok() {
        *last_loaded=Some(viewed.path.clone());
        let product=engine.as_ref().unwrap();
        let restoration=(||->Result<()> {
            for (channel,points) in viewed.curves.iter().enumerate() {product.set_curve_points(channel as u8,points)?;}
            for (record,bank) in &viewed.local_curves {
                for (channel,points) in bank.iter().enumerate() {product.set_local_curve_points(*record,channel as u8,points)?;}
            }
            Ok(())
        })();
        if let Err(error)=restoration {let _=event_tx.send(BridgeEvent::Error(format!("恢复导出前曲线：{error:#}")));}
        if viewed.custom_masks.requires_semantics() {
            *product.accepted_custom_masks.lock().expect("accepted mask lock")=viewed.custom_masks;
        } else if let Err(error)=product.set_custom_mask_document(viewed.custom_masks.clone(),None) {
            let _=event_tx.send(BridgeEvent::Error(format!("恢复导出前基础蒙版：{error:#}")));
        } else {
            *product.accepted_custom_masks.lock().expect("accepted mask lock")=viewed.custom_masks;
        }
            if let Err(error) = apply_remove_document(engine.as_ref(), &viewed.remove) {
                let _ = event_tx.send(BridgeEvent::Error(format!(
                    "恢复导出前的移除修复: {error:#}"
                )));
            }
        *last_request = viewed.request
            .or_else(|| latest.lock().expect("latest render lock").take())
            .or_else(|| last_request.clone())
            .map(|mut request| {
                request.epoch = current_epoch;
                request
            });
        if let Some(request) = last_request.clone() {
            render_one(engine, event_tx, epoch, request);
        }
    }
}

fn process_non_render(
    command: Cmd,
    engine: &mut Option<LoadedEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    latest: &Arc<Mutex<Option<RenderRequest>>>,
    epoch: &Arc<AtomicU64>,
    last_loaded: &mut Option<PathBuf>,
    last_request: &mut Option<RenderRequest>,
    last_analysis: &mut Option<PhotoAnalysis>,
    analysis_tx: &mpsc::Sender<AnalysisRequest>,
    export_viewed:&mut Option<ViewedExport>,
) {
    match command {
        Cmd::PrepareDenoise {path,epoch,cancelled,reply}=>{let _=reply.send(prepare_denoise(engine.as_ref(),&path,epoch,&cancelled));}
        Cmd::PickMaskColor {source_point,epoch,reply}=>{let _=reply.send(pick_mask_color(engine.as_ref(),source_point,epoch));}
        Cmd::ApplyCustomMasks {document,diagnostic_slot,crop,epoch:request_epoch,reply}=>{
            let _=reply.send(apply_custom_masks(engine.as_ref(),document,diagnostic_slot,crop,request_epoch));
        }
        Cmd::ApplyRemoveChecked { document,epoch: request_epoch,reply } => {
            replay_remove_checked(engine.as_ref(),document,request_epoch,reply);
        }
        Cmd::FindRemoveDust { sensitivity,reply } => {
            let _=reply.send(find_remove_dust(engine.as_ref(),sensitivity));
        }
        Cmd::VisualizeRemove { threshold,params } => {
            set_remove_visualization(engine,event_tx,epoch,threshold,params);
        }
        Cmd::ClearSource { epoch } => {
            *engine = None;
            *last_request = None;
            *last_loaded = None;
            *last_analysis = None;
            let _ = event_tx.send(BridgeEvent::Cleared { epoch });
        }
        Cmd::LoadSource {
            path,
            epoch: source_epoch,
        } => {
            *last_analysis = None;
            let _ = event_tx.send(BridgeEvent::Loading {
                epoch: source_epoch,
            });
            match load_source(engine, event_tx, &path, source_epoch, analysis_tx) {
                Ok(()) => *last_loaded = Some(path),
                Err(error) => {
                    *engine = None;
                    *last_loaded = None;
                    *last_request = None;
                    let _ = event_tx.send(BridgeEvent::Error(format!("{error:#}")));
                }
            }
        }
        Cmd::Render(_) | Cmd::PickPointColor { .. } | Cmd::AutoStraighten { .. } => {}
        Cmd::ApplyRemove { document } => {
            if let Err(error) = apply_remove_document(engine.as_ref(), &document) {
                let _ = event_tx.send(BridgeEvent::Error(format!("移除修复: {error:#}")));
            }
        }
        Cmd::RefreshRemoveSource {
            document,
            index,
            avoid,
            reply,
        } => {
            let result = (|| -> Result<Vec<crate::remove::Point>> {
                let product = engine.as_ref().context("no source loaded")?;
                let spot = document.spots.get(index).context("移除操作不存在")?;
                let (source_id, source_revision, inpaint_revision) = product.repair_state()?;
                let (width, height) = product.source_size().context("no source loaded")?;
                let rect = spot.target_roi([width, height], 4.0)?;
                let points = spot
                    .points
                    .iter()
                    .map(|p| [p.x * width as f32, p.y * height as f32])
                    .collect();
                let op = pm_render_contract::RemoveOperation {
                    source_id,
                    source_revision,
                    inpaint_revision,
                    rect,
                    points,
                    mode: 2,
                    radius: (spot.radius * width.max(height) as f32).max(1.0),
                    feather: spot.feather / 100.0,
                    opacity: spot.opacity / 100.0,
                    offset: [0.0, 0.0],
                    eye: None,
                };
                let scores = product.remove_scores(&op)?;
                crate::remove::ranked_source_offsets(&scores, spot, [width, height], avoid)
            })();
            let _ = reply.send(result);
        }
        Cmd::RenderSource {
            width,
            height,
            crop,
            epoch: source_epoch,
        } => render_source(engine, event_tx, epoch, width, height, crop, source_epoch),
        Cmd::RenderHiRes {
            origin_x,
            origin_y,
            width,
            height,
            params,
            identity,
            epoch: source_epoch,
        } => render_hires(
            engine,
            event_tx,
            epoch,
            origin_x,
            origin_y,
            width,
            height,
            &params,
            identity,
            source_epoch,
        ),
        Cmd::SetCurve { channel, points } => {
            if let Some(product) = engine.as_ref() {
                let _ = product.set_curve_points(channel, &points);
            }
        }
        Cmd::SetLocalCurve {
            record,
            channel,
            points,
        } => {
            if let Some(product) = engine.as_ref() {
                let _ = product.set_local_curve_points(record, channel, &points);
            }
        }
        Cmd::SetFaceMask {
            width,
            height,
            rgba,
        } => {
            if let Some(product) = engine.as_ref() {
                if product.set_face_mask_rgba(width, height, &rgba).is_ok() {
                    let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(mask_render_image(
                        rgba, width, height,
                    ))));
                }
            }
        }
        Cmd::SetLocalMaskBank {
            width,
            height,
            channels,
            data,
        } => {
            if let Some(product) = engine.as_ref() {
                let _ = product.set_local_mask_bank(width, height, channels, &data);
            }
        }
        Cmd::SetInpaintPatches { patches } => {
            if let Some(product) = engine.as_ref() {
                let refs = patches
                    .iter()
                    .map(|(rect, rgba)| (*rect, rgba.as_slice()))
                    .collect::<Vec<_>>();
                let _ = replace_automatic_inpaint_patches(product, &refs);
            }
        }
        Cmd::SetGeometryAnchors { faces } => {
            if let Some(product) = engine.as_ref() {
                let _ = product.set_geometry_anchors(&faces);
            }
        }
        Cmd::RefreshGeometry { params } => {
            if let (Some(product), Some(analysis)) = (engine.as_ref(), last_analysis.as_ref()) {
                let _ = upload_geometry(product, analysis, &params);
                settle_render(engine, event_tx, epoch, latest, last_request);
            }
        }
        Cmd::RefreshLocalOverlay { mask, semantic } => {
            if let Some(analysis) = last_analysis.as_ref() {
                publish_local_overlay(analysis, mask, semantic, event_tx);
            }
        }
        Cmd::RefreshFaceMask { active_face } => {
            if let (Some(analysis), Some(product)) = (last_analysis.as_ref(), engine.as_ref()) {
                if let Some((width, height, rgba)) = portrait_mask(analysis, active_face) {
                    if product.set_face_mask_rgba(width, height, &rgba).is_ok() {
                        let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(
                            mask_render_image(rgba, width, height),
                        )));
                        settle_render(engine, event_tx, epoch, latest, last_request);
                    }
                }
            }
        }
        Cmd::ApplyAnalysis {
            epoch: result_epoch,
            analysis,
        } => apply_analysis_command(
            result_epoch,
            analysis,
            engine,
            event_tx,
            epoch,
            latest,
            last_request,
            last_analysis,
        ),
        Cmd::AnalysisFailed {
            epoch: result_epoch,
            message,
        } => {
            if result_epoch == epoch.load(Ordering::Acquire) {
                let _ = event_tx.send(BridgeEvent::AnalysisFailed {
                    message,
                    epoch: result_epoch,
                });
            }
        }
        Cmd::Export {
            input,
            output,
            params,
            curves,
            local_curves,
            remove,
            custom_masks,
            index,
            total,
        } => {
            process_export(
                input,
                output,
                params,
                curves,
                local_curves,
                remove,
                custom_masks,
                index,
                total,
                event_tx,
                engine,
                epoch,
                latest,
                last_loaded,
                last_request,
                analysis_tx,
                export_viewed,
            );
        }
    }
}

fn load_source(
    engine: &mut Option<LoadedEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    path: &PathBuf,
    epoch: u64,
    analysis_tx: &mpsc::Sender<AnalysisRequest>,
) -> Result<()> {
    if engine.is_none() {
        *engine = Some(LoadedEngine::spawn()?);
    }
    eprintln!(
        "[pixelmaster] engine load source epoch={epoch} path={}",
        path.display()
    );
    let product = engine.as_ref().expect("engine initialized");
    let decoded =
        pm_engine::decode_file(path).with_context(|| format!("decode {}", path.display()))?;
    product.load_source(&decoded).context("load source")?;
    product.semantic_masks_ready.store(false,Ordering::Release);
    *product.source_path.lock().map_err(|_|anyhow::anyhow!("source path lock poisoned"))?=Some(path.clone());
    let histogram = product
        .source_rgb_statistics(SourceRgbStatisticsRegion::WholeSourceAnalysis)
        .ok();
    let size = product
        .source_size()
        .unwrap_or((decoded.width, decoded.height));
    let as_shot_kelvin = decoded
        .as_shot_wb
        .map(|wb| wb.kelvin)
        .or_else(|| (decoded.encoding == pm_engine::SourceEncoding::LinearSrgb).then_some(6500.0));
    engine.as_mut().expect("engine initialized").source_epoch = epoch;
    engine.as_mut().expect("engine initialized").remove_visualize = None;
    *engine.as_ref().unwrap().accepted_remove.lock().expect("accepted Remove lock")=Default::default();
    *engine.as_ref().unwrap().accepted_custom_masks.lock().expect("accepted mask lock")=Default::default();
    let _ = event_tx.send(BridgeEvent::SourceLoaded {
        size,
        histogram,
        as_shot_kelvin,
        epoch,
    });
    analysis_tx
        .send(AnalysisRequest {
            path: path.clone(),
            epoch,
            reply: None,
        })
        .context("analysis thread stopped")?;
    Ok(())
}

fn requires_analysis(params: &AdjustParams) -> bool {
    [
        params.skin_smooth,
        params.neutral_gray_stereoscopic,
        params.blemish,
        params.deoil,
        params.skin_texture,
        params.skin_glow,
        params.skin_whiten,
        params.skin_ruddy,
        params.skin_temperature,
        params.skin_tint,
        params.face_bright,
        params.face_skin_uniform,
        params.body_skin_uniform,
        params.dark_circle,
        params.teeth_white,
        params.eye_bright,
        params.eye_red,
        params.face_slim,
        params.face_small,
        params.v_face,
        params.chin_len,
        params.chin_sharp,
        params.eye_size,
        params.eye_dist,
        params.nose_size,
        params.mouth_size,
        params.mouth_width,
        params.lt_mask,
    ]
    .iter()
    .any(|value| value.abs() > f32::EPSILON)
        || params
            .lt_adjustment_bank
            [..pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS*12].iter()
            .any(|value| value.abs() > f32::EPSILON)
        || params
            .lt_hsl_bank
            [..pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS*24].iter()
            .any(|value| value.abs() > f32::EPSILON)
        || params.lt_curve_active[..pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS].iter().any(|value| *value != 0)
}

fn export_one(
    engine: &mut Option<LoadedEngine>,
    input: &PathBuf,
    output: &PathBuf,
    params: &AdjustParams,
    curves: &CurveBank,
    local_curves: &HashMap<u8, CurveBank>,
    remove: &crate::remove::RemoveDocument,
    custom_masks:&pm_render_contract::CustomMaskDocument,
    last_loaded: &mut Option<PathBuf>,
    analysis_tx: &mpsc::Sender<AnalysisRequest>,
    epoch: u64,
) -> Result<()> {
    if engine.is_none() {
        *engine = Some(LoadedEngine::spawn()?);
    }
    engine.as_mut().expect("engine initialized").source_epoch = 0;
    let product = engine.as_ref().expect("engine initialized");
    // A repair-bearing export must reload even when the same photo was just
    // viewed/exported: loading clears the prior cumulative repair sidecar. The
    // accepted revision check also covers a later export of the same source
    // with an empty Remove document after an earlier repair-bearing export.
    let has_accepted_repair = product
        .repair_state()
        .map(|(_, _, revision)| revision != 0)
        .unwrap_or(true);
    if last_loaded.as_ref() != Some(input) || !remove.spots.is_empty() || has_accepted_repair {
        let decoded =
            pm_engine::decode_file(input).with_context(|| format!("decode {}", input.display()))?;
        product
            .load_source(&decoded)
            .context("load export source")?;
        *product.source_path.lock().map_err(|_|anyhow::anyhow!("source path lock poisoned"))?=Some(input.clone());
        *last_loaded = Some(input.clone());
    }
    if params.ai_denoise_amount>0.0 {
        prepare_denoise_with_cancel(Some(product),input,0,||false).context("prepare AI denoise for export")?;
    }
    if requires_analysis(params) || custom_masks.requires_semantics() {
        let (reply, response) = mpsc::channel();
        analysis_tx
            .send(AnalysisRequest {
                path: input.clone(),
                epoch,
                reply: Some(reply),
            })
            .context("export analysis thread stopped")?;
        let analysis = response
            .recv_timeout(Duration::from_secs(180))
            .context("export analysis did not complete")??;
        let failures = upload_analysis_sidecars(product, &analysis, params, None);
        let required_failures: Vec<_> = failures
            .into_iter()
            .filter(|failure| *failure != "inpaint_patches" || params.blemish.abs() > f32::EPSILON)
            .collect();
        anyhow::ensure!(
            required_failures.is_empty(),
            "export sidecars unavailable: {}",
            required_failures.join(",")
        );
    } else {
        product.set_geometry_anchors(&[])?;
    }
    // Replay against the automatic retouch cache that preview uses as its base.
    apply_remove_document(engine.as_ref(), remove).context("apply Remove for export")?;
    product.set_custom_mask_document(custom_masks.clone(),None).context("apply custom masks for export")?;
    for (record, bank) in local_curves {
        for (channel, points) in bank.iter().enumerate() {
            product.set_local_curve_points(*record, channel as u8, points)?;
        }
    }
    for (channel, points) in curves.iter().enumerate() {
        if points.len() < 2 {
            continue;
        }
        let current = product.get_curve_points(channel as u8);
        if current != *points {
            product
                .set_curve_points(channel as u8, points)
                .context("set export curve")?;
        }
    }
    // Bound each export tile when dense semantic records or cosmetic sidecars
    // are active; a full 4096-square tile can exceed the worker's 5s contract.
    if output.extension().is_some_and(|ext|ext=="exr") {
        let hdr=product.export_hdr_rgba(params).context("export HDR linear pixels")?;
        if let Some(parent)=output.parent() {fs::create_dir_all(parent)?;}
        let temporary=output.with_extension("exr.tmp");
        let result=(||->Result<()> {
            hdr.write_exr(&temporary).context("encode OpenEXR")?;
            fs::File::open(&temporary)?.sync_all()?;
            fs::rename(&temporary,output)?;Ok(())
        })();
        if result.is_err() {let _=fs::remove_file(&temporary);}
        return result;
    }
    let frame = if requires_analysis(params) {
        product.export_rgba_with_tile_edge(params, 2048)
    } else {
        product.export_rgba(params)
    }
    .context("export RGBA")?;
    let (jpeg, _) = encode_jpeg_turbo(&frame, 95).context("encode JPEG")?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = output.with_extension("jpg.tmp");
    fs::write(&tmp, jpeg)?;
    fs::rename(tmp, output)?;
    Ok(())
}

fn preview_dimensions(source: (u32, u32), edge: u32) -> (u32, u32) {
    let longest = source.0.max(source.1).max(1) as f64;
    let scale = (edge.max(1) as f64 / longest).min(1.0);
    (
        (source.0 as f64 * scale).round().max(1.0) as u32,
        (source.1 as f64 * scale).round().max(1.0) as u32,
    )
}

fn prepare_denoise(engine:Option<&LoadedEngine>,path:&PathBuf,epoch:u64,cancelled:&AtomicBool)->Result<()> {
    prepare_denoise_with_cancel(engine,path,epoch,||cancelled.load(Ordering::Acquire))
}
fn prepare_denoise_with_cancel(engine:Option<&LoadedEngine>,path:&PathBuf,epoch:u64,cancelled:impl Fn()->bool)->Result<()> {
    let product=engine.context("no source loaded")?;
    anyhow::ensure!(product.source_epoch==epoch,"denoise request belongs to a replaced photograph");
    let (id,revision)=product.source_identity().context("no source loaded")?;
    if *product.denoise_ready.lock().map_err(|_|anyhow::anyhow!("denoise ready lock poisoned"))?==Some((id,revision)) {return Ok(());}
    let (width,height)=product.source_size().context("no source loaded")?;
    let (raw,crop)=pm_engine::decode::acquire_bayer_for_source(path,width,height)?;
    anyhow::ensure!(!cancelled(),"denoise cancelled");
    let model=models_directory().join("rawnind_bayer.onnx");
    let mut executor=pm_ai::denoise::RawNindDenoise::new(model.to_str().context("invalid model path")?)?;
    executor.run_bayer_job_with_cancel(product,id,revision,&raw,crop,&cancelled)?;
    anyhow::ensure!(!cancelled(),"denoise cancelled");
    *product.denoise_ready.lock().map_err(|_|anyhow::anyhow!("denoise ready lock poisoned"))?=Some((id,revision));
    eprintln!("[pixelmaster] RawNIND cleaned base accepted epoch={epoch} source={width}x{height}");Ok(())
}

pub fn custom_mask_document(value:&serde_json::Value)->Result<pm_render_contract::CustomMaskDocument> {
    let Some(state)=value.get("customDocument") else {return Ok(Default::default());};
    let value=state.get("document").unwrap_or(state);
    let document:pm_render_contract::CustomMaskDocument=serde_json::from_value(value.clone()).context("读取基础蒙版文档")?;
    document.validate()?;Ok(document)
}

fn pick_mask_color(engine:Option<&LoadedEngine>,point:[f32;2],epoch:u64)->Result<[f32;3]> {
    let product=engine.context("no source loaded")?;
    anyhow::ensure!(product.source_epoch==epoch && point.iter().all(|v|v.is_finite() && (0.0..=1.0).contains(v)),"color pick source is stale or invalid");
    let (width,height)=product.source_size().context("no source loaded")?;
    let x=((point[0]*width as f32).floor() as u32).min(width-1);let y=((point[1]*height as f32).floor() as u32).min(height-1);
    Ok(product.source_rgb_statistics(SourceRgbStatisticsRegion::SourceRoi {x,y,width:1,height:1})?.rgb)
}

fn apply_custom_masks(engine:Option<&LoadedEngine>,document:pm_render_contract::CustomMaskDocument,
    diagnostic_slot:Option<u8>,crop:pm_engine::crop::CropSettings,epoch:u64)->Result<Option<Arc<RenderImage>>> {
    let product=engine.context("no source loaded")?;
    anyhow::ensure!(product.source_epoch==epoch,"mask request belongs to a replaced photograph");
    if document.requires_semantics() && !product.semantic_masks_ready.load(Ordering::Acquire) {
        anyhow::ensure!(diagnostic_slot.is_none(),"AI 蒙版尚在分析中，请稍后编辑");
        // Restored documents arrive before asynchronous source analysis. Keep
        // metadata only, then build coverage after this source's AI bank lands.
        *product.accepted_custom_masks.lock().map_err(|_|anyhow::anyhow!("accepted mask lock poisoned"))?=document;
        return Ok(None);
    }
    let overlay=product.set_custom_mask_document_for_crop(document.clone(),diagnostic_slot,Some(crop))?;
    *product.accepted_custom_masks.lock().map_err(|_|anyhow::anyhow!("accepted mask lock poisoned"))?=document;
    Ok(overlay.map(|mapping| {
        let d=mapping.descriptor();Arc::new(render_image_from_rgba(mapping.as_slice().to_vec(),d.width,d.height))
    }))
}

fn find_remove_dust(engine: Option<&LoadedEngine>, sensitivity: u8) -> Result<Vec<crate::remove::Spot>> {
    let engine=engine.context("没有已加载照片")?;
    let (source_width,source_height)=engine.source_size().context("没有已加载照片尺寸")?;
    let (width,height)=preview_dimensions((source_width,source_height),1024);
    let candidates=engine.remove_diagnostics(width,height,sensitivity,None)?;
    let points=candidates.chunks_exact(4).enumerate().filter(|(_,p)| p[0]!=0).map(|(i,p)| crate::remove::DustCandidate {
        x:i as u32%width,y:i as u32/width,strength:f32::from(p[1])/255.0,
    }).collect::<Vec<_>>();
    let spots=crate::remove::dust_spots(width,height,&points)?;
    eprintln!("[pixelmaster] dust detection proxy={width}x{height} sensitivity={sensitivity} candidates={} spots={} epoch={}",points.len(),spots.len(),engine.source_epoch);
    Ok(resolve_remove_sources(Some(engine),crate::remove::RemoveDocument { version:1,spots })?.spots)
}

fn resolve_remove_sources(engine: Option<&LoadedEngine>, mut document: crate::remove::RemoveDocument) -> Result<crate::remove::RemoveDocument> {
    document.validate()?;
    let product=engine.context("no source loaded")?;
    let (width,height)=product.source_size().context("no source loaded")?;
    for spot in &mut document.spots {
        if spot.source_offset.is_some() || !matches!(spot.mode,crate::remove::Mode::Remove|crate::remove::Mode::Heal|crate::remove::Mode::Clone) { continue; }
        let (source_id,source_revision,inpaint_revision)=product.repair_state()?;
        let operation=pm_render_contract::RemoveOperation {
            source_id,source_revision,inpaint_revision,rect:spot.target_roi([width,height],4.0)?,
            points:spot.points.iter().map(|p| [p.x*width as f32,p.y*height as f32]).collect(),mode:2,
            radius:(spot.radius*width.max(height) as f32).max(1.0),
            feather:spot.feather/100.0,opacity:spot.opacity/100.0,offset:[0.0,0.0],eye:None,
        };
        let scores=product.remove_scores(&operation)?;
        spot.source_offset=Some(*crate::remove::ranked_source_offsets(&scores,spot,[width,height],None)?
            .first().context("没有合适的源点；请按住 Alt 手动选择源点")?);
    }
    Ok(document)
}

fn replay_remove_checked(engine: Option<&LoadedEngine>, document: crate::remove::RemoveDocument, epoch: u64,
    reply: mpsc::SyncSender<(crate::remove::RemoveDocument,Option<String>)>) {
    let result=(|| -> Result<()> {
        let product=engine.context("no source loaded")?;
        anyhow::ensure!(product.source_epoch==epoch,"Remove request belongs to a replaced photograph");
        let resolved=resolve_remove_sources(engine,document)?;
        apply_remove_document(engine,&resolved)
    })();
    let accepted=engine.and_then(|e| e.accepted_remove.lock().ok().map(|d| d.clone())).unwrap_or_default();
    eprintln!("[pixelmaster] Remove replay epoch={epoch} accepted={} success={}",accepted.spots.len(),result.is_ok());
    let _=reply.send((accepted,result.err().map(|e| format!("{e:#}"))));
}

fn set_remove_visualization(engine: &mut Option<LoadedEngine>, event_tx: &mpsc::Sender<BridgeEvent>,
    epoch: &Arc<AtomicU64>, threshold: Option<u8>, params: AdjustParams) {
    if let Some(loaded)=engine.as_mut() {
        eprintln!("[pixelmaster] Remove visualization threshold={threshold:?} epoch={}",loaded.source_epoch);
        loaded.remove_visualize=threshold;
        let request=RenderRequest { id:0,command_stage:0,params:Arc::new(params),width:SHARP_PREVIEW_EDGE,
            height:SHARP_PREVIEW_EDGE,epoch:loaded.source_epoch };
        render_one(engine,event_tx,epoch,request);
    }
}

fn render_one(
    engine: &Option<LoadedEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    epoch: &Arc<AtomicU64>,
    request: RenderRequest,
) {
    if request.epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    let Some(product) = engine.as_ref() else {
        let _ = event_tx.send(BridgeEvent::Error("no source loaded".into()));
        return;
    };
    if product.source_epoch != request.epoch {
        return;
    }
    if request.params.ai_denoise_amount>0.0 {
        let result=(||->Result<()> {
            let path=product.source_path.lock().map_err(|_|anyhow::anyhow!("source path lock poisoned"))?.clone().context("AI denoise source path is unavailable")?;
            prepare_denoise_with_cancel(Some(product),&path,request.epoch,||epoch.load(Ordering::Acquire)!=request.epoch)
        })();
        if let Err(error)=result {
            if epoch.load(Ordering::Acquire)==request.epoch {let _=event_tx.send(BridgeEvent::Error(format!("AI 降噪恢复失败：{error:#}")));}
            return;
        }
    }
    let (width, height) = preview_dimensions(
        product
            .output_size(&request.params)
            .ok()
            .unwrap_or((request.width, request.height)),
        if product.remove_visualize.is_some() { 1024 } else { request.width.max(request.height) },
    );
    let result = product
        .render_rgba(width, height, &request.params)
        .or_else(|first| {
            product
                .explicit_retry_renderer()
                .and_then(|_| {
                    if request.params.ai_denoise_amount>0.0 {
                        *product.denoise_ready.lock().map_err(|_|anyhow::anyhow!("denoise ready lock poisoned"))?=None;
                        let path=product.source_path.lock().map_err(|_|anyhow::anyhow!("source path lock poisoned"))?.clone().context("AI denoise source path unavailable")?;
                        prepare_denoise_with_cancel(Some(product),&path,request.epoch,||epoch.load(Ordering::Acquire)!=request.epoch)?;
                    }
                    product.render_rgba(width,height,&request.params)
                })
                .map_err(|second| anyhow::anyhow!("{first}; retry failed: {second}"))
        });
    let mut frame = match result {
        Ok(frame) => frame,
        Err(error) => {
            let _ = event_tx.send(BridgeEvent::Error(error.to_string()));
            return;
        }
    };
    if request.epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    if let Some(threshold)=product.remove_visualize {
        match product.remove_diagnostics(frame.width,frame.height,threshold,Some(&frame.rgba)) {
            Ok(rgba) => frame.rgba=rgba,
            Err(error) => { let _=event_tx.send(BridgeEvent::Error(format!("斑点可视化：{error:#}"))); return; }
        }
    }
    eprintln!(
        "[pixelmaster] frame edge={} {}x{} gpu_ms={:.2} epoch={} request={}",
        request.width.max(request.height),
        frame.width,
        frame.height,
        frame.gpu_ms,
        request.epoch,
        request.id
    );
    let _ = event_tx.send(BridgeEvent::Frame {
        image: Arc::new(render_image_from_rgba(
            frame.rgba,
            frame.width,
            frame.height,
        )),
        gpu_ms: frame.gpu_ms,
        width: frame.width,
        height: frame.height,
        crop: request.params.crop,
        epoch: request.epoch,
        diagnostic: product.remove_visualize.is_some(),
    });
}

fn point_color_probe(
    product: &LoadedEngine,
    x: f32,
    y: f32,
    mut params: AdjustParams,
) -> Result<pm_engine::point_color::PointColor> {
    // Match upstream after_mixer_neutral(): choose the colour before Point Color,
    // vibrance, grading, display curves, vignette and grain. Pixels are still
    // rendered entirely by Halide; this reads nine probe bytes as control metadata.
    params.point_count = 0.0;
    params.vibrance = 0.0;
    params.saturation = 0.0;
    params.bw_enabled = 0.0;
    params.color_grading = [[0.0; 3]; 4];
    params.vignette = 0.0;
    params.grain_amount = 0.0;
    params.apply_curve = 0.0;
    let (w, h) = preview_dimensions(product.output_size(&params)?, 384);
    let frame = product.render_rgba(w, h, &params)?;
    let px = (x * w as f32).floor().min((w - 1) as f32) as i64;
    let py = (y * h as f32).floor().min((h - 1) as f32) as i64;
    let mut rgb = [0.0f32; 3];
    for dy in -1..=1 {
        for dx in -1..=1 {
            let xx = (px + dx).clamp(0, i64::from(w) - 1) as usize;
            let yy = (py + dy).clamp(0, i64::from(h) - 1) as usize;
            let offset = (yy * w as usize + xx) * 4;
            let pixel = frame
                .rgba
                .get(offset..offset + 4)
                .context("invalid point colour probe frame")?;
            for i in 0..3 {
                rgb[i] += f32::from(pixel[i]) / 255.0 / 9.0;
            }
        }
    }
    Ok(pm_engine::point_color::PointColor::from_encoded(rgb))
}

fn reference_params(crop: pm_engine::crop::CropSettings) -> AdjustParams {
    AdjustParams {
        apply_curve: 0.0,
        crop,
        ..Default::default()
    }
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let range = (edge1 - edge0).max(1e-6);
    let t = ((value - edge0) / range).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lama_mask(spot: &crate::remove::Spot, rect: [u32; 4], source: [u32; 2]) -> Result<GrayImage> {
    let [x, y, width, height] = rect;
    let mut mask = GrayImage::from_pixel(width, height, Luma([0]));
    let radius = spot.radius * source[0].max(source[1]) as f32;
    anyhow::ensure!(
        radius.is_finite() && radius > 0.0,
        "LaMa brush radius is invalid"
    );
    let feather = (spot.feather / 100.0).clamp(0.0, 1.0);
    let inner = radius * (1.0 - feather * 0.8);
    let opacity = (spot.opacity / 100.0).clamp(0.0, 1.0);
    for local_y in 0..height {
        for local_x in 0..width {
            let source_x = x as f32 + local_x as f32 + 0.5;
            let source_y = y as f32 + local_y as f32 + 0.5;
            let distance = spot
                .points
                .iter()
                .map(|point| {
                    let px = point.x * source[0] as f32;
                    let py = point.y * source[1] as f32;
                    (source_x - px).hypot(source_y - py)
                })
                .fold(f32::INFINITY, f32::min);
            let alpha = if distance >= radius {
                0.0
            } else if feather <= 0.0 {
                opacity
            } else {
                (1.0 - smoothstep(inner, radius, distance)) * opacity
            };
            mask.put_pixel(local_x, local_y, Luma([(alpha * 255.0).round() as u8]));
        }
    }
    anyhow::ensure!(
        mask.pixels().any(|pixel| pixel[0] > 0),
        "LaMa brush mask is empty"
    );
    Ok(mask)
}

fn apply_lama_operation(
    product: &LoadedEngine,
    spot: &crate::remove::Spot,
    rect: [u32; 4],
) -> Result<u64> {
    let model_path = models_directory().join("lama_fp32_512.onnx");
    anyhow::ensure!(
        model_path.is_file()
            && pm_ai::model_manifest::verify_model_path("lama_fp32_512.onnx", &model_path).is_ok(),
        "LaMa 模型缺失或未通过 model-manifest.json 校验"
    );
    let (source_width, source_height) = product.source_size().context("no source loaded")?;
    let (_, _, inpaint_revision) = product.repair_state()?;
    let mask = lama_mask(spot, rect, [source_width, source_height])?;
    let [x, y, width, height] = rect;
    let (source_analysis_revision, tensor_revision, ai_revision) = product.next_ai_revisions()?;
    product.load_ai_mask(width, height, mask.as_raw(), ai_revision)?;
    let transform = AiTransform {
        identity: ai_revision,
        output_width: width,
        output_height: height,
        source_from_output: [1.0, 0.0, x as f32, 0.0, 1.0, y as f32],
    };
    let prepared = product.prepare_ai_input(
        TensorModel::Lama,
        source_analysis_revision,
        tensor_revision,
        ai_revision,
        ai_revision,
        transform,
    )?;
    let transaction = prepared.transaction.clone();
    let model_path_str = match model_path.to_str() {
        Some(path) => path,
        None => {
            let error = anyhow::anyhow!("LaMa model path is not valid UTF-8");
            let _ = product.cancel_ai_transaction(transaction, AiDiscardReason::Cancelled);
            return Err(error);
        }
    };
    let mut executor = match LamaInpaint::new(model_path_str) {
        Ok(executor) => executor,
        Err(error) => {
            let _ = product.cancel_ai_transaction(transaction, AiDiscardReason::Cancelled);
            return Err(error).context("LaMa model session creation failed");
        }
    };
    let output = match executor.execute_prepared(prepared) {
        Ok(output) => output,
        Err(error) => {
            let _ = product.cancel_ai_transaction(transaction, AiDiscardReason::Cancelled);
            return Err(error).context("LaMa inference failed");
        }
    };
    let artifact = match product.postprocess_ai_output(transaction.clone(), output) {
        Ok(artifact) => artifact,
        Err(error) => {
            let _ = product.cancel_ai_transaction(transaction, AiDiscardReason::Cancelled);
            return Err(error).context("LaMa output postprocessing failed");
        }
    };
    let publish_result = (|| -> Result<u64> {
        anyhow::ensure!(
            artifact.descriptor.kind == AiArtifactKind::InpaintPatch,
            "LaMa worker returned an unexpected artifact kind"
        );
        anyhow::ensure!(
            matches!(artifact.descriptor.payload, AiArtifactPayloadDescriptor::Mapping { .. }),
            "LaMa worker returned a tensor instead of an inpaint mapping"
        );
        let mapping = match artifact.payload {
            HalideAiArtifactPayload::Mapping(mapping) => mapping,
            HalideAiArtifactPayload::Tensor(_) => anyhow::bail!("LaMa worker returned a tensor payload"),
        };
        let descriptor = mapping.descriptor();
        anyhow::ensure!(
            descriptor.role == pm_render_contract::MappingRole::Sidecar
                && descriptor.source_id == transaction.source_id
                && descriptor.revision == ai_revision
                && descriptor.width == width && descriptor.height == height
                && descriptor.channels == 4
                && descriptor.element_type == pm_render_contract::ElementType::U8,
            "LaMa inpaint mapping extent or format does not match its ROI"
        );
        anyhow::ensure!(artifact.descriptor.transaction == transaction,
            "LaMa worker returned an artifact for a stale transaction");
        product.append_ai_inpaint_patch(&transaction, inpaint_revision, rect, mapping.as_slice())
    })();
    if publish_result.is_err() {
        let _ = product.cancel_ai_transaction(transaction, AiDiscardReason::SourceReplaced);
    }
    publish_result
}

fn apply_remove_document(
    engine: Option<&LoadedEngine>,
    document: &crate::remove::RemoveDocument,
) -> Result<()> {
    let Some(product) = engine else {
        anyhow::bail!("no source loaded");
    };
    document.validate()?;
    let previous = product.inpaint_patches_snapshot()?;
    let automatic = product.automatic_inpaint_patches_snapshot()?;
    product.replace_inpaint_patches(&automatic)?;
    let replay = (|| -> Result<()> {
        let resolved=resolve_remove_sources(Some(product),document.clone())?;
        let (source_id, source_revision, mut inpaint_revision) = product.repair_state()?;
        let (width, height) = product.source_size().context("no source loaded")?;
        for spot in &resolved.spots {
            let rect = spot.target_roi([width, height], 4.0)?;
            if rect[2] == 0 || rect[3] == 0 {
                continue;
            }
            let mut points = Vec::with_capacity(spot.points.len());
            for p in &spot.points {
                points.push([p.x * width as f32, p.y * height as f32]);
            }
            let mode = match spot.mode {
                crate::remove::Mode::Remove => 0,
                crate::remove::Mode::Heal => 1,
                crate::remove::Mode::Clone => 2,
                crate::remove::Mode::RedEye => 3,
                crate::remove::Mode::PetEye => 4,
                crate::remove::Mode::Lama => {
                    inpaint_revision = apply_lama_operation(product, spot, rect)?;
                    continue;
                }
            };
            let offset = spot.source_offset.unwrap_or(crate::remove::Point::default());
            let op = pm_render_contract::RemoveOperation {
                source_id,
                source_revision,
                inpaint_revision,
                rect,
                points,
                mode,
                radius: (spot.radius * width.max(height) as f32).max(1.0),
                feather: spot.feather / 100.0,
                opacity: spot.opacity / 100.0,
                offset: [offset.x * width as f32, offset.y * height as f32],
                eye: (mode >= 3).then(|| pm_render_contract::EyeRepair {
                    radius_y: (spot.radius_y * width.max(height) as f32).max(1.0),
                    pupil_size: spot.pupil_size / 100.0,
                    darken: spot.darken / 100.0,
                    catchlight: spot.catchlight.map(|p| [p.x, p.y]),
                }),
            };
            inpaint_revision = product.apply_remove_operation(&op)?;
        }
        *product.accepted_remove.lock().map_err(|_| anyhow::anyhow!("accepted Remove lock poisoned"))?=resolved;
        Ok(())
    })();
    if let Err(error) = replay {
        if let Err(rollback) = product.replace_inpaint_patches(&previous) {
            anyhow::bail!("Remove replay failed ({error:#}); restoring the previous repair cache also failed ({rollback:#})");
        }
        return Err(error).context("Remove replay failed; the previous repair cache was restored");
    }
    Ok(())
}

fn render_source(
    engine: &Option<LoadedEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    epoch: &Arc<AtomicU64>,
    width: u32,
    height: u32,
    crop: pm_engine::crop::CropSettings,
    source_epoch: u64,
) {
    if source_epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    let Some(product) = engine.as_ref() else {
        return;
    };
    if product.source_epoch != source_epoch {
        return;
    }
    let (width, height) = preview_dimensions(
        product
            .output_size(&reference_params(crop))
            .unwrap_or((width, height)),
        width.max(height),
    );
    let Ok(frame) = product.render_rgba(width, height, &reference_params(crop)) else {
        return;
    };
    if source_epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    eprintln!(
        "[pixelmaster] source frame {}x{} epoch={}",
        frame.width, frame.height, source_epoch
    );
    let _ = event_tx.send(BridgeEvent::SourceFrame {
        image: Arc::new(render_image_from_rgba(
            frame.rgba,
            frame.width,
            frame.height,
        )),
        width: frame.width,
        height: frame.height,
        crop,
        epoch: source_epoch,
    });
}

#[allow(clippy::too_many_arguments)]
fn render_hires(
    engine: &Option<LoadedEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    epoch: &Arc<AtomicU64>,
    origin_x: u32,
    origin_y: u32,
    width: u32,
    height: u32,
    params: &AdjustParams,
    identity: bool,
    source_epoch: u64,
) {
    if source_epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    let Some(product) = engine.as_ref() else {
        return;
    };
    if product.source_epoch != source_epoch {
        return;
    }
    let started = std::time::Instant::now();
    let reference = reference_params(params.crop);
    let params = if identity { &reference } else { params };
    let Ok(frame) = product.render_region_rgba(origin_x, origin_y, width, height, params) else {
        return;
    };
    if source_epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    eprintln!(
        "[pixelmaster] hires tile {origin_x},{origin_y} {}x{} identity={identity} in {:.0}ms",
        frame.width,
        frame.height,
        started.elapsed().as_secs_f64() * 1000.0
    );
    let _ = event_tx.send(BridgeEvent::HiResFrame {
        image: Arc::new(render_image_from_rgba(
            frame.rgba,
            frame.width,
            frame.height,
        )),
        origin_x,
        origin_y,
        width: frame.width,
        height: frame.height,
        identity,
        epoch: source_epoch,
    });
}

fn histogram_bins(bytes: &[u8], width: u32, height: u32) -> [[u32; 256]; 3] {
    let mut bins = [[0; 256]; 3];
    let step = if width.max(height) > 2048 { 8 } else { 4 };
    let width = width as usize;
    let height = height as usize;
    for y in (0..height).step_by(step) {
        for x in (0..width).step_by(step) {
            let offset = (y * width + x) * 4;
            let Some(pixel) = bytes.get(offset..offset + 4) else {
                continue;
            };
            bins[0][pixel[2] as usize] += 1;
            bins[1][pixel[1] as usize] += 1;
            bins[2][pixel[0] as usize] += 1;
        }
    }
    bins
}

fn grab_png(image: &Arc<RenderImage>, width: u32, height: u32, path: &PathBuf) -> Result<()> {
    let bytes = image
        .as_bytes(0)
        .ok_or_else(|| anyhow::anyhow!("render image frame 0 unavailable"))?;
    let mut rgba = bytes.to_vec();
    for pixel in rgba.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8)
        .map_err(|error| anyhow::anyhow!("encode {}: {error}", path.display()))
}

struct AnalysisRequest {
    path: PathBuf,
    epoch: u64,
    reply: Option<mpsc::Sender<Result<PhotoAnalysis>>>,
}

pub(crate) fn models_directory_for_ui() -> PathBuf {
    if let Ok(path) = std::env::var("PM_MODELS") {
        if !path.is_empty() {
            return PathBuf::from(path);
        }
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(PathBuf::from));
    let mut candidates = vec![cwd.join("models"), cwd.join("..").join("models")];
    if let Some(dir) = exe_dir {
        candidates.extend([
            dir.join("models"),
            dir.join("../share/PixelMaster/models"),
            dir.join("../../models"),
        ]);
    }
    candidates
        .into_iter()
        .find(|path| path.join("scrfd_2.5g_bnkps.onnx").is_file())
        .unwrap_or_else(|| cwd.join("models"))
}

fn models_directory() -> PathBuf {
    models_directory_for_ui()
}

fn analysis_loop(
    requests: mpsc::Receiver<AnalysisRequest>,
    command_tx: mpsc::Sender<Cmd>,
    epoch: Arc<AtomicU64>,
    models_dir: PathBuf,
) {
    eprintln!(
        "[pixelmaster] analysis thread ready models={}",
        models_dir.display()
    );
    while let Ok(request) = requests.recv() {
        if request.reply.is_none() && request.epoch != epoch.load(Ordering::Acquire) {
            continue;
        }
        let result = if !onnxruntime_likely_available() {
            Err(anyhow::anyhow!(
                "ONNX Runtime dylib unavailable; check libonnxruntime.so / ORT_DYLIB_PATH"
            ))
        } else {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // Model sessions own CUDA arenas. Keep them for this analysis
                // only; retaining the analyzer on an idle thread pins every
                // model's peak workspace for the lifetime of the application.
                let mut analyzer = NativePhotoAnalyzer::new(models_dir.clone());
                pm_render_contract::memory::in_background(||pm_engine::decode_file(&request.path))
                    .with_context(|| format!("analysis decode {}", request.path.display()))
                    .and_then(|decoded| analyzer.analyze(&decoded))
            })).unwrap_or_else(|_| Err(anyhow::anyhow!("ONNX Runtime initialization panicked; check libonnxruntime.so / ORT_DYLIB_PATH")))
        };
        if let Some(reply) = request.reply {
            let _ = reply.send(result);
            continue;
        }
        if request.epoch != epoch.load(Ordering::Acquire) {
            continue;
        }
        match result {
            Ok(analysis) => {
                eprintln!(
                    "[pixelmaster] analysis thread complete epoch={} faces={} proxy={}x{}",
                    request.epoch,
                    analysis.person_count,
                    analysis.proxy_width,
                    analysis.proxy_height
                );
                let _ = command_tx.send(Cmd::ApplyAnalysis {
                    epoch: request.epoch,
                    analysis,
                });
            }
            Err(error) => {
                let message = format!("{} (models: {})", error, models_dir.display());
                eprintln!(
                    "[pixelmaster] analysis thread failed epoch={}: {message}",
                    request.epoch
                );
                let _ = command_tx.send(Cmd::AnalysisFailed {
                    epoch: request.epoch,
                    message,
                });
            }
        }
    }
}

fn apply_analysis_command(
    result_epoch: u64,
    analysis: PhotoAnalysis,
    engine: &Option<LoadedEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    epoch: &Arc<AtomicU64>,
    latest: &Arc<Mutex<Option<RenderRequest>>>,
    last_request: &mut Option<RenderRequest>,
    last_analysis: &mut Option<PhotoAnalysis>,
) {
    if result_epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    let Some(product) = engine.as_ref() else {
        let _ = event_tx.send(BridgeEvent::AnalysisFailed {
            message: "no source loaded".into(),
            epoch: result_epoch,
        });
        return;
    };
    if product.source_epoch != result_epoch {
        return;
    }
    let params = latest
        .lock()
        .expect("latest render lock")
        .as_ref()
        .cloned()
        .or_else(|| last_request.clone())
        .map(|request| *request.params)
        .unwrap_or_default();
    let failures = upload_analysis_sidecars(product, &analysis, &params, Some(event_tx));
    *last_analysis = Some(analysis);
    eprintln!("[pixelmaster] analysis sidecars uploaded epoch={result_epoch}; settle render");
    let _ = event_tx.send(BridgeEvent::AnalysisReady {
        person_count: last_analysis.as_ref().map_or(0, |value| value.context.faces.len().min(8) as u32),
        mask_faces: last_analysis.as_ref().map_or([-1;4], |value| value.slot_faces),
        person_previews: last_analysis
            .as_ref()
            .map(|value| value.person_previews.clone())
            .unwrap_or([None, None, None, None]),
        epoch: result_epoch,
    });
    if !failures.is_empty() {
        let _ = event_tx.send(BridgeEvent::SidecarDegraded {
            failed: failures.join(","),
        });
    }
    product.semantic_masks_ready.store(last_analysis.as_ref().is_some_and(|a|a.local_tone_bank.is_some())
        && !failures.contains(&"local_mask_bank"),Ordering::Release);
    let document=product.accepted_custom_masks.lock().ok().map(|doc|doc.clone());
    if let Some(document)=document.filter(|doc|doc.requires_semantics()) {
        if let Err(error)=product.set_custom_mask_document(document,None) {
            let _=event_tx.send(BridgeEvent::SidecarDegraded {failed:format!("AI 蒙版恢复失败：{error:#}")});
        }
    }
    settle_render(engine, event_tx, epoch, latest, last_request);
}

/// 逐 sidecar 容错上传（对齐 Qt `reportEngineError` 语义：单项失败只降级该功能，
/// 不拖垮整个分析结果——例如高分辨率源下 inpaint patch 超出契约 1024 边长上限）。
fn upload_analysis_sidecars(
    product: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    event_tx: Option<&mpsc::Sender<BridgeEvent>>,
) -> Vec<&'static str> {
    let mut failures: Vec<&str> = Vec::new();
    if let Some((width, height, rgba)) = portrait_mask(analysis, params.active_face) {
        match product.set_face_mask_rgba(width, height, &rgba) {
            Ok(()) => {
                eprintln!(
                    "[pixelmaster] sidecar upload face_mask_rgba {}x{}",
                    width, height
                );
                if let Some(event_tx) = event_tx {
                    let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(mask_render_image(
                        rgba, width, height,
                    ))));
                }
            }
            Err(error) => {
                eprintln!("[pixelmaster] sidecar failed face_mask: {error:#}");
                failures.push("face_mask");
            }
        }
    }
    if let Some(bank) = analysis.local_tone_bank.as_deref() {
        match product.set_local_mask_bank(analysis.proxy_width, analysis.proxy_height, 68, bank) {
            Ok(()) => eprintln!(
                "[pixelmaster] sidecar upload local_mask_bank {}x{} channels=68",
                analysis.proxy_width, analysis.proxy_height
            ),
            Err(error) => {
                eprintln!("[pixelmaster] sidecar failed local_mask_bank: {error:#}");
                failures.push("local_mask_bank");
            }
        }
    }
    let patches = analysis
        .retouch_patches
        .iter()
        .map(|patch| (patch.source_rect, patch.rgba.as_slice()))
        .collect::<Vec<_>>();
    match replace_automatic_inpaint_patches(product, &patches) {
        Ok(()) => eprintln!(
            "[pixelmaster] sidecar upload inpaint_patches count={}",
            patches.len()
        ),
        Err(error) => {
            eprintln!("[pixelmaster] sidecar failed inpaint_patches: {error:#}");
            failures.push("inpaint_patches");
        }
    }
    if params.face_slim.abs() > 0.01
        || params.face_small.abs() > 0.01
        || params.v_face.abs() > 0.01
        || params.chin_len.abs() > 0.01
        || params.chin_sharp.abs() > 0.01
        || params.eye_size.abs() > 0.01
        || params.eye_dist.abs() > 0.01
        || params.nose_size.abs() > 0.01
        || params.mouth_size.abs() > 0.01
        || params.mouth_width.abs() > 0.01
    {
        match upload_geometry(product, analysis, params) {
            Ok(()) => eprintln!("[pixelmaster] sidecar upload geometry_anchors"),
            Err(error) => {
                eprintln!("[pixelmaster] sidecar failed geometry_anchors: {error:#}");
                failures.push("geometry_anchors");
            }
        }
    }
    failures
}

fn replace_automatic_inpaint_patches(
    product: &ProductHalideEngine,
    patches: &[([u32; 4], &[u8])],
) -> Result<()> {
    product.replace_automatic_inpaint_patches(patches)
}

#[cfg_attr(not(test), allow(dead_code))]
fn sampling_anchor(origin: [f32; 2], target: [f32; 2], width: u32, height: u32) -> [f32; 4] {
    // The warp maps destination UV to source UV; landmark edits are forward pixels.
    [
        target[0] / width as f32,
        target[1] / height as f32,
        origin[0] / width as f32,
        origin[1] / height as f32,
    ]
}

fn upload_geometry(
    product: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<()> {
    let liquify = pm_ai::warp::LiquifyParams {
        face_slim: params.face_slim,
        face_small: params.face_small,
        v_face: params.v_face,
        chin_len: params.chin_len,
        chin_sharp: params.chin_sharp,
        eye_size: params.eye_size,
        eye_dist: params.eye_dist,
        nose_size: params.nose_size,
        mouth_size: params.mouth_size,
        mouth_width: params.mouth_width,
        body_slim: params.body_slim,
    };
    if !liquify.any_active() {
        return product.set_geometry_anchors(&[]);
    }
    anyhow::ensure!(
        analysis.source_width > 0 && analysis.source_height > 0,
        "empty geometry source"
    );
    let active_face = if params.active_face >= 0.0 {
        Some(params.active_face as usize)
    } else {
        None
    };
    let face_count = active_face
        .map_or(analysis.context.faces.len(), |index| {
            (index + 1).min(analysis.context.faces.len())
        })
        .min(8);
    let mut faces = vec![[[0.0f32; 4]; 64]; face_count];
    for (index, face) in analysis.context.faces.iter().take(face_count).enumerate() {
        if active_face.is_some_and(|selected| selected != index) {
            continue;
        }
        faces[index] = pm_ai::warp::build_geometry_table(
            face,
            &liquify,
            analysis.source_width,
            analysis.source_height,
        );
    }
    if params.body_slim.abs() > 0.01 {
        for pose in &analysis.context.poses {
            if faces.len() >= 8 {
                break;
            }
            if active_face.is_some_and(|selected| pose.face_index != Some(selected)) {
                continue;
            }
            let table = pm_ai::warp::build_body_geometry_table(
                pose,
                params.body_slim,
                analysis.source_width,
                analysis.source_height,
            );
            if table.iter().any(|row| row != &[0.0; 4]) {
                faces.push(table);
            }
        }
    }
    if faces
        .iter()
        .all(|face| face.iter().all(|anchor| anchor == &[0.0; 4]))
    {
        return product.set_geometry_anchors(&[]);
    }
    product.set_geometry_anchors(&faces)
}

fn local_mask_rgba(bank: &[u8], mask: u8, semantic: u8) -> Option<Vec<u8>> {
    if mask >= 6 || semantic >= 17 || bank.len() % 68 != 0 {
        return None;
    }
    let mut rgba = Vec::with_capacity(bank.len() / 17);
    for pixel in bank.chunks_exact(68) {
        let coverage = match mask {
            0 => (0..4)
                .map(|slot| pixel[slot * 17 + semantic as usize])
                .max()
                .unwrap_or(0),
            1 => pixel[11],
            _ => pixel[(mask as usize - 2) * 17 + semantic as usize],
        };
        rgba.extend_from_slice(&[coverage, 0, 0, 0]);
    }
    Some(rgba)
}

fn publish_local_overlay(
    analysis: &PhotoAnalysis,
    mask: u8,
    semantic: u8,
    event_tx: &mpsc::Sender<BridgeEvent>,
) {
    if let Some(rgba) = analysis
        .local_tone_bank
        .as_deref()
        .and_then(|bank| local_mask_rgba(bank, mask, semantic))
    {
        eprintln!("[pixelmaster] local overlay mask={mask} semantic={semantic}");
        let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(mask_render_image(
            rgba,
            analysis.proxy_width,
            analysis.proxy_height,
        ))));
    }
}

fn under_eye_alpha(x: f32, y: f32, eye: [f32; 3], horizontal: [f32; 2]) -> u8 {
    if eye[2] <= 0.0 {
        return 0;
    }
    let dx = ((x - eye[0]) * horizontal[0] + (y - eye[1]) * horizontal[1]) / (eye[2] * 1.6);
    let dy = (-(x - eye[0]) * horizontal[1] + (y - eye[1]) * horizontal[0] - eye[2] * 0.9) / (eye[2] * 0.75);
    ((1.0 - ((dx * dx + dy * dy).sqrt() - 0.7) / 0.3).clamp(0.0, 1.0) * 255.0).round() as u8
}

fn portrait_mask(analysis: &PhotoAnalysis, active_face: f32) -> Option<(u32, u32, Vec<u8>)> {
    if let Some(rgba) = analysis.face_mask_rgba.as_ref() {
        if rgba.len() == (analysis.proxy_width as usize) * (analysis.proxy_height as usize) * 4 {
            return Some((analysis.proxy_width, analysis.proxy_height, rgba.clone()));
        }
    }
    let bank = analysis.local_tone_bank.as_deref()?;
    let width = analysis.proxy_width as usize;
    let height = analysis.proxy_height as usize;
    if bank.len() != width.checked_mul(height)?.checked_mul(68)? {
        return None;
    }
    let selected_slot = if active_face >= 0.0 {
        analysis
            .slot_faces
            .iter()
            .position(|face| *face == active_face as i32)
    } else {
        None
    };
    let eyes: Vec<_> = analysis
        .context
        .faces
        .iter()
        .enumerate()
        .filter(|(index, _)| active_face < 0.0 || *index == active_face as usize)
        .filter_map(|(_, face)| face.regions)
        .flat_map(|regions| {
            let dx = regions.eye_r[0] - regions.eye_l[0];
            let dy = regions.eye_r[1] - regions.eye_l[1];
            let length = dx.hypot(dy).max(1e-6);
            [(regions.eye_l, [dx / length, dy / length]), (regions.eye_r, [dx / length, dy / length])]
        })
        .collect();
    let mut rgba = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * 68;
            let mut coverage = 0u8;
            let mut body = 0u8;
            let mut protection = 0u8;
            for slot in 0..4 {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                // FaceSkin + NeckSkin. Do not use AllFace: it includes features,
                // and a 24px proxy dilation used to eat the leftover into a nose strip.
                coverage = coverage
                    .max(bank[base + slot * 17 + 3])
                    .max(bank[base + slot * 17 + 13]);
                body = body.max(bank[base + slot * 17 + 4]);
                for semantic in [6, 7, 8, 9, 10, 14, 15, 16] {
                    protection = protection.max(bank[base + slot * 17 + semantic]);
                }
            }
            let out = (y * width + x) * 4;
            let under_eye = if coverage == 0 {
                0
            } else {
                let sx = (x as f32 + 0.5) * analysis.source_width as f32 / width as f32 - 0.5;
                let sy = (y as f32 + 0.5) * analysis.source_height as f32 / height as f32 - 0.5;
                eyes.iter()
                    .map(|(eye, horizontal)| under_eye_alpha(sx, sy, *eye, *horizontal))
                    .max()
                    .unwrap_or(0)
            };
            rgba[out..out + 4].copy_from_slice(&[coverage, protection, body, under_eye]);
        }
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

fn settle_render(
    engine: &Option<LoadedEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    epoch: &Arc<AtomicU64>,
    latest: &Arc<Mutex<Option<RenderRequest>>>,
    last_request: &mut Option<RenderRequest>,
) {
    let current_epoch = epoch.load(Ordering::Acquire);
    // Source loading and analysis share the queue. Never relabel an old source's
    // render with a newly requested source's epoch before that source is loaded.
    if !last_request
        .as_ref()
        .is_some_and(|request| request.epoch == current_epoch)
    {
        return;
    }
    let Some(mut request) = latest
        .lock()
        .expect("latest render lock")
        .as_ref()
        .filter(|request| {
            last_request
                .as_ref()
                .is_some_and(|last| last.command_stage == request.command_stage)
        })
        .cloned()
        .or_else(|| last_request.clone())
    else {
        return;
    };
    let edge = request.width.max(request.height);
    if edge < 4096 {
        let scale = 4096.0 / edge as f32;
        request.width = (request.width as f32 * scale).round().max(1.0) as u32;
        request.height = (request.height as f32 * scale).round().max(1.0) as u32;
    }
    request.epoch = current_epoch;
    *last_request = Some(request.clone());
    render_one(engine, event_tx, epoch, request);
}
fn onnxruntime_likely_available() -> bool {
    if let Some(path) = std::env::var_os("ORT_DYLIB_PATH") {
        return std::path::Path::new(&path).is_file();
    }
    let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(PathBuf::from))
    else {
        return false;
    };
    let names = ["libonnxruntime.so", "libonnxruntime.so.1.29.0"];
    let bundled = names
        .iter()
        .any(|name| exe_dir.join("onnxruntime-gpu/lib").join(name).is_file());
    if bundled {
        return true;
    }
    let library_paths = std::env::var_os("LD_LIBRARY_PATH")
        .map(|value| std::env::split_paths(&value).collect::<Vec<_>>())
        .unwrap_or_default();
    library_paths
        .into_iter()
        .any(|dir| names.iter().any(|name| dir.join(name).is_file()))
}
fn mask_render_image(mut rgba: Vec<u8>, width: u32, height: u32) -> RenderImage {
    for pixel in rgba.chunks_exact_mut(4) {
        let alpha = (pixel[0] as u16 * 100 / 255) as u8;
        pixel.copy_from_slice(&[255, 64, 96, alpha]);
    }
    render_image_from_rgba(rgba, width, height)
}

fn render_image_from_rgba(mut rgba: Vec<u8>, width: u32, height: u32) -> RenderImage {
    for pixel in rgba.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    let image =
        RgbaImage::from_raw(width, height, rgba).expect("engine returned invalid RGBA frame");
    RenderImage::new([ImageFrame::new(image)])
}

#[cfg(test)]
mod tests {
    use super::{
        histogram_bins, mask_render_image, preview_dimensions, render_image_from_rgba,
        sampling_anchor, under_eye_alpha,
    };
    use pm_engine::AdjustParams;

    #[test]
    #[ignore = "requires PM_RAWNIND_RAW real Bayer photograph and installed RawNIND/ORT"]
    fn production_rawnind_real_photo_saves_restores_and_matches_crop_export() {
        let input=std::path::PathBuf::from(std::env::var_os("PM_RAWNIND_RAW").expect("PM_RAWNIND_RAW required"));
        let (event_tx,_events)=std::sync::mpsc::channel();
        let (analysis_tx,_analysis)=std::sync::mpsc::channel();
        let mut engine=None;
        super::load_source(&mut engine,&event_tx,&input,1,&analysis_tx).unwrap();
        let product=engine.as_ref().unwrap();
        let before=product.render_rgba(512,512,&Default::default()).unwrap();
        super::prepare_denoise(Some(product),&input,1,&std::sync::atomic::AtomicBool::new(false)).unwrap();
        let after=product.render_rgba(512,512,&AdjustParams {ai_denoise_amount:100.0,..Default::default()}).unwrap();
        assert_ne!(before.rgba,after.rgba,"actual RawNIND must alter the Sony production preview");
        assert_eq!(before.rgba,product.render_rgba(512,512,&Default::default()).unwrap().rgba,"amount zero retains immutable source exactly");
        let params=AdjustParams {ai_denoise_amount:75.0,crop:pm_engine::crop::CropSettings {
            rect:pm_engine::crop::CropRect {x:0.45,y:0.45,width:0.05,height:0.05},..Default::default()},..Default::default()};
        let (width,height)=product.output_size(&params).unwrap();
        let preview=product.render_rgba(width,height,&params).unwrap().rgba;
        assert_eq!(preview,product.export_rgba(&params).unwrap().rgba,"actual RawNIND crop preview/export is exact");
        let root=std::env::temp_dir().join(format!("pm-rawnind-recovery-{}",std::process::id()));std::fs::create_dir_all(&root).unwrap();
        let mut project=crate::project::Project::create("RawNIND recovery").unwrap();
        let mut photo=crate::project::PhotoEntry::new(input.clone());photo.params=params;project.photos.push(photo);project.current=0;
        let project_path=root.join("state.pmp");project.path=Some(project_path.clone());project.save().unwrap();
        let restored=crate::project::Project::load(&project_path).unwrap();
        let mut fresh=None;super::load_source(&mut fresh,&event_tx,&input,2,&analysis_tx).unwrap();
        super::prepare_denoise(fresh.as_ref(),&input,2,&std::sync::atomic::AtomicBool::new(false)).unwrap();
        assert_eq!(preview,fresh.as_ref().unwrap().export_rgba(&restored.photos[0].params).unwrap().rgba,
            "new worker rebuild of a saved Sony denoise edit is deterministic");
        let baseline_mean=before.rgba.chunks_exact(4).map(|p|f64::from(p[0])+f64::from(p[1])+f64::from(p[2])).sum::<f64>()/(before.width*before.height*3) as f64;
        let cleaned_mean=after.rgba.chunks_exact(4).map(|p|f64::from(p[0])+f64::from(p[1])+f64::from(p[2])).sum::<f64>()/(after.width*after.height*3) as f64;
        assert!((cleaned_mean-baseline_mean).abs()<40.0,"Bayer calibration must not create a gross brightness shift: {baseline_mean} -> {cleaned_mean}");
        eprintln!("[pixelmaster] Sony RawNIND real preview mean {baseline_mean:.3} -> {cleaned_mean:.3}, crop={width}x{height}, recovery exact");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exporting_another_photo_restores_viewed_repairs_and_source_identity() {
        use crate::remove::{Mode,Point,RemoveDocument,Spot};
        let root=std::env::temp_dir().join(format!("pixelmaster-viewed-export-{}",std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let a=root.join("a.png");
        let b=root.join("b.png");
        let mut photo=image::RgbaImage::new(64,64);
        for (x,y,p) in photo.enumerate_pixels_mut() { *p=image::Rgba([(x*3+20) as u8,(y*3+20) as u8,90,255]); }
        photo.save(&a).unwrap();
        image::RgbaImage::from_pixel(64,64,image::Rgba([20,40,190,255])).save(&b).unwrap();
        let (event_tx,_event_rx)=std::sync::mpsc::channel();
        let (analysis_tx,_analysis_rx)=std::sync::mpsc::channel();
        let mut engine=None;
        super::load_source(&mut engine,&event_tx,&a,1,&analysis_tx).unwrap();
        let document=RemoveDocument { version:1,spots:vec![Spot { mode:Mode::Clone,
            points:vec![Point::new(0.5,0.5)],radius:0.08,source_offset:Some(Point::new(-0.25,0.0)),..Default::default() }] };
        super::apply_remove_document(engine.as_ref(),&document).unwrap();
        let mut params=AdjustParams::default();
        params.lt_adjustment_bank[102*12]=0.5;
        params.lt_curve_active[102]=1;
        let mut mask=pm_render_contract::CustomMaskDocument::default();
        mask.slots[0].components.push(pm_render_contract::CustomMaskComponent {
            operation:pm_render_contract::CustomMaskOperation::Add,
            geometry:pm_render_contract::CustomMaskGeometry::Radial {center:[0.5,0.5],radii:[0.3,0.3],feather:0.3,density:1.0},
        });
        super::apply_custom_masks(engine.as_ref(),mask.clone(),None,params.crop,1).unwrap();
        let product=engine.as_ref().unwrap();
        product.set_curve_points(0,&[(0.0,0.0),(0.5,0.6),(1.0,1.0)]).unwrap();
        product.set_local_curve_points(102,0,&[(0.0,0.0),(0.5,0.65),(1.0,1.0)]).unwrap();
        let before=product.render_rgba(64,64,&params).unwrap().rgba;
        let epoch=std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1));
        let latest=std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut last_loaded=Some(a.clone());
        let mut last_request=Some(super::RenderRequest { id:1,command_stage:0,params:std::sync::Arc::new(params),width:64,height:64,epoch:1 });
        let mut viewed=None;
        for index in 0..2 {
            super::process_export(b.clone(),root.join(format!("b-{index}.jpg")),Default::default(),Default::default(),Default::default(),
                Default::default(),Default::default(),0,1,&event_tx,&mut engine,&epoch,&latest,&mut last_loaded,&mut last_request,&analysis_tx,&mut viewed);
            assert_eq!(last_loaded,Some(a.clone()),"view restoration updates loaded source bookkeeping");
            assert_eq!(before,engine.as_ref().unwrap().render_rgba(64,64,&params).unwrap().rgba,
                "exporting another photograph must retain the viewed repairs");
            assert_eq!(*engine.as_ref().unwrap().accepted_remove.lock().unwrap(),document);
            assert_eq!(*engine.as_ref().unwrap().accepted_custom_masks.lock().unwrap(),mask);
        }
        assert_eq!(std::fs::read(root.join("b-0.jpg")).unwrap(),std::fs::read(root.join("b-1.jpg")).unwrap(),
            "a second B export must decode B rather than using restored A");
        let expected=image::open(root.join("b-1.jpg")).unwrap().to_rgb8();
        assert!(expected.get_pixel(0,0)[2]>expected.get_pixel(0,0)[0]+60,"export contains B's blue source pixels");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn production_dust_candidates_become_visible_replayable_heal_operations() {
        let input=std::env::temp_dir().join(format!("pixelmaster-dust-{}.png",std::process::id()));
        let mut image=image::RgbaImage::new(128,96);
        for (x,y,pixel) in image.enumerate_pixels_mut() {
            let distance=(x as f32-64.0).powi(2)+(y as f32-48.0).powi(2);
            let encoded=0.65-0.15*(-distance/(2.0*0.8*0.8)).exp();
            let byte=(encoded*255.0).round() as u8;
            *pixel=image::Rgba([byte,byte,byte,255]);
        }
        image.save(&input).unwrap();
        let (event_tx,_event_rx)=std::sync::mpsc::channel();
        let (analysis_tx,_analysis_rx)=std::sync::mpsc::channel();
        let mut engine=None;
        super::load_source(&mut engine,&event_tx,&input,1,&analysis_tx).unwrap();
        let before=engine.as_ref().unwrap().render_rgba(128,96,&AdjustParams::default()).unwrap();
        let spots=super::find_remove_dust(engine.as_ref(),80).unwrap();
        assert_eq!(spots.len(),1,"one synthetic spot should produce one editable Heal operation");
        assert!((spots[0].points[0].x-0.5).abs()<0.02 && (spots[0].points[0].y-0.5).abs()<0.02);
        assert_eq!(spots[0].mode,crate::remove::Mode::Heal);
        let document=crate::remove::RemoveDocument { version:1,spots };
        super::apply_remove_document(engine.as_ref(),&document).unwrap();
        let product=engine.as_ref().unwrap();
        let after=product.render_rgba(128,96,&AdjustParams::default()).unwrap();
        let center=((48*128+64)*4) as usize;
        assert!(after.rgba[center]>before.rgba[center]+8,"dust Heal must repair the detected dark pixel");
        assert_eq!(&after.rgba[..4],&before.rgba[..4]);
        assert_eq!(after.rgba,product.export_rgba(&AdjustParams::default()).unwrap().rgba);
        super::apply_remove_document(engine.as_ref(),&document).unwrap();
        assert_eq!(after.rgba,product.render_rgba(128,96,&AdjustParams::default()).unwrap().rgba,"dust replay must be idempotent");
        super::apply_remove_document(engine.as_ref(),&Default::default()).unwrap();
        assert_eq!(before.rgba,product.export_rgba(&AdjustParams::default()).unwrap().rgba,"deleting dust repairs restores the source");
        std::fs::remove_file(input).unwrap();
    }

    #[test]
    fn production_lama_model_smoke() {
        if std::env::var_os("PM_RUN_LAMA_MODEL_SMOKE").is_none() {
            eprintln!("skipping production LaMa model smoke; set PM_RUN_LAMA_MODEL_SMOKE=1 to enable");
            return;
        }
        use pm_engine::decode::{DecodedImage, ExifInfo, SourceEncoding};
        use crate::remove::{Mode, Point, Spot};

        let width = 64u32;
        let height = 64u32;
        let levels = [0x2c00u16, 0x3000, 0x3200, 0x3400, 0x3600, 0x3800, 0x3a00, 0x3c00];
        let mut pixels_f16 = Vec::with_capacity((width * height * 8) as usize);
        for y in 0..height {
            for x in 0..width {
                let values = [
                    levels[(x * 7 / (width - 1)) as usize],
                    levels[(y * 7 / (height - 1)) as usize],
                    levels[((x + y) * 7 / (width + height - 2)) as usize],
                    0x3c00,
                ];
                for value in values {
                    pixels_f16.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let source = DecodedImage {
            width,
            height,
            pixels_f16,
            encoding: SourceEncoding::LinearSrgb,
            as_shot_wb: None,
            format: "lama-smoke".into(),
            exif: ExifInfo::default(),
        };
        let engine = super::LoadedEngine::spawn().expect("spawn production Halide worker");
        engine.product.load_source(&source).expect("load synthetic smoke source");
        let spot = Spot {
            mode: Mode::Lama,
            points: vec![Point { x: 0.5, y: 0.5 }],
            radius: 0.08,
            feather: 0.0,
            opacity: 100.0,
            ..Spot::default()
        };
        let rect = spot.target_roi([width, height], 4.0).expect("LaMa ROI");
        let before = engine.product.render_rgba(width, height, &AdjustParams::default())
            .expect("baseline preview");
        let revision = super::apply_lama_operation(&engine, &spot, rect)
            .expect("real manifest-verified LaMa inference and publication");
        assert!(revision > 0, "LaMa must publish a repair revision");
        let preview = engine.product.render_rgba(width, height, &AdjustParams::default())
            .expect("repaired preview");
        let export = engine.product.export_rgba(&AdjustParams::default())
            .expect("repaired export");
        assert_eq!(preview.rgba, export.rgba, "preview and export must match byte-for-byte");
        let changed = (rect[1]..rect[1] + rect[3])
            .flat_map(|y| (rect[0]..rect[0] + rect[2]).map(move |x| (x, y)))
            .filter(|(x, y)| {
                let i = ((*y * width + *x) * 4) as usize;
                before.rgba[i..i + 3] != preview.rgba[i..i + 3]
            })
            .count();
        assert!(changed > 0, "the real model repair must change output pixels in its ROI");

        // Exercise the production .pmp serializer and document replay, using a
        // fresh worker as well as the same worker after switching photographs.
        let project_path = std::env::temp_dir().join(format!(
            "pixelmaster-lama-restore-{}-{}.pmp", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),
        ));
        let document = crate::remove::RemoveDocument { version: 1, spots: vec![spot] };
        let mut photo = crate::project::PhotoEntry::new("lama-smoke.synthetic".into());
        photo.tool_state = serde_json::to_value(&document).unwrap();
        let project = crate::project::Project {
            version: 2, current: 0, photos: vec![photo], path: Some(project_path.clone()),
        };
        project.save().expect("save LaMa project through production serializer");
        let restored = crate::project::Project::load(&project_path).expect("reload saved LaMa project");
        let restored_document = serde_json::from_value(restored.photos[0].tool_state.clone())
            .expect("restore Remove tool state");
        let alternate = DecodedImage {
            width, height, pixels_f16: vec![0x00, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3c].repeat((width*height) as usize),
            encoding: SourceEncoding::LinearSrgb, as_shot_wb: None,
            format: "alternate-smoke".into(), exif: ExifInfo::default(),
        };
        engine.product.load_source(&alternate).expect("switch to second photograph");
        assert!(engine.product.inpaint_patches_snapshot().unwrap().is_empty(),
            "switching photographs must discard accepted patches from the previous source");
        engine.product.load_source(&source).expect("switch back to saved photograph");
        super::apply_remove_document(Some(&engine), &restored_document).expect("replay saved LaMa after photo switch");
        let switched = engine.product.render_rgba(width, height, &restored.photos[0].params).unwrap();
        assert_eq!(preview.rgba, switched.rgba, "photo-switch replay must restore identical LaMa pixels");
        let fresh = super::LoadedEngine::spawn().expect("open restored project in fresh worker");
        fresh.product.load_source(&source).unwrap();
        super::apply_remove_document(Some(&fresh), &restored_document).expect("replay LaMa in reopened project");
        assert_eq!(preview.rgba, fresh.product.render_rgba(width, height, &restored.photos[0].params).unwrap().rgba,
            "reopened project must reproduce saved LaMa pixels");
        assert_eq!(preview.rgba, fresh.product.export_rgba(&restored.photos[0].params).unwrap().rgba,
            "restored project preview/export must match");
        std::fs::remove_file(project_path).unwrap();
    }

    #[test]
    fn remove_export_then_empty_export_reloads_clean_source() {
        if std::env::var_os("PM_HALIDE_WORKER").is_none() {
            eprintln!("skipping Remove export replay smoke; set PM_HALIDE_WORKER to a dev AOT worker");
            return;
        }
        use crate::remove::{Mode, Point, RemoveDocument, Spot};
        use std::collections::HashMap;
        use std::time::{SystemTime, UNIX_EPOCH};

        let root = std::env::temp_dir().join(format!(
            "pixelmaster-remove-export-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos(),
        ));
        std::fs::create_dir_all(&root).unwrap();
        let input = root.join("source.png");
        let width = 64;
        let height = 64;
        image::RgbImage::from_fn(width, height, |x, _| {
            let value = (x * 4).min(255) as u8;
            image::Rgb([value, 255 - value, value / 2])
        }).save(&input).unwrap();

        let params = AdjustParams::default();
        let curves = crate::project::CurveBank::default();
        let local_curves = HashMap::new();
        let (analysis_tx, _analysis_rx) = std::sync::mpsc::channel();
        let mut engine = None;
        let mut last_loaded = None;
        let baseline = root.join("baseline.jpg");
        super::export_one(
            &mut engine, &input, &baseline, &params, &curves, &local_curves,
            &RemoveDocument::default(), &Default::default(), &mut last_loaded, &analysis_tx, 1,
        ).expect("export the unedited source baseline");
        let original = engine.as_ref().unwrap().product.render_rgba(width, height, &params).unwrap();

        let repaired = root.join("repaired.jpg");
        let remove = RemoveDocument {
            version: 1,
            spots: vec![Spot {
                mode: Mode::Clone,
                points: vec![Point { x: 0.5, y: 0.5 }],
                radius: 0.12,
                feather: 0.0,
                opacity: 100.0,
                source_offset: Some(Point { x: -0.25, y: 0.0 }),
                ..Spot::default()
            }],
        };
        super::export_one(
            &mut engine, &input, &repaired, &params, &curves, &local_curves,
            &remove, &Default::default(), &mut last_loaded, &analysis_tx, 2,
        ).expect("export the Remove replay");
        let product = &engine.as_ref().unwrap().product;
        let preview = product.render_rgba(width, height, &params).unwrap();
        let export = product.export_rgba(&params).unwrap();
        assert_eq!(preview.rgba, export.rgba, "Remove preview/export pixels must match");
        let target = ((32 * width + 32) * 4) as usize;
        let donor = ((32 * width + 16) * 4) as usize;
        for c in 0..3 {
            assert!(preview.rgba[target+c].abs_diff(original.rgba[donor+c]) <= 1,
                "Clone must sample the donor 16 source pixels left, not a fractional-pixel offset");
        }
        super::apply_remove_document(engine.as_ref(), &remove).expect("replay the same saved Remove document");
        let replayed = engine.as_ref().unwrap().product.render_rgba(width, height, &params).unwrap();
        assert_eq!(preview.rgba, replayed.rgba,
            "replaying a saved document must replace, not duplicate, its accepted patches");
        let over_budget = RemoveDocument {
            version: 1,
            spots: (0..17).map(|index| Spot {
                mode: Mode::Clone,
                points: vec![Point { x: 0.1 + index as f32 * 0.045, y: 0.35 }],
                radius: 0.02,
                feather: 0.0,
                opacity: 100.0,
                source_offset: Some(Point { x: -0.03, y: 0.0 }),
                ..Spot::default()
            }).collect(),
        };
        assert!(super::apply_remove_document(engine.as_ref(), &over_budget).is_err(),
            "a document exceeding the worker's patch capacity must fail visibly");
        let (ack_tx,ack_rx)=std::sync::mpsc::sync_channel(1);
        super::replay_remove_checked(engine.as_ref(),over_budget,
            engine.as_ref().unwrap().source_epoch,ack_tx);
        let (accepted,error)=ack_rx.recv().unwrap();
        assert!(error.is_some(),"failed replay requires an explicit rejected acknowledgment");
        assert_eq!(accepted,remove,"failure acknowledgment keeps the previously accepted document");
        let after_failure = engine.as_ref().unwrap().product.render_rgba(width, height, &params).unwrap();
        assert_eq!(replayed.rgba, after_failure.rgba,
            "a failed over-budget replay must restore the previously accepted repair cache");
        let automatic_rgba = [40, 210, 70, 255].repeat(16);
        let automatic = ([4, 4, 4, 4], automatic_rgba.clone(), false);
        super::replace_automatic_inpaint_patches(&engine.as_ref().unwrap().product,
            &[(automatic.0, automatic_rgba.as_slice())]).expect("upload automatic retouch after Remove");
        let with_automatic = engine.as_ref().unwrap().product.render_rgba(width, height, &params).unwrap();
        assert_eq!(replayed.rgba, with_automatic.rgba,
            "automatic retouch upload must preserve manual pixels at default blemish strength");
        super::apply_remove_document(engine.as_ref(), &RemoveDocument::default())
            .expect("clear the manual document while retaining automatic retouch");
        assert_eq!(engine.as_ref().unwrap().product.inpaint_patches_snapshot().unwrap(), vec![automatic],
            "clearing Remove must retain automatic retouch pixels and flags");

        let overlap_rgba=[210,50,40,255].repeat(16);
        let overlap=([30,30,4,4],overlap_rgba.clone(),false);
        super::replace_automatic_inpaint_patches(&engine.as_ref().unwrap().product,
            &[(overlap.0,overlap_rgba.as_slice())]).unwrap();
        super::apply_remove_document(engine.as_ref(),&remove).unwrap();
        let overlapping=engine.as_ref().unwrap().render_rgba(width,height,&params).unwrap();
        super::apply_remove_document(engine.as_ref(),&remove).unwrap();
        assert_eq!(overlapping.rgba,engine.as_ref().unwrap().render_rgba(width,height,&params).unwrap().rgba,
            "overlapping automatic/manual replay must use the same complete automatic base");
        super::apply_remove_document(engine.as_ref(),&RemoveDocument::default()).unwrap();
        assert_eq!(engine.as_ref().unwrap().inpaint_patches_snapshot().unwrap(),vec![overlap],
            "deleting a manual repair must restore automatic pixels inside its former ROI");

        let clean = root.join("clean-after-remove.jpg");
        super::export_one(
            &mut engine, &input, &clean, &params, &curves, &local_curves,
            &RemoveDocument::default(), &Default::default(), &mut last_loaded, &analysis_tx, 3,
        ).expect("export an empty Remove document after the repaired photo");
        let baseline_rgb = image::open(&baseline).unwrap().to_rgb8();
        let repaired_rgb = image::open(&repaired).unwrap().to_rgb8();
        assert_ne!(baseline_rgb.as_raw(), repaired_rgb.as_raw(),
            "the accepted Clone operation must change exported pixels");
        assert_eq!(std::fs::read(&baseline).unwrap(), std::fs::read(&clean).unwrap(),
            "same-photo empty Remove export must exactly match the clean baseline");
        // Exercise the production worker transaction boundary without requiring
        // ONNX: these outputs must be discarded before postprocessing pixels.
        let product = &engine.as_ref().unwrap().product;
        let prepare = || {
            let (analysis, tensor, ai) = product.next_ai_revisions().unwrap();
            product.load_ai_mask(8, 8, &[255; 64], ai).unwrap();
            product.prepare_ai_input(pm_render_contract::TensorModel::Lama, analysis, tensor, ai, ai,
                pm_render_contract::AiTransform {
                    identity: ai,
                    output_width: 8,
                    output_height: 8,
                    source_from_output: [1.0, 0.0, 20.0, 0.0, 1.0, 20.0],
                }).expect("prepare a real worker LaMa transaction").transaction
        };
        let output_for = |transaction: &pm_render_contract::AiTransaction| {
            pm_ai::tensor_boundary::seal_f32_outputs(
                "pm-rejected-lama-test-output", transaction.source_id, transaction.source_revision,
                transaction.tensor_revision, &[pm_ai::tensor_boundary::F32TensorOutput {
                    model: pm_render_contract::TensorModel::Lama,
                    request_id: transaction.request_id,
                    slot: 0,
                    shape: &[1, 3, 512, 512],
                    values: &vec![0.5; 3 * 512 * 512],
                }],
            ).unwrap()
        };
        let cancelled = prepare();
        product.cancel_ai_transaction(cancelled.clone(), pm_render_contract::AiDiscardReason::Cancelled)
            .expect("cancel the live worker transaction");
        assert!(product.postprocess_ai_output(cancelled.clone(), output_for(&cancelled)).is_err(),
            "cancelled inference output must be rejected by the worker");
        let stale = prepare();
        product.load_source(&pm_engine::decode_file(&input).unwrap()).unwrap();
        assert!(product.postprocess_ai_output(stale.clone(), output_for(&stale)).is_err(),
            "source replacement must discard the previous photo's live transaction");
        assert_eq!(product.render_rgba(width, height, &params).unwrap().rgba,
            product.export_rgba(&params).unwrap().rgba,
            "discarded transactions must leave the replacement source consistent");
        drop(engine);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn new_source_requests_wait_for_the_matching_loaded_source() {
        let latest = std::sync::Mutex::new(Some(super::RenderRequest {
            id: 1,
            command_stage: 0,
            epoch: 2,
            width: 1536,
            height: 1024,
            params: std::sync::Arc::new(AdjustParams::default()),
        }));
        assert!(super::take_render_request(&latest, 1, 0).is_none());
        assert!(latest.lock().unwrap().is_some());
        assert!(super::take_render_request(&latest, 2, 0).is_some());
        assert!(latest.lock().unwrap().is_none());
    }

    #[test]
    fn render_bursts_keep_one_wakeup_and_the_latest_parameters() {
        let (tx, rx) = std::sync::mpsc::channel();
        let bridge = super::RenderBridge {
            request_id: std::sync::atomic::AtomicU64::new(0),
            command_stage: std::sync::atomic::AtomicU64::new(0),
            tx,
            latest: std::sync::Arc::new(std::sync::Mutex::new(None)),
            epoch: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(2)),
            denoise_cancel:std::sync::Mutex::new(None),
            events: None,
        };
        for i in 0..100 {
            bridge
                .submit_render(
                    AdjustParams {
                        exposure: i as f32 / 100.0,
                        ..Default::default()
                    },
                    1536,
                    1024,
                )
                .unwrap();
        }
        assert!(matches!(rx.try_recv(), Ok(super::Cmd::Render(0))));
        assert!(rx.try_recv().is_err());
        assert!(super::take_render_request(&bridge.latest, 1, 0).is_none());
        let request = super::take_render_request(&bridge.latest, 2, 0).unwrap();
        assert_eq!(request.id, 100);
        assert_eq!((request.width, request.height), (4096, 4096));
        assert_eq!(request.params.exposure, 0.99);
        bridge
            .submit_render(AdjustParams::default(), 1536, 1024)
            .unwrap();
        let super::Cmd::Render(old_stage) = rx.try_recv().unwrap() else {
            panic!("missing wakeup")
        };
        bridge
            .set_curve_points(0, vec![(0.0, 0.0), (1.0, 1.0)])
            .unwrap();
        bridge
            .submit_render(AdjustParams::default(), 1536, 1024)
            .unwrap();
        assert!(super::take_render_request(&bridge.latest, 2, old_stage).is_none());
        assert!(matches!(rx.try_recv(), Ok(super::Cmd::SetCurve { .. })));
        let super::Cmd::Render(new_stage) = rx.try_recv().unwrap() else {
            panic!("missing barrier wakeup")
        };
        assert!(new_stage > old_stage);
        assert_eq!(
            super::take_render_request(&bridge.latest, 2, new_stage)
                .unwrap()
                .id,
            102
        );
        drop(rx);
        for _ in 0..2 {
            assert!(bridge
                .submit_render(AdjustParams::default(), 1536, 1024)
                .is_err());
            assert!(bridge.latest.lock().unwrap().is_none());
        }
    }

    #[test]
    fn exports_request_masks_for_beauty_geometry_and_local_curves() {
        let mut params = AdjustParams::default();
        assert!(!super::requires_analysis(&params));
        params.skin_whiten = 50.0;
        assert!(super::requires_analysis(&params));
        params.skin_whiten = 0.0;
        for value in [-100.0, 100.0] {
            params.skin_temperature = value;
            assert!(super::requires_analysis(&params));
            params.skin_temperature = 0.0;
            params.skin_tint = value;
            assert!(super::requires_analysis(&params));
            params.skin_tint = 0.0;
            assert!(!super::requires_analysis(&params));
        }
        params.eye_size = 20.0;
        assert!(super::requires_analysis(&params));
        params.eye_size = 0.0;
        params.lt_curve_active[0] = 1;
        assert!(super::requires_analysis(&params));
    }

    #[test]
    fn portrait_mask_uses_face_and_neck_skin_without_dilating_features() {
        let mut bank = vec![0u8; 2 * 68];
        bank[3] = 200;
        bank[13] = 90;
        bank[7] = 255;
        bank[68 + 7] = 255;
        let analysis = pm_ai::analyzer::PhotoAnalysis {
            context: pm_ai::AIContext {
                faces: Vec::new(),
                poses: Vec::new(),
                model: String::new(),
                source_key: None,
                identity_ledger: Vec::new(),
            },
            source_width: 2,
            source_height: 1,
            proxy_width: 2,
            proxy_height: 1,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: Some(bank),
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: [None, None, None, None],
        };
        let (width, height, rgba) = super::portrait_mask(&analysis, -1.0).unwrap();
        assert_eq!((width, height), (2, 1));
        assert_eq!(rgba[0], 200);
        assert_eq!(rgba[1], 255);
        assert_eq!(rgba[4], 0);
        assert_eq!(rgba[5], 255);
    }

    #[test]
    fn local_overlay_uses_canonical_semantic_and_person_indices() {
        let mut bank = [0; 68];
        bank[1] = 200;
        bank[3] = 90;
        bank[17 + 3] = 180;
        bank[11] = 100;
        assert_eq!(super::local_mask_rgba(&bank, 0, 3).unwrap()[0], 180);
        assert_eq!(super::local_mask_rgba(&bank, 2, 3).unwrap()[0], 90);
        assert_eq!(super::local_mask_rgba(&bank, 0, 1).unwrap()[0], 200);
        assert_eq!(super::local_mask_rgba(&bank, 1, 0).unwrap()[0], 100);
        assert!(super::local_mask_rgba(&bank, 0, 17).is_none());
    }

    #[test]
    fn under_eye_region_and_overlay_keep_unselected_pixels_clear() {
        assert_eq!(under_eye_alpha(100.0, 109.0, [100.0, 100.0, 10.0], [1.0, 0.0]), 255);
        assert_eq!(under_eye_alpha(100.0, 90.0, [100.0, 100.0, 10.0], [1.0, 0.0]), 0);
        let (sin, cos) = 0.6f32.sin_cos();
        assert_eq!(under_eye_alpha(100.0 - sin * 9.0, 100.0 + cos * 9.0,
            [100.0, 100.0, 10.0], [cos, sin]), 255);
        assert_eq!(under_eye_alpha(100.0 + sin * 9.0, 100.0 - cos * 9.0,
            [100.0, 100.0, 10.0], [cos, sin]), 0);
        let mask = mask_render_image(vec![0, 255, 0, 255, 255, 0, 0, 0], 2, 1);
        assert_eq!(mask.as_bytes(0).unwrap()[3], 0);
        assert_eq!(mask.as_bytes(0).unwrap()[7], 100);
    }

    #[test]
    fn geometry_converts_forward_pixels_to_inverse_sampling_uv() {
        assert_eq!(
            sampling_anchor([100.0, 50.0], [80.0, 60.0], 200, 100),
            [0.4, 0.6, 0.5, 0.5]
        );
    }

    #[test]
    fn preview_keeps_source_aspect_at_both_quality_levels() {
        for edge in [1536, 4096] {
            for source in [
                (6000, 4000),
                (4000, 6000),
                (4688, 7028),
                (4000, 4000),
                (10000, 1000),
            ] {
                let (width, height) = preview_dimensions(source, edge);
                assert_eq!(width.max(height), edge.min(source.0.max(source.1)));
                let expected_width = height as f64 * source.0 as f64 / source.1 as f64;
                assert!((width as f64 - expected_width).abs() <= 5.0);
            }
        }
        assert_eq!(preview_dimensions((4000, 6000), 1536), (1024, 1536));
        assert_eq!(preview_dimensions((6000, 4000), 1536), (1536, 1024));
        assert_eq!(preview_dimensions((800, 600), 4096), (800, 600));
        assert_eq!(preview_dimensions((600, 800), 1536), (600, 800));
        assert_eq!(preview_dimensions((0, 0), 4096), (1, 1));
    }
    #[test]
    fn bins_sample_bgra_channels_at_fixed_stride() {
        let mut bytes = vec![0; 4 * 4 * 4];
        bytes[0..4].copy_from_slice(&[3, 2, 1, 255]);
        let bins = histogram_bins(&bytes, 4, 4);
        assert_eq!(bins[0][1], 1);
        assert_eq!(bins[1][2], 1);
        assert_eq!(bins[2][3], 1);
        assert_eq!(bins[0].iter().sum::<u32>(), 1);
    }

    #[test]
    fn converts_engine_rgba_to_gpui_bgra() {
        let image = render_image_from_rgba(vec![1, 2, 3, 255], 1, 1);
        assert_eq!(image.as_bytes(0), Some(&[3, 2, 1, 255][..]));
    }
}
