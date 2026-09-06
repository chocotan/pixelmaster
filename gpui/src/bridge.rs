use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::Duration,
};

use anyhow::{Context as _, Result};
use gpui_kit::{App, AppContext, AsyncApp, Entity, RenderImage};
use image::{Frame as ImageFrame, RgbaImage};
use pm_ai::analyzer::{NativePhotoAnalyzer, PhotoAnalysis};
use pm_engine::{encode_jpeg_turbo, AdjustParams, ProductHalideEngine, SourceRgbStatisticsRegion};

use crate::{project::CurveBank, state::ExportState};

pub enum Cmd {
    LoadSource {
        path: PathBuf,
        epoch: u64,
    },
    Render,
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
        index: usize,
        total: usize,
    },
}

#[derive(Clone)]
pub struct RenderRequest {
    pub params: Arc<AdjustParams>,
    pub width: u32,
    pub height: u32,
    pub epoch: u64,
}

pub enum BridgeEvent {
    Loading {
        epoch: u64,
    },
    SourceLoaded {
        size: (u32, u32),
        histogram: Option<pm_engine::SourceRgbStatistics>,
        epoch: u64,
    },
    AnalysisReady {
        person_count: u32,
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

pub struct RenderBridge {
    tx: mpsc::Sender<Cmd>,
    latest: Arc<Mutex<Option<RenderRequest>>>,
    epoch: Arc<AtomicU64>,
    events: Option<mpsc::Receiver<BridgeEvent>>,
}

#[derive(Clone)]
pub struct ExportItem {
    pub input: PathBuf,
    pub output: PathBuf,
    pub params: AdjustParams,
    pub curves: CurveBank,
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
            tx,
            latest,
            epoch,
            events: Some(event_rx),
        }
    }

    pub fn take_events(&mut self) -> mpsc::Receiver<BridgeEvent> {
        self.events
            .take()
            .expect("render bridge events already taken")
    }

    pub fn load_source(&self, path: PathBuf) -> Result<()> {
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
        self.tx
            .send(Cmd::SetCurve { channel, points })
            .context("render thread stopped")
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
        self.tx
            .send(Cmd::SetLocalCurve {
                record,
                channel,
                points,
            })
            .context("render thread stopped")
    }

    pub fn set_face_mask_rgba(&self, width: u32, height: u32, rgba: Vec<u8>) -> Result<()> {
        self.tx
            .send(Cmd::SetFaceMask {
                width,
                height,
                rgba,
            })
            .context("render thread stopped")
    }

    pub fn set_local_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u16,
        data: Vec<u8>,
    ) -> Result<()> {
        self.tx
            .send(Cmd::SetLocalMaskBank {
                width,
                height,
                channels,
                data,
            })
            .context("render thread stopped")
    }

    pub fn refresh_geometry(&self, params: AdjustParams) -> Result<()> {
        self.tx
            .send(Cmd::RefreshGeometry { params })
            .context("render thread stopped")
    }

    pub fn refresh_face_mask(&self, active_face: f32) -> Result<()> {
        self.tx
            .send(Cmd::RefreshFaceMask { active_face })
            .context("render thread stopped")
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
            self.tx
                .send(Cmd::SetCurve { channel: channel as u8, points: points.clone() })
                .context("render thread stopped")?;
        }
        for (record, bank) in local_curves {
            for (channel, points) in bank.iter().enumerate() {
                self.tx
                    .send(Cmd::SetLocalCurve { record: *record, channel: channel as u8, points: points.clone() })
                    .context("render thread stopped")?;
            }
        }
        self.submit_render(params, 1536, 1024)
    }

    pub fn submit_render(&self, params: AdjustParams, width: u32, height: u32) -> Result<()> {
        *self.latest.lock().expect("latest render lock") = Some(RenderRequest {
            params: Arc::new(params),
            width: width.max(1),
            height: height.max(1),
            epoch: self.epoch.load(Ordering::Acquire),
        });
        self.tx.send(Cmd::Render).context("render thread stopped")
    }

    pub fn start_event_pump(
        &mut self,
        render_state: Entity<crate::state::RenderState>,
        editor_state: Entity<crate::state::EditorState>,
        export_state: Entity<ExportState>,
        cx: &mut App,
        grab_path: Option<PathBuf>,
    ) {
        let receiver = self.take_events();
        cx.spawn(async move |cx: &mut AsyncApp| {
            let mut epoch = 0;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                while let Ok(event) = receiver.try_recv() {
                    match event {
                        BridgeEvent::Loading { epoch: next } => {
                            epoch = next;
                            cx.update_entity(&render_state, |state, cx| {
                                state.engine_status = crate::state::EngineStatus::Loading;
                                state.analysis_status = crate::state::AnalysisStatus::Analyzing;
                                cx.notify();
                            });
                        }
                        BridgeEvent::SourceLoaded {
                            size,
                            histogram,
                            epoch: next,
                        } => {
                            epoch = next;
                            cx.update_entity(&render_state, |state, cx| {
                                state.source_size = size;
                                state.histogram = histogram;
                                state.engine_status = crate::state::EngineStatus::Ready;
                                state.analysis_status = crate::state::AnalysisStatus::Analyzing;
                                cx.notify();
                            });
                        }
                        BridgeEvent::AnalysisReady {
                            person_count,
                            epoch: next,
                        } if next == epoch => {
                            cx.update_entity(&render_state, |state, cx| {
                                state.analysis_status =
                                    crate::state::AnalysisStatus::Ready { person_count };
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
                            epoch: frame_epoch,
                        } if frame_epoch == epoch => {
                            if let Some(path) = grab_path.as_ref() {
                                if width.max(height) >= 4096 {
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
                                state.frame = Some(image);
                                state.frame_size = (width, height);
                                state.histogram_bins = histogram_bins;
                                state.last_gpu_ms = Some(gpu_ms);
                                state.engine_status = crate::state::EngineStatus::Ready;
                                cx.notify();
                            });
                        }
                        BridgeEvent::MaskOverlay(image) => {
                            cx.update_entity(&editor_state, |state, cx| {
                                state.mask_overlay = Some(image);
                                cx.notify();
                            });
                        }
                        BridgeEvent::Error(message) => {
                            eprintln!("[pixelmaster] render error: {message}");
                            cx.update_entity(&render_state, |state, cx| {
                                state.engine_status =
                                    crate::state::EngineStatus::WorkerDown(message);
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
                                    job.ok = ok;
                                    job.reason = reason;
                                    job.output = output;
                                } else {
                                    state.jobs.push(crate::state::ExportJob {
                                        path,
                                        output,
                                        progress,
                                        ok,
                                        reason,
                                    });
                                }
                                state.running = !(index + 1 == total && progress >= 1.0);
                                cx.notify();
                            });
                        }
                        BridgeEvent::AnalysisReady { .. }
                        | BridgeEvent::AnalysisFailed { .. }
                        | BridgeEvent::SidecarDegraded { .. }
                        | BridgeEvent::Frame { .. } => {}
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
    let mut engine: Option<ProductHalideEngine> = None;
    let mut last_request: Option<RenderRequest> = None;
    let mut last_loaded: Option<PathBuf> = None;
    let mut last_analysis: Option<PhotoAnalysis> = None;
    let mut export_viewed: Option<PathBuf> = None;
    while let Ok(command) = command_rx.recv() {
        match command {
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
                    let _ = event_tx.send(BridgeEvent::Error(error.to_string()));
                } else {
                    last_loaded = Some(path);
                }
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
                    let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(
                        render_image_from_rgba(rgba, width, height),
                    )));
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
                if let Err(error) = product.set_inpaint_patches(&refs) {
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
            Cmd::RefreshFaceMask { active_face } => {
                if let (Some(analysis), Some(product)) = (last_analysis.as_ref(), engine.as_ref()) {
                    if let Some((width, height, rgba)) = portrait_mask(analysis, active_face) {
                        if let Err(error) = product.set_face_mask_rgba(width, height, &rgba) {
                            let _ = event_tx
                                .send(BridgeEvent::Error(format!("set face mask: {error}")));
                        } else {
                            let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(
                                render_image_from_rgba(rgba, width, height),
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
                index,
                total,
            } => {
                process_export(
                    input,
                    output,
                    params,
                    curves,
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
            Cmd::Render => {
                let request = latest
                    .lock()
                    .expect("latest render lock")
                    .take()
                    .or_else(|| last_request.clone());
                let Some(request) = request else { continue };
                last_request = Some(request.clone());
                render_one(&engine, &event_tx, &epoch, request.clone());
                if request.width.max(request.height) == 1536 {
                    loop {
                        match command_rx.recv_timeout(Duration::from_millis(300)) {
                            Ok(Cmd::Render) => {
                                if let Some(next) =
                                    latest.lock().expect("latest render lock").take()
                                {
                                    last_request = Some(next.clone());
                                    render_one(&engine, &event_tx, &epoch, next);
                                }
                            }
                            Ok(other) => {
                                process_non_render(
                                    other,
                                    &mut engine,
                                    &event_tx,
                                    &latest,
                                    &epoch,
                                    &mut last_loaded,
                                    &mut last_request,
                                    &mut last_analysis,
                                    &analysis_tx,
                                    &mut export_viewed,
                                );
                                break;
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                let mut settle = latest
                                    .lock()
                                    .expect("latest render lock")
                                    .take()
                                    .or_else(|| last_request.clone());
                                if let Some(request) = settle.as_mut() {
                                    let scale = 4096.0 / request.width.max(request.height) as f32;
                                    request.width =
                                        ((request.width as f32) * scale).round().max(1.0) as u32;
                                    request.height =
                                        ((request.height as f32) * scale).round().max(1.0) as u32;
                                    if request.epoch == epoch.load(Ordering::Acquire) {
                                        render_one(&engine, &event_tx, &epoch, request.clone());
                                    }
                                }
                                break;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                    }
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
    index: usize,
    total: usize,
    event_tx: &mpsc::Sender<BridgeEvent>,
    engine: &mut Option<ProductHalideEngine>,
    epoch: &Arc<AtomicU64>,
    latest: &Arc<Mutex<Option<RenderRequest>>>,
    last_loaded: &mut Option<PathBuf>,
    last_request: &mut Option<RenderRequest>,
    analysis_tx: &mpsc::Sender<AnalysisRequest>,
    export_viewed: &mut Option<PathBuf>,
) {
    if index == 0 {
        // 队列首项：记录用户正在查看的照片（而非任一被导出的照片）。
        *export_viewed = last_loaded.clone();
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
    let result = export_one(engine, &input, &output, &params, &curves, last_loaded);
    let ok = result.is_ok();
    let reason = result.as_ref().err().map(|error| error.to_string());
    if let Some(error) = result.as_ref().err() {
        eprintln!("[pixelmaster] export failed: {error}");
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
    let Some(path) = export_viewed.take() else {
        return;
    };
    let current_epoch = epoch.load(Ordering::Acquire);
    if load_source(engine, event_tx, &path, current_epoch, analysis_tx).is_ok() {
        *last_request = latest
            .lock()
            .expect("latest render lock")
            .take()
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
    engine: &mut Option<ProductHalideEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    latest: &Arc<Mutex<Option<RenderRequest>>>,
    epoch: &Arc<AtomicU64>,
    last_loaded: &mut Option<PathBuf>,
    last_request: &mut Option<RenderRequest>,
    last_analysis: &mut Option<PhotoAnalysis>,
    analysis_tx: &mpsc::Sender<AnalysisRequest>,
    export_viewed: &mut Option<PathBuf>,
) {
    match command {
        Cmd::LoadSource {
            path,
            epoch: source_epoch,
        } => {
            *last_analysis = None;
            let _ = event_tx.send(BridgeEvent::Loading {
                epoch: source_epoch,
            });
            if load_source(engine, event_tx, &path, source_epoch, analysis_tx).is_ok() {
                *last_loaded = Some(path);
            }
        }
        Cmd::Render => {}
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
                    let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(
                        render_image_from_rgba(rgba, width, height),
                    )));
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
                let _ = product.set_inpaint_patches(&refs);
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
        Cmd::RefreshFaceMask { active_face } => {
            if let (Some(analysis), Some(product)) = (last_analysis.as_ref(), engine.as_ref()) {
                if let Some((width, height, rgba)) = portrait_mask(analysis, active_face) {
                    if product.set_face_mask_rgba(width, height, &rgba).is_ok() {
                        let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(
                            render_image_from_rgba(rgba, width, height),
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
            index,
            total,
        } => {
            process_export(
                input,
                output,
                params,
                curves,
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
    engine: &mut Option<ProductHalideEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    path: &PathBuf,
    epoch: u64,
    analysis_tx: &mpsc::Sender<AnalysisRequest>,
) -> Result<()> {
    if engine.is_none() {
        *engine = Some(ProductHalideEngine::spawn_resolved(
            ProductHalideEngine::resolve_worker()?,
        )?);
    }
    eprintln!("[pixelmaster] engine load source epoch={epoch} path={}", path.display());
    let product = engine.as_ref().expect("engine initialized");
    let decoded =
        pm_engine::decode_file(path).with_context(|| format!("decode {}", path.display()))?;
    product.load_source(&decoded).context("load source")?;
    let histogram = product
        .source_rgb_statistics(SourceRgbStatisticsRegion::WholeSourceAnalysis)
        .ok();
    let size = product
        .source_size()
        .unwrap_or((decoded.width, decoded.height));
    let _ = event_tx.send(BridgeEvent::SourceLoaded {
        size,
        histogram,
        epoch,
    });
    analysis_tx
        .send(AnalysisRequest {
            path: path.clone(),
            epoch,
        })
        .context("analysis thread stopped")?;
    Ok(())
}

fn export_one(
    engine: &mut Option<ProductHalideEngine>,
    input: &PathBuf,
    output: &PathBuf,
    params: &AdjustParams,
    curves: &CurveBank,
    last_loaded: &mut Option<PathBuf>,
) -> Result<()> {
    if engine.is_none() {
        *engine = Some(ProductHalideEngine::spawn_resolved(
            ProductHalideEngine::resolve_worker()?,
        )?);
    }
    let product = engine.as_ref().expect("engine initialized");
    if last_loaded.as_ref() != Some(input) {
        let decoded =
            pm_engine::decode_file(input).with_context(|| format!("decode {}", input.display()))?;
        product
            .load_source(&decoded)
            .context("load export source")?;
        *last_loaded = Some(input.clone());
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
    let frame = product.export_rgba(params).context("export RGBA")?;
    let (jpeg, _) = encode_jpeg_turbo(&frame, 95).context("encode JPEG")?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = output.with_extension("jpg.tmp");
    fs::write(&tmp, jpeg)?;
    fs::rename(tmp, output)?;
    Ok(())
}

fn render_one(
    engine: &Option<ProductHalideEngine>,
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
    let result = product
        .render_rgba(request.width, request.height, &request.params)
        .or_else(|first| {
            product
                .explicit_retry_renderer()
                .and_then(|_| product.render_rgba(request.width, request.height, &request.params))
                .map_err(|second| anyhow::anyhow!("{first}; retry failed: {second}"))
        });
    let frame = match result {
        Ok(frame) => frame,
        Err(error) => {
            let _ = event_tx.send(BridgeEvent::Error(error.to_string()));
            return;
        }
    };
    if request.epoch != epoch.load(Ordering::Acquire) {
        return;
    }
    eprintln!(
        "[pixelmaster] frame edge={} {}x{} gpu_ms={:.2} epoch={}",
        request.width.max(request.height),
        frame.width,
        frame.height,
        frame.gpu_ms,
        request.epoch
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
        epoch: request.epoch,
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
}

fn models_directory() -> PathBuf {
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

fn analysis_loop(
    requests: mpsc::Receiver<AnalysisRequest>,
    command_tx: mpsc::Sender<Cmd>,
    epoch: Arc<AtomicU64>,
    models_dir: PathBuf,
) {
    let mut analyzer = NativePhotoAnalyzer::new(models_dir.clone());
    eprintln!(
        "[pixelmaster] analysis thread ready models={}",
        models_dir.display()
    );
    while let Ok(request) = requests.recv() {
        if request.epoch != epoch.load(Ordering::Acquire) {
            continue;
        }
        let result = if !onnxruntime_likely_available() {
            Err(anyhow::anyhow!(
                "ONNX Runtime dylib unavailable; check libonnxruntime.so / ORT_DYLIB_PATH"
            ))
        } else {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pm_engine::decode_file(&request.path)
                    .with_context(|| format!("analysis decode {}", request.path.display()))
                    .and_then(|decoded| analyzer.analyze(&decoded))
            })).unwrap_or_else(|_| Err(anyhow::anyhow!("ONNX Runtime initialization panicked; check libonnxruntime.so / ORT_DYLIB_PATH")))
        };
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
    engine: &Option<ProductHalideEngine>,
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
    let params = latest
        .lock()
        .expect("latest render lock")
        .as_ref()
        .cloned()
        .or_else(|| last_request.clone())
        .map(|request| *request.params)
        .unwrap_or_default();
    if let Err(error) = upload_analysis_sidecars(product, &analysis, &params, event_tx) {
        let message = format!("AI sidecar upload failed: {error:#}");
        eprintln!("[pixelmaster] {message}");
        let _ = event_tx.send(BridgeEvent::AnalysisFailed {
            message,
            epoch: result_epoch,
        });
        return;
    }
    *last_analysis = Some(analysis);
    eprintln!("[pixelmaster] analysis sidecars uploaded epoch={result_epoch}; settle render");
    let _ = event_tx.send(BridgeEvent::AnalysisReady {
        person_count: last_analysis.as_ref().map_or(0, |value| value.person_count),
        epoch: result_epoch,
    });
    settle_render(engine, event_tx, epoch, latest, last_request);
}

/// 逐 sidecar 容错上传（对齐 Qt `reportEngineError` 语义：单项失败只降级该功能，
/// 不拖垮整个分析结果——例如高分辨率源下 inpaint patch 超出契约 1024 边长上限）。
fn upload_analysis_sidecars(
    product: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    event_tx: &mpsc::Sender<BridgeEvent>,
) -> Result<()> {
    let mut failures: Vec<&str> = Vec::new();
    if let Some((width, height, rgba)) = portrait_mask(analysis, params.active_face) {
        match product.set_face_mask_rgba(width, height, &rgba) {
            Ok(()) => {
                eprintln!(
                    "[pixelmaster] sidecar upload face_mask_rgba {}x{}",
                    width, height
                );
                let _ = event_tx.send(BridgeEvent::MaskOverlay(Arc::new(render_image_from_rgba(
                    rgba, width, height,
                ))));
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
    match product.set_inpaint_patches(&patches) {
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
    if !failures.is_empty() {
        let _ = event_tx.send(BridgeEvent::SidecarDegraded {
            failed: failures.join(","),
        });
    }
    Ok(())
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
    };
    if !liquify.any_active() {
        return product.set_geometry_anchors(&[]);
    }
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
        for (anchor, (origin, target)) in pm_ai::warp::build_anchors(face, &liquify)
            .into_iter()
            .take(64)
            .enumerate()
        {
            faces[index][anchor] = [origin[0], origin[1], target[0], target[1]];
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
    let mut rgba = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * 68;
            let mut coverage = 0u8;
            let mut protection = 0u8;
            for slot in 0..4 {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                coverage = coverage.max(bank[base + slot * 17 + 3]);
                for semantic in [6, 7, 8, 9, 10, 14, 15, 16] {
                    protection = protection.max(bank[base + slot * 17 + semantic]);
                }
            }
            let out = (y * width + x) * 4;
            rgba[out..out + 4].copy_from_slice(&[coverage, protection, 0, 255]);
        }
    }
    dilate_mask_channel(&mut rgba, width, height, 1, 24);
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

fn dilate_mask_channel(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    channel: usize,
    radius: usize,
) {
    let mut horizontal = rgba.to_vec();
    for y in 0..height {
        for x in 0..width {
            let start = x.saturating_sub(radius);
            let end = (x + radius + 1).min(width);
            horizontal[(y * width + x) * 4 + channel] = (start..end)
                .map(|sample| rgba[(y * width + sample) * 4 + channel])
                .max()
                .unwrap_or(0);
        }
    }
    for y in 0..height {
        for x in 0..width {
            let start = y.saturating_sub(radius);
            let end = (y + radius + 1).min(height);
            rgba[(y * width + x) * 4 + channel] = (start..end)
                .map(|sample| horizontal[(sample * width + x) * 4 + channel])
                .max()
                .unwrap_or(0);
        }
    }
}

fn settle_render(
    engine: &Option<ProductHalideEngine>,
    event_tx: &mpsc::Sender<BridgeEvent>,
    epoch: &Arc<AtomicU64>,
    latest: &Arc<Mutex<Option<RenderRequest>>>,
    last_request: &mut Option<RenderRequest>,
) {
    let current_epoch = epoch.load(Ordering::Acquire);
    let Some(mut request) = latest
        .lock()
        .expect("latest render lock")
        .as_ref()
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
    use super::{histogram_bins, render_image_from_rgba};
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
