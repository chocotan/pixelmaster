mod ai_remove;
mod analysis;

pub use ai_remove::AiRemoveDelivery;
pub(crate) use analysis::mask_timing;

use crate::{
    beauty,
    i18n::tr,
    masks::{self, OverlayTarget},
    models, tools,
};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_render_contract::RenderExtent;
use pm_sdk::{LoadedPhotoInfo, Recipe, RenderFidelity, Session, ViewportJob, ViewportRect};
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::Instant,
};

// A render never needs the undo stack. Manual state is transferred only on open/restore.
pub fn snapshot(src: &PhotoEntry, include_tools: bool) -> PhotoEntry {
    let mut photo = PhotoEntry::new(src.path.clone());
    photo.params = src.params;
    photo.set_dcp_profile_path(src.dcp_profile_path());
    photo.set_global_lut_path(src.global_lut_path());
    photo.set_color_match_ref_path(src.color_match_ref_path());
    photo.set_lens_profile_override(src.lens_profile_override());
    photo.curves = src.curves.clone();
    photo.local_curves = src.local_curves.clone();
    photo.set_local_pro_grading(src.local_pro_grading());
    photo.local_masks = src.local_masks.clone();
    if include_tools {
        photo.tool_state = src.tool_state.clone();
    }
    photo
}

pub fn recipe(photo: &PhotoEntry) -> Recipe {
    let mut params = photo.params;
    crate::beauty::sanitize_active_face(&mut params, None);
    Recipe {
        params,
        dcp_profile_path: photo.dcp_profile_path().map(Into::into),
        global_lut_path: photo.global_lut_path().map(Into::into),
        color_match_ref_path: photo.color_match_ref_path().map(Into::into),
        lens_profile_override: photo.lens_profile_override().map(str::to_owned),
        curves: photo.curves.clone(),
        local_curves: photo.local_curves.clone(),
        local_pro_grading: photo.local_pro_grading(),
        ..Recipe::default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub source: u64,
    pub edit: u64,
    pub region: Option<ViewportRect>,
    pub edge: u32,
    pub original: bool,
    pub liquify_compare: bool,
    pub split: bool,
    pub interactive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OverlayKey {
    pub source: u64,
    pub revision: u64,
    pub slot: OverlayTarget,
}

impl Target {
    /// Only advance an ongoing gesture. Exact, comparison and view transitions
    /// must never be overwritten by a late interactive response.
    pub fn advances(self, current: Self, displayed: Option<Self>) -> bool {
        self.interactive
            && current.interactive
            && self.edit < current.edit
            && Self {
                edit: current.edit,
                ..self
            } == current
            && displayed.is_none_or(|old| old.source != self.source || old.edit < self.edit)
    }

    pub fn rect(self, size: RenderExtent) -> ViewportRect {
        self.region
            .unwrap_or_else(|| ViewportRect::new(0, 0, size.width, size.height))
    }

    pub fn extent(self, size: RenderExtent) -> Result<RenderExtent> {
        let rect = self.rect(size);
        let scale = (self.edge as f64 / rect.width.max(rect.height) as f64).min(1.);
        let fit = |v: u32| ((v as f64 * scale).round() as u32).max(1);
        Ok(RenderExtent::preview(fit(rect.width), fit(rect.height))?)
    }
}

pub type InstalledAnalysis = (u64, pm_sdk::AnalysisSummary, pm_sdk::PhotoAnalysisHandle);

pub struct Frame {
    pub trace_id: u64,
    pub target: Target,
    pub pixels: egui::ColorImage,
    pub neutral: Option<egui::ColorImage>,
    pub histogram: Option<Box<[[u32; 256]; 4]>>,
    pub canvas: RenderExtent,
    pub sdk_ms: f64,
    pub start: Instant,
    pub replied_at: Instant,
    pub info: LoadedPhotoInfo,
    pub analysis: Option<InstalledAnalysis>,
    bind_after_frame: Option<pm_sdk::PreparedAnalysisOutcome>,
}

struct Envelope {
    trace_id: u64,
    queued_at: Instant,
    cmd: Command,
}

pub enum Command {
    CheckBeauty(mpsc::Sender<models::BeautyAvailability>),
    CheckAiRemove(mpsc::Sender<models::AiRemoveAvailability>),
    Geometry {
        source: u64,
        recipe: Box<Recipe>,
        mode: crate::composition::Auto,
        reply: mpsc::Sender<Result<pm_engine::auto_geometry::AutoPerspective>>,
    },
    Render {
        trace_id: u64,
        seq: u64,
        target: Target,
        photo: Box<PhotoEntry>,
        restore: bool,
        start: Instant,
    },
    Overlay {
        key: OverlayKey,
        photo: Box<PhotoEntry>,
    },
    LiquifyBase {
        key: crate::display::LiquifyBaseKey,
        target: Target,
        photo: Box<PhotoEntry>,
    },
    Tool {
        source: u64,
        photo: Box<PhotoEntry>,
        action: tools::Action,
    },
    Sample {
        source: u64,
        recipe: Box<Recipe>,
        uv: [f64; 2],
        raw: bool,
        reply: mpsc::Sender<Result<[f32; 3]>>,
    },
    SampleDepth {
        source: u64,
        recipe: Box<Recipe>,
        uv: [f64; 2],
        reply: mpsc::Sender<Result<f32>>,
    },
    LocalAiMask {
        source: u64,
        photo: Box<PhotoEntry>,
        request: LocalAiMaskRequest,
        reply: mpsc::Sender<Result<LocalAiMaskDelivery>>,
    },
    TrimIdle {
        aggressive: bool,
    },
    Prewarm,
    Close,
}

pub enum Event {
    Analysis(u64, pm_sdk::CancellationToken, Result<InstalledAnalysis>),
    PreviewAnalysis(u64, pm_sdk::CancellationToken, Result<InstalledAnalysis>),
    PreliminaryRender(u64, Target, Box<Frame>),
    Render(u64, Target, Result<Box<Frame>>),
    RenderCancelled(u64, Target),
    Overlay(OverlayKey, Result<Option<Arc<egui::ColorImage>>>),
    LiquifyBase(crate::display::LiquifyBaseKey, Result<egui::ColorImage>),
    Tool(u64, Result<serde_json::Value>),
    AiRemove(u64, u64, Result<AiRemoveDelivery>),
}

/// Race-free cancellation state for in-flight `pm-preview` renders.
/// Ensures cancelling a stale render cannot leak a cancelled token to subsequent
/// `Overlay`/`Tool`/`Sample`/`Geometry` commands or cancel a newer render.
#[derive(Default)]
struct RenderGate {
    next_seq: u64,
    running_seq: Option<u64>,
    cancelled_up_to: u64,
    token: Option<pm_sdk::CancellationToken>,
}

// Detach only this photo's analysis, without waiting for the renderer or cancelling its session.
#[derive(Default)]
struct Foreground {
    source: AtomicU64,
    interest: Mutex<pm_sdk::CancellationToken>,
    render_gate: Mutex<RenderGate>,
}

impl Foreground {
    fn current(&self) -> u64 {
        self.source.load(Ordering::Acquire)
    }

    fn interest(&self, source: u64) -> Result<pm_sdk::CancellationToken> {
        let token = self.interest.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(self.current() == source, "{}", tr("照片已切换"));
        Ok(token.clone())
    }

    fn next_render_seq(&self) -> u64 {
        let mut gate = self.render_gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.next_seq = gate.next_seq.wrapping_add(1).max(1);
        gate.next_seq
    }

    fn cancel_render(&self, seq: u64) {
        let token = {
            let mut gate = self.render_gate.lock().unwrap_or_else(|e| e.into_inner());
            gate.cancelled_up_to = gate.cancelled_up_to.max(seq);
            if gate.running_seq == Some(seq) {
                gate.token.clone()
            } else {
                None
            }
        };
        if let Some(token) = token {
            token.cancel();
        }
    }

    fn cancel_all_renders(&self) {
        let token = {
            let mut gate = self.render_gate.lock().unwrap_or_else(|e| e.into_inner());
            gate.cancelled_up_to = gate.cancelled_up_to.max(gate.next_seq);
            if gate.running_seq.is_some() {
                gate.token.clone()
            } else {
                None
            }
        };
        if let Some(token) = token {
            token.cancel();
        }
    }

    fn begin_render(&self, seq: u64) -> bool {
        let mut gate = self.render_gate.lock().unwrap_or_else(|e| e.into_inner());
        if seq <= gate.cancelled_up_to {
            return false;
        }
        gate.running_seq = Some(seq);
        if let Some(token) = &gate.token {
            token.reset();
        }
        true
    }

    fn register_render_token(&self, seq: u64, token: pm_sdk::CancellationToken) {
        let should_cancel = {
            let mut gate = self.render_gate.lock().unwrap_or_else(|e| e.into_inner());
            gate.token = Some(token.clone());
            seq <= gate.cancelled_up_to
        };
        if should_cancel {
            token.cancel();
        }
    }

    fn finish_render(&self, seq: u64) -> bool {
        let mut gate = self.render_gate.lock().unwrap_or_else(|e| e.into_inner());
        if gate.running_seq == Some(seq) {
            gate.running_seq = None;
        }
        if let Some(token) = &gate.token {
            token.reset();
        }
        seq > gate.cancelled_up_to
    }

    fn clear_render_token(&self) {
        let mut gate = self.render_gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.running_seq = None;
        gate.token = None;
    }
}

pub struct Worker {
    analysis: Option<mpsc::Sender<analysis::Request>>,
    ai_remove: Option<mpsc::Sender<ai_remove::Msg>>,
    shared: Arc<Mutex<Renderer>>,
    send: Option<mpsc::Sender<Envelope>>,
    threads: Vec<thread::JoinHandle<()>>,
    foreground: Arc<Foreground>,
    pub events: mpsc::Receiver<Event>,
    fast_preview_req: Arc<(Mutex<Option<(u64, std::path::PathBuf)>>, std::sync::Condvar)>,
    fast_preview_rx: mpsc::Receiver<(u64, egui::ColorImage)>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.select_source(0);
        self.analysis.take();
        self.ai_remove.take();
        self.send.take();
        {
            let mut req = self.fast_preview_req.0.lock().unwrap_or_else(|e| e.into_inner());
            *req = Some((0, std::path::PathBuf::new()));
            self.fast_preview_req.1.notify_one();
        }
        // Keep the renderer alive here until all workers release their GPU references.
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Worker {
    pub fn new(ctx: egui::Context, gpu: egui_wgpu::RenderState) -> Result<Self> {
        let shared = Arc::new(Mutex::new(Renderer::default()));
        let background = shared.clone();
        let (send, work) = mpsc::channel();
        let (emit, events) = mpsc::channel();
        let foreground = Arc::new(Foreground::default());
        let latest = foreground.clone();
        let (analysis, analysis_thread) =
            analysis::start(ctx.clone(), shared.clone(), latest.clone(), emit.clone())?;
        let (ai_remove_tx, ai_remove_thread) =
            ai_remove::start(ctx.clone(), shared.clone(), latest.clone(), emit.clone())?;
        let fp_ctx = ctx.clone();
        let gpu_bg = gpu.clone();
        let preview_thread = thread::Builder::new()
            .name("pm-preview".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let gpu = gpu_bg;
                for Envelope {
                    trace_id,
                    queued_at,
                    cmd,
                } in work
                {
                    let cmd_name = match &cmd {
                        Command::CheckBeauty(_) => "CheckBeauty",
                        Command::CheckAiRemove(_) => "CheckAiRemove",
                        Command::Geometry { .. } => "Geometry",
                        Command::Overlay { .. } => "Overlay",
                        Command::Render { .. } => "Render",
                        Command::LiquifyBase { .. } => "LiquifyBase",
                        Command::Tool { .. } => "Tool",
                        Command::Sample { .. } => "Sample",
                        Command::SampleDepth { .. } => "SampleDepth",
                        Command::LocalAiMask { .. } => "LocalAiMask",
                        Command::TrimIdle { .. } => "TrimIdle",
                        Command::Prewarm => "Prewarm",
                        Command::Close => "Close",
                    };
                    let dequeued_at = Instant::now();
                    let queue_ms = dequeued_at.saturating_duration_since(queued_at).as_secs_f64() * 1000.0;
                    if !matches!(cmd, Command::CheckBeauty(_) | Command::CheckAiRemove(_) | Command::TrimIdle { .. }) {
                        crate::trace::emit(
                            trace_id,
                            "worker_dequeue",
                            vec![
                                ("cmd", cmd_name.into()),
                                ("queue_ms", queue_ms.into()),
                            ],
                        );
                    }
                    let mut guard = background.lock().unwrap_or_else(|e| e.into_inner());
                    let renderer = &mut *guard;
                    let _sdk_trace = pm_sdk::perf_trace::enter(trace_id);
                    if let Some(session) = &renderer.session {
                        session.set_trace_id(trace_id);
                    }
                    let mut warm_zoom = None;
                    let event = match cmd {
                        Command::CheckBeauty(reply) => {
                            let dir = match &renderer.session {
                                Some(session) => session.config().retouch_models_dir.clone(),
                                None => {
                                    models::config(pm_sdk::PipelineCacheSlotKind::Ui)
                                        .retouch_models_dir
                                }
                            };
                            drop(guard);
                            if reply
                                .send(models::beauty_availability(dir.as_deref()))
                                .is_ok()
                            {
                                ctx.request_repaint();
                            }
                            continue;
                        }
                        Command::CheckAiRemove(reply) => {
                            let dir = match &renderer.session {
                                Some(session) => session.config().models_dir.clone(),
                                None => {
                                    models::config(pm_sdk::PipelineCacheSlotKind::Ui).models_dir
                                }
                            };
                            drop(guard);
                            if reply
                                .send(models::ai_remove_availability(dir.as_deref()))
                                .is_ok()
                            {
                                ctx.request_repaint();
                            }
                            continue;
                        }
                        Command::Geometry {
                            source,
                            recipe,
                            mode,
                            reply,
                        } => {
                            let result = renderer
                                .session
                                .as_mut()
                                .filter(|_| {
                                    renderer.source == source && latest.current() == source
                                })
                                .with_context(|| tr("照片已切换，自动校正已取消"))
                                .and_then(|session| mode.run(session, *recipe));
                            crate::trace::emit(
                                trace_id,
                                "sdk_exec",
                                vec![
                                    ("cmd", "Geometry".into()),
                                    ("source", source.into()),
                                    ("ok", result.is_ok().into()),
                                    ("worker_ms", crate::trace::ms(dequeued_at).into()),
                                ],
                            );
                            if reply.send(result).is_ok() {
                                ctx.request_repaint();
                            }
                            continue;
                        }
                        Command::Overlay { key, photo } => {
                            if latest.current() != key.source {
                                continue;
                            }
                            let res = renderer.render_overlay(key, &photo);
                            crate::trace::emit(
                                trace_id,
                                "sdk_exec",
                                vec![
                                    ("cmd", "Overlay".into()),
                                    ("source", key.source.into()),
                                    ("ok", res.is_ok().into()),
                                    ("worker_ms", crate::trace::ms(dequeued_at).into()),
                                ],
                            );
                            Event::Overlay(key, res)
                        }
                        Command::Render {
                            trace_id,
                            seq,
                            target,
                            photo,
                            restore,
                            start,
                        } => {
                            if latest.current() != target.source {
                                continue;
                            }
                            if !latest.begin_render(seq) {
                                Event::RenderCancelled(seq, target)
                            } else {
                                let result = renderer.render(
                                    trace_id,
                                    seq,
                                    target,
                                    &photo,
                                    restore,
                                    start,
                                    &gpu,
                                    &latest,
                                    &emit,
                                    &ctx,
                                );
                                let still_current = latest.finish_render(seq);
                                if result
                                    .as_ref()
                                    .err()
                                    .is_some_and(|e| e.is::<pm_sdk::SdkCancellation>())
                                {
                                    crate::trace::emit(
                                        trace_id,
                                        "worker_reply",
                                        vec![
                                            ("cmd", "Render".into()),
                                            ("status", "cancelled".into()),
                                            ("source", target.source.into()),
                                            ("edit", target.edit.into()),
                                            ("worker_ms", crate::trace::ms(dequeued_at).into()),
                                        ],
                                    );
                                    Event::RenderCancelled(seq, target)
                                } else {
                                    if still_current
                                        && result.is_ok()
                                        && !target.interactive
                                        && !target.original
                                        && !target.liquify_compare
                                        && !target.split
                                        && !crate::display::separate_device()
                                        && beauty::is_active(&photo.params)
                                    {
                                        warm_zoom = Some(recipe(&photo));
                                    }
                                    crate::trace::emit(
                                        trace_id,
                                        "worker_reply",
                                        vec![
                                            ("cmd", "Render".into()),
                                            (
                                                "status",
                                                if result.is_ok() { "ok" } else { "err" }.into(),
                                            ),
                                            ("source", target.source.into()),
                                            ("edit", target.edit.into()),
                                            ("worker_ms", crate::trace::ms(dequeued_at).into()),
                                        ],
                                    );
                                    Event::Render(seq, target, result)
                                }
                            }
                        }
                        Command::LiquifyBase { key, target, photo } => {
                            let result = renderer.render_liquify_base(target, &photo);
                            crate::trace::emit(
                                trace_id,
                                "sdk_exec",
                                vec![
                                    ("cmd", "LiquifyBase".into()),
                                    ("source", key.source.into()),
                                    ("ok", result.is_ok().into()),
                                    ("worker_ms", crate::trace::ms(dequeued_at).into()),
                                ],
                            );
                            Event::LiquifyBase(key, result)
                        }
                        Command::Tool {
                            source,
                            photo,
                            action,
                        } => {
                            let result = renderer
                                .session
                                .as_mut()
                                .filter(|_| renderer.source == source)
                                .with_context(|| tr("照片已切换，笔触未应用"))
                                .and_then(|session| tools::execute(session, &photo, action));
                            crate::trace::emit(
                                trace_id,
                                "sdk_exec",
                                vec![
                                    ("cmd", "Tool".into()),
                                    ("source", source.into()),
                                    ("ok", result.is_ok().into()),
                                    ("worker_ms", crate::trace::ms(dequeued_at).into()),
                                ],
                            );
                            Event::Tool(source, result)
                        }
                        Command::Sample {
                            source,
                            recipe,
                            uv: [x, y],
                            raw,
                            reply,
                        } => {
                            let result = renderer
                                .session
                                .as_mut()
                                .filter(|_| renderer.source == source)
                                .with_context(|| tr("照片已切换，取样取消"))
                                .and_then(|session| {
                                    if raw {
                                        let [r, g, b, _] = session.pick_custom_mask_sample(
                                            x,
                                            y,
                                            &recipe.params,
                                        )?;
                                        Ok([r, g, b])
                                    } else {
                                        let values = session.pick_point_color(x, y, &recipe)?;
                                        ensure!(values.len() >= 3, "{}", tr("未取得颜色数据"));
                                        Ok([values[0] as f32, values[1] as f32, values[2] as f32])
                                    }
                                });
                            let _ = reply.send(result);
                            ctx.request_repaint();
                            continue;
                        }
                        Command::SampleDepth {
                            source,
                            recipe,
                            uv: [x, y],
                            reply,
                        } => {
                            let result = renderer
                                .session
                                .as_ref()
                                .filter(|_| renderer.source == source)
                                .with_context(|| tr("照片已切换，取样取消"))
                                .and_then(|session| session.pick_lens_blur_depth(x, y, &recipe));
                            let _ = reply.send(result);
                            ctx.request_repaint();
                            continue;
                        }
                        Command::LocalAiMask {
                            source,
                            photo,
                            request,
                            reply,
                        } => {
                            let result = renderer
                                .session
                                .as_mut()
                                .filter(|_| {
                                    renderer.source == source && latest.current() == source
                                })
                                .with_context(|| tr("照片已切换，AI 蒙版计算已取消"))
                                .and_then(|session| {
                                    let res = match request {
                                        LocalAiMaskRequest::Subject => {
                                            session.compute_subject_mask()?
                                        }
                                        LocalAiMaskRequest::Background => {
                                            session.compute_background_mask()?
                                        }
                                        LocalAiMaskRequest::Sky => session.compute_sky_mask()?,
                                        LocalAiMaskRequest::SmartObject { points, box_norm } => {
                                            session.segment_local_object(&points, box_norm)?
                                        }
                                        LocalAiMaskRequest::ScenePet { classes } => {
                                            session.compute_scene_pet_mask(&classes)?
                                        }
                                    };
                                    let installed_analysis = session.installed_analysis_snapshot();
                                    let overlay = session
                                        .local_ai_mask_overlay(res.plane_id, &photo.params)?
                                        .map(|o| {
                                            overlay_image(o.width, o.height, &o.rgba).map(Arc::new)
                                        })
                                        .transpose()?;
                                    Ok(LocalAiMaskDelivery {
                                        result: res,
                                        overlay,
                                        installed_analysis,
                                    })
                                });
                            if let Ok(delivery) = &result {
                                if let (Some(info), Some((_, summary, _))) =
                                    (renderer.info.as_mut(), delivery.installed_analysis.as_ref())
                                {
                                    info.ai_analysis = Some(summary.clone());
                                }
                            }
                            crate::trace::emit(
                                trace_id,
                                "sdk_exec",
                                vec![
                                    ("cmd", "LocalAiMask".into()),
                                    ("source", source.into()),
                                    ("ok", result.is_ok().into()),
                                    ("worker_ms", crate::trace::ms(dequeued_at).into()),
                                ],
                            );
                            let _ = reply.send(result);
                            ctx.request_repaint();
                            continue;
                        }
                        Command::TrimIdle { aggressive } => {
                            if let Some(session) = renderer.session.as_mut() {
                                let _ = session.trim_idle_resources_mut(aggressive);
                            }
                            continue;
                        }
                        Command::Prewarm => {
                            if renderer.session.is_none() {
                                let index = gpu
                                    .available_adapters
                                    .iter()
                                    .position(|a| a == &gpu.adapter)
                                    .or_else(|| std::env::var("PM_GPU_INDEX").ok()?.parse().ok())
                                    .unwrap_or(0);
                                let config = models::config(pm_sdk::PipelineCacheSlotKind::Ui);
                                renderer.session = if crate::display::separate_device() {
                                    Session::new(config).ok()
                                } else {
                                    Session::for_display(
                                        config,
                                        &gpu.adapter,
                                        index,
                                        gpu.device.clone(),
                                        gpu.queue.clone(),
                                    )
                                    .ok()
                                };
                            }
                            // Drop lock before heavy WGSL shader compilation if already constructed
                            // by releasing `guard`, or run inside `prewarm_ui_core` which itself releases
                            // `WgpuRenderEngine::inner`. Wait: `renderer` owns `session`, so just call
                            // `prewarm_ui_core` here while `guard` is idle at startup.
                            if let Some(session) = renderer.session.as_mut() {
                                let _ = session.prewarm_ui_core();
                            }
                            continue;
                        }
                        Command::Close => {
                            if let Some(session) = renderer.session.as_mut() {
                                session.close();
                            }
                            *renderer = Renderer::default();
                            latest.clear_render_token();
                            continue;
                        }
                    };
                    // Neutral pixels and the validated portrait summary can be displayed before
                    // rebinding the source-owned GPU sidecars. Serialize binding with later edits.
                    let mut event = event;
                    if let Event::Render(_, target, Ok(frame)) = &mut event {
                        if let Some(outcome) = frame.bind_after_frame.take() {
                            let source = target.source;
                            if emit.send(event).is_err() {
                                break;
                            }
                            ctx.request_repaint();
                            let Ok(interest) = latest.interest(source) else { continue };
                            let result = renderer.bind_preview_analysis(outcome);
                            drop(guard);
                            if emit.send(Event::PreviewAnalysis(source, interest, result)).is_err() {
                                break;
                            }
                            ctx.request_repaint();
                            continue;
                        }
                    }
                    drop(guard);
                    if emit.send(event).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                    // Only after delivering the frame: staging zoom materials must
                    // never hold the window thread or delay an accepted preview.
                    if let Some(recipe) = warm_zoom {
                        if let Ok(state) = background.try_lock() {
                            if state.source == latest.current() {
                                if let Some(session) = &state.session {
                                    session.warm_zoom_display(&recipe, &gpu.device);
                                }
                            }
                        }
                    }
                }
                let mut guard = background.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(session) = guard.session.as_mut() {
                    session.close();
                }
                *guard = Renderer::default();
            })?;
        let fast_preview_req = Arc::new((
            Mutex::new(Option::<(u64, std::path::PathBuf)>::None),
            std::sync::Condvar::new(),
        ));
        let (fp_tx, fast_preview_rx) = mpsc::channel();
        let fp_req_bg = fast_preview_req.clone();
        let fp_fg = foreground.clone();
        let fp_thread = thread::Builder::new()
            .name("pm-fast-preview".into())
            .stack_size(4 << 20)
            .spawn(move || loop {
                let (source, path) = {
                    let mut guard = fp_req_bg.0.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(item) = guard.take() {
                            break item;
                        }
                        guard = fp_req_bg.1.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                };
                if source == 0 {
                    break;
                }
                if fp_fg.current() != source {
                    continue;
                }
                if let Ok(raw) = pm_engine::decode::thumbnail(&path, 1600) {
                    if fp_fg.current() != source {
                        continue;
                    }
                    if let Ok(img) = image::load_from_memory(&raw) {
                        if fp_fg.current() != source {
                            continue;
                        }
                        let rgb = img.into_rgb8();
                        let ci = egui::ColorImage::from_rgb(
                            [rgb.width() as usize, rgb.height() as usize],
                            &rgb,
                        );
                        let _ = fp_tx.send((source, ci));
                        fp_ctx.request_repaint();
                    }
                }
            })?;
        let _ = send.send(Envelope {
            trace_id: 0,
            queued_at: Instant::now(),
            cmd: Command::Prewarm,
        });
        Ok(Self {
            analysis: Some(analysis),
            ai_remove: Some(ai_remove_tx),
            shared,
            send: Some(send),
            threads: vec![analysis_thread, ai_remove_thread, preview_thread, fp_thread],
            foreground,
            events,
            fast_preview_req,
            fast_preview_rx,
        })
    }

    pub fn select_source(&self, source: u64) {
        let mut slot = self
            .foreground
            .interest
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.foreground.source.swap(source, Ordering::AcqRel);
        if old != source && old != 0 {
            let interest = std::mem::take(&mut *slot);
            drop(slot);
            interest.cancel();
            self.foreground.cancel_all_renders();
            if let Some(tx) = &self.ai_remove {
                let msg = if source == 0 {
                    ai_remove::Msg::UnloadHeavy
                } else {
                    ai_remove::Msg::ResetPhoto
                };
                let _ = tx.send(msg);
            }
            if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                eprintln!("[preview] cancel analysis source={old} next={source}");
            }
        }
    }

    pub fn submit_ai_remove(
        &self,
        source: u64,
        seq: u64,
        photo: Box<PhotoEntry>,
        restore_tools: bool,
        request: pm_sdk::AiRemoveRequest,
        cancel: pm_sdk::CancellationToken,
    ) -> Result<()> {
        let (trace_id, _) = crate::trace::active_or_new("ai_remove", "submit");
        self.ai_remove
            .as_ref()
            .with_context(|| tr("AI 消除线程已退出"))?
            .send(ai_remove::Msg::Run {
                trace_id,
                queued_at: Instant::now(),
                source,
                seq,
                photo,
                restore_tools,
                request,
                cancel,
            })
            .with_context(|| tr("AI 消除线程已退出"))
    }

    pub fn reset_ai_remove_photo(&self) {
        if let Some(tx) = &self.ai_remove {
            let _ = tx.send(ai_remove::Msg::ResetPhoto);
        }
    }

    pub fn unload_ai_remove_models(&self) {
        if let Some(tx) = &self.ai_remove {
            let _ = tx.send(ai_remove::Msg::UnloadHeavy);
        }
    }

    pub fn trim_idle(&self, aggressive: bool) {
        self.unload_ai_remove_models();
        if let Some(tx) = &self.send {
            let _ = tx.send(Envelope {
                trace_id: 0,
                queued_at: Instant::now(),
                cmd: Command::TrimIdle { aggressive },
            });
        }
    }

    pub fn cache_handle(&self) -> Option<pm_sdk::BackgroundCacheHandle> {
        let state = self.shared.try_lock().ok()?;
        state.session.as_ref().map(Session::background_cache_handle)
    }

    pub fn mask_projection(&self, photo: &PhotoEntry) -> Result<Option<masks::Projection>> {
        let Ok(state) = self.shared.try_lock() else {
            return Ok(None);
        };
        ensure!(
            state.source == self.foreground.current() && state.info.is_some(),
            "{}",
            tr("照片已切换")
        );
        let session = state.session.as_ref().with_context(|| tr("照片未就绪"))?;
        masks::Projection::new(session, &photo.params).map(Some)
    }

    pub fn request_fast_preview(&self, source: u64, path: std::path::PathBuf) {
        if source == 0 {
            return;
        }
        let mut guard = self.fast_preview_req.0.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((source, path));
        self.fast_preview_req.1.notify_one();
    }

    pub fn poll_fast_preview(&self) -> Option<(u64, egui::ColorImage)> {
        let mut latest = None;
        while let Ok(item) = self.fast_preview_rx.try_recv() {
            latest = Some(item);
        }
        latest
    }

    // Only a materialized, idle session can encode on the current window frame.
    #[allow(clippy::too_many_arguments)]
    pub fn grade(
        &self,
        target: Target,
        expected_canvas: RenderExtent,
        photo: &PhotoEntry,
        cached_doc: Option<&pm_render_contract::CustomMaskDocument>,
        texture: &wgpu::Texture,
        gpu: &egui_wgpu::RenderState,
        warp: &mut Option<crate::display::Warp>,
    ) -> Result<bool> {
        let Ok(mut state) = self.shared.try_lock() else {
            return Ok(false);
        };
        if state.source != target.source || state.info.is_none() || !state.opaque {
            return Ok(false);
        }
        let owned_doc;
        let doc = match cached_doc {
            Some(doc) => doc,
            None => {
                owned_doc = masks::document(photo)?;
                &owned_doc
            }
        };
        if !Renderer::masks_match(&state.masks, doc, photo.params.crop) {
            if doc.requires_semantics()
                && state.session.as_ref().is_none_or(|s| s.analysis_snapshot().is_none())
            {
                return Ok(false);
            }
            let all_resident = state.session.as_ref().is_some_and(|s| {
                doc.slots.iter().all(|slot| {
                    slot.components.iter().all(|comp| match comp.geometry {
                        pm_render_contract::CustomMaskGeometry::Raster {
                            plane_id,
                            semantic_origin,
                            ..
                        } => s.has_custom_raster_plane_for(plane_id, semantic_origin),
                        _ => true,
                    })
                })
            });
            if !all_resident {
                return Ok(false);
            }
            if let Some(session) = state.session.as_mut() {
                if masks::apply(session, photo, doc).is_ok() {
                    state.resolved_masks = Some(doc.clone());
                    state.masks = Some((doc.clone(), photo.params.crop));
                } else {
                    return Ok(false);
                }
            }
        }
        let session = state.session.as_mut().with_context(|| tr("照片未就绪"))?;
        let (trace_id, _) = crate::trace::active_or_new("direct_grade", "gpu");
        let _sdk_trace = pm_sdk::perf_trace::enter(trace_id);
        session.set_trace_id(trace_id);
        let recipe = recipe(photo);
        if let Some(region) = target.region.filter(|_| !target.interactive) {
            if beauty::is_active(&photo.params) {
                return session.try_render_zoom_display(
                    &recipe,
                    region,
                    expected_canvas,
                    texture,
                    &gpu.device,
                    &gpu.queue,
                );
            }
        }
        if target.interactive && target.region.is_none() && session.display_warp().is_some() {
            let warp = warp.get_or_insert_with(|| crate::display::Warp::new(&gpu.device, texture));
            let input = warp.input(&gpu.device, texture);
            if !session.try_render_display(&recipe, input, None, true, expected_canvas)? {
                return Ok(false);
            }
            let field = session
                .display_warp()
                .with_context(|| tr("液化位移场已失效"))?;
            warp.submit(gpu, target.source, field, texture);
            return Ok(true);
        }
        session.try_render_display_with_fidelity(
            &recipe,
            texture,
            target.region,
            false,
            target.interactive,
            expected_canvas,
        )
    }

    pub fn render_liquify_base_direct(
        &self,
        source: u64,
        photo: &PhotoEntry,
        region: Option<ViewportRect>,
        expected_canvas: RenderExtent,
        texture: &wgpu::Texture,
    ) -> Result<bool> {
        let Ok(mut state) = self.shared.try_lock() else {
            return Ok(false);
        };
        if state.source != source
            || state.info.is_none()
            || !state.opaque
            || !Renderer::masks_match(&state.masks, &masks::document(photo)?, photo.params.crop)
        {
            return Ok(false);
        }
        let session = state.session.as_mut().with_context(|| tr("照片未就绪"))?;
        let (trace_id, _) = crate::trace::active_or_new("direct_grade", "gpu");
        let _sdk_trace = pm_sdk::perf_trace::enter(trace_id);
        session.set_trace_id(trace_id);
        let recipe = recipe(photo);
        session.try_render_display(&recipe, texture, region, true, expected_canvas)
    }

    pub fn sample(&self, photo: &PhotoEntry, uv: egui::Vec2, raw: bool) -> Result<Sample> {
        let (reply, sample) = Sample::channel();
        self.submit(Command::Sample {
            source: self.foreground.current(),
            recipe: Box::new(recipe(photo)),
            uv: [uv.x as f64, uv.y as f64],
            raw,
            reply,
        })?;
        Ok(sample)
    }

    pub fn sample_depth(&self, photo: &PhotoEntry, uv: egui::Vec2) -> Result<mpsc::Receiver<Result<f32>>> {
        let (reply, rx) = mpsc::channel();
        self.submit(Command::SampleDepth {
            source: self.foreground.current(),
            recipe: Box::new(recipe(photo)),
            uv: [uv.x as f64, uv.y as f64],
            reply,
        })?;
        Ok(rx)
    }

    pub fn compute_local_ai_mask(
        &self,
        photo: &PhotoEntry,
        request: LocalAiMaskRequest,
    ) -> Result<LocalAiMaskJob> {
        let (reply, rx) = mpsc::channel();
        self.submit(Command::LocalAiMask {
            source: self.foreground.current(),
            photo: Box::new(snapshot(photo, false)),
            request,
            reply,
        })?;
        Ok(LocalAiMaskJob(rx))
    }

    pub fn analyze(
        &self,
        source: u64,
        force: bool,
        interest: pm_sdk::CancellationToken,
    ) -> Result<()> {
        let queued = Instant::now();
        let (trace_id, _) = crate::trace::active_or_new("analysis", "local_masks");
        mask_timing(source, format_args!("request force={force}"));
        crate::trace::emit(
            trace_id,
            "analysis_submit",
            vec![("source", source.into()), ("force", force.into())],
        );
        self.analysis
            .as_ref()
            .with_context(|| tr("人物识别线程已退出"))?
            .send((trace_id, source, force, interest, queued))
            .with_context(|| tr("人物识别线程已退出"))
    }

    pub fn submit_render(
        &self,
        trace_id: u64,
        target: Target,
        photo: Box<PhotoEntry>,
        restore: bool,
        start: Instant,
    ) -> Result<u64> {
        let seq = self.foreground.next_render_seq();
        let queued_at = Instant::now();
        self.send
            .as_ref()
            .with_context(|| tr("预览线程已退出"))?
            .send(Envelope {
                trace_id,
                queued_at,
                cmd: Command::Render {
                    trace_id,
                    seq,
                    target,
                    photo,
                    restore,
                    start,
                },
            })
            .map_err(|_| anyhow::anyhow!("{}", tr("预览线程已退出，请保存工程并重新打开应用")))?;
        Ok(seq)
    }

    pub fn cancel_render(&self, seq: u64) {
        self.foreground.cancel_render(seq);
    }

    pub fn submit(&self, cmd: Command) -> Result<()> {
        if matches!(cmd, Command::Close) {
            self.select_source(0);
            self.unload_ai_remove_models();
        }
        let trace_id = if matches!(
            cmd,
            Command::CheckBeauty(_) | Command::CheckAiRemove(_) | Command::TrimIdle { .. }
        ) {
            0
        } else {
            crate::trace::active_or_new("worker_cmd", "submit").0
        };
        self.send
            .as_ref()
            .with_context(|| tr("预览线程已退出"))?
            .send(Envelope {
                trace_id,
                queued_at: Instant::now(),
                cmd,
            })
            .map_err(|_| anyhow::anyhow!("{}", tr("预览线程已退出，请保存工程并重新打开应用")))
    }
}

pub struct Sample(mpsc::Receiver<Result<[f32; 3]>>);
impl Sample {
    pub(crate) fn channel() -> (mpsc::Sender<Result<[f32; 3]>>, Self) {
        let (sender, receiver) = mpsc::channel();
        (sender, Self(receiver))
    }

    pub fn result(&self) -> Result<Option<[f32; 3]>> {
        match self.0.try_recv() {
            Ok(value) => value.map(Some),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("{}", tr("取样已中断")),
        }
    }
}

#[derive(Clone, Debug)]
pub enum LocalAiMaskRequest {
    Subject,
    Background,
    Sky,
    SmartObject {
        points: Vec<pm_sdk::Sam2Point>,
        box_norm: Option<[f32; 4]>,
    },
    ScenePet {
        classes: Vec<pm_sdk::SceneClass>,
    },
}

pub struct LocalAiMaskDelivery {
    pub result: pm_sdk::LocalAiMaskResult,
    pub overlay: Option<Arc<egui::ColorImage>>,
    pub installed_analysis: Option<InstalledAnalysis>,
}

pub struct LocalAiMaskJob(mpsc::Receiver<Result<LocalAiMaskDelivery>>);
impl LocalAiMaskJob {
    pub fn result(&self) -> Result<Option<LocalAiMaskDelivery>> {
        match self.0.try_recv() {
            Ok(value) => value.map(Some),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => {
                anyhow::bail!("{}", tr("AI 蒙版计算已中断"))
            }
        }
    }
}

#[derive(Default)]
struct Renderer {
    source: u64,
    opaque: bool,
    histogram_at: Option<Instant>,
    verified_beauty: Option<(std::path::PathBuf, Vec<&'static str>, Instant)>,
    session: Option<Session>,
    info: Option<LoadedPhotoInfo>,
    masks: Option<MaskKey>,
    resolved_masks: Option<pm_render_contract::CustomMaskDocument>,
}

type MaskKey = (
    pm_render_contract::CustomMaskDocument,
    pm_engine::crop::CropSettings,
);

impl Renderer {
    // The SDK uses a zero digest for an empty bank independently of crop. Keep
    // nonempty masks tied to their projection, and never skip clearing old masks.
    fn masks_match(
        masks: &Option<MaskKey>,
        doc: &pm_render_contract::CustomMaskDocument,
        crop: pm_engine::crop::CropSettings,
    ) -> bool {
        masks.as_ref().is_some_and(|(installed, previous)| {
            installed == doc
                && (*previous == crop
                    || doc
                        .slots
                        .iter()
                        .all(|s| s.components.is_empty() && !s.invert))
        })
    }

    fn render_overlay(
        &mut self,
        key: OverlayKey,
        photo: &PhotoEntry,
    ) -> Result<Option<Arc<egui::ColorImage>>> {
        if self.source != key.source || self.info.is_none() {
            return Ok(None);
        }
        let session = self.session.as_mut().with_context(|| tr("照片未就绪"))?;
        let pixels = match key.slot {
            OverlayTarget::Custom(i) => {
                let doc = masks::document(photo)?;
                let mask_key = (doc, photo.params.crop);
                if !Self::masks_match(&self.masks, &mask_key.0, mask_key.1) {
                    let resolved = masks::apply(session, photo, &mask_key.0)?;
                    self.resolved_masks = Some(resolved);
                    self.masks = Some(mask_key.clone());
                }
                let overlay_doc = self.resolved_masks.as_ref().unwrap_or(&mask_key.0);
                masks::overlay(session, photo, overlay_doc, i)?
            }
            OverlayTarget::Semantic { mask, semantic } => session.local_overlay_for_params(
                mask,
                semantic,
                &photo.params,
                Some(&photo.path),
            )?,
        }
        .map(|o| overlay_image(o.width, o.height, &o.rgba).map(Arc::new))
        .transpose()?;
        Ok(pixels)
    }

    fn bind_preview_analysis(&mut self, outcome: pm_sdk::PreparedAnalysisOutcome) -> Result<InstalledAnalysis> {
        let session = self.session.as_mut().with_context(|| tr("照片已关闭"))?;
        let summary = session.commit_prepared_analysis(outcome)?;
        self.info
            .as_mut()
            .with_context(|| tr("照片已切换"))?
            .ai_analysis = Some(summary);
        session
            .installed_analysis_snapshot()
            .with_context(|| tr("识别结果已失效"))
    }

    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        trace_id: u64,
        seq: u64,
        target: Target,
        photo: &PhotoEntry,
        restore: bool,
        start: Instant,
        gpu: &egui_wgpu::RenderState,
        foreground: &Foreground,
        emit: &mpsc::Sender<Event>,
        ctx: &egui::Context,
    ) -> Result<Box<Frame>> {
        if !target.original {
            pm_sdk::validate_retouch_availability(&photo.params)?;
        }
        let t_init = Instant::now();
        let mut init_ms = 0.0_f64;
        if self.session.is_none() {
            let index = gpu
                .available_adapters
                .iter()
                .position(|a| a == &gpu.adapter)
                .or_else(|| std::env::var("PM_GPU_INDEX").ok()?.parse().ok())
                .unwrap_or(0);
            let config = models::config(pm_sdk::PipelineCacheSlotKind::Ui);
            let session = if crate::display::separate_device() {
                // A presentation-only adapter cannot share its texture handles with the engine.
                let mut session = Session::new(config)?;
                let backend = session.probe_backend()?;
                eprintln!("[desktop] compute={} transfer=rgba", backend.device_name);
                session
            } else {
                Session::for_display(
                    config,
                    &gpu.adapter,
                    index,
                    gpu.device.clone(),
                    gpu.queue.clone(),
                )?
            };
            foreground.register_render_token(seq, session.cancellation_token());
            self.session = Some(session);
            init_ms = crate::trace::ms(t_init);
        }
        let session = self.session.as_mut().unwrap();
        session.set_trace_id(trace_id);
        // Pin the same catalog for preflight, Base restoration and SDK cache lookup.
        let _catalog = if !target.original && beauty::is_active(&photo.params) {
            let catalog = pm_sdk::ModelCatalogSnapshot::capture_runtime()?;
            let retouch_dir = session.config().retouch_models_dir.as_deref();
            let active_keys: Vec<&'static str> =
                beauty::active_models(&photo.params).map(|e| e.key).collect();
            let fresh = retouch_dir.is_some_and(|dir| {
                self.verified_beauty.as_ref().is_some_and(|(d, keys, at)| {
                    d.as_path() == dir
                        && *keys == active_keys
                        && at.elapsed() < std::time::Duration::from_millis(500)
                })
            });
            if !fresh {
                models::verify_beauty(
                    &catalog,
                    retouch_dir,
                    beauty::active_models(&photo.params),
                )?;
                self.verified_beauty =
                    retouch_dir.map(|dir| (dir.to_path_buf(), active_keys, Instant::now()));
            }
            Some(catalog.enter())
        } else {
            None
        };
        let opening = self.source != target.source || self.info.is_none();
        let mut open_ms = 0.0_f64;
        if opening {
            let t_open = Instant::now();
            self.info = None;
            self.opaque = false;
            self.histogram_at = None;
            let info = session.open_for_preview(&photo.path)?;
            self.masks = None;
            self.resolved_masks = None;
            tools::restore(session, photo)?;
            self.source = target.source;
            self.info = Some(info);
            open_ms = crate::trace::ms(t_open);
        } else if restore {
            tools::restore(session, photo)?;
        }
        let info = self.info.as_mut().with_context(|| tr("照片没有加载完成"))?;
        let mask_key = (masks::document(photo)?, photo.params.crop);
        let interest = foreground.interest(target.source)?;
        let mut bind_after_frame = None;
        let mut ready_analysis_ms = 0.0_f64;
        if opening {
            let t_ready = Instant::now();
            let required = !target.original && models::required(photo, &mask_key.0);
            match session.ready_preview_analysis_with_disk(interest.clone(), required) {
                Ok(Some(outcome)) => {
                    mask_timing(target.source, format_args!("reuse ready required={required}"));
                    if required {
                        info.ai_analysis = Some(session.commit_prepared_analysis(outcome)?);
                    } else {
                        bind_after_frame = Some(outcome);
                    }
                }
                Ok(None) => (),
                Err(err) => eprintln!("[preview] cached analysis unavailable: {err:#}"),
            }
            ready_analysis_ms = crate::trace::ms(t_ready);
        }
        let crop = photo
            .params
            .crop
            .frame(pm_engine::crop::SourceSize {
                width: info.width,
                height: info.height,
            })
            .map_err(anyhow::Error::msg)?;
        let (w, h) = crop.native_size();
        let canvas = RenderExtent::source(w, h)?;
        let rect = target.rect(canvas);
        // Bound only the worker's full-overview readback. SDK model inputs keep
        // their canonical canvas, and both native display and zoom tiles stay sharp.
        let draft = target.interactive && target.region.is_none();
        let extent = if draft {
            Target {
                edge: target.edge.min(1280),
                ..target
            }
            .extent(canvas)?
        } else {
            target.extent(canvas)?
        };
        // Fast first-paint path: when opening a photo whose recipe requires uncached multi-second
        // AI analysis/retouch, immediately render and ship a <=1280px neutral base preview (~15 ms,
        // skipping histogram) so the canvas shows the photo right away without a blank stall.
        let mut prelim_ms = 0.0_f64;
        if opening
            && !target.original
            && session.analysis_snapshot().is_none()
            && models::required(photo, &mask_key.0)
        {
            let t_prelim = Instant::now();
            let prelim_extent = Target {
                edge: target.edge.min(1280),
                ..target
            }
            .extent(canvas)?;
            let fast_job = ViewportJob::for_region(
                canvas,
                rect,
                prelim_extent,
                0,
                0,
                RenderFidelity::InteractiveApprox,
            )
            .with_neutral(true);
            let fast_recipe = recipe(photo);
            if let Ok(fast_frame) = session.render_viewport(&fast_recipe, fast_job, None) {
                if let Ok(pixels) =
                    image(prelim_extent.width, prelim_extent.height, &fast_frame.pixels)
                {
                    prelim_ms = crate::trace::ms(t_prelim);
                    crate::trace::emit(
                        trace_id,
                        "prelim_frame_sent",
                        vec![
                            ("source", target.source.into()),
                            ("open_ms", open_ms.into()),
                            ("prelim_ms", prelim_ms.into()),
                            ("since_ui_ms", crate::trace::ms(start).into()),
                            (
                                "size",
                                format!("{}x{}", prelim_extent.width, prelim_extent.height).into(),
                            ),
                        ],
                    );
                    let prelim = Box::new(Frame {
                        trace_id,
                        target,
                        pixels,
                        neutral: None,
                        histogram: None,
                        canvas,
                        sdk_ms: open_ms + prelim_ms,
                        start,
                        replied_at: Instant::now(),
                        info: info.clone(),
                        analysis: None,
                        bind_after_frame: None,
                    });
                    let _ = emit.send(Event::PreliminaryRender(seq, target, prelim));
                    ctx.request_repaint();
                }
            }
        }
        let mut restore_ms = 0.0_f64;
        let mut masks_ms = 0.0_f64;
        if !target.original {
            let t_restore = Instant::now();
            if let Some(summary) = models::restore(session, photo, &mask_key.0, Some(interest))? {
                info.ai_analysis = Some(summary);
                restore_ms = crate::trace::ms(t_restore);
            }
            if !Self::masks_match(&self.masks, &mask_key.0, mask_key.1) {
                let t_masks = Instant::now();
                let resolved = masks::apply(session, photo, &mask_key.0)?;
                self.resolved_masks = Some(resolved);
                self.masks = Some(mask_key);
                masks_ms = crate::trace::ms(t_masks);
            }
        }
        let quality = if target.interactive {
            RenderFidelity::InteractiveApprox
        } else {
            RenderFidelity::ExactSettled
        };
        let job = ViewportJob::for_region(canvas, rect, extent, 0, 0, quality)
            .with_neutral(target.original);
        let mut recipe = recipe(photo);
        beauty::sanitize_active_face(&mut recipe.params, info.ai_analysis.as_ref());
        let before = Instant::now();
        let neutral = if target.split {
            let base = session.render_viewport(&recipe, job.clone().with_neutral(true), None)?;
            Some(image(extent.width, extent.height, &base.pixels)?)
        } else {
            None
        };
        let frame = if target.liquify_compare {
            session.render_liquify_comparison(&recipe, job)?
        } else {
            session.render_viewport(&recipe, job, None)?
        };
        let sdk_ms = before.elapsed().as_secs_f64() * 1000.;
        ensure!(
            frame.fidelity == quality && frame.output_extent == extent && frame.render_rect == rect,
            "{}",
            tr("渲染帧与请求的视口不一致")
        );
        if target.region.is_none() && !draft && !target.original {
            self.opaque = frame.pixels.chunks_exact(4).all(|px| px[3] == 255);
        }
        let pixels = image(extent.width, extent.height, &frame.pixels)?;
        // A zoomed tile must never replace the whole-photo histogram.
        let throttle = draft
            && self
                .histogram_at
                .is_some_and(|at| at.elapsed().as_millis() < 100);
        let histogram = if target.original || target.region.is_some() || throttle {
            None
        } else {
            self.histogram_at = Some(Instant::now());
            Some(compute_histogram(&frame.pixels))
        };
        crate::trace::emit(
            trace_id,
            "sdk_exec",
            vec![
                ("cmd", "Render".into()),
                ("source", target.source.into()),
                ("edit", target.edit.into()),
                ("interactive", target.interactive.into()),
                ("opening", opening.into()),
                ("init_ms", init_ms.into()),
                ("open_ms", open_ms.into()),
                ("ready_analysis_ms", ready_analysis_ms.into()),
                ("prelim_ms", prelim_ms.into()),
                ("restore_ms", restore_ms.into()),
                ("masks_ms", masks_ms.into()),
                ("render_ms", sdk_ms.into()),
                ("readback_ms", frame.timings.readback_ms.into()),
                ("size", format!("{}x{}", extent.width, extent.height).into()),
            ],
        );
        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!("[preview] target={target:?} size={}x{} sdk_ms={sdk_ms:.3} readback_ms={:.3} dispatch_to_ready_ms={:.3}",extent.width,extent.height,frame.timings.readback_ms,start.elapsed().as_secs_f64()*1000.);
        }
        let analysis = session.installed_analysis_snapshot();
        if let Some((_, summary, _)) = &analysis {
            info.ai_analysis = Some(summary.clone());
        }
        let mut frame_info = info.clone();
        if analysis.is_some() {
            bind_after_frame = None;
        } else if let Some(outcome) = &bind_after_frame {
            frame_info.ai_analysis = Some(outcome.summary());
        }
        Ok(Box::new(Frame {
            trace_id,
            analysis,
            bind_after_frame,
            target,
            pixels,
            neutral,
            histogram,
            canvas,
            sdk_ms,
            start,
            replied_at: Instant::now(),
            info: frame_info,
        }))
    }

    fn render_liquify_base(
        &mut self,
        target: Target,
        photo: &PhotoEntry,
    ) -> Result<egui::ColorImage> {
        ensure!(
            self.source == target.source && self.info.is_some(),
            "{}",
            tr("照片已切换")
        );
        let session = self.session.as_mut().with_context(|| tr("照片未就绪"))?;
        let info = self.info.as_ref().with_context(|| tr("照片未就绪"))?;
        let doc = masks::document(photo)?;
        let mask_key = (doc, photo.params.crop);
        if !Self::masks_match(&self.masks, &mask_key.0, mask_key.1) {
            let resolved = masks::apply(session, photo, &mask_key.0)?;
            self.resolved_masks = Some(resolved);
            self.masks = Some(mask_key);
        }
        let crop = photo
            .params
            .crop
            .frame(pm_engine::crop::SourceSize {
                width: info.width,
                height: info.height,
            })
            .map_err(anyhow::Error::msg)?;
        let (w, h) = crop.native_size();
        let canvas = RenderExtent::source(w, h)?;
        let rect = target.rect(canvas);
        let extent = target.extent(canvas)?;
        let job = ViewportJob::for_region(canvas, rect, extent, 0, 0, RenderFidelity::ExactSettled)
            .with_neutral(false);
        let mut recipe = recipe(photo);
        beauty::sanitize_active_face(&mut recipe.params, info.ai_analysis.as_ref());
        let frame = session.render_liquify_comparison(&recipe, job)?;
        image(extent.width, extent.height, &frame.pixels)
    }
}

fn compute_histogram(pixels: &[u8]) -> Box<[[u32; 256]; 4]> {
    let mut bins = Box::new([[0u32; 256]; 4]);
    for rgba in pixels
        .chunks_exact(4)
        .step_by((pixels.len() / 4 / 262144).max(1))
    {
        let (r, g, b) = (rgba[0] as usize, rgba[1] as usize, rgba[2] as usize);
        bins[0][(54 * r + 183 * g + 19 * b) / 256] += 1;
        bins[1][r] += 1;
        bins[2][g] += 1;
        bins[3][b] += 1;
    }
    bins
}

fn image(width: u32, height: u32, pixels: &[u8]) -> Result<egui::ColorImage> {
    ensure!(
        width > 0
            && height > 0
            && width as u64 * height as u64 == (pixels.len() / 4) as u64
            && pixels.len().is_multiple_of(4),
        "{}",
        tr("收到不完整的像素缓冲区")
    );
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        [width as usize, height as usize],
        pixels,
    ))
}

// Overlay textures blend directly in egui's sRGB framebuffer; linear premultiplication avoids
// Color32::from_rgba_unmultiplied's gamma lift on tiny alpha (a=1 -> r=13/255), which otherwise
// turns 0.4% soft mask tails into a sharp translucent border around subjects.
fn overlay_image(width: u32, height: u32, pixels: &[u8]) -> Result<egui::ColorImage> {
    ensure!(
        width > 0
            && height > 0
            && width as u64 * height as u64 == (pixels.len() / 4) as u64
            && pixels.len().is_multiple_of(4),
        "{}",
        tr("收到不完整的像素缓冲区")
    );
    let data = pixels
        .chunks_exact(4)
        .map(|px| {
            let a = px[3];
            if a == 0 {
                egui::Color32::TRANSPARENT
            } else {
                let premul = |c: u8| ((u16::from(c) * u16::from(a) + 127) / 255) as u8;
                egui::Color32::from_rgba_premultiplied(
                    premul(px[0]),
                    premul(px[1]),
                    premul(px[2]),
                    a,
                )
            }
        })
        .collect();
    Ok(egui::ColorImage {
        size: [width as usize, height as usize],
        pixels: data,
    })
}
