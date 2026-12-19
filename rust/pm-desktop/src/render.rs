mod ai_remove;
mod analysis;

pub use ai_remove::AiRemoveDelivery;

use crate::{
    beauty,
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
    photo.set_lens_profile_override(src.lens_profile_override());
    photo.curves = src.curves.clone();
    photo.local_curves = src.local_curves.clone();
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
        lens_profile_override: photo.lens_profile_override().map(str::to_owned),
        curves: photo.curves.clone(),
        local_curves: photo.local_curves.clone(),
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
    pub target: Target,
    pub pixels: egui::ColorImage,
    pub neutral: Option<egui::ColorImage>,
    pub histogram: Option<Box<[[u32; 256]; 4]>>,
    pub canvas: RenderExtent,
    pub sdk_ms: f64,
    pub start: Instant,
    pub info: LoadedPhotoInfo,
    pub analysis: Option<InstalledAnalysis>,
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
    Close,
}

pub enum Event {
    Analysis(u64, pm_sdk::CancellationToken, Result<InstalledAnalysis>),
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
        ensure!(self.current() == source, "照片已切换");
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
    send: Option<mpsc::Sender<Command>>,
    threads: Vec<thread::JoinHandle<()>>,
    foreground: Arc<Foreground>,
    pub events: mpsc::Receiver<Event>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.select_source(0);
        self.analysis.take();
        self.ai_remove.take();
        self.send.take();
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
        let preview_thread = thread::Builder::new()
            .name("pm-preview".into())
            .stack_size(8 << 20)
            .spawn(move || {
                for cmd in work {
                    let mut guard = background.lock().unwrap_or_else(|e| e.into_inner());
                    let renderer = &mut *guard;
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
                            if reply
                                .send(
                                    renderer
                                        .session
                                        .as_mut()
                                        .filter(|_| {
                                            renderer.source == source && latest.current() == source
                                        })
                                        .context("照片已切换，自动校正已取消")
                                        .and_then(|session| mode.run(session, *recipe)),
                                )
                                .is_ok()
                            {
                                ctx.request_repaint();
                            }
                            continue;
                        }
                        Command::Overlay { key, photo } => {
                            if latest.current() != key.source {
                                continue;
                            }
                            Event::Overlay(key, renderer.render_overlay(key, &photo))
                        }
                        Command::Render {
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
                                let result = renderer
                                    .render(seq, target, &photo, restore, start, &gpu, &latest);
                                let still_current = latest.finish_render(seq);
                                if result
                                    .as_ref()
                                    .err()
                                    .is_some_and(|e| e.is::<pm_sdk::SdkCancellation>())
                                {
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
                                    Event::Render(seq, target, result)
                                }
                            }
                        }
                        Command::LiquifyBase { key, target, photo } => {
                            let result = renderer.render_liquify_base(target, &photo);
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
                                .context("照片已切换，笔触未应用")
                                .and_then(|session| tools::execute(session, &photo, action));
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
                                .context("照片已切换，取样取消")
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
                                        ensure!(values.len() >= 3, "未取得颜色数据");
                                        Ok([values[0] as f32, values[1] as f32, values[2] as f32])
                                    }
                                });
                            let _ = reply.send(result);
                            ctx.request_repaint();
                            continue;
                        }
                        Command::Close => {
                            *renderer = Renderer::default();
                            latest.clear_render_token();
                            continue;
                        }
                    };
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
            })?;
        Ok(Self {
            analysis: Some(analysis),
            ai_remove: Some(ai_remove_tx),
            shared,
            send: Some(send),
            threads: vec![analysis_thread, ai_remove_thread, preview_thread],
            foreground,
            events,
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
                let _ = tx.send(ai_remove::Msg::ResetPhoto);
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
        self.ai_remove
            .as_ref()
            .context("AI 消除线程已退出")?
            .send(ai_remove::Msg::Run {
                source,
                seq,
                photo,
                restore_tools,
                request,
                cancel,
            })
            .context("AI 消除线程已退出")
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
            "照片已切换"
        );
        let session = state.session.as_ref().context("照片未就绪")?;
        masks::Projection::new(session, &photo.params).map(Some)
    }

    // Only a materialized, idle session can encode on the current window frame.
    pub fn grade(
        &self,
        target: Target,
        photo: &PhotoEntry,
        texture: &wgpu::Texture,
        gpu: &egui_wgpu::RenderState,
        warp: &mut Option<crate::display::Warp>,
    ) -> Result<bool> {
        let Ok(mut state) = self.shared.try_lock() else {
            return Ok(false);
        };
        if state.source != target.source
            || state.info.is_none()
            || !state.opaque
            || !Renderer::masks_match(&state.masks, &masks::document(photo)?, photo.params.crop)
        {
            return Ok(false);
        }
        let session = state.session.as_mut().context("照片未就绪")?;
        let recipe = recipe(photo);
        if let Some(region) = target.region.filter(|_| !target.interactive) {
            if session.analysis_snapshot().is_some() || beauty::is_active(&photo.params) {
                return session.try_render_zoom_display(
                    &recipe,
                    region,
                    texture,
                    &gpu.device,
                    &gpu.queue,
                );
            }
        }
        if target.interactive && target.region.is_none() && session.display_warp().is_some() {
            let warp = warp.get_or_insert_with(|| crate::display::Warp::new(&gpu.device, texture));
            let input = warp.input(&gpu.device, texture);
            if !session.try_render_display(&recipe, input, None, true)? {
                return Ok(false);
            }
            let field = session.display_warp().context("液化位移场已失效")?;
            warp.submit(gpu, target.source, field, texture);
            return Ok(true);
        }
        session.try_render_display(&recipe, texture, target.region, false)
    }

    pub fn render_liquify_base_direct(
        &self,
        source: u64,
        photo: &PhotoEntry,
        region: Option<ViewportRect>,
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
        let session = state.session.as_mut().context("照片未就绪")?;
        let recipe = recipe(photo);
        session.try_render_display(&recipe, texture, region, true)
    }

    pub fn sample(&self, photo: &PhotoEntry, uv: egui::Vec2, raw: bool) -> Result<Sample> {
        let (reply, rx) = mpsc::channel();
        self.submit(Command::Sample {
            source: self.foreground.current(),
            recipe: Box::new(recipe(photo)),
            uv: [uv.x as f64, uv.y as f64],
            raw,
            reply,
        })?;
        Ok(Sample(rx))
    }

    pub fn analyze(
        &self,
        source: u64,
        force: bool,
        interest: pm_sdk::CancellationToken,
    ) -> Result<()> {
        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!("[local-masks] request source={source} force={force}");
        }
        self.analysis
            .as_ref()
            .context("人物识别线程已退出")?
            .send((source, force, interest))
            .context("人物识别线程已退出")
    }

    pub fn submit_render(
        &self,
        target: Target,
        photo: Box<PhotoEntry>,
        restore: bool,
        start: Instant,
    ) -> Result<u64> {
        let seq = self.foreground.next_render_seq();
        self.submit(Command::Render {
            seq,
            target,
            photo,
            restore,
            start,
        })?;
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
        self.send
            .as_ref()
            .context("预览线程已退出")?
            .send(cmd)
            .map_err(|_| anyhow::anyhow!("预览线程已退出，请保存工程并重新打开应用"))
    }
}

pub struct Sample(mpsc::Receiver<Result<[f32; 3]>>);
impl Sample {
    pub fn result(&self) -> Result<Option<[f32; 3]>> {
        match self.0.try_recv() {
            Ok(value) => value.map(Some),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("取样已中断"),
        }
    }
}

#[derive(Default)]
struct Renderer {
    source: u64,
    opaque: bool,
    histogram_at: Option<Instant>,
    session: Option<Session>,
    info: Option<LoadedPhotoInfo>,
    masks: Option<MaskKey>,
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
        let session = self.session.as_mut().context("照片未就绪")?;
        let pixels = match key.slot {
            OverlayTarget::Custom(i) => {
                let doc = masks::document(photo)?;
                let mask_key = (doc, photo.params.crop);
                if !Self::masks_match(&self.masks, &mask_key.0, mask_key.1) {
                    masks::apply(session, photo, &mask_key.0)?;
                    self.masks = Some(mask_key.clone());
                }
                masks::overlay(session, photo, &mask_key.0, i)?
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

    fn render(
        &mut self,
        seq: u64,
        target: Target,
        photo: &PhotoEntry,
        restore: bool,
        start: Instant,
        gpu: &egui_wgpu::RenderState,
        foreground: &Foreground,
    ) -> Result<Box<Frame>> {
        if !target.original {
            pm_sdk::validate_retouch_availability(&photo.params)?;
        }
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
        }
        let session = self.session.as_mut().unwrap();
        // Pin the same catalog for preflight, Base restoration and SDK cache lookup.
        let _catalog = if !target.original && beauty::is_active(&photo.params) {
            let catalog = pm_sdk::ModelCatalogSnapshot::capture_runtime()?;
            models::verify_beauty(
                &catalog,
                session.config().retouch_models_dir.as_deref(),
                beauty::active_models(&photo.params),
            )?;
            Some(catalog.enter())
        } else {
            None
        };
        let opening = self.source != target.source || self.info.is_none();
        if opening {
            self.info = None;
            self.opaque = false;
            self.histogram_at = None;
            let info = session.open_for_preview(&photo.path)?;
            self.masks = None;
            tools::restore(session, photo)?;
            self.source = target.source;
            self.info = Some(info);
        } else if restore {
            tools::restore(session, photo)?;
        }
        let info = self.info.as_mut().context("照片没有加载完成")?;
        let mask_key = (masks::document(photo)?, photo.params.crop);
        let interest = foreground.interest(target.source)?;
        if !target.original {
            if let Some(summary) = models::restore(session, photo, &mask_key.0, Some(interest))? {
                info.ai_analysis = Some(summary);
            }
            if !Self::masks_match(&self.masks, &mask_key.0, mask_key.1) {
                masks::apply(session, photo, &mask_key.0)?;
                self.masks = Some(mask_key);
            }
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
            "渲染帧与请求的视口不一致"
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
            let mut bins = Box::new([[0u32; 256]; 4]);
            for rgba in frame
                .pixels
                .chunks_exact(4)
                .step_by((frame.pixels.len() / 4 / 262144).max(1))
            {
                let (r, g, b) = (rgba[0] as usize, rgba[1] as usize, rgba[2] as usize);
                bins[0][(54 * r + 183 * g + 19 * b) / 256] += 1;
                bins[1][r] += 1;
                bins[2][g] += 1;
                bins[3][b] += 1;
            }
            Some(bins)
        };
        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!("[preview] target={target:?} size={}x{} sdk_ms={sdk_ms:.3} readback_ms={:.3} dispatch_to_ready_ms={:.3}",extent.width,extent.height,frame.timings.readback_ms,start.elapsed().as_secs_f64()*1000.);
        }
        let analysis = session.installed_analysis_snapshot();
        if let Some((_, summary, _)) = &analysis {
            info.ai_analysis = Some(summary.clone());
        }
        Ok(Box::new(Frame {
            analysis,
            target,
            pixels,
            neutral,
            histogram,
            canvas,
            sdk_ms,
            start,
            info: info.clone(),
        }))
    }

    fn render_liquify_base(
        &mut self,
        target: Target,
        photo: &PhotoEntry,
    ) -> Result<egui::ColorImage> {
        ensure!(
            self.source == target.source && self.info.is_some(),
            "照片已切换"
        );
        let session = self.session.as_mut().context("照片未就绪")?;
        let info = self.info.as_ref().context("照片未就绪")?;
        let doc = masks::document(photo)?;
        let mask_key = (doc, photo.params.crop);
        if !Self::masks_match(&self.masks, &mask_key.0, mask_key.1) {
            masks::apply(session, photo, &mask_key.0)?;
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

fn image(width: u32, height: u32, pixels: &[u8]) -> Result<egui::ColorImage> {
    ensure!(
        width > 0
            && height > 0
            && width as u64 * height as u64 == (pixels.len() / 4) as u64
            && pixels.len().is_multiple_of(4),
        "收到不完整的像素缓冲区"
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
        "收到不完整的像素缓冲区"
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
