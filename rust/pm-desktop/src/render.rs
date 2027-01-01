//! Window-facing API for preview submission, source selection and frame delivery.
mod ai_remove;
mod analysis;
mod command;
mod direct;
mod fast_preview;
mod foreground;
mod frame;
mod preview;

pub use ai_remove::AiRemoveDelivery;
pub(crate) use analysis::mask_timing;
use command::Envelope;
pub use command::{Command, Event};
use fast_preview::FastPreview;
use foreground::Foreground;

use crate::{
    i18n::tr,
    masks::{self, OverlayTarget},
};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_render_contract::RenderExtent;
use pm_sdk::{LoadedPhotoInfo, Recipe, Session, ViewportRect};
use std::{
    sync::{mpsc, Arc, Mutex},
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

pub struct Worker {
    analysis: Option<mpsc::Sender<analysis::Request>>,
    ai_remove: Option<mpsc::Sender<ai_remove::Msg>>,
    shared: Arc<Mutex<Renderer>>,
    send: Option<mpsc::Sender<Envelope>>,
    threads: Vec<thread::JoinHandle<()>>,
    foreground: Arc<Foreground>,
    pub events: mpsc::Receiver<Event>,
    fast_preview: FastPreview,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.select_source(0);
        self.analysis.take();
        self.ai_remove.take();
        self.send.take();
        self.fast_preview.stop();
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
        let preview_thread = preview::start(ctx, gpu.clone(), background, latest, emit, work)?;
        let (fast_preview, fp_thread) = FastPreview::start(fp_ctx, foreground.clone())?;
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
            fast_preview,
        })
    }

    pub fn select_source(&self, source: u64) {
        if let Some(old) = self.foreground.select_source(source) {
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
        self.fast_preview.request(source, path);
    }

    pub fn poll_fast_preview(&self) -> Option<(u64, egui::ColorImage)> {
        self.fast_preview.poll()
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
        let trace_id = if cmd.trace_name().is_none() {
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
    masks: masks::MaskInstallation,
}

impl Renderer {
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
                let overlay_doc = self.masks.resolve_overlay(session, photo, doc)?;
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
