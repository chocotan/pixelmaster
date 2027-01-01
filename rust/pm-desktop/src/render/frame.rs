//! Build a viewport from one queued edit. Source selection and final publication
//! stay with the preview thread so this code can borrow its session throughout.
use super::{image, mask_timing, recipe, Event, Foreground, Frame, Renderer, Target};
use crate::{beauty, i18n::tr, masks, models, tools};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_render_contract::RenderExtent;
use pm_sdk::{LoadedPhotoInfo, RenderFidelity, Session, ViewportJob, ViewportResult};
use std::time::Instant;

const DRAFT_EDGE: u32 = 1280;

enum SessionStart {
    Prewarm,
    Render,
}

fn open_session(gpu: &egui_wgpu::RenderState, reason: SessionStart) -> Result<Session> {
    let index = gpu
        .available_adapters
        .iter()
        .position(|a| a == &gpu.adapter)
        .or_else(|| std::env::var("PM_GPU_INDEX").ok()?.parse().ok())
        .unwrap_or(0);
    let config = models::config(pm_sdk::PipelineCacheSlotKind::Ui);
    if crate::display::separate_device() {
        // A presentation-only adapter cannot share its textures with the engine.
        let mut session = Session::new(config)?;
        if matches!(reason, SessionStart::Render) {
            let backend = session.probe_backend()?;
            eprintln!("[desktop] compute={} transfer=rgba", backend.device_name);
        }
        Ok(session)
    } else {
        Session::for_display(
            config,
            &gpu.adapter,
            index,
            gpu.device.clone(),
            gpu.queue.clone(),
        )
    }
}

fn canvas_size(photo: &PhotoEntry, info: &LoadedPhotoInfo) -> Result<RenderExtent> {
    let crop = photo
        .params
        .crop
        .frame(pm_engine::crop::SourceSize {
            width: info.width,
            height: info.height,
        })
        .map_err(anyhow::Error::msg)?;
    let (w, h) = crop.native_size();
    Ok(RenderExtent::source(w, h)?)
}

#[derive(Clone, Copy)]
pub(super) struct FrameRequest<'a> {
    pub(super) trace_id: u64,
    pub(super) seq: u64,
    pub(super) target: Target,
    pub(super) photo: &'a PhotoEntry,
    pub(super) restore: bool,
    pub(super) start: Instant,
}

struct ViewportPixels {
    frame: ViewportResult,
    neutral: Option<egui::ColorImage>,
    sdk_ms: f64,
}

impl FrameRequest<'_> {
    /// A missing neutral preview must not prevent the requested frame.
    fn send_preliminary(
        &self,
        session: &mut Session,
        info: &LoadedPhotoInfo,
        canvas: RenderExtent,
        open_ms: f64,
        foreground: &Foreground,
        publish: impl FnOnce(Event),
    ) -> Result<f64> {
        let Self {
            trace_id,
            seq,
            target,
            photo,
            start,
            ..
        } = *self;
        let rect = target.rect(canvas);
        let t_prelim = Instant::now();
        let prelim_extent = Target {
            edge: target.edge.min(DRAFT_EDGE),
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

        let Ok(fast_frame) = session.render_viewport(&fast_recipe, fast_job, None) else {
            return Ok(0.0);
        };
        let Ok(pixels) = image(
            prelim_extent.width,
            prelim_extent.height,
            &fast_frame.pixels,
        ) else {
            return Ok(0.0);
        };
        if !foreground.render_current(seq) {
            return Ok(0.0);
        }
        let prelim_ms = crate::trace::ms(t_prelim);
        crate::trace::emit(
            trace_id,
            "prelim_frame_sent",
            vec![
                ("render_seq", seq.into()),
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
        publish(Event::PreliminaryRender(seq, target, prelim));

        Ok(prelim_ms)
    }

    fn viewport(
        &self,
        session: &mut Session,
        info: &LoadedPhotoInfo,
        canvas: RenderExtent,
        extent: RenderExtent,
    ) -> Result<ViewportPixels> {
        let Self { target, photo, .. } = *self;
        let rect = target.rect(canvas);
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
        crate::diagnostics::record_viewport_providers(&frame.execution_contract);

        Ok(ViewportPixels {
            frame,
            neutral,
            sdk_ms,
        })
    }
}

impl Renderer {
    pub(super) fn prewarm(&mut self, gpu: &egui_wgpu::RenderState) {
        if self.session.is_none() {
            self.session = open_session(gpu, SessionStart::Prewarm).ok();
        }
        if let Some(session) = self.session.as_mut() {
            let _ = session.prewarm_ui_core();
        }
    }

    /// None means the queued render was cancelled before the session could be attached.
    pub(super) fn render(
        &mut self,
        request: FrameRequest<'_>,
        gpu: &egui_wgpu::RenderState,
        foreground: &Foreground,
        publish_preliminary: impl FnOnce(Event),
    ) -> Result<Option<Box<Frame>>> {
        let FrameRequest {
            trace_id,
            seq,
            target,
            photo,
            restore,
            start,
        } = request;
        if !target.original {
            pm_sdk::validate_retouch_availability(&photo.params)?;
        }
        let t_init = Instant::now();
        let mut init_ms = 0.0_f64;
        if self.session.is_none() {
            let session = open_session(gpu, SessionStart::Render)?;
            self.session = Some(session);
            init_ms = crate::trace::ms(t_init);
        }
        let session = self.session.as_mut().unwrap();
        if !foreground.attach_session(seq, session.cancellation_token()) {
            return Ok(None);
        }
        session.set_trace_id(trace_id);
        // Pin the same catalog for preflight, Base restoration and SDK cache lookup.
        let _catalog = if !target.original && beauty::is_active(&photo.params) {
            let catalog = pm_sdk::ModelCatalogSnapshot::capture_runtime()?;
            let retouch_dir = session.config().retouch_models_dir.as_deref();
            let active_keys: Vec<&'static str> = beauty::active_models(&photo.params)
                .map(|e| e.key)
                .collect();
            let fresh = retouch_dir.is_some_and(|dir| {
                self.verified_beauty.as_ref().is_some_and(|(d, keys, at)| {
                    d.as_path() == dir
                        && *keys == active_keys
                        && at.elapsed() < std::time::Duration::from_millis(500)
                })
            });
            if !fresh {
                models::verify_beauty(&catalog, retouch_dir, beauty::active_models(&photo.params))?;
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
            self.masks = Default::default();
            tools::restore(session, photo)?;
            self.source = target.source;
            self.info = Some(info);
            open_ms = crate::trace::ms(t_open);
        } else if restore {
            tools::restore(session, photo)?;
        }
        let info = self.info.as_mut().with_context(|| tr("照片没有加载完成"))?;
        let mask_doc = masks::document(photo)?;
        let interest = foreground.interest(target.source)?;
        let mut bind_after_frame = None;
        let mut ready_analysis_ms = 0.0_f64;
        if opening {
            let t_ready = Instant::now();
            let required = !target.original && models::required(photo, &mask_doc);
            match session.ready_preview_analysis_with_disk(interest.clone(), required) {
                Ok(Some(outcome)) => {
                    mask_timing(
                        target.source,
                        format_args!("reuse ready required={required}"),
                    );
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
        let canvas = canvas_size(photo, info)?;
        // Bound only the worker's full-overview readback. SDK model inputs keep
        // their canonical canvas, and both native display and zoom tiles stay sharp.
        let draft = target.interactive && target.region.is_none();
        let extent = if draft {
            Target {
                edge: target.edge.min(DRAFT_EDGE),
                ..target
            }
            .extent(canvas)?
        } else {
            target.extent(canvas)?
        };
        let prelim_ms = if opening
            && !target.original
            && session.analysis_snapshot().is_none()
            && models::required(photo, &mask_doc)
        {
            request.send_preliminary(
                session,
                info,
                canvas,
                open_ms,
                foreground,
                publish_preliminary,
            )?
        } else {
            0.0
        };
        let mut restore_ms = 0.0_f64;
        let mut masks_ms = 0.0_f64;
        if !target.original {
            let t_restore = Instant::now();
            if let Some(summary) = models::restore(session, photo, &mask_doc, Some(interest))? {
                info.ai_analysis = Some(summary);
                restore_ms = crate::trace::ms(t_restore);
            }
            if !self.masks.current(session, photo, &mask_doc)? {
                let t_masks = Instant::now();
                self.masks.install(session, photo, mask_doc)?;
                masks_ms = crate::trace::ms(t_masks);
            }
        }
        let ViewportPixels {
            frame,
            neutral,
            sdk_ms,
        } = request.viewport(session, info, canvas, extent)?;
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
                ("render_seq", seq.into()),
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
        Ok(Some(Box::new(Frame {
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
        })))
    }

    pub(super) fn render_liquify_base(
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
        if !self.masks.current(session, photo, &doc)? {
            self.masks.install(session, photo, doc)?;
        }
        let canvas = canvas_size(photo, info)?;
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
        .step_by((pixels.len() / 4 / 262_144).max(1))
    {
        let (r, g, b) = (rgba[0] as usize, rgba[1] as usize, rgba[2] as usize);
        bins[0][(54 * r + 183 * g + 19 * b) / 256] += 1;
        bins[1][r] += 1;
        bins[2][g] += 1;
        bins[3][b] += 1;
    }
    bins
}
