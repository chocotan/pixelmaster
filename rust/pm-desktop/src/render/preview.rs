//! One serial command stream owns the preview session while rendering.
//! The window can still try a direct submission between commands.
use super::{
    command::Envelope, frame::FrameRequest, overlay_image, recipe, Command, Event, Foreground,
    LocalAiMaskDelivery, LocalAiMaskRequest, Renderer,
};
use crate::{beauty, i18n::tr, models, tools};
use anyhow::{ensure, Context, Result};
use pm_engine::project::PhotoEntry;
use pm_sdk::Recipe;
use std::{
    ops::ControlFlow::{self, Break, Continue},
    sync::{mpsc, Arc, Mutex, MutexGuard},
    thread,
    time::Instant,
};

pub(super) fn start(
    ctx: egui::Context,
    gpu: egui_wgpu::RenderState,
    shared: Arc<Mutex<Renderer>>,
    latest: Arc<Foreground>,
    emit: mpsc::Sender<Event>,
    work: mpsc::Receiver<Envelope>,
) -> Result<thread::JoinHandle<()>> {
    let preview = Preview {
        ctx,
        gpu,
        shared,
        latest,
        emit,
    };
    Ok(thread::Builder::new()
        .name("pm-preview".into())
        .stack_size(8 << 20)
        .spawn(move || {
            for envelope in work {
                if preview.dispatch(envelope).is_break() {
                    break;
                }
            }
            preview
                .shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .close();
        })?)
}

// These handles live only as long as the pm-preview thread.
struct Preview {
    ctx: egui::Context,
    gpu: egui_wgpu::RenderState,
    shared: Arc<Mutex<Renderer>>,
    latest: Arc<Foreground>,
    emit: mpsc::Sender<Event>,
}

impl Preview {
    fn dispatch(&self, envelope: Envelope) -> ControlFlow<()> {
        let trace = CommandTrace::dequeue(&envelope);
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let renderer = &mut *guard;
        let _sdk_trace = pm_sdk::perf_trace::enter(envelope.trace_id);
        if let Some(session) = &renderer.session {
            session.set_trace_id(envelope.trace_id);
        }
        let mut warm_zoom = None;
        let event = match envelope.cmd {
            Command::CheckBeauty(reply) => {
                let dir = match &renderer.session {
                    Some(session) => session.config().retouch_models_dir.clone(),
                    None => models::config(pm_sdk::PipelineCacheSlotKind::Ui).retouch_models_dir,
                };
                drop(guard);
                if reply
                    .send(models::beauty_availability(dir.as_deref()))
                    .is_ok()
                {
                    self.ctx.request_repaint();
                }
                return Continue(());
            }
            Command::CheckAiRemove(reply) => {
                let dir = match &renderer.session {
                    Some(session) => session.config().models_dir.clone(),
                    None => models::config(pm_sdk::PipelineCacheSlotKind::Ui).models_dir,
                };
                drop(guard);
                if reply
                    .send(models::ai_remove_availability(dir.as_deref()))
                    .is_ok()
                {
                    self.ctx.request_repaint();
                }
                return Continue(());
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
                    .filter(|_| renderer.source == source && self.latest.current() == source)
                    .with_context(|| tr("照片已切换，自动校正已取消"))
                    .and_then(|session| mode.run(session, *recipe));
                trace.executed(source, result.is_ok());
                if reply.send(result).is_ok() {
                    self.ctx.request_repaint();
                }
                return Continue(());
            }
            Command::Overlay { key, photo } => {
                if self.latest.current() != key.source {
                    return Continue(());
                }
                let result = renderer.render_overlay(key, &photo);
                trace.executed(key.source, result.is_ok());
                Event::Overlay(key, result)
            }
            Command::Render {
                trace_id,
                seq,
                target,
                photo,
                restore,
                start,
            } => {
                let request = FrameRequest {
                    trace_id,
                    seq,
                    target,
                    photo: &photo,
                    restore,
                    start,
                };
                let (event, warm) = self.render(renderer, request, trace.dequeued_at);
                warm_zoom = warm;
                event
            }
            Command::LiquifyBase { key, target, photo } => {
                let result = renderer.render_liquify_base(target, &photo);
                trace.executed(key.source, result.is_ok());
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
                trace.executed(source, result.is_ok());
                Event::Tool(source, result)
            }
            Command::Sample {
                source,
                recipe,
                uv,
                raw,
                reply,
            } => {
                let _ = reply.send(renderer.sample(source, &recipe, uv, raw));
                self.ctx.request_repaint();
                return Continue(());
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
                self.ctx.request_repaint();
                return Continue(());
            }
            Command::LocalAiMask {
                source,
                photo,
                request,
                reply,
            } => {
                let result = renderer.local_mask(source, &self.latest, &photo, request);
                trace.executed(source, result.is_ok());
                let _ = reply.send(result);
                self.ctx.request_repaint();
                return Continue(());
            }
            Command::TrimIdle { aggressive } => {
                if let Some(session) = renderer.session.as_mut() {
                    let _ = session.trim_idle_resources_mut(aggressive);
                }
                return Continue(());
            }
            Command::Prewarm => {
                renderer.prewarm(&self.gpu);
                return Continue(());
            }
            Command::Close => {
                renderer.close();
                return Continue(());
            }
        };
        self.deliver(guard, event, warm_zoom)
    }

    fn render(
        &self,
        renderer: &mut Renderer,
        request: FrameRequest<'_>,
        dequeued_at: Instant,
    ) -> (Event, Option<Recipe>) {
        let FrameRequest {
            trace_id,
            seq,
            target,
            photo,
            ..
        } = request;
        let (event, status) = if self.latest.begin_render(seq, target.source) {
            let result = renderer.render(request, &self.gpu, &self.latest, |preliminary| {
                let _ = self.emit.send(preliminary);
                self.ctx.request_repaint();
            });
            // Cancellation can win after the SDK's last check. Only a matching
            // completion may publish a frame, bind analysis or warm a zoom.
            match (self.latest.finish_render(seq), result) {
                (true, Ok(Some(frame))) => (Event::Render(seq, target, Ok(frame)), "ok"),
                (true, Err(error)) if !error.is::<pm_sdk::SdkCancellation>() => {
                    (Event::Render(seq, target, Err(error)), "err")
                }
                _ => (Event::RenderCancelled(seq, target), "cancelled"),
            }
        } else {
            (Event::RenderCancelled(seq, target), "cancelled")
        };
        let warm_zoom = (matches!(&event, Event::Render(_, _, Ok(_)))
            && !target.interactive
            && !target.original
            && !target.liquify_compare
            && !target.split
            && !crate::display::separate_device()
            && beauty::is_active(&photo.params))
        .then(|| recipe(photo));
        crate::trace::emit(
            trace_id,
            "worker_reply",
            vec![
                ("cmd", "Render".into()),
                ("render_seq", seq.into()),
                ("status", status.into()),
                ("source", target.source.into()),
                ("edit", target.edit.into()),
                ("worker_ms", crate::trace::ms(dequeued_at).into()),
            ],
        );
        (event, warm_zoom)
    }

    fn deliver(
        &self,
        mut renderer: MutexGuard<'_, Renderer>,
        mut event: Event,
        warm_zoom: Option<Recipe>,
    ) -> ControlFlow<()> {
        // Publish neutral pixels first, but keep analysis binding serialized
        // with the next edit. The analysis notification goes out unlocked.
        if let Event::Render(_, target, Ok(frame)) = &mut event {
            if let Some(outcome) = frame.bind_after_frame.take() {
                let source = target.source;
                self.publish(event)?;
                let Ok(interest) = self.latest.interest(source) else {
                    return Continue(());
                };
                let result = renderer.bind_preview_analysis(outcome);
                drop(renderer);
                return self.publish(Event::PreviewAnalysis(source, interest, result));
            }
        }
        drop(renderer);
        self.publish(event)?;
        // Never delay a delivered frame to stage zoom resources.
        if let Some(recipe) = warm_zoom {
            if let Ok(state) = self.shared.try_lock() {
                if state.source == self.latest.current() {
                    if let Some(session) = &state.session {
                        session.warm_zoom_display(&recipe, &self.gpu.device);
                    }
                }
            }
        }
        Continue(())
    }

    fn publish(&self, event: Event) -> ControlFlow<()> {
        if self.emit.send(event).is_err() {
            return Break(());
        }
        self.ctx.request_repaint();
        Continue(())
    }
}

impl Renderer {
    fn close(&mut self) {
        if let Some(session) = self.session.as_mut() {
            session.close();
        }
        *self = Self::default();
    }

    fn sample(
        &mut self,
        source: u64,
        recipe: &Recipe,
        [x, y]: [f64; 2],
        raw: bool,
    ) -> Result<[f32; 3]> {
        self.session
            .as_mut()
            .filter(|_| self.source == source)
            .with_context(|| tr("照片已切换，取样取消"))
            .and_then(|session| {
                if raw {
                    let [r, g, b, _] = session.pick_custom_mask_sample(x, y, &recipe.params)?;
                    Ok([r, g, b])
                } else {
                    let values = session.pick_point_color(x, y, recipe)?;
                    ensure!(values.len() >= 3, "{}", tr("未取得颜色数据"));
                    Ok([values[0] as f32, values[1] as f32, values[2] as f32])
                }
            })
    }

    fn local_mask(
        &mut self,
        source: u64,
        latest: &Foreground,
        photo: &PhotoEntry,
        request: LocalAiMaskRequest,
    ) -> Result<LocalAiMaskDelivery> {
        let result = self
            .session
            .as_mut()
            .filter(|_| self.source == source && latest.current() == source)
            .with_context(|| tr("照片已切换，AI 蒙版计算已取消"))
            .and_then(|session| {
                let res = match request {
                    LocalAiMaskRequest::Subject => session.compute_subject_mask()?,
                    LocalAiMaskRequest::Background => session.compute_background_mask()?,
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
                    .map(|o| overlay_image(o.width, o.height, &o.rgba).map(Arc::new))
                    .transpose()?;
                Ok(LocalAiMaskDelivery {
                    result: res,
                    overlay,
                    installed_analysis,
                })
            });
        if let Ok(delivery) = &result {
            if let (Some(info), Some((_, summary, _))) =
                (self.info.as_mut(), delivery.installed_analysis.as_ref())
            {
                info.ai_analysis = Some(summary.clone());
            }
        }
        result
    }
}

struct CommandTrace {
    id: u64,
    name: Option<&'static str>,
    dequeued_at: Instant,
}

impl CommandTrace {
    fn dequeue(envelope: &Envelope) -> Self {
        let name = envelope.cmd.trace_name();
        let dequeued_at = Instant::now();
        if let Some(name) = name {
            let queue_ms = dequeued_at
                .saturating_duration_since(envelope.queued_at)
                .as_secs_f64()
                * 1000.;
            let mut fields = vec![("cmd", name.into()), ("queue_ms", queue_ms.into())];
            if let Command::Render { seq, target, .. } = &envelope.cmd {
                fields.extend([
                    ("render_seq", (*seq).into()),
                    ("source", target.source.into()),
                    ("edit", target.edit.into()),
                ]);
            }
            crate::trace::emit(envelope.trace_id, "worker_dequeue", fields);
        }
        Self {
            id: envelope.trace_id,
            name,
            dequeued_at,
        }
    }

    fn executed(&self, source: u64, ok: bool) {
        let Some(name) = self.name else { return };
        crate::trace::emit(
            self.id,
            "sdk_exec",
            vec![
                ("cmd", name.into()),
                ("source", source.into()),
                ("ok", ok.into()),
                ("worker_ms", crate::trace::ms(self.dequeued_at).into()),
            ],
        );
    }
}
