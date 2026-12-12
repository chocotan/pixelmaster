//! Viewport raster planning, source coordinates and execution-contract publication.
use crate::*;
use pm_render_contract::ViewportExecutionPlan;
use execution::{command_completed, command_identity, CommandStage, StageState, TypedRenderCommand};

pub(super) struct ViewportCommand {
    job: ViewportJob,
    retouch_active: bool,
    started: Instant,
    params: Option<AdjustParams>,
    plan: Option<ViewportExecutionPlan>,
    full: (u32, u32),
    pixels: Vec<u8>,
    body_support: Option<pm_ai::warp::BodySupportReport>,
}
impl ViewportCommand {
    pub(super) fn new(job: ViewportJob, retouch_active: bool, started: Instant) -> Self {
        Self { job, retouch_active, started, params: None, plan: None, full: (0, 0), pixels: Vec::new(), body_support: None }
    }
}
impl TypedRenderCommand for ViewportCommand {
    type Output = ViewportResult;
    fn execute(&mut self, stage: CommandStage, session: &mut Session, recipe: &Recipe) -> Result<StageState> {
        match stage {
            CommandStage::Prepare => {
                self.plan = Some(self.job.validate_and_plan()?);
                let started = Instant::now();
                let params = session.prepare_materialized_recipe(recipe, self.job.neutral_compare)?;
                if !self.job.neutral_compare {
                    self.body_support = session.sync.geometry_body_support.clone();
                }
                self.full = session.engine.as_ref().context("renderer unavailable")?.output_size(&backend_params(session,
                    &retouch::native_params(&params, session.config.retouch_models_dir.as_deref())))?;
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                session.render_timings.prepare_ms += ms;
                session.detailed_timings.prepare_ms += ms;
                self.params = Some(params);
            }
            CommandStage::Render => {
                self.pixels = render_pixels(session, recipe, self.params.as_ref().unwrap(), &self.job,
                    self.plan.as_ref().unwrap(), self.full.0, self.full.1)?;
            }
            CommandStage::Publish => {
                session.record_request_cache_timings();
                session.record_viewport_timings(self.job.output_extent.width, self.job.output_extent.height,
                    self.started.elapsed().as_secs_f64() * 1000.0);
                session.last_execution_contract = execution_contract(session, &self.job, self.plan.as_ref().unwrap(),
                    self.job.output_extent.width, self.job.output_extent.height, self.retouch_active);
                let full_canvas = self.plan.as_ref().is_some_and(|p| {
                    p.render_rect == ViewportRect::new(0, 0, self.job.canvas_size.width, self.job.canvas_size.height)
                });
                let (out_w, out_h) = (self.job.output_extent.width, self.job.output_extent.height);
                if !self.job.fidelity.is_interactive()
                    && !self.job.neutral_compare
                    && full_canvas
                    && out_w > 0
                    && out_h > 0
                    && self.pixels.len() == (out_w as usize) * (out_h as usize) * 4
                {
                    session.publish_effect_pyramid_async(recipe, out_w, out_h, &self.pixels);
                }
            }
            _ => return Ok(command_identity()), // Raster fragments already execute their own compose/resample.
        }
        Ok(command_completed(stage.spec().id))
    }
    fn finish(self, session: &mut Session) -> Result<ViewportResult> {
        let plan = self.plan.context("viewport command produced no plan")?;
        // Bitmap caches do not retain their warp report; never borrow the current session's evidence.
        let body_support = if session.render_timings.cache_status == "base_hit" { None } else {
            self.body_support.map(viewport_body_support)
        };
        Ok(ViewportResult { width: self.job.output_extent.width, height: self.job.output_extent.height,
            canvas_size: self.job.canvas_size, visible_rect: plan.visible_rect, render_rect: plan.render_rect,
            output_extent: self.job.output_extent, fidelity: self.job.fidelity,
            revision: session.retouch_revision.load(Ordering::Acquire), execution_contract: session.last_execution_contract.clone(),
            timings: session.detailed_timings.clone(), body_support, pixels: self.pixels })
    }
    fn outcome(f: &ViewportResult) -> RenderOutcome {
        RenderOutcome { width: f.width, height: f.height, gpu_ms: f.timings.wgpu_ms, total_ms: f.timings.total_native_ms }
    }
}

fn viewport_body_support(report: pm_ai::warp::BodySupportReport) -> pm_render_contract::BodySupportReport {
    use pm_ai::warp::BodySupportStatus as Source;
    use pm_render_contract::BodySupportStatus as Target;
    pm_render_contract::BodySupportReport {
        features: report.features.into_iter().map(|f| pm_render_contract::BodyFeatureSupport {
            feature_key: f.feature_key.into(), applied: f.applied, reason: f.reason, requested_value: f.raw_value,
            status: match f.status { Source::Inactive => Target::Inactive, Source::Applied => Target::Applied,
                Source::NotApplicable => Target::NotApplicable },
        }).collect(),
    }
}

struct FullCanvasCommand<'a> {
    params: &'a AdjustParams,
    job: &'a ViewportJob,
    full: [u32; 2],
    key: Option<String>,
    hit: bool,
    frame_id: Option<execution::ArtifactId>,
    frame: Option<pm_engine::Frame>,
}
impl TypedRenderCommand for FullCanvasCommand<'_> {
    type Output = Vec<u8>;
    fn execute(&mut self, stage: CommandStage, session: &mut Session, recipe: &Recipe) -> Result<StageState> {
        let (w, h) = (self.job.output_extent.width, self.job.output_extent.height);
        let opts = PreviewOptions { max_width: w, max_height: h, neutral_compare: self.job.neutral_compare };
        match stage {
            CommandStage::Prepare => {
                #[cfg(feature = "wgpu-backend")]
                let can_cache = !session.sync.raw_owned.has_source();
                #[cfg(not(feature = "wgpu-backend"))]
                let can_cache = true;
                if can_cache && !self.job.neutral_compare && !self.job.fidelity.is_interactive() {
                    self.key = Some(pm_render_contract::span_timing::measure(
                        "viewport.baseKey",
                        "backend.total",
                        || Ok::<_, anyhow::Error>(format!("viewport:{}", session.base_cache_key(recipe, self.full[0], self.full[1], opts)?)),
                    )?);
                }
            }
            CommandStage::Render => {
                let hit = super::preview::cached_base(session, self.key.as_deref(), (w, h));
                let lookup = super::preview::base_lookup(session, self.key.as_deref(), (w, h), hit.is_some());
                let (frame, id) = if let Some((frame, id)) = hit {
                    self.hit = true;
                    session.render_timings.cache_status = "base_hit".into();
                    (frame, id)
                } else {
                    let frame = session.render_base_preview_frame(recipe, self.params, opts, w, h,
                        w >= self.full[0] && h >= self.full[1], self.job.fidelity.is_interactive())?;
                    (frame, execution::next_artifact_id()?)
                };
                let frame = if frame.width != w || frame.height != h { retouch::fit_frame_to(frame, w, h) } else { frame };
                let state = super::preview::base_ready(session, lookup, self.key.as_deref(), &frame, id, self.hit);
                self.frame_id = Some(id);
                self.frame = Some(frame);
                return Ok(state);
            }
            CommandStage::Overlays => {
                let f = self.frame.as_mut().unwrap();
                if !self.hit && !self.job.neutral_compare {
                    overlays::apply_frame_overlays(&mut f.rgba, f.width, f.height, 0, 0, self.full[0], self.full[1],
                        self.full[0], self.full[1], session.doc.analysis.as_deref(), self.params)?;
                }
                if !self.hit {
                    if let Some(key) = self.key.take() {
                        session.sync.base_preview_cache = Some((key, f.width, f.height, f.rgba.clone()));
                        session.sync.base_preview_artifact = self.frame_id;
                    }
                }
                if self.hit || self.job.neutral_compare { return Ok(command_identity()); }
            }
            CommandStage::ManualTools => {
                if self.job.neutral_compare || !session.tools.is_active() { return Ok(command_identity()); }
                let f = self.frame.as_mut().unwrap();
                session.tools.apply_full(&mut f.rgba, f.width, f.height, !self.job.fidelity.is_interactive());
            }
            _ => return Ok(command_identity()),
        }
        Ok(command_completed(stage.spec().id))
    }
    fn finish(self, _: &mut Session) -> Result<Vec<u8>> { Ok(self.frame.context("viewport produced no pixels")?.rgba) }
    fn outcome(_: &Vec<u8>) -> RenderOutcome { unreachable!("raster fragments do not complete requests") }
}

pub(super) fn render_pixels(
    session: &mut Session,
    recipe: &Recipe,
    params: &AdjustParams,
    job: &ViewportJob,
    plan: &ViewportExecutionPlan,
    full_width: u32,
    full_height: u32,
) -> Result<Vec<u8>> {
    let neutral = job.neutral_compare;
    let interactive = job.fidelity.is_interactive();
    let (out_w, out_h) = (job.output_extent.width, job.output_extent.height);
    let pixels = if plan.needs_interior_tiling {
        let mut assembled = vec![0u8; out_w as usize * out_h as usize * 4];
        for tile in &plan.interior_tiles {
            let (src_x, src_y, src_w, src_h) =
                map_rect_to_source(job.canvas_size, full_width, full_height, tile.canvas_rect);
            let region = session.render_viewport_source_slice(
                recipe,
                params,
                full_width,
                full_height,
                src_x,
                src_y,
                src_w,
                src_h,
                tile.output_rect.width,
                tile.output_rect.height,
                neutral,
                interactive,
                !neutral,
            )?;
            let dst_stride = out_w as usize * 4;
            let tile_stride = tile.output_rect.width as usize * 4;
            for row in 0..tile.output_rect.height as usize {
                let dst_off = (tile.output_rect.y as usize + row) * dst_stride
                    + tile.output_rect.x as usize * 4;
                let src_off = row * tile_stride;
                if dst_off + tile_stride <= assembled.len()
                    && src_off + tile_stride <= region.rgba.len()
                {
                    assembled[dst_off..dst_off + tile_stride]
                        .copy_from_slice(&region.rgba[src_off..src_off + tile_stride]);
                }
            }
        }
        assembled
    } else if plan.is_full_canvas {
        render_full_canvas(session, recipe, params, job, full_width, full_height)?
    } else {
        let (src_x, src_y, src_w, src_h) =
            map_rect_to_source(job.canvas_size, full_width, full_height, plan.render_rect);
        let frame = session.render_viewport_source_slice(
            recipe,
            params,
            full_width,
            full_height,
            src_x,
            src_y,
            src_w,
            src_h,
            out_w,
            out_h,
            neutral,
            interactive,
            !neutral,
        )?;
        frame.rgba
    };
    Ok(pixels)
}

fn map_rect_to_source(
    canvas_size: pm_render_contract::RenderExtent,
    full_width: u32,
    full_height: u32,
    r: ViewportRect,
) -> (u32, u32, u32, u32) {
    let cw = canvas_size.width.max(1) as f64;
    let ch = canvas_size.height.max(1) as f64;
    let sx = full_width as f64 / cw;
    let sy = full_height as f64 / ch;
    let ox = ((r.x as f64 * sx).floor() as u32).min(full_width.saturating_sub(1));
    let oy = ((r.y as f64 * sy).floor() as u32).min(full_height.saturating_sub(1));
    let w = ((r.width as f64 * sx).ceil() as u32).clamp(1, full_width.saturating_sub(ox));
    let h = ((r.height as f64 * sy).ceil() as u32).clamp(1, full_height.saturating_sub(oy));
    (ox, oy, w, h)
}

fn render_full_canvas(
    session: &mut Session,
    recipe: &Recipe,
    params: &AdjustParams,
    job: &ViewportJob,
    full_width: u32,
    full_height: u32,
) -> Result<Vec<u8>> {
    let registry = session.materials.registry.clone();
    registry.execute_fragment(session, recipe, FullCanvasCommand {
        params, job, full: [full_width, full_height], key: None, hit: false, frame_id: None, frame: None,
    })
}

pub(super) fn execution_contract(
    session: &Session,
    job: &ViewportJob,
    plan: &ViewportExecutionPlan,
    out_w: u32,
    out_h: u32,
    retouch_active: bool,
) -> ExecutionContract {
    let viewport_backend = session
        .engine
        .as_ref()
        .map(|e| e.backend_identity().backend.clone())
        .unwrap_or_else(|| "unknown".into());
    let primary_uuid = Some(
        session
            .cache_hub
            .gpu_coordinator()
            .device_key()
            .canonical_uuid_or_key(),
    );
    let contract_digest = format!(
        "{:016x}",
        structured_hash::structured_hash(&(
            plan.render_rect,
            out_w,
            out_h,
            plan.needs_interior_tiling,
            viewport_backend.as_str(),
            primary_uuid.as_deref(),
        ))
        .unwrap_or(0)
    );
    ExecutionContract {
        contract_version: pm_render_contract::CONTRACT_VERSION,
        fidelity: job.fidelity,
        viewport_backend,
        primary_device_uuid: primary_uuid,
        disk_cache_eligible: job.fidelity.allows_persistent_disk_cache(),
        tiled_execution: plan.needs_interior_tiling,
        gpu_mip_pyramid_used: plan.use_mip_pyramid && !retouch_active,
        transient_cpu_stage_fallbacks: session
            .last_execution_contract
            .transient_cpu_stage_fallbacks,
        stage_providers: session.last_stage_records.clone(),
        contract_digest,
    }
}
