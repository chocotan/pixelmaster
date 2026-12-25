//! Region commands share numerical components with viewport tiles and bounded exports.
use crate::*;
use execution::{command_completed, command_identity, CommandStage, StageState, TypedRenderCommand};

// Keep the canvas and origin rounding identical for direct display and RGBA reads.
pub(super) fn scaled_tile(full: [u32; 2], rect: [u32; 4], output: [u32; 2]) -> ([u32; 2], [u32; 4]) {
    let [x, y, w, h] = rect;
    let [ow, oh] = output;
    let axis = |length: u32, offset: u32, input: u32, out: u32| {
        let scale = out as f64 / input.max(1) as f64;
        let size = ((length as f64 * scale).round() as u32).clamp(out, length);
        let origin = ((offset as f64 * scale).round() as u32).min(size - out);
        (size, origin)
    };
    let (width, left) = axis(full[0], x, w, ow);
    let (height, top) = axis(full[1], y, h, oh);
    ([width, height], [left, top, ow, oh])
}

pub(super) struct RegionCommand {
    origin: [u32; 2],
    extent: [u32; 2],
    output: Option<[u32; 2]>,
    neutral: bool,
    interactive: bool,
    manual: bool,
    started: Instant,
    raster: Option<RegionRaster>,
    logical: [u32; 2],
}
impl RegionCommand {
    pub(super) fn new(origin: [u32; 2], extent: [u32; 2], output: Option<[u32; 2]>, neutral: bool,
        interactive: bool, manual: bool, started: Instant) -> Self {
        Self { origin, extent, output, neutral, interactive, manual, started, raster: None, logical: [0, 0] }
    }
}
impl TypedRenderCommand for RegionCommand {
    type Output = RegionFrame;
    fn execute(&mut self, stage: CommandStage, session: &mut Session, recipe: &Recipe) -> Result<StageState> {
        if stage == CommandStage::Prepare {
            let started = Instant::now();
            let params = session.prepare_materialized_recipe(recipe, self.neutral)?;
            session.diagnostics.timings.prepare_ms = started.elapsed().as_secs_f64() * 1000.0;
            let (fw, fh) = session.engine.as_ref().context("renderer unavailable")?.output_size(&backend_params(session,
                &retouch::native_params(&params, session.config.retouch_models_dir.as_deref())))?;
            let ox = self.origin[0].min(fw.saturating_sub(1));
            let oy = self.origin[1].min(fh.saturating_sub(1));
            let retouch = !self.neutral && retouch::enabled_with_dir(&params, session.config.retouch_models_dir.as_deref());
            let (cw, ch) = region_caps(retouch);
            let max_w = (fw - ox).min(cw);
            let max_h = (fh - oy).min(ch);
            let mut w = self.extent[0].clamp(1, max_w);
            let mut h = self.extent[1].clamp(1, max_h);
            if u64::from(w) * u64::from(h) > pm_render_contract::MAX_PREVIEW_PIXELS {
                let scale = (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / (w as f64 * h as f64)).sqrt();
                w = ((w as f64 * scale).floor() as u32).clamp(1, max_w);
                h = ((h as f64 * scale).floor() as u32).clamp(1, max_h);
            }
            ViewportJob::for_region(pm_render_contract::RenderExtent::unchecked(fw, fh),
                ViewportRect::new(ox, oy, w, h), pm_render_contract::RenderExtent::unchecked(w, h), 0, 0,
                if self.interactive { RenderFidelity::InteractiveApprox } else { RenderFidelity::ExactSettled }).validate_and_plan()?;
            self.raster = Some(RegionRaster::new(session, params, [fw, fh], [ox, oy, w, h],
                self.neutral, self.interactive, self.manual));
            return Ok(command_completed("RegionPlan"));
        }
        let raster = self.raster.as_mut().context("region not prepared")?;
        if stage == CommandStage::Publish {
            session.record_request_cache_timings();
            if session.diagnostics.timings.cache_status.is_empty() { session.diagnostics.timings.cache_status = "miss".into(); }
            let f = raster.frame.as_ref().unwrap();
            session.diagnostics.timings.output_width = Some(f.width);
            session.diagnostics.timings.output_height = Some(f.height);
            return Ok(command_completed("RegionOutput"));
        }
        let state = raster.execute(stage, session, recipe)?;
        if stage == CommandStage::Resample {
            let f = raster.frame.as_mut().unwrap();
            self.logical = [f.width, f.height];
            if let Some([requested_w, requested_h]) = self.output {
                let w = requested_w.clamp(1, f.width);
                let h = requested_h.clamp(1, f.height);
                if w < f.width || h < f.height {
                    let old = raster.frame.take().unwrap();
                    raster.frame = Some(retouch::fit_frame_to(old, w, h));
                    return Ok(command_completed("RegionOutputResample"));
                }
            }
        }
        Ok(state)
    }
    fn finish(self, session: &mut Session) -> Result<RegionFrame> {
        let raster = self.raster.context("region command produced no raster")?;
        let origin = [raster.rect[0], raster.rect[1]];
        let full = raster.full;
        let f = raster.finish(session)?;
        let mut timings = session.diagnostics.timings.clone();
        timings.total_native_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        Ok(RegionFrame { origin_x: origin[0], origin_y: origin[1], width: self.logical[0], height: self.logical[1],
            pixel_width: f.width, pixel_height: f.height, full_width: full[0], full_height: full[1],
            rgba: f.rgba, gpu_ms: timings.backend_wall_ms, timings })
    }
    fn outcome(f: &RegionFrame) -> RenderOutcome {
        RenderOutcome { width: f.width, height: f.height, gpu_ms: f.gpu_ms, total_ms: f.timings.total_native_ms }
    }
}

fn region_caps(retouch: bool) -> (u32, u32) {
    if retouch { (retouch::REGION_EDGE, retouch::REGION_EDGE) }
    else { (pm_render_contract::MAX_PREVIEW_WIDTH, pm_render_contract::MAX_PREVIEW_HEIGHT) }
}

struct RegionRaster {
    params: AdjustParams,
    full: [u32; 2],
    rect: [u32; 4],
    fetch: [u32; 4],
    sampled_repair: bool,
    neutral: bool,
    interactive: bool,
    manual: bool,
    retouch: bool,
    scaled: bool,
    frame: Option<pm_engine::Frame>,
}
impl RegionRaster {
    fn new(session: &Session, params: AdjustParams, full: [u32; 2], rect: [u32; 4], neutral: bool,
        interactive: bool, manual: bool) -> Self {
        Self::new_inner(session, params, full, rect, neutral, interactive, manual, false)
    }
    fn new_scaled(session: &Session, params: AdjustParams, full: [u32; 2], rect: [u32; 4], neutral: bool,
        interactive: bool, manual: bool) -> Self {
        Self::new_inner(session, params, full, rect, neutral, interactive, manual, true)
    }
    #[allow(clippy::too_many_arguments)]
    fn new_inner(session: &Session, params: AdjustParams, full: [u32; 2], rect: [u32; 4], neutral: bool,
        interactive: bool, manual: bool, scaled: bool) -> Self {
        let [_, _, w, h] = rect;
        let retouch = !neutral && retouch::enabled_with_dir(&params, session.config.retouch_models_dir.as_deref());
        let (cw, ch) = if scaled {
            (pm_render_contract::MAX_PREVIEW_WIDTH, pm_render_contract::MAX_PREVIEW_HEIGHT)
        } else {
            region_caps(retouch)
        };
        // A bounded output tile may span a larger source window; caps only limit extra padding.
        let (cw, ch) = (cw.max(w), ch.max(h));
        let (fetch, sampled_repair) = if !neutral && manual {
            session.tools.region_fetch(rect, full, [cw, ch])
        } else { (rect, false) };
        Self { params, full, rect, fetch, sampled_repair, neutral, interactive, manual, retouch, scaled, frame: None }
    }
}
#[cfg(feature = "wgpu-backend")]
struct RegionSource<'a> {
    session: &'a mut Session,
    recipe: &'a Recipe,
    params: &'a AdjustParams,
    full: [u32; 2],
    interactive: bool,
    scaled: bool,
}

#[cfg(feature = "wgpu-backend")]
impl pm_engine::backend::export_file::ExportRgbaRead for RegionSource<'_> {
    fn extent(&self) -> pm_render_contract::RenderExtent {
        pm_render_contract::RenderExtent::unchecked(self.full[0], self.full[1])
    }
    fn read(&mut self, [x, y]: [u32; 2], size: pm_render_contract::RenderExtent, pixels: &mut [u8]) -> Result<()> {
        let fragment = RegionRaster::new_inner(self.session, self.params.clone(), self.full,
            [x, y, size.width, size.height], false, self.interactive, false, self.scaled);
        let registry = self.session.materials.registry.clone();
        let frame = registry.execute_fragment(self.session, self.recipe, fragment)?;
        anyhow::ensure!((frame.width, frame.height) == (size.width, size.height) && frame.rgba.len() == pixels.len(),
            "repair source window differs from requested extent");
        pixels.copy_from_slice(&frame.rgba);
        Ok(())
    }
}

impl TypedRenderCommand for RegionRaster {
    type Output = pm_engine::Frame;
    fn execute(&mut self, stage: CommandStage, session: &mut Session, recipe: &Recipe) -> Result<StageState> {
        let [fx, fy, fw, fh] = self.fetch;
        match stage {
            CommandStage::Render => {
                let _work = session.admit_raster("region", self.fetch, self.interactive)?;
                self.frame = Some(if self.scaled && self.retouch {
                    session.render_retouch_scaled_region_with_mode(
                        recipe,
                        &self.params,
                        self.full,
                        [fx, fy, fw, fh],
                        self.interactive,
                    )?
                } else if self.retouch {
                    session.render_retouch_models_with_mode(recipe, &self.params,
                        retouch::View::Region { x: fx, y: fy, width: fw, height: fh }, self.interactive)?
                } else if self.scaled {
                    let native = retouch::native_params(&self.params, session.config.retouch_models_dir.as_deref());
                    let hp = backend_params(session, &masks::strip_halide_vertical_stretch_if_pose(session.doc.analysis.as_deref(), &native));
                    run_with_renderer_retry(session, &hp, |engine| {
                        engine.render_scaled_region_rgba(self.full[0], self.full[1], fx, fy, fw, fh, &hp)
                    })?
                } else {
                    let native = retouch::native_params(&self.params, session.config.retouch_models_dir.as_deref());
                    let hp = backend_params(session, &masks::strip_halide_vertical_stretch_if_pose(session.doc.analysis.as_deref(), &native));
                    run_with_renderer_retry(session, &hp, |engine| engine.render_region_rgba(fx, fy, fw, fh, &hp))?
                });
            }
            CommandStage::Overlays => {
                if self.neutral { return Ok(command_identity()); }
                let f = self.frame.as_mut().unwrap();
                overlays::apply_frame_overlays_with_optical(&mut f.rgba, f.width, f.height, fx, fy, fw, fh, self.full[0], self.full[1],
                    session.doc.analysis.as_deref(), &self.params, session.sync.active_optical_lut.clone(), Some((session, recipe)))?;
            }
            CommandStage::ManualTools => {
                if self.neutral || !self.manual { return Ok(command_identity()); }
                let f = self.frame.as_mut().unwrap();
                if self.sampled_repair {
                    #[cfg(not(feature = "wgpu-backend"))]
                    bail!("repair source exceeds the region limit and requires bounded WGPU sampling");
                    #[cfg(feature = "wgpu-backend")]
                    {
                        let host = session.sync.raw_owned.export_budget().host;
                        let repair = std::mem::take(&mut session.tools.repair);
                        let mut source = RegionSource { session, recipe, params: &self.params, full: self.full,
                            interactive: self.interactive, scaled: self.scaled };
                        let result = repair.apply_sampled_region(&mut source, &host, [fx, fy], f);
                        session.tools.repair = repair;
                        result?;
                    }
                } else if session.tools.repair.is_active() {
                    session.tools.repair.apply_region(&mut f.rgba, f.width, f.height, fx, fy, self.full[0], self.full[1]);
                }
                if session.tools.liquify.is_active() {
                    f.rgba = session.tools.liquify.warp_rgba_region(&f.rgba, f.width, f.height, fx, fy,
                        self.full[0], self.full[1], !self.interactive);
                }
            }
            CommandStage::Resample => {
                let [ox, oy, w, h] = self.rect;
                let f = self.frame.as_mut().unwrap();
                if self.rect == self.fetch || f.width < w || f.height < h { return Ok(command_identity()); }
                let rx = (ox - fx).min(f.width - w) as usize;
                let ry = (oy - fy).min(f.height - h) as usize;
                let mut cropped = vec![0; w as usize * h as usize * 4];
                for row in 0..h as usize {
                    let src = ((ry + row) * f.width as usize + rx) * 4;
                    let dst = row * w as usize * 4;
                    cropped[dst..dst + w as usize * 4].copy_from_slice(&f.rgba[src..src + w as usize * 4]);
                }
                f.rgba = cropped;
                f.width = w;
                f.height = h;
            }
            _ => return Ok(command_identity()),
        }
        Ok(command_completed(stage.spec().id))
    }
    fn finish(self, session: &mut Session) -> Result<pm_engine::Frame> {
        session.cancel.check()?;
        self.frame.context("region raster produced no pixels")
    }
    fn outcome(f: &pm_engine::Frame) -> RenderOutcome {
        RenderOutcome { width: f.width, height: f.height, gpu_ms: f.gpu_ms, total_ms: 0.0 }
    }
}

impl Session {
    pub(crate) fn render_region_with_mode_inner(&mut self, recipe: &Recipe, origin_x: u32, origin_y: u32,
        width: u32, height: u32, neutral: bool, interactive: bool, manual: bool) -> Result<RegionFrame> {
        let registry = self.materials.registry.clone();
        registry.execute_fragment(self, recipe, RegionCommand::new([origin_x, origin_y], [width, height], None,
            neutral, interactive, manual, Instant::now()))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_source_region_core(&mut self, recipe: &Recipe, params: &AdjustParams, full_width: u32,
        full_height: u32, ox: u32, oy: u32, w: u32, h: u32, neutral: bool, interactive: bool, manual: bool) -> Result<pm_engine::Frame> {
        let command = RegionRaster::new(self, params.clone(), [full_width, full_height], [ox, oy, w, h], neutral, interactive, manual);
        let registry = self.materials.registry.clone();
        registry.execute_fragment(self, recipe, command)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_viewport_source_slice(&mut self, recipe: &Recipe, params: &AdjustParams, full_width: u32,
        full_height: u32, src_x: u32, src_y: u32, src_w: u32, src_h: u32, out_w: u32, out_h: u32,
        neutral: bool, interactive: bool, manual: bool) -> Result<pm_engine::Frame> {
        let can_scaled = (out_w < src_w || out_h < src_h)
            && self.engine.as_ref().is_some_and(|e| e.supports_scaled_region())
            && pm_render_contract::RenderExtent::preview(out_w, out_h).is_ok();
        if can_scaled {
            let full = [full_width, full_height];
            let (scaled, tile) = scaled_tile(full, [src_x, src_y, src_w, src_h], [out_w, out_h]);
            if scaled != full {
                let command = RegionRaster::new_scaled(
                    self,
                    params.clone(),
                    scaled,
                    tile,
                    neutral,
                    interactive,
                    manual,
                );
                let registry = self.materials.registry.clone();
                return registry.execute_fragment(self, recipe, command);
            }
        }
        let mut frame = self.render_source_region_core(recipe, params, full_width, full_height, src_x, src_y, src_w, src_h,
            neutral, interactive, manual)?;
        if frame.width != out_w || frame.height != out_h {
            let started = Instant::now();
            frame = retouch::fit_frame_to(frame, out_w, out_h);
            self.diagnostics.detailed.cpu_resample_ms += started.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(frame)
    }
}
