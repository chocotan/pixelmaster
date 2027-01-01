//! Public rendering facade. Direct display attempts can fall back to a full viewport request.
use crate::*;
use runtime::work_admission::{self, Priority};

mod dimensions;
mod preview;
mod region;
mod request;
mod timings;
mod viewport;

#[cfg(feature = "wgpu-backend")]
use super::RecipeAnalysis;
#[cfg(feature = "wgpu-backend")]
use crate::runtime::display::{self, Attempt, Attempt::Declined, Reason, Route};

impl Session {
    // Raster fragments inherit their request's intent, including NativeExport and SDR tiles.
    fn admit_raster(&self, unit: &str, rect: [u32; 4], interactive: bool) -> Result<Option<work_admission::Permit>> {
        let export = self.materials.active_exchange.as_ref()
            .is_some_and(|e| e.request().context().kind == RenderKind::Export);
        let priority = if export { Priority::Export }
            else if interactive { Priority::Interactive }
            else { Priority::Settled };
        work_admission::raster(&self.cache_hub.gpu_coordinator(), unit, rect, priority, || self.cancel.check())
    }

    #[cfg(feature = "wgpu-backend")]
    pub fn display_warp(&self) -> Option<&crate::liquify::LiquifyState> {
        (self.tools.liquify.is_active() && !self.tools.repair.is_active()).then_some(&self.tools.liquify)
    }

    /// Grade the whole photo or a region in native, post-crop coordinates into a display texture.
    /// With pre_warp, the caller must apply display_warp on the same queue before sampling.
    /// A false result leaves the caller responsible for rendering the complete composited viewport.
    #[cfg(feature = "wgpu-backend")]
    pub fn try_render_display(
        &mut self,
        recipe: &Recipe,
        target: &wgpu::Texture,
        region: Option<ViewportRect>,
        pre_warp: bool,
        expected_canvas: pm_render_contract::RenderExtent,
    ) -> Result<bool> {
        self.try_render_display_with_fidelity(
            recipe,
            target,
            region,
            pre_warp,
            false,
            expected_canvas,
        )
    }

    #[cfg(feature = "wgpu-backend")]
    pub fn try_render_display_with_fidelity(
        &mut self,
        recipe: &Recipe,
        target: &wgpu::Texture,
        region: Option<ViewportRect>,
        pre_warp: bool,
        interactive: bool,
        expected_canvas: pm_render_contract::RenderExtent,
    ) -> Result<bool> {
        let entry = if pre_warp {
            "pre_warp"
        } else if region.is_some() {
            "region"
        } else {
            "overview"
        };
        display::observe(self.trace_id(), entry, target, interactive, || {
            self.submit_display(recipe, target, region, pre_warp, interactive, expected_canvas)
        })
    }

    #[cfg(feature = "wgpu-backend")]
    fn submit_display(
        &mut self,
        recipe: &Recipe,
        target: &wgpu::Texture,
        region: Option<ViewportRect>,
        pre_warp: bool,
        interactive: bool,
        expected_canvas: pm_render_contract::RenderExtent,
    ) -> Result<Attempt> {
        retouch::validate_feature_geometry(&recipe.params)?;
        let manual = self.tools.is_active()
            && !(pre_warp && region.is_none() && self.display_warp().is_some());
        if manual
            || recipe.params.hdr_enabled
            || recipe.params.ai_denoise_amount > 0.
            || recipe.params.portrait_blur.abs() > 0.001
            || recipe.params.long_legs.abs() > 0.001
        {
            return Ok(Declined(Reason::UnsupportedMode));
        }
        let retouch_on = retouch::enabled_with_dir(
            &recipe.params,
            self.config.retouch_models_dir.as_deref(),
        );
        let analysis = RecipeAnalysis::inspect(recipe);
        if analysis.overlays {
            return Ok(Declined(Reason::UnsupportedMode));
        }
        if !self.display_analysis_ready(&analysis, &recipe.params, retouch_on) {
            return Ok(Declined(Reason::AnalysisNotReady));
        }
        if retouch_on {
            if region.is_some() {
                return Ok(Declined(Reason::ZoomRequiresViewport));
            }
            let native = retouch::native_params(
                &recipe.params,
                self.config.retouch_models_dir.as_deref(),
            );
            let backend_p = backend_params(self, &native);
            let (width, height) = self
                .engine
                .as_deref()
                .context("display renderer unavailable")?
                .output_size(&backend_p)?;
            if (width, height) != (expected_canvas.width, expected_canvas.height) {
                return Ok(Declined(Reason::CanvasMismatch));
            }
            return self.try_render_beauty_l3_display(recipe, target, interactive);
        }
        let use_portrait_target = analysis.portrait_target();
        if use_portrait_target && self.doc.decoded.is_none() {
            return Ok(Declined(Reason::SourceNotReady));
        }
        let _trace = pm_ai::portrait_trace::enter(pm_ai::portrait_trace::start(self.doc.source_sha256));
        let gpu = self.cache_hub.gpu_coordinator();
        let _foreground = self.warmup.enter_with_gpu(gpu.clone());
        let _lease = self.cancel.enter(None)?;
        self.diagnostics.begin_render();
        let params = if self.doc.decoded.is_some() {
            self.prepare_materialized_recipe(recipe, false)?
        } else {
            self.prepare_recipe(recipe, false)?
        };
        let native = retouch::native_params(&params, self.config.retouch_models_dir.as_deref());
        let params = backend_params(self, &native);
        let engine = self.engine.as_deref().context("display renderer unavailable")?;
        // The viewport resolves the raster size once. Fitting that size again floors
        // one edge on many camera aspect ratios, invalidating the exact target.
        pm_render_contract::RenderExtent::preview(target.width(), target.height())?;
        let (width, height) = engine.output_size(&params)?;
        if (width, height) != (expected_canvas.width, expected_canvas.height) {
            return Ok(Declined(Reason::CanvasMismatch));
        }
        if target.width() > width || target.height() > height {
            return Ok(Declined(Reason::UnsupportedTarget));
        }
        let tile = if let Some(r) = region {
            if r.width < target.width() || r.height < target.height()
                || r.x.checked_add(r.width).is_none_or(|end| end > width)
                || r.y.checked_add(r.height).is_none_or(|end| end > height) {
                return Ok(Declined(Reason::InvalidRegion));
            }
            Some(region::scaled_tile([width, height], [r.x, r.y, r.width, r.height],
                [target.width(), target.height()]))
        } else { None };
        // Never park the window thread. The existing worker fallback can queue the same intent.
        let Some(_work) = work_admission::try_display(&gpu, target.width(), target.height(), || {
            self.cancel.check()
        })? else {
            return Ok(Declined(Reason::Busy));
        };
        let render_res = if use_portrait_target {
            engine.render_portrait_display(target, &params, tile)
        } else {
            engine.render_display(target, &params, tile)
        };
        Attempt::from_render(render_res, || {
            self.sync.base_preview_cache = None;
            self.sync.base_preview_artifact = None;
            if use_portrait_target {
                Route::Portrait
            } else {
                Route::Grade
            }
        })
    }

    /// Same-device display only. The texture and queue must be from the device passed
    /// to `for_display`; false requests a full viewport render on the worker instead.
    #[cfg(feature = "wgpu-backend")]
    pub fn try_render_zoom_display(
        &mut self,
        recipe: &Recipe,
        region: ViewportRect,
        expected_canvas: pm_render_contract::RenderExtent,
        target: &wgpu::Texture,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<bool> {
        display::observe(self.trace_id(), "zoom", target, false, || {
            self.submit_zoom_display(recipe, region, expected_canvas, target, device, queue)
        })
    }

    #[cfg(feature = "wgpu-backend")]
    fn submit_zoom_display(
        &mut self,
        recipe: &Recipe,
        region: ViewportRect,
        expected_canvas: pm_render_contract::RenderExtent,
        target: &wgpu::Texture,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Attempt> {
        let p = &recipe.params;
        retouch::validate_feature_geometry(p)?;
        if self.owns_renderer || self.tools.is_active() || p.hdr_enabled || p.ai_denoise_amount > 0.
            || self.sync.raw_owned.has_source()
        { return Ok(Declined(Reason::UnsupportedMode)); }
        let analysis = RecipeAnalysis::inspect(recipe);
        let retouch_on = retouch::enabled_with_dir(p, self.config.retouch_models_dir.as_deref());
        if analysis.overlays {
            return Ok(Declined(Reason::UnsupportedMode));
        }
        if !self.display_analysis_ready(&analysis, p, retouch_on) {
            return Ok(Declined(Reason::AnalysisNotReady));
        }
        let (w, h) = (target.width(), target.height());
        pm_render_contract::RenderExtent::preview(w, h)?;
        if region.width < w || region.height < h || target.format() != wgpu::TextureFormat::Rgba8Unorm
            || target.dimension() != wgpu::TextureDimension::D2 || target.depth_or_array_layers() != 1
            || target.sample_count() != 1 || target.mip_level_count() != 1
            || !target.usage().contains(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING)
        { return Ok(Declined(Reason::UnsupportedTarget)); }
        let gpu = self.cache_hub.gpu_coordinator();
        let _foreground = self.warmup.enter_with_gpu(gpu.clone());
        let _lease = self.cancel.enter(None)?;
        // A pure view transform consumes an existing exact material, never starts
        // portrait analysis or rebuilds the recipe graph on the window thread.
        let params = if retouch_on {
            let Some(params) = self.sync.last_params else { return Ok(Declined(Reason::MaterialNotReady)) };
            let Some(path) = self.doc.path.as_deref() else { return Ok(Declined(Reason::SourceNotReady)) };
            if Some(source_stamp(path)?) != self.doc.source_stamp
                || self.sync.last_global_curves.as_ref() != Some(&recipe.curves)
                || self.sync.last_local_curves != recipe.local_curves
                || self.sync.last_local_pro_grading_sig
                    != crate::structured_hash::structured_hash(&recipe.local_pro_grading).ok()
                || !self.sync.active_luts.matches(recipe)
                || !retouch::enabled_with_dir(&params, self.config.retouch_models_dir.as_deref())
            { return Ok(Declined(Reason::MaterialMismatch)); }
            // project_zoom_display also checks the exact recipe, analysis, model
            // stamps, masks, source and current stage generations before use.
            params
        } else {
            self.prepare_recipe(recipe, false)?
        };
        let hp = backend_params(self, &retouch::native_params(&params, self.config.retouch_models_dir.as_deref()));
        let (width, height) = self.engine.as_ref().context("display renderer unavailable")?.output_size(&hp)?;
        if (width, height) != (expected_canvas.width, expected_canvas.height) {
            return Ok(Declined(Reason::CanvasMismatch));
        }
        if region.x.checked_add(region.width).is_none_or(|v| v > width)
            || region.y.checked_add(region.height).is_none_or(|v| v > height)
        { return Ok(Declined(Reason::InvalidRegion)); }
        let full = [width, height];
        let tile = region::scaled_tile(full, [region.x, region.y, region.width, region.height], [w, h]);
        let Some(_work) = work_admission::try_display(&gpu, w, h, || self.cancel.check())? else {
            return Ok(Declined(Reason::Busy));
        };
        self.project_zoom_display(recipe, &params, full, tile, target, device, queue)
    }

    /// Only a versioned, settled full-canvas request can publish a display pyramid.
    pub fn render_viewport(
        &mut self,
        recipe: &Recipe,
        job: ViewportJob,
        target_epoch: Option<u64>,
    ) -> Result<ViewportResult> {
        let _perf_scope = pm_ai::perf_trace::enter(self.trace_id());
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        let _lease = self.cancel.enter(None)?;
        let started = Instant::now();
        self.cache_hub.take_request_cache_timings();
        self.diagnostics.begin_render();
        let neutral = job.neutral_compare;
        let interactive = job.fidelity.is_interactive();
        let retouch_active = !neutral
            && retouch::enabled_with_dir(&recipe.params, self.config.retouch_models_dir.as_deref());
        let full_canvas = job.render_rect
            == ViewportRect::new(0, 0, job.canvas_size.width, job.canvas_size.height);
        let kind = if job.fidelity == RenderFidelity::NativeExport {
            RenderKind::Export
        } else if full_canvas {
            RenderKind::Preview
        } else {
            RenderKind::Region
        };
        let context = RenderContext {
            kind,
            requested_width: job.output_extent.width,
            requested_height: job.output_extent.height,
            interactive,
            neutral,
            retouch_active,
        };
        let out = self.execute_render_request(
            recipe,
            context,
            viewport::ViewportCommand::new(job, target_epoch, retouch_active, started),
        );
        if pm_ai::perf_trace::enabled() {
            let total_ms = started.elapsed().as_secs_f64() * 1000.0;
            let gpu_ms = self.diagnostics.timings.backend_wall_ms;
            pm_ai::perf_trace::emit(
                "sdk_render",
                &format!(
                    "kind=Viewport ok={} total_ms={total_ms:.2} gpu_ms={gpu_ms:.2} retouch_active={retouch_active} interactive={interactive} cache_status={}",
                    out.is_ok(),
                    self.diagnostics.timings.cache_status,
                ),
            );
        }
        out
    }

    pub fn render_preview(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
    ) -> Result<RenderedFrame> {
        self.render_preview_with_flags(recipe, options, false, false)
    }

    /// Endpoint preparation can omit histogram work without changing preview defaults.
    pub fn render_preview_with_flags(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
        interactive: bool,
        skip_histogram: bool,
    ) -> Result<RenderedFrame> {
        self.render_preview_request(recipe, options, interactive, skip_histogram, None)
    }

    pub(in crate::session) fn render_delivery_preview(
        &mut self,
        recipe: &Recipe,
        target: pm_render_contract::RenderExtent,
    ) -> Result<RenderedFrame> {
        let edge = target.width.max(target.height);
        let options = PreviewOptions { max_width: edge, max_height: edge, neutral_compare: false };
        self.render_preview_request(recipe, options, false, false, Some(target))
    }

    fn render_preview_request(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
        interactive: bool,
        skip_histogram: bool,
        target: Option<pm_render_contract::RenderExtent>,
    ) -> Result<RenderedFrame> {
        let _perf_scope = pm_ai::perf_trace::enter(self.trace_id());
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        let _lease = self.cancel.enter(None)?;
        let started = Instant::now();
        self.cache_hub.take_request_cache_timings();
        self.diagnostics.begin_render();
        let context = RenderContext {
            kind: RenderKind::Preview,
            requested_width: target.map_or(options.max_width, |t| t.width),
            requested_height: target.map_or(options.max_height, |t| t.height),
            interactive,
            neutral: options.neutral_compare,
            retouch_active: !options.neutral_compare
                && retouch::enabled_with_dir(
                    &recipe.params,
                    self.config.retouch_models_dir.as_deref(),
                ),
        };
        let retouch_active = context.retouch_active;
        let mut command = preview::PreviewCommand::new(options, interactive, skip_histogram, started);
        command.output_extent = target;
        let out = self.execute_render_request(recipe, context, command);
        if pm_ai::perf_trace::enabled() {
            let total_ms = started.elapsed().as_secs_f64() * 1000.0;
            let gpu_ms = out.as_ref().map_or(0.0, |r| r.gpu_ms);
            pm_ai::perf_trace::emit(
                "sdk_render",
                &format!(
                    "kind=Preview ok={} total_ms={total_ms:.2} gpu_ms={gpu_ms:.2} retouch_active={retouch_active} interactive={interactive} cache_status={}",
                    out.is_ok(),
                    self.diagnostics.timings.cache_status,
                ),
            );
        }
        out
    }

    pub fn render_region(
        &mut self,
        recipe: &Recipe,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral: bool,
    ) -> Result<RegionFrame> {
        self.render_region_with_options(recipe, origin_x, origin_y, width, height, None, None, neutral, false)
    }

    pub fn render_region_with_options(
        &mut self,
        recipe: &Recipe,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        output_width: Option<u32>,
        output_height: Option<u32>,
        neutral: bool,
        interactive: bool,
    ) -> Result<RegionFrame> {
        let _foreground = self.warmup.enter();
        let _lease = self.cancel.enter(None)?;
        let started = Instant::now();
        self.cache_hub.take_request_cache_timings();
        self.diagnostics.begin_render();
        let context = RenderContext {
            kind: RenderKind::Region,
            requested_width: width,
            requested_height: height,
            interactive,
            neutral,
            retouch_active: !neutral
                && retouch::enabled_with_dir(
                    &recipe.params,
                    self.config.retouch_models_dir.as_deref(),
                ),
        };
        self.execute_render_request(
            recipe,
            context,
            region::RegionCommand::new(
                [origin_x, origin_y], [width, height], output_width.zip(output_height).map(|(w, h)| [w, h]),
                neutral, interactive, true, started,
            ),
        )
    }
}

#[cfg(all(test, feature = "wgpu-backend"))]
mod tests {
    use super::*;
    use std::task::{Context, Poll, Wake, Waker};

    struct NoopWake;
    impl Wake for NoopWake {
        fn wake(self: Arc<Self>) {}
    }

    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        let waker = Waker::from(Arc::new(NoopWake));
        let mut cx = Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        loop {
            match future.as_mut().poll(&mut cx) {
                Poll::Ready(out) => return out,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    #[test]
    fn direct_display_rejects_mismatched_expected_canvas_extent() -> Result<()> {
        let instance = wgpu::Instance::default();
        let Some(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        }) else {
            return Ok(());
        };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))?;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("expected-canvas-test"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let (mut sdk, _, _) = crate::backend_tests::session(0, false);
        sdk.owns_renderer = false;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("source.png");
        image::RgbaImage::from_pixel(1, 1, image::Rgba([120, 110, 100, 255])).save(&path)?;
        sdk.open(path)?;

        let recipe = Recipe::default();
        // Backend output_size is (1, 1); passing a mismatched proxy-sized expected_canvas must
        // bail out cleanly with Ok(false) before touching render_display.
        let mismatched = pm_render_contract::RenderExtent::source(1067, 1600)?;
        assert!(!sdk.try_render_display_with_fidelity(
            &recipe,
            &texture,
            None,
            false,
            false,
            mismatched,
        )?);
        assert!(!sdk.try_render_zoom_display(
            &recipe,
            ViewportRect::new(0, 0, 1, 1),
            mismatched,
            &texture,
            &device,
            &queue,
        )?);
        Ok(())
    }
}
