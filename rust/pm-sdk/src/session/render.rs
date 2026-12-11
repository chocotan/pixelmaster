//! Public rendering facade. Every entry uses the same request boundary.
use crate::*;

mod dimensions;
mod preview;
mod region;
mod request;
mod timings;
mod viewport;

impl Session {
    pub fn render_viewport(&mut self, recipe: &Recipe, job: ViewportJob) -> Result<ViewportResult> {
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        let _lease = self.cancel.enter(None)?;
        let started = Instant::now();
        self.cache_hub.take_request_cache_timings();
        self.render_timings = RenderStageTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        self.detailed_timings = DetailedRenderTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        self.last_stage_records.clear();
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
        self.execute_render_request(
            recipe,
            context,
            viewport::ViewportCommand::new(job, retouch_active, started),
        )
    }

    pub fn render_preview(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
    ) -> Result<RenderedFrame> {
        self.render_preview_with_mode(recipe, options, false)
    }

    pub fn render_preview_with_mode(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
        interactive: bool,
    ) -> Result<RenderedFrame> {
        self.render_preview_with_flags(recipe, options, interactive, false)
    }

    /// Endpoint preparation can omit histogram work without changing preview defaults.
    pub fn render_preview_with_flags(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
        interactive: bool,
        skip_histogram: bool,
    ) -> Result<RenderedFrame> {
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        let _lease = self.cancel.enter(None)?;
        let started = Instant::now();
        self.cache_hub.take_request_cache_timings();
        self.render_timings = RenderStageTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        self.detailed_timings = DetailedRenderTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        self.last_stage_records.clear();
        let context = RenderContext {
            kind: RenderKind::Preview,
            requested_width: options.max_width,
            requested_height: options.max_height,
            interactive,
            neutral: options.neutral_compare,
            retouch_active: !options.neutral_compare
                && retouch::enabled_with_dir(
                    &recipe.params,
                    self.config.retouch_models_dir.as_deref(),
                ),
        };
        self.execute_render_request(
            recipe,
            context,
            preview::PreviewCommand::new(options, interactive, skip_histogram, started),
        )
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
        self.render_region_with_mode(recipe, origin_x, origin_y, width, height, neutral, false)
    }

    pub fn render_region_with_mode(
        &mut self,
        recipe: &Recipe,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral: bool,
        interactive: bool,
    ) -> Result<RegionFrame> {
        self.render_region_with_options(
            recipe,
            origin_x,
            origin_y,
            width,
            height,
            None,
            None,
            neutral,
            interactive,
        )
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
        self.render_timings = RenderStageTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        self.detailed_timings = DetailedRenderTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        self.last_stage_records.clear();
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
