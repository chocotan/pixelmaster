//! Typed native export components and atomic file publication.
use crate::*;
use execution::{command_completed, command_identity, CommandStage, StageState, TypedRenderCommand};

pub(super) struct ExportHandler;
impl ExportHandler {
    pub(super) fn handle(session: &mut Session, recipe: &Recipe, options: ExportOptions) -> Result<ExportResult> {
        let _foreground = session.warmup.enter();
        let _export_vram = session.enter_export_vram_scope();
        let _lease = session.cancel.enter(None)?;
        recipe.validate()?;
        session.cancel.check()?;
        session.tools.ai_remove.unload_heavy_models();
        session.tools.local_ai_models.unload();
        if session.export_vram_plan().proactive_evict {
            let _ = session.evict_caches_for_low_vram_export(false);
        }
        let format = options.format.to_ascii_lowercase();
        if !["jpg", "jpeg", "png", "tiff", "tif", "exr"].contains(&format.as_str()) {
            bail!("unsupported export format: {format}");
        }
        if options.path.as_os_str().is_empty() { bail!("export path is empty"); }
        if options.overwrite {
            if let Some(source) = &session.doc.path {
                check_export_path(source, &options.path)?;
            }
        }
        let started = Instant::now();
        let (width, height) = session.doc.source_dimensions()?;
        let retouch_active = retouch::enabled_with_dir(
            &recipe.params,
            session.config.retouch_models_dir.as_deref(),
        );
        let needs_catalog = session.export_uses_analysis(recipe)
            || recipe.params.ai_denoise_amount > 0.
            || retouch_active;
        let _catalog = needs_catalog
            .then(ModelCatalogSnapshot::capture_runtime)
            .transpose()?
            .map(|c| c.enter());
        let context = RenderContext {
            kind: RenderKind::Export,
            requested_width: width,
            requested_height: height,
            interactive: false,
            neutral: false,
            retouch_active,
        };
        session.execute_render_request(recipe, context, ExportCommand {
            options: Some(options), format, started, params: None, frame: None, result: None,
        })
    }
}

struct ExportCommand {
    options: Option<ExportOptions>,
    format: String,
    started: Instant,
    params: Option<AdjustParams>,
    frame: Option<pm_engine::Frame>,
    result: Option<ExportResult>,
}
impl TypedRenderCommand for ExportCommand {
    type Output = ExportResult;
    fn is_completed(&self) -> bool {
        self.result.is_some()
    }
    fn execute(&mut self, stage: CommandStage, session: &mut Session, recipe: &Recipe) -> Result<StageState> {
        if self.result.is_some() { return Ok(command_identity()); }
        match stage {
            CommandStage::Prepare => {
                if self.format == "exr" { return Ok(command_identity()); }
                session.notify("export", "prepare", 0.05);
                let kelvin_ov = (recipe.params.kelvin > 0.0).then_some(recipe.params.kelvin);
                let tint_ov = kelvin_ov.map(|_| recipe.params.tint);
                session.set_dcp_profile_with_wb(
                    recipe.dcp_profile_path.as_deref(),
                    recipe.params.profile_amount,
                    kelvin_ov,
                    tint_ov,
                )?;
                self.params = Some(session.prepare_materialized_recipe(recipe, false)?);
            }
            CommandStage::Render => {
                #[cfg(feature = "local-retouch")]
                if session.sxb_candidate.is_some() {
                    anyhow::ensure!(self.format == "png", "SXB candidate requires a lossless PNG export");
                    let params = self.params.as_ref().context("SXB export parameters unavailable")?;
                    self.frame = Some(session.render_sxb_candidate(recipe, params)?);
                    session.cancel.check()?;
                    return Ok(command_completed("SxbCandidate"));
                }
                if self.format == "exr" {
                    self.result = Some(session.export_hdr(recipe, self.options.take().unwrap())?);
                    return Ok(command_completed("HDRExport"));
                }
                let params = self.params.as_ref().unwrap();
                #[cfg(feature = "wgpu-backend")]
                if uses_wgpu_backend(session) {
                    pm_ai::portrait_trace::event("export_route", || serde_json::json!({"path":"export_bounded"}));
                    let hp = masks::strip_halide_vertical_stretch_if_pose(session.doc.analysis.as_deref(), params);
                    let result = session.export_bounded(recipe, &hp, self.options.take().unwrap(), self.started);
                    // SDR tiles bypass the product renderer's cleanup. Publication may already be committed.
                    if let Some(engine) = &session.engine {
                        if let Err(error) = engine.trim_vram(false) {
                            eprintln!("[pm-sdk] post-export GPU trim failed: {error:#}");
                        }
                    }
                    self.result = Some(result?);
                    return Ok(command_completed("BoundedExport"));
                }
                pm_ai::portrait_trace::event("export_route", || serde_json::json!({"path":"Full"}));
                session.notify("export", "render", 0.3);
                self.frame = Some(if session.retouch_enabled(params) {
                    session.render_retouch_models(recipe, params, retouch::View::Full)?
                } else {
                    let native = session.retouch_native_params(params);
                    let hp = backend_params(session, &masks::strip_halide_vertical_stretch_if_pose(session.doc.analysis.as_deref(), &native));
                    run_with_renderer_retry(session, &hp, |engine| retouch::render_full_base(engine, &hp))?
                });
                session.cancel.check()?;
                session.notify("export", "finish", 0.8);
            }
            CommandStage::Overlays => {
                let f = self.frame.as_mut().unwrap();
                overlays::apply_frame_overlays_with_optical(&mut f.rgba, f.width, f.height, 0, 0, f.width, f.height,
                    f.width, f.height, session.doc.analysis.as_deref(), self.params.as_ref().unwrap(),
                    session.sync.active_optical_lut.clone(), Some((session, recipe)))?;
            }
            CommandStage::ManualTools => {
                let f = self.frame.as_mut().unwrap();
                session.tools.apply_full(&mut f.rgba, f.width, f.height, true);
            }
            CommandStage::Publish => {
                session.notify("export", "encode", 0.9);
                session.cancel.check()?;
                let f = self.frame.take().unwrap();
                let options = self.options.as_ref().unwrap();
                let bytes = if self.format == "jpg" || self.format == "jpeg" {
                    encode_jpeg_turbo(&f, options.quality.clamp(1, 100) as i32)?.0
                } else {
                    let image = image::RgbaImage::from_raw(f.width, f.height, f.rgba).context("export frame extent mismatch")?;
                    let mut cursor = std::io::Cursor::new(Vec::new());
                    image.write_to(&mut cursor, if self.format == "png" { image::ImageFormat::Png } else { image::ImageFormat::Tiff })?;
                    cursor.into_inner()
                };
                session.cancel.check()?;
                let operation = session.cancel.operation_stamp();
                let source_path = session.doc.path.clone();
                let out_path = export_file::write_with_policy(&options.path, &bytes, |temporary| {
                    session.verify_export_inputs(session.export_uses_analysis(recipe))?;
                    session.cancel.with_current_operation_commit(&operation, || {
                        export_file::persist_with_policy(
                            &options.path,
                            temporary,
                            source_path.as_deref(),
                            options.overwrite,
                        )
                    })
                })?;
                session.notify("export", "ready", 1.0);
                self.result = Some(ExportResult { out_path: out_path.display().to_string(), width: f.width, height: f.height,
                    ms: self.started.elapsed().as_secs_f64() * 1000.0, bytes_written: bytes.len() as u64, hdr_color_metadata: None });
            }
            _ => return Ok(command_identity()),
        }
        Ok(command_completed(stage.spec().id))
    }
    fn finish(self, _: &mut Session) -> Result<ExportResult> {
        let mut result = self.result.context("export command produced no result")?;
        result.ms = self.started.elapsed().as_secs_f64() * 1000.0;
        Ok(result)
    }
    fn outcome(r: &ExportResult) -> RenderOutcome {
        RenderOutcome { width: r.width, height: r.height, gpu_ms: 0.0, total_ms: r.ms }
    }
}
