//! Typed native export components and atomic file publication.
use crate::*;
use execution::{command_completed, command_identity, CommandStage, StageState, TypedRenderCommand};

pub(super) struct ExportHandler;
impl ExportHandler {
    pub(super) fn handle_with_delivery(
        session: &mut Session,
        recipe: &Recipe,
        options: ExportOptions,
        delivery: ExportDeliveryOptions,
    ) -> Result<ExportResult> {
        let format = options.format.to_ascii_lowercase();
        let needs_custom_encode = format == "jxl"
            || delivery.color_space != pm_engine::ExportColorSpace::Srgb
            || (matches!(format.as_str(), "jpg" | "jpeg") && delivery.max_file_size_kb.is_some())
            || delivery.has_frame_overlay();
        if delivery.max_long_edge.is_none_or(|v| v == 0) && !needs_custom_encode {
            return Self::handle(session, recipe, options);
        }
        if format == "exr" {
            return Self::handle(session, recipe, options);
        }
        if !["jpg", "jpeg", "png", "tiff", "tif", "jxl"].contains(&format.as_str()) {
            bail!("unsupported export format: {format}");
        }
        if options.path.as_os_str().is_empty() {
            bail!("export path is empty");
        }
        if options.overwrite {
            if let Some(source) = &session.doc.path {
                check_export_path(source, &options.path)?;
            }
        }
        recipe.validate()?;
        let started = Instant::now();
        let (full_w, full_h) = {
            let params = session.prepare_materialized_recipe_for_export(recipe, false)?;
            let native = retouch::native_params(&params, session.config.retouch_models_dir.as_deref());
            let hp = backend_params(
                session,
                &masks::strip_halide_vertical_stretch_if_pose(
                    session.doc.analysis.as_deref(),
                    &native,
                ),
            );
            session
                .engine
                .as_deref()
                .context("renderer unavailable")?
                .output_size(&hp)?
        };
        let (tw, th) = if let Some(target_long) = delivery.max_long_edge.filter(|&v| v > 0 && full_w.max(full_h) > v) {
            if full_w >= full_h {
                let h = ((u64::from(full_h) * u64::from(target_long) + u64::from(full_w) / 2)
                    / u64::from(full_w))
                .max(1) as u32;
                (target_long, h)
            } else {
                let w = ((u64::from(full_w) * u64::from(target_long) + u64::from(full_h) / 2)
                    / u64::from(full_h))
                .max(1) as u32;
                (w, target_long)
            }
        } else {
            (full_w, full_h)
        };

        let mut frame = if (tw, th) != (full_w, full_h)
            && pm_render_contract::RenderExtent::preview(tw, th).is_ok()
        {
            let rendered = session.render_preview(
                recipe,
                PreviewOptions {
                    max_width: tw,
                    max_height: th,
                    neutral_compare: false,
                },
            )?;
            pm_engine::Frame {
                width: rendered.width,
                height: rendered.height,
                rgba: rendered.rgba,
                gpu_ms: rendered.gpu_ms,
                mip: 0,
            }
        } else {
            let parent = options
                .path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent)?;
            let tmp_png = tempfile::Builder::new()
                .prefix(".pm-export-resize-")
                .suffix(".png")
                .tempfile_in(parent)?;
            let tmp_path = tmp_png.path().to_path_buf();
            drop(tmp_png);
            struct RemoveOnDrop(PathBuf);
            impl Drop for RemoveOnDrop {
                fn drop(&mut self) {
                    let _ = fs::remove_file(&self.0);
                }
            }
            let _cleanup = RemoveOnDrop(tmp_path.clone());
            Self::handle(
                session,
                recipe,
                ExportOptions {
                    path: tmp_path.clone(),
                    format: "png".into(),
                    quality: 100,
                    overwrite: true,
                    include_metadata: false,
                    strip_gps: true,
                },
            )?;
            let img = image::open(&tmp_path)?.into_rgba8();
            if (tw, th) != (full_w, full_h) {
                let resized = image::imageops::resize(
                    &img,
                    tw,
                    th,
                    image::imageops::FilterType::Lanczos3,
                );
                pm_engine::Frame {
                    width: resized.width(),
                    height: resized.height(),
                    rgba: resized.into_raw(),
                    gpu_ms: 0.0,
                    mip: 0,
                }
            } else {
                pm_engine::Frame {
                    width: img.width(),
                    height: img.height(),
                    rgba: img.into_raw(),
                    gpu_ms: 0.0,
                    mip: 0,
                }
            }
        };

        if (frame.width, frame.height) != (tw, th) {
            let img = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
                .context("resized export frame extent mismatch")?;
            let resized = image::imageops::resize(
                &img,
                tw,
                th,
                image::imageops::FilterType::Lanczos3,
            );
            frame.width = resized.width();
            frame.height = resized.height();
            frame.rgba = resized.into_raw();
        }
        super::overlay::apply_border_and_watermark(&mut frame, &delivery)?;
        let (final_w, final_h) = (frame.width, frame.height);

        let _lease = session.cancel.enter(None)?;
        session.notify("export", "encode", 0.9);
        session.cancel.check()?;
        let source_exif = if options.include_metadata {
            let exif_opts = pm_engine::ExifExportOptions {
                strip_gps: options.strip_gps,
            };
            session
                .doc
                .path
                .as_deref()
                .and_then(|p| pm_engine::read_source_exif_tiff_bytes_with_options(p, exif_opts))
                .or_else(|| {
                    session
                        .doc
                        .decoded
                        .as_ref()
                        .and_then(|d| pm_engine::build_exif_tiff_from_info(&d.exif))
                })
        } else {
            None
        };
        let mut bytes = if format == "jpg" || format == "jpeg" {
            pm_engine::encode_jpeg_with_options(
                &frame,
                options.quality.clamp(1, 100) as u8,
                delivery.color_space,
                delivery.max_file_size_kb,
            )?
            .0
        } else if format == "png" {
            pm_engine::encode_png_with_metadata(
                &frame,
                delivery.color_space,
                source_exif.as_deref(),
            )?
        } else if format == "jxl" {
            pm_engine::encode_jxl(&frame, delivery.color_space)?
        } else {
            pm_engine::encode_tiff_with_metadata(
                &frame,
                delivery.color_space,
                source_exif.as_deref(),
            )?
        };
        if (format == "jpg" || format == "jpeg") && bytes.starts_with(&[0xFF, 0xD8]) {
            if let Some(exif_tiff) = source_exif.as_deref() {
                if let Some(seg_len) = (exif_tiff.len() + 8).try_into().ok().map(|v: u16| v) {
                    let mut out = Vec::with_capacity(bytes.len() + exif_tiff.len() + 10);
                    out.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE1]);
                    out.extend_from_slice(&seg_len.to_be_bytes());
                    out.extend_from_slice(b"Exif\0\0");
                    out.extend_from_slice(exif_tiff);
                    out.extend_from_slice(&bytes[2..]);
                    bytes = out;
                }
            }
        }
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
        Ok(ExportResult {
            out_path: out_path.display().to_string(),
            width: final_w,
            height: final_h,
            ms: started.elapsed().as_secs_f64() * 1000.0,
            bytes_written: bytes.len() as u64,
            hdr_color_metadata: None,
        })
    }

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
                self.params = Some(session.prepare_materialized_recipe_for_export(recipe, false)?);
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
