use super::*;

fn project_liquify_freeze_mask(
    analysis: &pm_ai::analyzer::PhotoAnalysis, params: &AdjustParams, liquify: &liquify::LiquifyState,
    mask: &[u8], mw: u32, mh: u32,
) -> Result<(u32, u32, Vec<u8>)> {
    anyhow::ensure!(mw > 0 && mh > 0 && mask.len() == mw as usize * mh as usize, "invalid liquify analysis mask");
    let mapper = masks::OutputToSourceMapper::new(analysis, params)?;
    let max_edge = analysis.source_width.max(analysis.source_height).min(512).max(1);
    let (width, height) = mapper.output_fit(max_edge, max_edge);
    let mut projected = vec![0; width as usize * height as usize];
    for y in 0..height {
        for x in 0..width {
            let (u, v) = liquify.map_output_norm((x as f32 + 0.5) / width as f32, (y as f32 + 0.5) / height as f32);
            let (su, sv) = mapper.map_output_norm(u, v);
            if !(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv) { continue; }
            let fx = (su * mw as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
            let fy = (sv * mh as f32 - 0.5).clamp(0.0, (mh - 1) as f32);
            let (x0, y0) = (fx.floor() as u32, fy.floor() as u32);
            let (x1, y1) = ((x0 + 1).min(mw - 1), (y0 + 1).min(mh - 1));
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let read = |x, y| mask[(y * mw + x) as usize] as f32;
            let top = read(x0, y0) * (1.0 - tx) + read(x1, y0) * tx;
            let bot = read(x0, y1) * (1.0 - tx) + read(x1, y1) * tx;
            projected[(y * width + x) as usize] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok((width, height, projected))
}

#[cfg(test)]
#[path = "tools_tests.rs"]
mod liquify_contract_tests;

#[cfg(test)]
mod overlay_request_tests {
    use super::*;

    #[test]
    fn explicit_overlay_ignores_last_params_and_checks_source() {
        let mut session = Session::new(SdkConfig::default()).unwrap();
        let mut bank = vec![0; 8 * 12 * 4 * 17];
        for y in 3..10 {
            for x in 4..8 {
                bank[(y * 8 + x) * 4 * 17] = 255;
            }
        }
        let analysis = pm_ai::analyzer::PhotoAnalysis {
            source_width: 64, source_height: 96, proxy_width: 8, proxy_height: 12,
            context: pm_ai::AIContext::default(), local_tone_bank: Some(bank),
            face_mask_rgba: None, slot_faces: [-1; 4], person_count: 1,
            person_previews: [None, None, None, None], retouch_patches: Vec::new(),
            face_flows: Vec::new(), face_smooth_flows: Vec::new(), body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        };
        session.doc.path = Some(PathBuf::from("source.jpg"));
        session.doc.analysis = Some(Arc::new(analysis));
        let mut requested = AdjustParams::default();
        requested.crop.rect.x = 0.5;
        requested.crop.rect.width = 0.5;
        session.sync.last_params = Some(AdjustParams::default());
        let frame = session.local_overlay_for_params(0, 0, &requested, Some(Path::new("source.jpg")))
            .unwrap().unwrap();
        let legacy = session.local_overlay(0, 0).unwrap().unwrap();
        assert_ne!((frame.width, frame.height, &frame.rgba), (legacy.width, legacy.height, &legacy.rgba));
        session.sync.last_params = Some(AdjustParams { distortion: 50.0, ..AdjustParams::default() });
        let repeated = session.local_overlay_for_params(0, 0, &requested, Some(Path::new("source.jpg")))
            .unwrap().unwrap();
        assert_eq!((frame.width, frame.height, frame.rgba), (repeated.width, repeated.height, repeated.rgba));
        assert!(session.local_overlay_for_params(0, 0, &requested, Some(Path::new("other.jpg"))).is_err());
        assert!(session.local_overlay_for_params(6, 0, &requested, None).is_err());
    }
}

impl Session {
    pub fn local_overlay(&self, mask: u32, semantic: u32) -> Result<Option<OverlayFrame>> {
        self.local_overlay_impl(mask, semantic, self.sync.last_params.as_ref(), None)
    }

    /// Explicit requests never borrow the renderer's mutable last-params snapshot.
    pub fn local_overlay_for_params(
        &self, mask: u32, semantic: u32, params: &AdjustParams, source_path: Option<&Path>,
    ) -> Result<Option<OverlayFrame>> {
        self.local_overlay_impl(mask, semantic, Some(params), source_path)
    }

    fn local_overlay_impl(
        &self, mask: u32, semantic: u32, params: Option<&AdjustParams>, source_path: Option<&Path>,
    ) -> Result<Option<OverlayFrame>> {
        let _lease = self.cancel.enter(None)?;
        if mask >= 6 || semantic >= 17 {
            bail!("local mask or semantic index out of range");
        }
        if let Some(expected) = source_path {
            let loaded = self.doc.path.as_deref();
            if loaded != Some(expected) {
                let loaded_canon = loaded.and_then(|p| std::fs::canonicalize(p).ok());
                let req_canon = std::fs::canonicalize(expected).ok();
                if loaded_canon.is_none() || loaded_canon != req_canon {
                    bail!("local overlay source no longer matches the request");
                }
            }
        }
        let Some(analysis) = self.doc.analysis.as_ref() else { return Ok(None); };
        let fallback = (params.is_none() && self.tools.liquify.is_active()).then(AdjustParams::default);
        let overlay = if let Some(params) = params.or(fallback.as_ref()) {
            masks::build_local_overlay_rgba_with_liquify(
                analysis, params, mask as u8, semantic as u8,
                Some(&self.tools.liquify),
            )?
        } else {
            masks::build_local_overlay_rgba(analysis, mask as u8, semantic as u8)
        };
        Ok(overlay.map(|(width, height, rgba)| OverlayFrame { width, height, rgba }))
    }
    pub fn apply_custom_masks(&self, document_json: &str, crop_json: Option<&str>) -> Result<bool> {
        let _lease = self.cancel.enter(None)?;
        let doc: pm_render_contract::CustomMaskDocument = serde_json::from_str(document_json)?;
        doc.validate()?;
        let crop: Option<CropSettings> = crop_json
            .filter(|s| !s.trim().is_empty())
            .map(serde_json::from_str)
            .transpose()?;
        let needs_analysis = doc.requires_semantics();
        let next_mask_digest = if doc
            .slots
            .iter()
            .all(|s| s.components.is_empty() && !s.invert)
        {
            [0u8; 32]
        } else {
            let encoded = serde_json::to_vec(&(&doc, &crop))?;
            pm_cache::sha256_bytes(&encoded)
        };
        self.engine
            .as_ref()
            .context("no photo loaded")?
            .set_custom_mask_document_for_crop(doc, None, crop)?;
        self.doc.custom_masks_need_analysis.store(needs_analysis, Ordering::Release);
        *self
            .doc
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = next_mask_digest;
        self.retouch_revision.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }
    pub(crate) fn render_base_preview_frame(
        &mut self,
        recipe: &Recipe,
        params: &pm_engine::AdjustParams,
        options: PreviewOptions,
        out_w: u32,
        out_h: u32,
        full: bool,
        interactive: bool,
    ) -> Result<pm_engine::Frame> {
        let (max_width, max_height) = (options.max_width, options.max_height);
        let (target_w, target_h) = retouch::preview_dimensions(out_w, out_h, options);
        if !options.neutral_compare
            && retouch::enabled_with_dir(params, self.config.retouch_models_dir.as_deref())
        {
            let view = if max_width == 0 && max_height == 0 {
                retouch::View::Full
            } else {
                retouch::View::Preview
            };
            let target_hint = Some((target_w, target_h));
            let rendered = self.render_retouch_models_for_target(
                recipe,
                params,
                view,
                interactive,
                target_hint,
            )?;
            if full {
                Ok(rendered)
            } else {
                Ok(retouch::fit_frame_to(rendered, target_w, target_h))
            }
        } else {
            let native_p = retouch::native_params(params, self.config.retouch_models_dir.as_deref());
            let hp = backend_params(self, &crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &native_p,
            ));
            run_with_renderer_retry(self, &hp, |engine| {
                if full {
                    if out_w > pm_render_contract::MAX_PREVIEW_WIDTH
                        || out_h > pm_render_contract::MAX_PREVIEW_HEIGHT
                        || u64::from(out_w) * u64::from(out_h)
                            > pm_render_contract::MAX_PREVIEW_PIXELS
                    {
                        engine.export_rgba(&hp)
                    } else {
                        engine.render_preview_rgba(out_w, out_h, &hp)
                    }
                } else {
                    engine.render_preview_rgba(target_w, target_h, &hp)
                }
            })
        }
    }
    pub fn apply_remove_operation(&mut self, json: &str) -> Result<u64> {
        let _lease = self.cancel.enter(None)?;
        if let Ok(op) = serde_json::from_str::<pm_render_contract::RemoveOperation>(json) {
            let revision = self
                .engine
                .as_ref()
                .context("no photo loaded")?
                .apply_remove_operation(&op)?;
            let mut fold = [0u8; 64];
            fold[..32].copy_from_slice(&self.doc.remove_ops_digest);
            fold[32..].copy_from_slice(&pm_cache::sha256_bytes(json.as_bytes()));
            self.doc.remove_ops_digest = pm_cache::sha256_bytes(&fold);
            self.retouch_revision.fetch_add(1, Ordering::AcqRel);
            self.sync.base_preview_cache = None;
            self.invalidate_global_histogram();
            return Ok(revision);
        }
        // Friendly fallback for `{ kind: "spotHeal", source: [nx, ny], radius }` or `RepairStroke`
        let val: serde_json::Value = serde_json::from_str(json)?;
        let stroke = if let Ok(s) = serde_json::from_value::<repair::RepairStroke>(val.clone()) {
            s
        } else {
            let src = val
                .get("source")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() >= 2)
                .context("invalid remove operation JSON")?;
            let nx = src[0].as_f64().context("invalid x")? as f32;
            let ny = src[1].as_f64().context("invalid y")? as f32;
            let radius = val.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.025) as f32;
            repair::RepairStroke {
                mode: repair::RepairMode::Spot,
                blend_mode: repair::CloneBlendMode::Normal,
                points: vec![[nx, ny]],
                radius,
                feather: 0.35,
                opacity: 0.95,
                source_offset: None,
            }
        };
        let ref_buf = self.cropped_reference_rgba(1536, None)?;
        let ref_slice = ref_buf.as_ref().map(|(b, w, h)| (b.as_slice(), *w, *h));
        if self.tools.repair.push_stroke(stroke, ref_slice) {
            self.invalidate_global_histogram();
        }
        Ok(self.tools.repair.revision())
    }

    fn active_crop(&self, crop_override: Option<pm_engine::crop::CropSettings>) -> pm_engine::crop::CropSettings {
        crop_override
            .or(self.doc.last_crop)
            .or_else(|| self.latest_recipe.as_ref().map(|r| r.params.crop))
            .unwrap_or_default()
    }

    fn cropped_source_dimensions(
        &self,
        crop_override: Option<pm_engine::crop::CropSettings>,
    ) -> Result<(u32, u32)> {
        let (src_w, src_h) = self.doc.source_dimensions()?;
        let crop = self.active_crop(crop_override);
        if crop == pm_engine::crop::CropSettings::default() {
            return Ok((src_w, src_h));
        }
        Ok(crop
            .frame(pm_engine::crop::SourceSize {
                width: src_w,
                height: src_h,
            })
            .map(|f| f.native_size())
            .unwrap_or((src_w, src_h)))
    }

    fn cropped_reference_rgba(
        &mut self,
        max_edge: u32,
        crop_override: Option<pm_engine::crop::CropSettings>,
    ) -> Result<Option<(Vec<u8>, u32, u32)>> {
        if crop_override.is_none() || crop_override == self.doc.last_crop {
            if let Some((_, w, h, buf)) = &self.sync.base_preview_cache {
                return Ok(Some((buf.clone(), *w, *h)));
            }
        }
        let crop = self.active_crop(crop_override);
        let (cw, ch) = self.cropped_source_dimensions(Some(crop))?;
        let scale = (max_edge.max(16) as f64 / cw.max(ch).max(1) as f64).min(1.0);
        let pw = ((cw as f64 * scale).round() as u32).max(16);
        let ph = ((ch as f64 * scale).round() as u32).max(16);
        if self.engine.is_some() && self.doc.decoded.is_some() {
            let mut recipe = self
                .latest_recipe
                .as_deref()
                .cloned()
                .unwrap_or_default();
            recipe.params.crop = crop;
            if let Ok(params) = self.prepare_materialized_recipe(&recipe, false) {
                let native_p = retouch::native_params(&params, self.config.retouch_models_dir.as_deref());
                let hp = backend_params(
                    self,
                    &crate::masks::strip_halide_vertical_stretch_if_pose(
                        self.doc.analysis.as_deref(),
                        &native_p,
                    ),
                );
                if let Ok(frame) = run_with_renderer_retry(self, &hp, |engine| {
                    engine.render_preview_rgba(pw, ph, &hp)
                }) {
                    return Ok(Some((frame.rgba, frame.width, frame.height)));
                }
            }
        }
        let Some(decoded) = self.doc.decoded.as_ref() else {
            return Ok(None);
        };
        let rgb = pm_ai::f16_to_rgb8(decoded.width, decoded.height, &decoded.pixels_f16);
        let (sw, sh) = rgb.dimensions();
        if crop == pm_engine::crop::CropSettings::default() {
            let resized = if pw != sw || ph != sh {
                image::imageops::resize(&rgb, pw, ph, image::imageops::FilterType::Triangle)
            } else {
                rgb
            };
            let mut rgba = Vec::with_capacity((pw * ph * 4) as usize);
            for p in resized.pixels() {
                rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            return Ok(Some((rgba, pw, ph)));
        }
        let frame = crop
            .frame(pm_engine::crop::SourceSize {
                width: sw.max(1),
                height: sh.max(1),
            })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut rgba = vec![0u8; (pw * ph * 4) as usize];
        for y in 0..ph {
            for x in 0..pw {
                let u = (x as f64 + 0.5) / pw as f64;
                let v = (y as f64 + 0.5) / ph as f64;
                let [sx, sy] = frame.output_to_source([u, v]);
                let ix = (sx.floor() as i64).clamp(0, sw as i64 - 1) as u32;
                let iy = (sy.floor() as i64).clamp(0, sh as i64 - 1) as u32;
                let p = rgb.get_pixel(ix, iy).0;
                let off = ((y * pw + x) * 4) as usize;
                rgba[off..off + 4].copy_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        Ok(Some((rgba, pw, ph)))
    }

    /// Render one edited viewport without the final manual warp. Never publish it as an edit.
    pub fn render_liquify_comparison(
        &mut self,
        recipe: &Recipe,
        job: ViewportJob,
    ) -> Result<ViewportResult> {
        // Move the field, including history, so even its revision survives a failed render.
        let field = std::mem::take(&mut self.tools.liquify);
        let result = self.render_viewport(recipe, job.with_neutral(false), None);
        self.tools.liquify = field;
        result
    }

    /// Restore both project layers together, including history steps with no manual edits.
    pub fn restore_manual_tools(
        &mut self,
        crop: CropSettings,
        liquify: Option<&str>,
        repair: Option<&str>,
    ) -> Result<()> {
        let _lease = self.cancel.enter(None)?;
        let (w, h) = self.cropped_source_dimensions(Some(crop))?;
        // Keep the repair revision monotonic without copying the liquify undo grids.
        let mut staged = self.tools.repair.clone();
        staged
            .import_state_json(repair)
            .context("恢复图章和修复失败")?;
        self.tools
            .liquify
            .import_state_json(w, h, liquify)
            .context("恢复液化失败")?;
        self.tools.repair = staged;
        self.doc.last_crop = Some(crop);
        self.invalidate_global_histogram();
        Ok(())
    }

    pub fn liquify_command(&mut self, json: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        self.doc.source_dimensions()?;
        #[derive(serde::Deserialize)]
        #[serde(tag = "action", rename_all = "camelCase")]
        enum Cmd {
            BeginSession { #[serde(default)] crop: Option<pm_engine::crop::CropSettings> },
            CommitSession,
            CancelSession,
            BeginStroke { #[serde(default)] crop: Option<pm_engine::crop::CropSettings> },
            Dab { dab: liquify::LiquifyDab, #[serde(default)] crop: Option<pm_engine::crop::CropSettings> },
            Dabs { dabs: Vec<liquify::LiquifyDab>, #[serde(default)] crop: Option<pm_engine::crop::CropSettings> },
            SetPinEdges { #[serde(rename = "pinEdges")] pin_edges: bool },
            SetCompare { held: bool },
            FreezeFace { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
            FreezeOrgans { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
            FreezeBackground { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
            FreezePerson { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
            InvertFreeze,
            ClearFreeze,
            ScaleWarp { factor: f32 },
            Undo,
            Redo,
            Reset,
            ExportState,
            ImportState { state: Option<String>, #[serde(default)] crop: Option<pm_engine::crop::CropSettings> },
            Status,
        }
        let cmd: Cmd = serde_json::from_str(json).context("parse liquify command")?;
        let revision = self.tools.liquify.revision();
        let mut exported_state: Option<Option<String>> = None;
        let mut warning: Option<String> = None;
        let mut applied: Option<bool> = None;
        match cmd {
            Cmd::BeginSession { crop } => {
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
                let (cw, ch) = self.cropped_source_dimensions(crop)?;
                self.tools.liquify.begin_session(cw, ch);
            }
            Cmd::CommitSession => self.tools.liquify.commit_session(),
            Cmd::CancelSession => {
                self.tools.liquify.cancel_session();
            }
            Cmd::BeginStroke { crop } => {
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
                let (cw, ch) = self.cropped_source_dimensions(crop)?;
                self.tools.liquify.begin_stroke(cw, ch);
            }
            Cmd::Dab { dab, crop } => {
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
                let (cw, ch) = self.cropped_source_dimensions(crop)?;
                self.tools.liquify.apply_dab(cw, ch, &dab);
            }
            Cmd::Dabs { dabs, crop } => {
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
                let (cw, ch) = self.cropped_source_dimensions(crop)?;
                for dab in &dabs {
                    self.tools.liquify.apply_dab(cw, ch, dab);
                }
            }
            Cmd::SetPinEdges { pin_edges } => self.tools.liquify.set_pin_edges(pin_edges),
            Cmd::SetCompare { held } => self.tools.liquify.set_compare(held),
            Cmd::FreezeFace { params, source_path } => {
                if !self.freeze_liquify_analysis(&params, &source_path, masks::build_face_freeze_mask)? {
                    warning = Some("当前画面未检测到人脸，可使用冻结画笔手动涂抹".into());
                }
            }
            Cmd::FreezeOrgans { params, source_path } => {
                if !self.freeze_liquify_analysis(&params, &source_path, masks::build_organs_freeze_mask)? {
                    warning = Some("当前画面未检测到五官，可使用冻结画笔手动涂抹".into());
                }
            }
            Cmd::FreezeBackground { params, source_path } => {
                if !self.freeze_liquify_analysis(&params, &source_path, masks::build_background_freeze_mask)? {
                    warning = Some("当前画面未检测到背景，可使用冻结画笔手动涂抹".into());
                }
            }
            Cmd::FreezePerson { params, source_path } => {
                if !self.freeze_liquify_analysis(&params, &source_path, masks::build_person_freeze_mask)? {
                    warning = Some("当前画面未检测到人物，可使用冻结画笔手动涂抹".into());
                }
            }
            Cmd::InvertFreeze => {
                let (cw, ch) = self.cropped_source_dimensions(None)?;
                self.tools.liquify.invert_freeze(cw, ch);
            }
            Cmd::ClearFreeze => self.tools.liquify.clear_freeze(),
            Cmd::ScaleWarp { factor } => self.tools.liquify.scale_warp(factor),
            Cmd::Undo => {
                applied = Some(self.tools.liquify.undo());
            }
            Cmd::Redo => {
                applied = Some(self.tools.liquify.redo());
            }
            Cmd::Reset => self.tools.liquify.clear(),
            Cmd::ExportState => {
                exported_state = Some(self.tools.liquify.export_state_json());
            }
            Cmd::ImportState { state, crop } => {
                let (cw, ch) = self.cropped_source_dimensions(crop)?;
                self.tools.liquify
                    .import_state_json(cw, ch, state.as_deref())?;
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
            }
            Cmd::Status => {}
        }
        if revision != self.tools.liquify.revision() {
            self.invalidate_global_histogram();
        }
        let (fw, fh) = self.tools.liquify.field_dimensions();
        let mut payload = serde_json::json!({
            "active": self.tools.liquify.is_active(),
            "hasFreeze": self.tools.liquify.has_freeze_mask(),
            "canUndo": self.tools.liquify.can_undo(),
            "canRedo": self.tools.liquify.can_redo(),
            "undoDepth": self.tools.liquify.undo_depth(),
            "redoDepth": self.tools.liquify.redo_depth(),
            "revision": self.tools.liquify.revision(),
            "width": fw,
            "height": fh,
            "pinEdges": self.tools.liquify.pin_edges(),
        });
        if let Some(v) = applied {
            payload["applied"] = serde_json::Value::Bool(v);
        }
        if let Some(st) = exported_state {
            payload["state"] = serde_json::to_value(st)?;
        }
        if let Some(w) = warning {
            payload["warning"] = serde_json::Value::String(w);
        }
        Ok(payload.to_string())
    }

    fn freeze_liquify_analysis(
        &mut self,
        params: &AdjustParams,
        source_path: &Path,
        build_mask: fn(&pm_ai::analyzer::PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)>,
    ) -> Result<bool> {
        if self.doc.path.as_deref() != Some(source_path) {
            bail!("liquify freeze source no longer matches the request");
        }
        if self.doc.analysis.is_none() {
            let _foreground = self.warmup.enter();
            let job = self
                .prepare_local_masks(false)
                .context("准备液化保护识别失败")?;
            let outcome = Self::run_prepared_analysis(job).context("液化保护识别失败")?;
            self.commit_prepared_analysis(outcome.clone())?;
            outcome.persist();
        }
        let Some(analysis) = self.doc.analysis.as_deref() else {
            return Ok(false);
        };
        let Some((mw, mh, mask)) = build_mask(analysis) else {
            return Ok(false);
        };
        let (width, height, projected) =
            project_liquify_freeze_mask(analysis, params, &self.tools.liquify, &mask, mw, mh)?;
        // A crop can exclude the entire detected subject. Do not push an empty freeze step.
        if !projected.iter().any(|&alpha| alpha > 1) {
            return Ok(false);
        }
        let (cw, ch) = self.cropped_source_dimensions(Some(params.crop))?;
        self.doc.last_crop = Some(params.crop);
        Ok(self
            .tools
            .liquify
            .freeze_from_mask(cw, ch, &projected, width, height, false))
    }

    pub fn liquify_freeze_overlay(&self, source_path: &Path) -> Result<Option<OverlayFrame>> {
        let _lease = self.cancel.enter(None)?;
        if self.doc.path.as_deref() != Some(source_path) {
            bail!("liquify overlay source no longer matches the request");
        }
        // The field is applied after recipe geometry; its mask is already in edited-output UV space.
        Ok(self
            .tools.liquify
            .freeze_overlay_rgba()
            .map(|(width, height, rgba)| OverlayFrame {
                width,
                height,
                rgba,
            }))
    }

    /// Export the backend displacement field for UI mesh lines only.
    pub fn liquify_warp_grid(&self, max_edge: u32) -> Result<Option<(u32, u32, Vec<f32>)>> {
        let _lease = self.cancel.enter(None)?;
        Ok(self.tools.liquify.export_warp_grid(max_edge))
    }

    pub fn repair_command(&mut self, json: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        #[derive(serde::Deserialize)]
        #[serde(tag = "action", rename_all = "camelCase")]
        enum Cmd {
            AddStroke {
                stroke: repair::RepairStroke,
                #[serde(default)]
                crop: Option<pm_engine::crop::CropSettings>,
            },
            Undo,
            Redo,
            Clear,
            ExportState,
            ImportState { state: Option<String> },
            Status,
        }
        let cmd: Cmd = serde_json::from_str(json).context("parse repair command")?;
        let revision = self.tools.repair.revision();
        let mut exported_state: Option<Option<String>> = None;
        let mut applied: Option<bool> = None;
        match cmd {
            Cmd::AddStroke { stroke, crop } => {
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
                let mut ref_buf = if stroke.source_offset.is_none() {
                    self.cropped_reference_rgba(1536, crop)?
                } else {
                    None
                };
                if let Some((ref mut buf, w, h)) = ref_buf {
                    self.tools.repair.apply_full(buf, w, h);
                }
                let ref_slice = ref_buf.as_ref().map(|(b, w, h)| (b.as_slice(), *w, *h));
                self.tools.repair.push_stroke(stroke, ref_slice);
            }
            Cmd::Undo => {
                applied = Some(self.tools.repair.undo());
            }
            Cmd::Redo => {
                applied = Some(self.tools.repair.redo());
            }
            Cmd::Clear => {
                self.tools.repair.clear();
            }
            Cmd::ExportState => {
                exported_state = Some(self.tools.repair.export_state_json());
            }
            Cmd::ImportState { state } => {
                self.tools.repair.import_state_json(state.as_deref())?;
            }
            Cmd::Status => {}
        }
        if revision != self.tools.repair.revision() {
            self.invalidate_global_histogram();
        }
        let mut payload = serde_json::json!({
            "active": self.tools.repair.is_active(),
            "count": self.tools.repair.count(),
            "canUndo": self.tools.repair.can_undo(),
            "canRedo": self.tools.repair.can_redo(),
            "undoDepth": self.tools.repair.undo_depth(),
            "redoDepth": self.tools.repair.redo_depth(),
            "revision": self.tools.repair.revision(),
        });
        if let Some(v) = applied {
            payload["applied"] = serde_json::Value::Bool(v);
        }
        if let Some(st) = exported_state {
            payload["state"] = serde_json::to_value(st)?;
        }
        Ok(payload.to_string())
    }

    /// Zero-render mask dimensions matching `current_rgb_for_ai_remove()` (max edge 1536),
    /// used by mask editing/preview commands so brushing or dragging dilation never triggers a GPU render.
    fn ai_remove_mask_dimensions(&self) -> Result<(u32, u32)> {
        let (cw, ch) = self.cropped_source_dimensions(None)?;
        let scale = (1536.0f64 / cw.max(ch).max(1) as f64).min(1.0);
        let pw = ((cw as f64 * scale).round() as u32).max(16);
        let ph = ((ch as f64 * scale).round() as u32).max(16);
        Ok((pw, ph))
    }

    fn ai_remove_protect_mask(
        &self,
        w: u32,
        h: u32,
        subject_protect: Option<&str>,
        outer_edge_optimize: Option<bool>,
    ) -> Option<image::GrayImage> {
        let crop = self.active_crop(None);
        let mut params = self
            .latest_recipe
            .as_deref()
            .map(|r| r.params.clone())
            .unwrap_or_default();
        params.crop = crop;
        ai_remove::build_subject_protect_mask(
            self.doc.analysis.as_deref(),
            Some(&params),
            w,
            h,
            ai_remove::SubjectProtectMode::parse(subject_protect),
            outer_edge_optimize.unwrap_or(true),
        )
    }

    /// Build a current-state sRGB image (including prior repair strokes & AI erasures)
    /// for AI Object Removal (SAM 2 + LaMa) and One-Click Passerby Removal (Depth V2 + SAM 2 + LaMa).
    fn current_rgb_for_ai_remove(&mut self) -> Result<image::RgbImage> {
        let (mut rgba, w, h) = self
            .cropped_reference_rgba(1536, None)?
            .context("no photo loaded")?;
        if self.tools.repair.is_active() {
            self.tools.repair.apply_full(&mut rgba, w, h);
        }
        let mut rgb = image::RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgb.put_pixel(x, y, image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]]));
            }
        }
        Ok(rgb)
    }

    /// Execute AI Object Removal (SAM 2 + Adaptive LaMa / Fast Harmonic) and One-Click Passerby Removal
    /// (YOLOv8n-Pose + Depth Anything V2 + SAM 2 + Adaptive LaMa) commands.
    pub fn ai_remove_command(&mut self, json: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        #[derive(serde::Deserialize)]
        #[serde(tag = "action", rename_all = "camelCase")]
        enum Cmd {
            Status,
            ClearSelection,
            SegmentObject {
                #[serde(default)]
                points: Vec<pm_ai::sam2::Sam2Point>,
                #[serde(default)]
                r#box: Option<[f32; 4]>,
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
                #[serde(default, rename = "subjectProtect")]
                subject_protect: Option<String>,
                #[serde(default, rename = "outerEdgeOptimize")]
                outer_edge_optimize: Option<bool>,
            },
            BrushMaskStroke {
                #[serde(default)]
                target: Option<String>,
                points: Vec<[f32; 2]>,
                radius: f32,
                #[serde(default = "default_true")]
                add: bool,
                #[serde(default, rename = "candidateIds")]
                candidate_ids: Vec<usize>,
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
                #[serde(default, rename = "subjectProtect")]
                subject_protect: Option<String>,
                #[serde(default, rename = "outerEdgeOptimize")]
                outer_edge_optimize: Option<bool>,
            },
            InvertMask {
                #[serde(default)]
                target: Option<String>,
                #[serde(default, rename = "candidateIds")]
                candidate_ids: Vec<usize>,
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
                #[serde(default, rename = "subjectProtect")]
                subject_protect: Option<String>,
                #[serde(default, rename = "outerEdgeOptimize")]
                outer_edge_optimize: Option<bool>,
            },
            ClearMask {
                #[serde(default)]
                target: Option<String>,
            },
            PreviewMask {
                #[serde(default)]
                target: Option<String>,
                #[serde(default, rename = "candidateIds")]
                candidate_ids: Vec<usize>,
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
                #[serde(default, rename = "subjectProtect")]
                subject_protect: Option<String>,
                #[serde(default, rename = "outerEdgeOptimize")]
                outer_edge_optimize: Option<bool>,
            },
            EraseObject {
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
                #[serde(default, rename = "featherPx")]
                feather_px: Option<u32>,
                #[serde(default)]
                engine: Option<String>,
                #[serde(default, rename = "subjectProtect")]
                subject_protect: Option<String>,
                #[serde(default, rename = "outerEdgeOptimize")]
                outer_edge_optimize: Option<bool>,
            },
            DetectPassersby,
            PreviewPasserbySelection {
                #[serde(rename = "candidateIds")]
                candidate_ids: Vec<usize>,
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
            },
            ErasePassersby {
                #[serde(rename = "candidateIds")]
                candidate_ids: Vec<usize>,
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
                #[serde(default, rename = "featherPx")]
                feather_px: Option<u32>,
            },
            EraseBackStroke {
                points: Vec<[f32; 2]>,
                radius: f32,
                #[serde(default = "default_erase_back_feather")]
                feather: f32,
                #[serde(default = "default_erase_back_opacity")]
                opacity: f32,
                #[serde(default)]
                restore: bool,
            },
            CommitSession,
        }
        fn default_true() -> bool {
            true
        }
        fn default_erase_back_feather() -> f32 {
            0.35
        }
        fn default_erase_back_opacity() -> f32 {
            1.0
        }

        let cmd: Cmd = serde_json::from_str(json).context("parse ai_remove command")?;
        let revision = self.tools.repair.revision();
        if let Some(path) = self.doc.path.as_deref() {
            self.tools.ai_remove.bind_photo(path, revision);
        }
        let result = match cmd {
            Cmd::Status => Ok(ai_remove::AiRemoveRuntime::capabilities(
                self.config.models_dir.as_deref(),
            )
            .to_string()),
            Cmd::ClearSelection => {
                self.tools.ai_remove.clear_selection();
                Ok(serde_json::json!({ "ok": true }).to_string())
            }
            Cmd::SegmentObject {
                points,
                r#box,
                dilate_px,
                subject_protect,
                outer_edge_optimize,
            } => {
                self.configure_ai_runtime()?;
                self.retouch.trim_resident_sessions(2);
                let models_dir = self.config.models()?.to_path_buf();
                let photo_path = self.doc.path.clone().context("no photo loaded")?;
                let repair_rev = self.tools.repair.revision();
                let rgb = self.current_rgb_for_ai_remove()?;
                let protect = self.ai_remove_protect_mask(
                    rgb.width(),
                    rgb.height(),
                    subject_protect.as_deref(),
                    outer_edge_optimize,
                );
                let res = self.tools.ai_remove.segment_object(
                    &models_dir,
                    &photo_path,
                    repair_rev,
                    &rgb,
                    &points,
                    r#box,
                    dilate_px.unwrap_or(14),
                    protect.as_ref(),
                )?;
                Ok(res.to_string())
            }
            Cmd::BrushMaskStroke {
                target,
                points,
                radius,
                add,
                candidate_ids,
                dilate_px,
                subject_protect,
                outer_edge_optimize,
            } => {
                let (mw, mh) = self.ai_remove_mask_dimensions()?;
                let protect = self.ai_remove_protect_mask(
                    mw,
                    mh,
                    subject_protect.as_deref(),
                    outer_edge_optimize,
                );
                let res = self.tools.ai_remove.brush_mask_stroke(
                    ai_remove::MaskTarget::parse(target.as_deref()),
                    mw,
                    mh,
                    &points,
                    radius,
                    add,
                    &candidate_ids,
                    dilate_px.unwrap_or(14),
                    protect.as_ref(),
                )?;
                Ok(res.to_string())
            }
            Cmd::InvertMask {
                target,
                candidate_ids,
                dilate_px,
                subject_protect,
                outer_edge_optimize,
            } => {
                let (mw, mh) = self.ai_remove_mask_dimensions()?;
                let protect = self.ai_remove_protect_mask(
                    mw,
                    mh,
                    subject_protect.as_deref(),
                    outer_edge_optimize,
                );
                let res = self.tools.ai_remove.invert_mask(
                    ai_remove::MaskTarget::parse(target.as_deref()),
                    mw,
                    mh,
                    &candidate_ids,
                    dilate_px.unwrap_or(14),
                    protect.as_ref(),
                )?;
                Ok(res.to_string())
            }
            Cmd::ClearMask { target } => {
                self.tools
                    .ai_remove
                    .clear_target_mask(ai_remove::MaskTarget::parse(target.as_deref()));
                Ok(serde_json::json!({ "ok": true, "overlayDataUrl": null, "hasMask": false })
                    .to_string())
            }
            Cmd::PreviewMask {
                target,
                candidate_ids,
                dilate_px,
                subject_protect,
                outer_edge_optimize,
            } => {
                let (mw, mh) = self.ai_remove_mask_dimensions()?;
                let protect = self.ai_remove_protect_mask(
                    mw,
                    mh,
                    subject_protect.as_deref(),
                    outer_edge_optimize,
                );
                let res = self.tools.ai_remove.preview_mask(
                    ai_remove::MaskTarget::parse(target.as_deref()),
                    mw,
                    mh,
                    &candidate_ids,
                    dilate_px.unwrap_or(14),
                    protect.as_ref(),
                )?;
                Ok(res.to_string())
            }
            Cmd::EraseObject {
                dilate_px,
                feather_px,
                engine,
                subject_protect,
                outer_edge_optimize,
            } => {
                self.configure_ai_runtime()?;
                self.retouch.trim_resident_sessions(2);
                let models_dir = self.config.models()?.to_path_buf();
                let rgb = self.current_rgb_for_ai_remove()?;
                let protect = self.ai_remove_protect_mask(
                    rgb.width(),
                    rgb.height(),
                    subject_protect.as_deref(),
                    outer_edge_optimize,
                );
                let engine_mode = match engine.as_deref() {
                    Some("fast") => pm_ai::inpaint::InpaintEngine::Fast,
                    _ => pm_ai::inpaint::InpaintEngine::Deep,
                };
                let patches = self.tools.ai_remove.erase_object(
                    &models_dir,
                    &rgb,
                    protect.as_ref(),
                    dilate_px,
                    feather_px,
                    engine_mode,
                )?;
                let patch_count = patches.len();
                self.tools.repair.push_ai_patches(patches);
                self.retouch_revision
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(serde_json::json!({
                    "active": self.tools.repair.is_active(),
                    "count": self.tools.repair.count(),
                    "canUndo": self.tools.repair.can_undo(),
                    "canRedo": self.tools.repair.can_redo(),
                    "revision": self.tools.repair.revision(),
                    "hasRecentAiPatch": self.tools.repair.has_recent_ai_patches(),
                    "erasedPatches": patch_count,
                })
                .to_string())
            }
            Cmd::DetectPassersby => {
                self.configure_ai_runtime()?;
                self.retouch.trim_resident_sessions(1);
                let models_dir = self.config.models()?.to_path_buf();
                let photo_path = self.doc.path.clone().context("no photo loaded")?;
                let repair_rev = self.tools.repair.revision();
                let rgb = self.current_rgb_for_ai_remove()?;
                let ai_ctx = self.doc.analysis.as_ref().map(|a| a.context.clone());
                let ai_src_size = self
                    .doc
                    .analysis
                    .as_ref()
                    .map(|a| (a.source_width, a.source_height));
                let crop_frame = self.sync.last_params.as_ref().and_then(|p| {
                    if p.crop == pm_engine::crop::CropSettings::default() {
                        return None;
                    }
                    let (sw, sh) = ai_src_size.or_else(|| self.doc.source_dimensions().ok())?;
                    p.crop
                        .frame(pm_engine::crop::SourceSize { width: sw, height: sh })
                        .ok()
                });
                let res = self.tools.ai_remove.detect_passersby(
                    &models_dir,
                    &photo_path,
                    repair_rev,
                    &rgb,
                    ai_ctx.as_ref(),
                    ai_src_size,
                    crop_frame,
                )?;
                Ok(res.to_string())
            }
            Cmd::PreviewPasserbySelection {
                candidate_ids,
                dilate_px,
            } => {
                let (mw, mh) = self.ai_remove_mask_dimensions()?;
                let overlay = self.tools.ai_remove.render_passerby_overlay_with_edits(
                    mw,
                    mh,
                    &candidate_ids,
                    dilate_px.unwrap_or(14),
                )?;
                let has_mask = self
                    .tools
                    .ai_remove
                    .compose_passerby_raw_mask(mw, mh, &candidate_ids)
                    .pixels()
                    .any(|p| p[0] > 127);
                Ok(serde_json::json!({ "overlayDataUrl": overlay, "hasMask": has_mask }).to_string())
            }
            Cmd::ErasePassersby {
                candidate_ids,
                dilate_px,
                feather_px,
            } => {
                self.configure_ai_runtime()?;
                self.retouch.trim_resident_sessions(1);
                let models_dir = self.config.models()?.to_path_buf();
                let rgb = self.current_rgb_for_ai_remove()?;
                let patches = self.tools.ai_remove.erase_passersby(
                    &models_dir,
                    &rgb,
                    &candidate_ids,
                    dilate_px,
                    feather_px,
                )?;
                let patch_count = patches.len();
                self.tools.repair.push_ai_patches(patches);
                self.retouch_revision
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(serde_json::json!({
                    "active": self.tools.repair.is_active(),
                    "count": self.tools.repair.count(),
                    "canUndo": self.tools.repair.can_undo(),
                    "canRedo": self.tools.repair.can_redo(),
                    "revision": self.tools.repair.revision(),
                    "hasRecentAiPatch": self.tools.repair.has_recent_ai_patches(),
                    "erasedPatches": patch_count,
                })
                .to_string())
            }
            Cmd::EraseBackStroke {
                points,
                radius,
                feather,
                opacity,
                restore,
            } => {
                let (cw, ch) = self.cropped_source_dimensions(None).unwrap_or((1, 1));
                let modified = self.tools.repair.erase_back_last_ai_patch(
                    &points, radius, feather, opacity, restore, cw, ch,
                );
                if modified {
                    self.retouch_revision
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(serde_json::json!({
                    "modified": modified,
                    "active": self.tools.repair.is_active(),
                    "count": self.tools.repair.count(),
                    "canUndo": self.tools.repair.can_undo(),
                    "canRedo": self.tools.repair.can_redo(),
                    "revision": self.tools.repair.revision(),
                    "hasRecentAiPatch": self.tools.repair.has_recent_ai_patches(),
                })
                .to_string())
            }
            Cmd::CommitSession => {
                self.tools.ai_remove.clear_selection();
                self.retouch_revision
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(serde_json::json!({
                    "ok": true,
                    "revision": self.tools.repair.revision(),
                })
                .to_string())
            }
        };
        if revision != self.tools.repair.revision() {
            self.invalidate_global_histogram();
        }
        result
    }
    pub fn auto_straighten(&mut self, recipe: &Recipe) -> Result<f64> {
        let _lease = self.cancel.enter(None)?;
        let f = self.render_preview(
            recipe,
            PreviewOptions {
                max_width: 512,
                max_height: 512,
                neutral_compare: false,
            },
        )?;
        auto_geometry::straighten_angle(&f.rgba, f.width, f.height)
    }
    pub fn auto_perspective(&mut self, recipe: &Recipe, mode: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        let mut neutral = recipe.clone();
        neutral.params.crop.straighten = 0.0;
        neutral.params.crop.rect = pm_engine::crop::CropRect::default();
        neutral.params.crop.aspect = pm_engine::crop::CropAspect::Free;
        neutral.params.keystone_v = 0.0;
        neutral.params.keystone_h = 0.0;
        let f = self.render_preview(
            &neutral,
            PreviewOptions {
                max_width: 512,
                max_height: 512,
                neutral_compare: false,
            },
        )?;
        let est = auto_geometry::estimate_perspective(&f.rgba, f.width, f.height, mode)?;
        Ok(serde_json::to_string(&est)?)
    }
    pub fn pick_point_color(&mut self, x: f64, y: f64, recipe: &Recipe) -> Result<Vec<f64>> {
        let _lease = self.cancel.enter(None)?;
        if !x.is_finite() || !y.is_finite() {
            bail!("point coordinates must be finite");
        }
        let frame = self.render_preview(
            recipe,
            PreviewOptions {
                max_width: 512,
                max_height: 512,
                neutral_compare: false,
            },
        )?;
        let x = (x.clamp(0.0, 1.0) * frame.width.saturating_sub(1) as f64).round() as usize;
        let y = (y.clamp(0.0, 1.0) * frame.height.saturating_sub(1) as f64).round() as usize;
        let off = (y * frame.width as usize + x) * 4;
        let rgb = [
            frame.rgba[off] as f32 / 255.0,
            frame.rgba[off + 1] as f32 / 255.0,
            frame.rgba[off + 2] as f32 / 255.0,
        ];
        let p = PointColor::from_encoded(rgb);
        Ok(vec![
            p.hue as f64,
            p.chroma as f64,
            p.lum as f64,
            rgb[0] as f64,
            rgb[1] as f64,
            rgb[2] as f64,
        ])
    }
}
