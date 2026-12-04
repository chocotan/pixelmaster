use super::*;

impl Session {
    pub fn local_overlay(&self, mask: u32, semantic: u32) -> Result<Option<OverlayFrame>> {
        self.cancel.check()?;
        if mask >= 6 || semantic >= 17 {
            bail!("local mask or semantic index out of range");
        }
        Ok(self
            .doc.analysis
            .as_ref()
            .and_then(|a| masks::build_local_overlay_rgba(a, mask as u8, semantic as u8))
            .map(|(width, height, rgba)| OverlayFrame {
                width,
                height,
                rgba,
            }))
    }
    pub fn apply_custom_masks(&self, document_json: &str, crop_json: Option<&str>) -> Result<bool> {
        self.cancel.check()?;
        let doc: pm_render_contract::CustomMaskDocument = serde_json::from_str(document_json)?;
        doc.validate()?;
        let crop: Option<CropSettings> = crop_json
            .filter(|s| !s.trim().is_empty())
            .map(serde_json::from_str)
            .transpose()?;
        self.engine
            .as_ref()
            .context("no photo loaded")?
            .set_custom_mask_document_for_crop(doc, None, crop)?;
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
        if !options.neutral_compare
            && retouch::enabled_with_dir(params, self.config.retouch_models_dir.as_deref())
        {
            let view = if max_width == 0 && max_height == 0 {
                retouch::View::Full
            } else {
                retouch::View::Preview
            };
            Ok(retouch::fit_frame(
                self.render_retouch_models_with_mode(recipe, params, view, interactive)?,
                options,
            ))
        } else {
            run_with_renderer_retry(self, params, |engine| {
                if full {
                    if out_w > pm_render_contract::MAX_PREVIEW_WIDTH
                        || out_h > pm_render_contract::MAX_PREVIEW_HEIGHT
                        || u64::from(out_w) * u64::from(out_h)
                            > pm_render_contract::MAX_PREVIEW_PIXELS
                    {
                        engine.export_rgba(params)
                    } else {
                        engine.render_rgba(out_w, out_h, params)
                    }
                } else {
                    let cap_w = if max_width == 0 {
                        pm_render_contract::MAX_PREVIEW_WIDTH
                    } else {
                        max_width.min(pm_render_contract::MAX_PREVIEW_WIDTH)
                    };
                    let cap_h = if max_height == 0 {
                        pm_render_contract::MAX_PREVIEW_HEIGHT
                    } else {
                        max_height.min(pm_render_contract::MAX_PREVIEW_HEIGHT)
                    };
                    let mut scale = (cap_w as f64 / out_w.max(1) as f64)
                        .min(cap_h as f64 / out_h.max(1) as f64)
                        .min(1.0);
                    let pixels = (out_w as f64 * scale) * (out_h as f64 * scale);
                    if pixels > pm_render_contract::MAX_PREVIEW_PIXELS as f64 {
                        scale *=
                            (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / pixels).sqrt() * 0.999;
                    }
                    engine.render_rgba(
                        ((out_w as f64 * scale).floor() as u32)
                            .clamp(1, pm_render_contract::MAX_PREVIEW_WIDTH),
                        ((out_h as f64 * scale).floor() as u32)
                            .clamp(1, pm_render_contract::MAX_PREVIEW_HEIGHT),
                        params,
                    )
                }
            })
        }
    }
    pub fn apply_remove_operation(&mut self, json: &str) -> Result<u64> {
        self.cancel.check()?;
        if let Ok(op) = serde_json::from_str::<pm_render_contract::RemoveOperation>(json) {
            let revision = self
                .engine
                .as_ref()
                .context("no photo loaded")?
                .apply_remove_operation(&op)?;
            self.retouch_revision.fetch_add(1, Ordering::AcqRel);
            self.sync.base_preview_cache = None;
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
        let ref_buf = self
            .sync.base_preview_cache
            .as_ref()
            .map(|(_, w, h, buf)| (buf.clone(), *w, *h));
        let ref_slice = ref_buf.as_ref().map(|(b, w, h)| (b.as_slice(), *w, *h));
        self.tools.repair.push_stroke(stroke, ref_slice);
        Ok(self.tools.repair.revision())
    }
    pub fn liquify_command(&mut self, json: &str) -> Result<String> {
        self.cancel.check()?;
        let (src_w, src_h) = self.doc.source_dimensions()?;
        #[derive(serde::Deserialize)]
        #[serde(tag = "action", rename_all = "camelCase")]
        enum Cmd {
            BeginSession,
            CommitSession,
            CancelSession,
            BeginStroke,
            Dab { dab: liquify::LiquifyDab },
            Dabs { dabs: Vec<liquify::LiquifyDab> },
            SetPinEdges { pin_edges: bool },
            FreezeFace,
            FreezeBackground,
            ClearFreeze,
            Undo,
            Redo,
            Reset,
            ExportState,
            ImportState { state: Option<String> },
            Status,
        }
        let cmd: Cmd = serde_json::from_str(json).context("parse liquify command")?;
        let mut exported_state: Option<Option<String>> = None;
        let mut warning: Option<String> = None;
        match cmd {
            Cmd::BeginSession => self.tools.liquify.begin_session(src_w, src_h),
            Cmd::CommitSession => self.tools.liquify.commit_session(),
            Cmd::CancelSession => {
                self.tools.liquify.cancel_session();
            }
            Cmd::BeginStroke => self.tools.liquify.begin_stroke(src_w, src_h),
            Cmd::Dab { dab } => {
                self.tools.liquify.apply_dab(src_w, src_h, &dab);
            }
            Cmd::Dabs { dabs } => {
                for dab in &dabs {
                    self.tools.liquify.apply_dab(src_w, src_h, dab);
                }
            }
            Cmd::SetPinEdges { pin_edges } => self.tools.liquify.set_pin_edges(pin_edges),
            Cmd::FreezeFace => {
                if self.doc.analysis.is_none() {
                    let _ = self.analyze(false);
                }
                if let Some((mw, mh, mask)) = self
                    .doc.analysis
                    .as_deref()
                    .and_then(masks::build_face_freeze_mask)
                {
                    self.tools.liquify
                        .freeze_from_mask(src_w, src_h, &mask, mw, mh, false);
                } else {
                    warning = Some("未检测到人脸区域，请先运行 AI 分析或使用冻结画笔手动涂抹".into());
                }
            }
            Cmd::FreezeBackground => {
                if self.doc.analysis.is_none() {
                    let _ = self.analyze(false);
                }
                if let Some((mw, mh, mask)) = self
                    .doc.analysis
                    .as_deref()
                    .and_then(masks::build_background_freeze_mask)
                {
                    self.tools.liquify
                        .freeze_from_mask(src_w, src_h, &mask, mw, mh, false);
                } else {
                    warning = Some("未检测到背景分割区域，请先运行 AI 分析或使用冻结画笔手动涂抹".into());
                }
            }
            Cmd::ClearFreeze => self.tools.liquify.clear_freeze(),
            Cmd::Undo => {
                self.tools.liquify.undo();
            }
            Cmd::Redo => {
                self.tools.liquify.redo();
            }
            Cmd::Reset => self.tools.liquify.clear(),
            Cmd::ExportState => {
                exported_state = Some(self.tools.liquify.export_state_json());
            }
            Cmd::ImportState { state } => {
                self.tools.liquify
                    .import_state_json(src_w, src_h, state.as_deref())?;
            }
            Cmd::Status => {}
        }
        let mut payload = serde_json::json!({
            "active": self.tools.liquify.is_active(),
            "hasFreeze": self.tools.liquify.has_freeze_mask(),
            "canUndo": self.tools.liquify.can_undo(),
            "canRedo": self.tools.liquify.can_redo(),
            "revision": self.tools.liquify.revision(),
        });
        if let Some(st) = exported_state {
            payload["state"] = serde_json::to_value(st)?;
        }
        if let Some(w) = warning {
            payload["warning"] = serde_json::Value::String(w);
        }
        Ok(payload.to_string())
    }

    pub fn liquify_freeze_overlay(&self) -> Result<Option<OverlayFrame>> {
        self.cancel.check()?;
        Ok(self
            .tools.liquify
            .freeze_overlay_rgba()
            .map(|(width, height, rgba)| OverlayFrame {
                width,
                height,
                rgba,
            }))
    }

    /// Export compact interleaved `(du, dv)` RG32F warp grid of the manual Liquify field
    /// for 120 FPS WebGL2 GPU preview and mesh visualization.
    pub fn liquify_warp_grid(&self, max_edge: u32) -> Result<Option<(u32, u32, Vec<f32>)>> {
        self.cancel.check()?;
        Ok(self.tools.liquify.export_warp_grid(max_edge))
    }

    /// Return the pre-liquify preview RGBA frame (cached base + repair strokes, NO manual liquify)
    /// so the WebGL2 renderer can warp it directly on the GPU at 120 FPS without double-warping.
    pub fn liquify_base_frame(&mut self) -> Result<Option<OverlayFrame>> {
        self.cancel.check()?;
        let Some((_, w, h, buf)) = self.sync.base_preview_cache.as_ref() else {
            return Ok(None);
        };
        let (width, height) = (*w, *h);
        let mut rgba = buf.clone();
        if self.tools.repair.is_active() {
            self.tools.repair.apply_full(&mut rgba, width, height);
        }
        Ok(Some(OverlayFrame {
            width,
            height,
            rgba,
        }))
    }
    pub fn repair_command(&mut self, json: &str) -> Result<String> {
        self.cancel.check()?;
        #[derive(serde::Deserialize)]
        #[serde(tag = "action", rename_all = "camelCase")]
        enum Cmd {
            AddStroke { stroke: repair::RepairStroke },
            Undo,
            Redo,
            Clear,
            ExportState,
            ImportState { state: Option<String> },
            Status,
        }
        let cmd: Cmd = serde_json::from_str(json).context("parse repair command")?;
        let mut exported_state: Option<Option<String>> = None;
        match cmd {
            Cmd::AddStroke { stroke } => {
                // Build a current-state reference buffer (base + existing strokes) so auto-spot
                // source search sees prior repairs too!
                let mut ref_buf = self
                    .sync.base_preview_cache
                    .as_ref()
                    .map(|(_, w, h, buf)| (buf.clone(), *w, *h));
                if let Some((ref mut buf, w, h)) = ref_buf {
                    self.tools.repair.apply_full(buf, w, h);
                }
                let ref_slice = ref_buf.as_ref().map(|(b, w, h)| (b.as_slice(), *w, *h));
                self.tools.repair.push_stroke(stroke, ref_slice);
            }
            Cmd::Undo => {
                self.tools.repair.undo();
            }
            Cmd::Redo => {
                self.tools.repair.redo();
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
        let mut payload = serde_json::json!({
            "active": self.tools.repair.is_active(),
            "count": self.tools.repair.count(),
            "canUndo": self.tools.repair.can_undo(),
            "canRedo": self.tools.repair.can_redo(),
            "revision": self.tools.repair.revision(),
        });
        if let Some(st) = exported_state {
            payload["state"] = serde_json::to_value(st)?;
        }
        Ok(payload.to_string())
    }

    /// Build a current-state sRGB image (including prior repair strokes & AI erasures)
    /// for AI Object Removal (SAM 2 + LaMa) and One-Click Passerby Removal (Depth V2 + SAM 2 + LaMa).
    fn current_rgb_for_ai_remove(&mut self) -> Result<image::RgbImage> {
        if let Some((_, w, h, buf)) = &self.sync.base_preview_cache {
            let (w, h) = (*w, *h);
            let mut rgba = buf.clone();
            self.tools.repair.apply_full(&mut rgba, w, h);
            let mut rgb = image::RgbImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    rgb.put_pixel(x, y, image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]]));
                }
            }
            return Ok(rgb);
        }
        let decoded = self
            .doc.decoded
            .as_ref()
            .context("no photo loaded")?;
        let mut rgb = pm_ai::f16_to_rgb8(decoded.width, decoded.height, &decoded.pixels_f16);
        if self.tools.repair.is_active() {
            let (w, h) = rgb.dimensions();
            let mut rgba = vec![255u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let p = rgb.get_pixel(x, y).0;
                    let i = ((y * w + x) * 4) as usize;
                    rgba[i] = p[0];
                    rgba[i + 1] = p[1];
                    rgba[i + 2] = p[2];
                }
            }
            self.tools.repair.apply_full(&mut rgba, w, h);
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    rgb.put_pixel(x, y, image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]]));
                }
            }
        }
        Ok(rgb)
    }

    /// Execute AI Object Removal (SAM 2 + Adaptive LaMa) and One-Click Passerby Removal
    /// (YOLOv8n-Pose + Depth Anything V2 + SAM 2 + Adaptive LaMa) commands.
    pub fn ai_remove_command(&mut self, json: &str) -> Result<String> {
        self.cancel.check()?;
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
            },
            EraseObject {
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
            },
            DetectPassersby,
            PreviewPasserbySelection {
                #[serde(rename = "candidateIds")]
                candidate_ids: Vec<usize>,
            },
            ErasePassersby {
                #[serde(rename = "candidateIds")]
                candidate_ids: Vec<usize>,
                #[serde(default, rename = "dilatePx")]
                dilate_px: Option<u32>,
            },
        }
        let cmd: Cmd = serde_json::from_str(json).context("parse ai_remove command")?;
        match cmd {
            Cmd::Status => Ok(ai_remove::AiRemoveRuntime::capabilities(
                self.config.models_dir.as_deref(),
            )
            .to_string()),
            Cmd::ClearSelection => {
                self.tools.ai_remove.clear_selection();
                Ok(serde_json::json!({ "ok": true }).to_string())
            }
            Cmd::SegmentObject { points, r#box } => {
                self.configure_ai_runtime()?;
                self.retouch.trim_resident_sessions(2);
                let models_dir = self.config.models()?.to_path_buf();
                let photo_path = self.doc.path.clone().context("no photo loaded")?;
                let repair_rev = self.tools.repair.revision();
                let rgb = self.current_rgb_for_ai_remove()?;
                let res = self.tools.ai_remove.segment_object(
                    &models_dir,
                    &photo_path,
                    repair_rev,
                    &rgb,
                    &points,
                    r#box,
                )?;
                Ok(res.to_string())
            }
            Cmd::EraseObject { dilate_px } => {
                self.configure_ai_runtime()?;
                self.retouch.trim_resident_sessions(2);
                let models_dir = self.config.models()?.to_path_buf();
                let rgb = self.current_rgb_for_ai_remove()?;
                let patches = self.tools.ai_remove.erase_object(&models_dir, &rgb, dilate_px)?;
                let patch_count = patches.len();
                self.tools.repair.push_ai_patches(patches);
                Ok(serde_json::json!({
                    "active": self.tools.repair.is_active(),
                    "count": self.tools.repair.count(),
                    "canUndo": self.tools.repair.can_undo(),
                    "canRedo": self.tools.repair.can_redo(),
                    "revision": self.tools.repair.revision(),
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
                let res = self.tools.ai_remove.detect_passersby(
                    &models_dir,
                    &photo_path,
                    repair_rev,
                    &rgb,
                    ai_ctx.as_ref(),
                )?;
                Ok(res.to_string())
            }
            Cmd::PreviewPasserbySelection { candidate_ids } => {
                let rgb = self.current_rgb_for_ai_remove()?;
                let overlay = self.tools.ai_remove.render_passerby_overlay(
                    rgb.width(),
                    rgb.height(),
                    &candidate_ids,
                )?;
                Ok(serde_json::json!({ "overlayDataUrl": overlay }).to_string())
            }
            Cmd::ErasePassersby {
                candidate_ids,
                dilate_px,
            } => {
                self.configure_ai_runtime()?;
                self.retouch.trim_resident_sessions(1);
                let models_dir = self.config.models()?.to_path_buf();
                let rgb = self.current_rgb_for_ai_remove()?;
                let patches =
                    self.tools.ai_remove
                        .erase_passersby(&models_dir, &rgb, &candidate_ids, dilate_px)?;
                let patch_count = patches.len();
                self.tools.repair.push_ai_patches(patches);
                Ok(serde_json::json!({
                    "active": self.tools.repair.is_active(),
                    "count": self.tools.repair.count(),
                    "canUndo": self.tools.repair.can_undo(),
                    "canRedo": self.tools.repair.can_redo(),
                    "revision": self.tools.repair.revision(),
                    "erasedPatches": patch_count,
                })
                .to_string())
            }
        }
    }
    pub fn auto_straighten(&mut self, recipe: &Recipe) -> Result<f64> {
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
