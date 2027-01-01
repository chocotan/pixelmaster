//! Session manual-tool facade, shared crop/reference frame helpers, local/custom masks,
//! and auto-geometry / color-picker entry points.

mod ai_remove_cmd;
mod liquify_cmd;
mod repair_cmd;

use std::path::Path;
use std::sync::atomic::Ordering;

use anyhow::{bail, Context, Result};
use pm_engine::{auto_geometry, crop::CropSettings, point_color::PointColor};

use crate::pipeline::{backend_params, run_with_renderer_retry};
use crate::types::{AdjustParams, OverlayFrame, PreviewOptions, Recipe};
use crate::{masks, retouch, Session};

#[cfg(test)]
use std::path::PathBuf;
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use crate::{liquify, SdkConfig};
#[cfg(test)]
use liquify_cmd::project_liquify_freeze_mask;

const MAX_LOCAL_MASK_SLOTS: u32 = 6;
const MAX_LOCAL_SEMANTIC_CLASSES: u32 = 17;
const MIN_REFERENCE_EDGE: u32 = 16;
const AUTO_TOOL_PREVIEW_EDGE: u32 = 512;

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
            context: pm_ai::AIContext::default(), local_tone_bank: Some(bank), hat_mask: None, fine_masks: Default::default(),
            face_mask_rgba: None, slot_faces: [-1; 4], person_count: 1,
            person_previews: [None, None, None, None], retouch_patches: Vec::new(),
            face_smooth_flows: Vec::new(),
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
    pub fn sample_lens_blur_depth(&self, uv_x: f64, uv_y: f64) -> f32 {
        crate::overlays::lens_blur::sample_depth_at_uv(self, uv_x, uv_y)
    }

    /// Commit a focus pick in display coordinates. The desktop stores this
    /// depth in the recipe, so a temporary preview estimate cannot be used.
    pub fn pick_lens_blur_depth(&self, x: f64, y: f64, recipe: &Recipe) -> Result<f32> {
        let (w, h) = self.doc.source_dimensions()?;
        let analysis = self.doc.analysis.as_deref();
        let optical = self.resolve_optical_lut_for_recipe_params(
            &recipe.params, recipe.lens_profile_override.as_deref(),
        );
        let mapper = masks::OutputToSourceMapper::for_source(analysis, &recipe.params, w, h)?
            .with_optical(optical);
        let (u, v) = mapper.map_display_norm(x as f32, y as f32, Some(&self.tools.liquify))
            .context("focus point outside valid source")?;
        let dm = crate::overlays::lens_blur::acquire_depth_map(
            Some(self), analysis, &[], w, h, false,
        );
        Ok(crate::overlays::lens_blur::sample_depth_median(&dm, u.into(), v.into()))
    }

    pub fn local_overlay(&self, mask: u32, semantic: u32) -> Result<Option<OverlayFrame>> {
        self.local_overlay_impl(mask, semantic, self.sync.last_params.as_ref(), None)
    }

    /// Explicit requests never borrow the renderer's mutable last-params snapshot.
    pub fn local_overlay_for_params(
        &self,
        mask: u32,
        semantic: u32,
        params: &AdjustParams,
        source_path: Option<&Path>,
    ) -> Result<Option<OverlayFrame>> {
        self.local_overlay_impl(mask, semantic, Some(params), source_path)
    }

    fn local_overlay_impl(
        &self,
        mask: u32,
        semantic: u32,
        params: Option<&AdjustParams>,
        source_path: Option<&Path>,
    ) -> Result<Option<OverlayFrame>> {
        let _lease = self.cancel.enter(None)?;
        if mask >= MAX_LOCAL_MASK_SLOTS || semantic >= MAX_LOCAL_SEMANTIC_CLASSES {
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
        let Some(analysis) = self.doc.analysis.as_ref() else {
            return Ok(None);
        };
        let fallback =
            (params.is_none() && self.tools.liquify.is_active()).then(AdjustParams::default);
        let overlay = if let Some(params) = params.or(fallback.as_ref()) {
            let optical = self.resolve_optical_lut_for_params(params);
            masks::build_local_overlay_rgba_with_liquify_and_optical(
                analysis, params, mask as u8, semantic as u8, Some(&self.tools.liquify), optical,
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
        let needs_analysis = doc.requires_semantics() || doc.requires_recomputable_ai();
        let next_mask_digest = if doc.slots.iter().all(|s| s.components.is_empty() && !s.invert) {
            [0u8; 32]
        } else {
            pm_cache::sha256_bytes(&serde_json::to_vec(&(&doc, &crop))?)
        };
        if doc.requires_raster_planes() {
            self.sync_custom_raster_planes_to_engine()?;
        }
        self.engine
            .as_ref()
            .context("no photo loaded")?
            .set_custom_mask_document_for_crop(doc, None, crop)?;
        self.doc.custom_masks_need_analysis.store(needs_analysis, Ordering::Release);
        *self.doc.custom_masks_digest.lock().unwrap_or_else(|p| p.into_inner()) = next_mask_digest;
        self.retouch_revision.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }

    pub(crate) fn render_base_preview_frame(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        options: PreviewOptions,
        out_w: u32,
        out_h: u32,
        full: bool,
        interactive: bool,
    ) -> Result<pm_engine::Frame> {
        let (max_width, max_height) = (options.max_width, options.max_height);
        let (target_w, target_h) = retouch::preview_dimensions(out_w, out_h, options);
        if !options.neutral_compare && self.retouch_enabled(params) {
            let view = if max_width == 0 && max_height == 0 {
                retouch::View::Full
            } else {
                retouch::View::Preview
            };
            let rendered = self.render_retouch_models_for_target(
                recipe, params, view, interactive, Some((target_w, target_h)),
            )?;
            if full { Ok(rendered) } else { Ok(retouch::fit_frame_to(rendered, target_w, target_h)) }
        } else {
            let native_p = self.retouch_native_params(params);
            let hp = backend_params(
                self,
                &masks::strip_halide_vertical_stretch_if_pose(self.doc.analysis.as_deref(), &native_p),
            );
            run_with_renderer_retry(self, &hp, |engine| {
                if full {
                    if out_w > pm_render_contract::MAX_PREVIEW_WIDTH
                        || out_h > pm_render_contract::MAX_PREVIEW_HEIGHT
                        || u64::from(out_w) * u64::from(out_h) > pm_render_contract::MAX_PREVIEW_PIXELS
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

    pub(super) fn active_crop(&self, crop_override: Option<CropSettings>) -> CropSettings {
        crop_override
            .or(self.doc.last_crop)
            .or_else(|| self.latest_recipe.as_ref().map(|r| r.params.crop))
            .unwrap_or_default()
    }

    pub(super) fn cropped_source_dimensions(
        &self,
        crop_override: Option<CropSettings>,
    ) -> Result<(u32, u32)> {
        let (src_w, src_h) = self.doc.source_dimensions()?;
        let crop = self.active_crop(crop_override);
        if crop == CropSettings::default() {
            return Ok((src_w, src_h));
        }
        Ok(crop
            .frame(pm_engine::crop::SourceSize { width: src_w, height: src_h })
            .map(|f| f.native_size())
            .unwrap_or((src_w, src_h)))
    }

    pub(super) fn cropped_reference_rgba(
        &mut self,
        max_edge: u32,
        crop_override: Option<CropSettings>,
    ) -> Result<Option<(Vec<u8>, u32, u32)>> {
        if crop_override.is_none() || crop_override == self.doc.last_crop {
            if let Some((_, w, h, buf)) = &self.sync.base_preview_cache {
                return Ok(Some((buf.clone(), *w, *h)));
            }
        }
        let crop = self.active_crop(crop_override);
        let (cw, ch) = self.cropped_source_dimensions(Some(crop))?;
        let scale = (max_edge.max(MIN_REFERENCE_EDGE) as f64 / cw.max(ch).max(1) as f64).min(1.0);
        let pw = ((cw as f64 * scale).round() as u32).max(MIN_REFERENCE_EDGE);
        let ph = ((ch as f64 * scale).round() as u32).max(MIN_REFERENCE_EDGE);
        if self.engine.is_some() && self.doc.decoded.is_some() {
            let mut recipe = self.latest_recipe.as_deref().cloned().unwrap_or_default();
            recipe.params.crop = crop;
            if let Ok(params) = self.prepare_materialized_recipe(&recipe, false) {
                let native_p = self.retouch_native_params(&params);
                let hp = backend_params(
                    self,
                    &masks::strip_halide_vertical_stretch_if_pose(self.doc.analysis.as_deref(), &native_p),
                );
                if let Ok(frame) =
                    run_with_renderer_retry(self, &hp, |engine| engine.render_preview_rgba(pw, ph, &hp))
                {
                    return Ok(Some((frame.rgba, frame.width, frame.height)));
                }
            }
        }
        let Some(decoded) = self.doc.decoded.as_ref() else {
            return Ok(None);
        };
        let rgb = pm_ai::f16_to_rgb8(decoded.width, decoded.height, &decoded.pixels_f16);
        let (sw, sh) = rgb.dimensions();
        if crop == CropSettings::default() {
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
            .frame(pm_engine::crop::SourceSize { width: sw.max(1), height: sh.max(1) })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut rgba = vec![0u8; (pw * ph * 4) as usize];
        for y in 0..ph {
            for x in 0..pw {
                let [sx, sy] = frame.output_to_source([
                    (x as f64 + 0.5) / pw as f64,
                    (y as f64 + 0.5) / ph as f64,
                ]);
                let ix = (sx.floor() as i64).clamp(0, sw as i64 - 1) as u32;
                let iy = (sy.floor() as i64).clamp(0, sh as i64 - 1) as u32;
                let p = rgb.get_pixel(ix, iy).0;
                let off = ((y * pw + x) * 4) as usize;
                rgba[off..off + 4].copy_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        Ok(Some((rgba, pw, ph)))
    }

    /// Render an exact-dimension sRGB reference frame for AI Object / Passerby Removal from an
    /// explicit `Recipe`. Never reuses stale/mismatched `base_preview_cache` and always runs
    /// the full retouch + overlay + prior-repair chain (without manual Liquify, which runs after repair).
    pub(crate) fn render_ai_remove_reference_rgb(
        &mut self,
        recipe: &Recipe,
        target_w: u32,
        target_h: u32,
    ) -> Result<image::RgbImage> {
        let params = self.prepare_materialized_recipe(recipe, false)?;
        let native_p = self.retouch_native_params(&params);
        let hp = backend_params(
            self,
            &masks::strip_halide_vertical_stretch_if_pose(self.doc.analysis.as_deref(), &native_p),
        );
        let (out_w, out_h) = self
            .engine
            .as_ref()
            .context("no photo loaded")?
            .output_size(&hp)?;
        let opts = PreviewOptions {
            max_width: target_w,
            max_height: target_h,
            neutral_compare: false,
        };
        let mut frame =
            self.render_base_preview_frame(recipe, &params, opts, out_w, out_h, false, false)?;
        if frame.width != target_w || frame.height != target_h {
            frame = retouch::fit_frame_to(frame, target_w, target_h);
        }
        crate::overlays::apply_frame_overlays_with_optical(
            &mut frame.rgba,
            frame.width,
            frame.height,
            0,
            0,
            out_w,
            out_h,
            out_w,
            out_h,
            self.doc.analysis.as_deref(),
            &params,
            self.sync.active_optical_lut.clone(), Some((self, recipe)),
        )?;
        if self.tools.repair.is_active() {
            self.tools
                .repair
                .apply_full(&mut frame.rgba, frame.width, frame.height);
        }
        Ok(rgba_slice_to_rgb_image(&frame.rgba, frame.width, frame.height))
    }

    /// Render a single high-resolution local ROI crop (capped at `max_edge`, e.g. 1024px) directly
    /// from the native cropped source so small clutter receives 1:1 sharp context into LaMa 512.
    pub(crate) fn render_ai_remove_hd_roi(
        &mut self,
        recipe: &Recipe,
        rect_norm: [f32; 4],
        max_edge: u32,
    ) -> Result<Option<image::RgbImage>> {
        let params = self.prepare_materialized_recipe(recipe, false)?;
        let native_p = self.retouch_native_params(&params);
        let hp = backend_params(
            self,
            &masks::strip_halide_vertical_stretch_if_pose(self.doc.analysis.as_deref(), &native_p),
        );
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("no photo loaded")?
            .output_size(&hp)?;
        let x0 = ((rect_norm[0].clamp(0.0, 1.0) * full_w as f32).floor() as u32)
            .min(full_w.saturating_sub(1));
        let y0 = ((rect_norm[1].clamp(0.0, 1.0) * full_h as f32).floor() as u32)
            .min(full_h.saturating_sub(1));
        let x1 = ((rect_norm[2].clamp(0.0, 1.0) * full_w as f32).ceil() as u32)
            .clamp(x0 + 1, full_w);
        let y1 = ((rect_norm[3].clamp(0.0, 1.0) * full_h as f32).ceil() as u32)
            .clamp(y0 + 1, full_h);
        let sw = (x1 - x0).max(1);
        let sh = (y1 - y0).max(1);
        let scale = (max_edge as f64 / sw.max(sh).max(1) as f64).min(1.0);
        let out_w = ((sw as f64 * scale).round() as u32).clamp(16, max_edge);
        let out_h = ((sh as f64 * scale).round() as u32).clamp(16, max_edge);

        let mut frame = self.render_viewport_source_slice(
            recipe, &params, full_w, full_h, x0, y0, sw, sh, out_w, out_h, false, false, false,
        )?;
        if self.tools.repair.is_active() {
            let eff_full_w = ((full_w as f64 * (frame.width as f64 / sw as f64)).round() as u32)
                .max(frame.width);
            let eff_full_h = ((full_h as f64 * (frame.height as f64 / sh as f64)).round() as u32)
                .max(frame.height);
            let eff_ox = ((x0 as f64 * (frame.width as f64 / sw as f64)).round() as u32)
                .min(eff_full_w.saturating_sub(frame.width));
            let eff_oy = ((y0 as f64 * (frame.height as f64 / sh as f64)).round() as u32)
                .min(eff_full_h.saturating_sub(frame.height));
            self.tools.repair.apply_region(
                &mut frame.rgba,
                frame.width,
                frame.height,
                eff_ox,
                eff_oy,
                eff_full_w,
                eff_full_h,
            );
        }
        Ok(Some(rgba_slice_to_rgb_image(
            &frame.rgba,
            frame.width,
            frame.height,
        )))
    }

    pub fn auto_straighten(&mut self, recipe: &Recipe) -> Result<f64> {
        let _lease = self.cancel.enter(None)?;
        let light = fast_geometry_recipe(recipe);
        let f = self.render_preview(&light, auto_tool_preview_options())?;
        auto_geometry::straighten_angle(&f.rgba, f.width, f.height)
    }

    pub fn auto_perspective(&mut self, recipe: &Recipe, mode: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        let mut neutral = fast_geometry_recipe(recipe);
        neutral.params.crop.straighten = 0.0;
        neutral.params.crop.rect = pm_engine::crop::CropRect::default();
        neutral.params.crop.aspect = pm_engine::crop::CropAspect::Free;
        neutral.params.keystone_v = 0.0;
        neutral.params.keystone_h = 0.0;
        let f = self.render_preview(&neutral, auto_tool_preview_options())?;
        let est = auto_geometry::estimate_perspective(&f.rgba, f.width, f.height, mode)?;
        Ok(serde_json::to_string(&est)?)
    }

    pub fn pick_point_color(&mut self, x: f64, y: f64, recipe: &Recipe) -> Result<Vec<f64>> {
        let _lease = self.cancel.enter(None)?;
        if !x.is_finite() || !y.is_finite() {
            bail!("point coordinates must be finite");
        }
        let pre = pre_point_color_recipe(recipe);
        let frame = self.render_preview(&pre, auto_tool_preview_options())?;
        let w = frame.width as isize;
        let h = frame.height as isize;
        let cx = (x.clamp(0.0, 1.0) * frame.width.saturating_sub(1) as f64).round() as isize;
        let cy = (y.clamp(0.0, 1.0) * frame.height.saturating_sub(1) as f64).round() as isize;
        // 5x5 neighborhood per-channel median resists high-ISO noise and stray hot pixels.
        let mut rs = [0u8; 25];
        let mut gs = [0u8; 25];
        let mut bs = [0u8; 25];
        let mut n = 0usize;
        for dy in -2..=2 {
            let py = (cy + dy).clamp(0, h - 1) as usize;
            for dx in -2..=2 {
                let px = (cx + dx).clamp(0, w - 1) as usize;
                let off = (py * frame.width as usize + px) * 4;
                rs[n] = frame.rgba[off];
                gs[n] = frame.rgba[off + 1];
                bs[n] = frame.rgba[off + 2];
                n += 1;
            }
        }
        rs[..n].sort_unstable();
        gs[..n].sort_unstable();
        bs[..n].sort_unstable();
        let mid = n / 2;
        let rgb = [
            rs[mid] as f32 / 255.0,
            gs[mid] as f32 / 255.0,
            bs[mid] as f32 / 255.0,
        ];
        let p = PointColor::from_encoded(rgb);
        Ok(vec![
            p.hue as f64, p.chroma as f64, p.lum as f64,
            rgb[0] as f64, rgb[1] as f64, rgb[2] as f64,
        ])
    }
}

/// Strip AI retouch ONNX, overlays, local masks, curves, and heavy S7 effects so
/// `auto_straighten` / `auto_perspective` render a fast `<15 ms` S1+tone proxy.
fn fast_geometry_recipe(recipe: &Recipe) -> Recipe {
    let mut light = Recipe::default();
    let src = &recipe.params;
    let dst = &mut light.params;
    dst.crop = src.crop;
    dst.keystone_v = src.keystone_v;
    dst.keystone_h = src.keystone_h;
    dst.distortion = src.distortion;
    dst.lens_profile_mode = src.lens_profile_mode;
    dst.lens_distortion_amount = src.lens_distortion_amount;
    dst.lens_tca_amount = src.lens_tca_amount;
    dst.lens_vignette_amount = src.lens_vignette_amount;
    dst.lens_auto_crop = src.lens_auto_crop;
    dst.exposure = src.exposure;
    dst.contrast = src.contrast;
    dst.highlights = src.highlights;
    dst.shadows = src.shadows;
    dst.whites = src.whites;
    dst.blacks = src.blacks;
    dst.kelvin = src.kelvin;
    dst.temperature = src.temperature;
    dst.tint = src.tint;
    light.dcp_profile_path = recipe.dcp_profile_path.clone();
    light.lens_profile_override = recipe.lens_profile_override.clone();
    light
}

/// Strip Point Colors and downstream S7 finishing stages (grading, B&W, vignette, curves,
/// fade, glow, grain) so Point Color sampling reads the true pre-perceptual base color.
fn pre_point_color_recipe(recipe: &Recipe) -> Recipe {
    let mut pre = recipe.clone();
    let defaults = Recipe::default();
    pre.params.point_count = 0.0;
    pre.params.point_colors = defaults.params.point_colors;
    pre.params.bw_enabled = 0.0;
    pre.params.color_grading = defaults.params.color_grading;
    pre.params.vignette = 0.0;
    pre.params.parametric_regions = [0.0; 4];
    pre.params.fade = 0.0;
    pre.params.soft_glow = 0.0;
    pre.params.grain_amount = 0.0;
    pre.curves = defaults.curves;
    pre
}

fn auto_tool_preview_options() -> PreviewOptions {
    PreviewOptions {
        max_width: AUTO_TOOL_PREVIEW_EDGE,
        max_height: AUTO_TOOL_PREVIEW_EDGE,
        neutral_compare: false,
    }
}

fn rgba_slice_to_rgb_image(rgba: &[u8], w: u32, h: u32) -> image::RgbImage {
    let mut rgb = image::RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            rgb.put_pixel(x, y, image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]]));
        }
    }
    rgb
}
