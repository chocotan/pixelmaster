//! Full-canvas histogram identity, computation and asynchronous publication.

use crate::*;

impl Session {
    pub(crate) fn invalidate_global_histogram(&mut self) {
        self.histogram_cache = None;
        // In-flight workers own the old slot and cannot publish into the new edit.
        self.async_histogram = Arc::default();
    }

    pub fn cached_global_histogram(&self) -> Option<GlobalHistogramResult> {
        if let Some(cached) = &self.histogram_cache {
            return Some(cached.clone());
        }
        self.async_histogram
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub(crate) fn histogram_identity_digests(
        &self,
        recipe: &Recipe,
    ) -> Result<(String, String, String)> {
        let source_digest = self
            .doc
            .source_sha256
            .map(|sha| sha.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .unwrap_or_else(|| {
                self.doc
                    .path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default()
            });
        // Histogram lookup also runs before prepare_recipe(), so resolve the
        // requested inputs rather than borrowing the last displayed frame.
        let luts = crate::lut_inputs::LutInputs::capture(recipe)?;
        let recipe_digest = format!("{:016x}", luts.recipe_hash(recipe)?);
        let geom_digest = format!(
            "{:016x}",
            structured_hash::structured_hash(&(
                self.retouch_revision.load(Ordering::Acquire),
                self.tools.repair.revision(),
                self.tools.liquify.revision(),
                retouch::l1_params(&recipe.params),
                recipe.dcp_profile_path.as_deref(),
                recipe.dcp_profile_path.as_deref()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| self.cache_hub.dcp_sha256(p)).transpose()?,
                recipe.lens_profile_override.as_deref(),
            ))?
        );
        Ok((source_digest, recipe_digest, geom_digest))
    }

    /// Dedicated mip-3 global histogram computation completely decoupled from local/region
    /// viewport renders so region tiles NEVER wipe or compute stale partial histograms.
    pub fn compute_global_histogram(&mut self, recipe: &Recipe) -> Result<GlobalHistogramResult> {
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        let _lease = self.cancel.enter(None)?;
        let (source_digest, recipe_digest, geometry_digest) =
            self.histogram_identity_digests(recipe)?;
        if let Some(hit) = &self.histogram_cache {
            if hit.source_digest == source_digest
                && hit.recipe_digest == recipe_digest
                && hit.geometry_digest == geometry_digest
            {
                return Ok(hit.clone());
            }
        }
        if let Some(hit) = self
            .async_histogram
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .filter(|h| {
                h.source_digest == source_digest
                    && h.recipe_digest == recipe_digest
                    && h.geometry_digest == geometry_digest
            })
            .cloned()
        {
            self.histogram_cache = Some(hit.clone());
            return Ok(hit);
        }

        let hist_started = Instant::now();
        let params = self.prepare_recipe(recipe, false)?;
        let hist_native =
            retouch::without_retouch_model_params(params, true, true, true, true);
        let hist_hp = pipeline::backend_params(
            self,
            &crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &hist_native,
            ),
        );
        pipeline::apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&hist_hp)?;
        let long = full_w.max(full_h).max(1);
        let scale = (256.0 / long as f64).min(1.0);
        let tw = ((full_w as f64 * scale).round() as u32).max(1);
        let th = ((full_h as f64 * scale).round() as u32).max(1);
        let mut frame = pipeline::run_with_renderer_retry(self, &hist_hp, |engine| {
            engine.render_preview_rgba(tw, th, &hist_hp)
        })?;
        self.tools.repair.apply_for_histogram(&mut frame.rgba, frame.width, frame.height);
        if self.tools.liquify.is_active() {
            frame.rgba = self.tools.liquify.warp_rgba_full(&frame.rgba, frame.width, frame.height, true);
        }
        let (bins_r, bins_g, bins_b, bins_luma) =
            masks::histogram_rgba_bins(&frame.rgba, frame.width, frame.height);
        let result = GlobalHistogramResult {
            bins_r,
            bins_g,
            bins_b,
            bins_luma,
            source_digest,
            recipe_digest,
            geometry_digest,
            mip_level: 3,
            sample_width: frame.width,
            sample_height: frame.height,
            histogram_ms: hist_started.elapsed().as_secs_f64() * 1000.0,
        };
        self.histogram_cache = Some(result.clone());
        *self
            .async_histogram
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(result.clone());
        Ok(result)
    }

    /// Asynchronously extract a mip-3 global histogram from an already-rendered full-canvas frame,
    /// stamped with `(source_digest, recipe_digest, geometry_digest)`.
    pub fn schedule_global_histogram_from_frame(
        &mut self,
        recipe: &Recipe,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<()> {
        let (source_digest, recipe_digest, geometry_digest) =
            self.histogram_identity_digests(recipe)?;
        if self.histogram_cache.as_ref().is_some_and(|h| {
            h.source_digest == source_digest
                && h.recipe_digest == recipe_digest
                && h.geometry_digest == geometry_digest
        }) {
            return Ok(());
        }
        let target = self.async_histogram.clone();
        let cancel = self.cancel.clone();
        let stamp = self.cancel.capture();
        let owned = rgba.to_vec();
        let _ = std::thread::Builder::new()
            .name("pm-mip3-histogram".into())
            .spawn(move || {
                if cancel.check_stamp(&stamp).is_err() {
                    return;
                }
                let t0 = Instant::now();
                let long = width.max(height).max(1);
                let (sw, sh, sample_buf) = if long > 256 {
                    let s = 256.0 / long as f64;
                    let tw = ((width as f64 * s).floor() as u32).max(1);
                    let th = ((height as f64 * s).floor() as u32).max(1);
                    let fitted = retouch::fit_frame_to(
                        pm_engine::Frame {
                            width,
                            height,
                            rgba: owned,
                            gpu_ms: 0.0,
                            mip: 0,
                        },
                        tw,
                        th,
                    );
                    (fitted.width, fitted.height, fitted.rgba)
                } else {
                    (width, height, owned)
                };
                let (bins_r, bins_g, bins_b, bins_luma) =
                    masks::histogram_rgba_bins(&sample_buf, sw, sh);
                if cancel.check_stamp(&stamp).is_err() {
                    return;
                }
                let res = GlobalHistogramResult {
                    bins_r,
                    bins_g,
                    bins_b,
                    bins_luma,
                    source_digest,
                    recipe_digest,
                    geometry_digest,
                    mip_level: 3,
                    sample_width: sw,
                    sample_height: sh,
                    histogram_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
                *target.lock().unwrap_or_else(|p| p.into_inner()) = Some(res);
            });
        Ok(())
    }
}
