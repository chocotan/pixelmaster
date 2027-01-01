//! Region is a display of canonical model material over source pixels, never a new NN canvas.
use super::*;

pub(in crate::retouch) struct ZoomMaterial {
    key: crate::execution::ArtifactKey,
    reference: Vec<u8>,
    canonical: Frame,
    hd_rois: std::sync::OnceLock<Arc<Vec<gpu_compose::PreparedHdRoi>>>,
    #[cfg(feature = "wgpu-backend")]
    gpu: std::sync::OnceLock<Option<(wgpu::Device, gpu_compose::zoom::ZoomProjector)>>,
    #[cfg(feature = "wgpu-backend")]
    zoom_input: std::sync::Mutex<Option<(wgpu::Device, wgpu::Extent3d, wgpu::Texture)>>,
}

impl Session {
    pub(super) fn remember_zoom_material(
        &mut self, recipe: &Recipe, params: &AdjustParams, full: [u32; 2],
        canonical: Frame, reference: Vec<u8>,
    ) -> Result<()> {
        if let Some(key) = self.zoom_key(recipe, params, full)? {
            self.retouch.zoom_material = Some(Arc::new(ZoomMaterial {
                key, reference, canonical,
                hd_rois: Default::default(),
                #[cfg(feature = "wgpu-backend")]
                gpu: Default::default(),
                #[cfg(feature = "wgpu-backend")]
                zoom_input: Default::default(),
            }));
        }
        Ok(())
    }

    // A cached correction must match both the requested recipe and the *current*
    // base/stage generations: HD face detail is borrowed from the latter below.
    fn zoom_key(&self, recipe: &Recipe, params: &AdjustParams, full: [u32; 2])
        -> Result<Option<crate::execution::ArtifactKey>>
    {
        let Some(cache) = &self.retouch.caches[View::Preview.slot()] else { return Ok(None) };
        let mut recipe = recipe.clone();
        recipe.params = without_skin_texture(recipe.params);
        let params = without_skin_texture(*params);
        let scope = self.render_preview_material_identity(
            &params, self.config.retouch_models_dir.as_deref(), true,
        )?;
        let tags = cache.stages.iter().map(|s| s.as_ref().map_or(0, |s| s.gpu_tag)).collect::<Vec<_>>();
        let r_hash = crate::structured_hash::recipe_hash(&recipe)?;
        Ok(Some(crate::structured_hash::fast_artifact_key(
            "retouch/zoom-material",
            2,
            &(&scope.0, r_hash, &params, full, &cache.key, &tags),
        )?))
    }
}

fn without_skin_texture(mut p: AdjustParams) -> AdjustParams {
    p.skin_glow = 0.;
    p.skin_texture = 0.;
    p.skin_clarity = 0.;
    p.skin_texture_overrides.fill(None);
    p
}

/// Keep skin texture native on the display canvas; other S3 stages still use canonical statistics.
pub(super) fn display_source_params(mut params: AdjustParams) -> Option<AdjustParams> {
    let controls = [
        &mut params.skin_smooth, &mut params.neutral_gray_stereoscopic,
        &mut params.blemish, &mut params.dark_circle, &mut params.deoil,
        &mut params.face_skin_uniform, &mut params.body_skin_uniform,
        &mut params.face_hl_smooth, &mut params.retouch_body_hlsmooth,
        &mut params.face_moisturize, &mut params.body_moisturize,
    ];
    if !controls.iter().any(|v| v.abs() > 0.00001) { return None; }
    for value in controls { *value = 0.0; }
    Some(params)
}

impl Session {
    pub(super) fn render_canonical_retouch_region(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        native_params: AdjustParams,
        interactive: bool,
        full_extent: [u32; 2],
        rect: [u32; 4],
    ) -> Result<Frame> {
        self.render_canonical_retouch_region_on_canvas(
            recipe,
            params,
            native_params,
            interactive,
            full_extent,
            full_extent,
            rect,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_canonical_retouch_region_on_canvas(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        native_params: AdjustParams,
        interactive: bool,
        full_extent: [u32; 2],
        display_canvas: [u32; 2],
        [x, y, width, height]: [u32; 4],
    ) -> Result<Frame> {
        anyhow::ensure!(
            width > 0 && height > 0
                && x.checked_add(width).is_some_and(|end| end <= display_canvas[0])
                && y.checked_add(height).is_some_and(|end| end <= display_canvas[1]),
            "retouch display region exceeds display canvas"
        );
        let canonical_extent = preview_extent(full_extent[0], full_extent[1]);
        let trace = std::env::var_os("PM_DESKTOP_TRACE").is_some();
        let started = Instant::now();
        let cached = if !interactive && self.retouch.zoom_material.is_some() {
            let key = self.zoom_key(recipe, params, full_extent)?;
            self.retouch.zoom_material.as_ref().filter(|m| Some(&m.key) == key.as_ref()).cloned()
        } else { None };
        let hit = cached.is_some();
        let mut interactive_warp_hit = false;
        let canonical = if hit { None } else {
            let mut model_recipe = recipe.clone();
            model_recipe.params = without_skin_texture(model_recipe.params);
            let frame = self.render_retouch_models_for_target(
                &model_recipe, &without_skin_texture(*params), View::Preview, interactive, Some(canonical_extent),
            )?;
            interactive_warp_hit = self.diagnostics.timings.cache_status == "interactive_warp_hit";
            Some(frame)
        };
        apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
        let source_params = display_source_params(native_params).unwrap_or(native_params);
        let hp = backend_params(self, &crate::masks::strip_halide_vertical_stretch_if_pose(
            self.doc.analysis.as_deref(), &source_params,
        ));
        let material = if let Some(m) = cached { m } else {
            let canonical = canonical.context("missing canonical retouch output")?;
            let reference_params = without_skin_texture(hp);
            let reference = run_with_renderer_retry(self, &reference_params, |engine| {
                engine.render_preview_rgba(canonical_extent.0, canonical_extent.1, &reference_params)
            })?;
            anyhow::ensure!((reference.width, reference.height) == (canonical.width, canonical.height),
                "retouch region reference extent mismatch");
            let key = self.zoom_key(recipe, params, full_extent)?.context("missing retouch base")?;
            let material = Arc::new(ZoomMaterial {
                key, canonical, reference: reference.rgba,
                hd_rois: Default::default(),
                #[cfg(feature = "wgpu-backend")]
                gpu: Default::default(),
                #[cfg(feature = "wgpu-backend")]
                zoom_input: Default::default(),
            });
            if !interactive { self.retouch.zoom_material = Some(material.clone()); }
            material
        };
        let prepared = Instant::now();
        let source = run_with_renderer_retry(self, &hp, |engine| {
            // A single viewport submission avoids serializing several small GPU readbacks.
            // Keep the existing tiled fallback for large or budget-constrained rasters.
            if (width > 2560 || height > 2560) && width as u64 * height as u64 <= 12 * 1024 * 1024
                && pm_render_contract::RenderExtent::preview(width, height).is_ok()
                && engine.supports_scaled_region()
            {
                let single = if display_canvas == full_extent {
                    engine.render_region_rgba(x, y, width, height, &hp)
                } else {
                    engine.render_scaled_region_rgba(display_canvas[0], display_canvas[1], x, y, width, height, &hp)
                };
                match single {
                    Ok(frame) => return Ok(frame),
                    Err(err) if err.chain().any(|cause| {
                        let text = cause.to_string();
                        text.contains("budget") || text.contains("384 MiB")
                    }) => (),
                    Err(err) => return Err(err),
                }
            }
            if display_canvas == full_extent {
                render_base_region(engine, x, y, width, height, &hp)
            } else {
                base::render_base_scaled_region(
                    engine,
                    display_canvas[0],
                    display_canvas[1],
                    x,
                    y,
                    width,
                    height,
                    &hp,
                )
            }
        })?;
        self.cancel.check()?;
        anyhow::ensure!(
            (source.width, source.height) == (width, height),
            "retouch region source/reference extent mismatch"
        );
        let sampled = Instant::now();
        let strengths = self.retouch_degrees(params);
        let sub = SparseSubParams::from_params(params);
        let native_hyq = strengths[StageId::EyeDarkCircles.index()] > 0.0
            && features::Hyq::enabled(self.config.retouch_models_dir.as_deref());
        let native_qyd = strengths[StageId::EyeBag.index()] > 0.0;
        let native_qyg = strengths[StageId::FaceDeoil.index()] > 0.0
            && features::QygV21::enabled(self.config.retouch_models_dir.as_deref());
        let native_eyelid = strengths[StageId::EyelidEnhance.index()] > 0.0
            && features::EyelidV2::enabled(self.config.retouch_models_dir.as_deref());
        let native_skin_db_flat = strengths[StageId::FaceNeutralGrayFlat.index()] > 0.0;
        let native_skin_db_stereo = strengths[StageId::FaceNeutralGrayStereo.index()] > 0.0;
        let native_sxb_fold = strengths[StageId::DoubleChin.index()] > 0.0
            && features::SxbV2::enabled(self.config.retouch_models_dir.as_deref());
        let native_sxb_shadow = strengths[StageId::DoubleChinShadow.index()] > 0.0;
        let native_jw = strengths[StageId::NeckWrinkles.index()] > 0.0
            && features::JwV6::enabled(self.config.retouch_models_dir.as_deref());
        let wrinkles323_on =
            features::Wrinkles323Stage::enabled(self.config.retouch_models_dir.as_deref());
        let native_wrinkles323 = wrinkles323_on
            && [
                StageId::CrowFeet, StageId::ForeheadWrinkles, StageId::FrownWrinkles, StageId::NasalWrinkles,
                StageId::CheekWrinkles, StageId::PerioralWrinkles, StageId::NasolabialFolds, StageId::MarionetteLines,
            ]
            .iter()
            .any(|id| strengths[id.index()] > 0.0);
        let native_cw = strengths[StageId::LipWrinkles.index()] > 0.0
            && features::CwV6::enabled(self.config.retouch_models_dir.as_deref());
        let native_textured = strengths[StageId::FaceTexturedSmooth.index()] != 0.0;
        let native_hair = strengths[StageId::HairSmooth.index()] > 0.0;
        let native_jawline = strengths[StageId::JawlineEnhance.index()] > 0.0;
        let native_teeth = features::Teeth::active(self.retouch.caches[View::Preview.slot()].as_ref(), &strengths);
        let glasses_degree = strengths[StageId::GlassesGlare.index()];
        let native_glasses = features::Glasses::active(self.retouch.caches[View::Preview.slot()].as_ref(), glasses_degree);
        let any_native = !native_teeth.is_empty()
            || native_glasses
            || native_hyq
            || native_qyd
            || native_qyg
            || native_eyelid
            || native_skin_db_flat
            || native_skin_db_stereo
            || native_sxb_fold
            || native_sxb_shadow
            || native_jw
            || native_wrinkles323
            || native_cw
            || native_textured
            || native_hair
            || native_jawline;
        let only_native = any_native
            && strengths.iter().enumerate().all(|(i, &s)| {
                s == 0.0
                    || (native_hyq && i == StageId::EyeDarkCircles.index())
                    || (native_qyd && i == StageId::EyeBag.index())
                    || (native_qyg && i == StageId::FaceDeoil.index())
                    || (native_eyelid && i == StageId::EyelidEnhance.index())
                    || (native_skin_db_flat && i == StageId::FaceNeutralGrayFlat.index())
                    || (native_skin_db_stereo && i == StageId::FaceNeutralGrayStereo.index())
                    || (native_sxb_fold && i == StageId::DoubleChin.index())
                    || (native_sxb_shadow && i == StageId::DoubleChinShadow.index())
                    || (native_jw && i == StageId::NeckWrinkles.index())
                    || (wrinkles323_on
                        && StageId::from_index(i)
                            .and_then(features::Wrinkle323Zone::from_stage_id)
                            .is_some())
                    || (native_cw && i == StageId::LipWrinkles.index())
                    || (native_textured && i == StageId::FaceTexturedSmooth.index())
                    || (native_hair && i == StageId::HairSmooth.index())
                    || native_teeth.contains(&i)
                    || (native_glasses && i == StageId::GlassesGlare.index())
                    || (native_jawline && i == StageId::JawlineEnhance.index())
            });
        let has_l3 = if only_native && params.makeup_protect <= 0.5 {
            recipe_has_l3_grading(
                recipe,
                &native_params,
                native_hyq,
                strengths[StageId::FaceDeoil.index()] > 0.0,
                strengths[StageId::EyeWhiten.index()] > 0.0,
                strengths[StageId::BodySkinUnify.index()] > 0.0,
            )?
        } else {
            true
        };
        if only_native && !has_l3 && params.makeup_protect <= 0.5 && !interactive_warp_hit {
            let mut output = source;
            let cancel = self.cancel.clone();
            let preview_cache = self.retouch.caches[View::Preview.slot()]
                .as_mut()
                .context("native preview cache unavailable for region")?;
            if native_hyq {
                let deg = strengths[StageId::EyeDarkCircles.index()];
                let Some(Stage { data: StageData::Hyq(data), .. }) =
                    preview_cache.stages[StageId::EyeDarkCircles.index()].as_mut() else {
                    bail!("native HYQ material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_qyd {
                let deg = strengths[StageId::EyeBag.index()];
                let Some(Stage { data: StageData::Qyd(data), .. }) =
                    preview_cache.stages[StageId::EyeBag.index()].as_mut() else {
                    bail!("native Qyd material unavailable for region");
                };
                data.apply(deg, sub.wocan_keep, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_textured {
                let deg = strengths[StageId::FaceTexturedSmooth.index()];
                let Some(Stage { data: StageData::Textured(data), .. }) =
                    preview_cache.stages[StageId::FaceTexturedSmooth.index()].as_mut() else {
                    bail!("native Textured material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_hair {
                let deg = strengths[StageId::HairSmooth.index()];
                let Some(Stage { data: StageData::HairSmooth(data), .. }) =
                    preview_cache.stages[StageId::HairSmooth.index()].as_mut() else {
                    bail!("native HairSmooth material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_sxb_fold {
                let deg = strengths[StageId::DoubleChin.index()];
                let Some(Stage { data: StageData::SxbV2Fold(data), .. }) =
                    preview_cache.stages[StageId::DoubleChin.index()].as_mut() else {
                    bail!("native SxbV2Fold material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_jawline {
                let deg = strengths[StageId::JawlineEnhance.index()];
                let Some(Stage { data: StageData::Jawline(data), .. }) =
                    preview_cache.stages[StageId::JawlineEnhance.index()].as_mut() else {
                    bail!("native Jawline material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_sxb_shadow {
                let deg = strengths[StageId::DoubleChinShadow.index()];
                let Some(Stage { data: StageData::SxbV2Shadow(data), .. }) =
                    preview_cache.stages[StageId::DoubleChinShadow.index()].as_mut() else {
                    bail!("native SxbV2Shadow material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_jw {
                let deg = strengths[StageId::NeckWrinkles.index()];
                let Some(Stage { data: StageData::JwV6(data), .. }) =
                    preview_cache.stages[StageId::NeckWrinkles.index()].as_mut() else {
                    bail!("native JwV6 material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_wrinkles323 {
                for id in [
                    StageId::CrowFeet, StageId::ForeheadWrinkles, StageId::FrownWrinkles, StageId::NasalWrinkles,
                    StageId::CheekWrinkles, StageId::PerioralWrinkles, StageId::NasolabialFolds, StageId::MarionetteLines,
                ] {
                    let deg = strengths[id.index()];
                    if deg <= 0.0 {
                        continue;
                    }
                    let Some(Stage { data: StageData::Wrinkles323(data), .. }) =
                        preview_cache.stages[id.index()].as_mut() else {
                        bail!("native Wrinkles323 material unavailable for region");
                    };
                    data.apply(deg, sub, &cancel)?;
                    data.project(&mut output, display_canvas, [x, y], &cancel)?;
                }
            }
            if native_cw {
                let deg = strengths[StageId::LipWrinkles.index()];
                let Some(Stage { data: StageData::CwV6(data), .. }) =
                    preview_cache.stages[StageId::LipWrinkles.index()].as_mut() else {
                    bail!("native CwV6 material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_skin_db_flat {
                let deg = strengths[StageId::FaceNeutralGrayFlat.index()];
                let Some(Stage { data: StageData::SkinDbFlat(data), .. }) =
                    preview_cache.stages[StageId::FaceNeutralGrayFlat.index()].as_mut() else {
                    bail!("native SkinDbFlat material unavailable for region");
                };
                data.apply(deg, sub, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_skin_db_stereo {
                let deg = strengths[StageId::FaceNeutralGrayStereo.index()];
                let Some(Stage { data: StageData::SkinDbStereo(data), .. }) =
                    preview_cache.stages[StageId::FaceNeutralGrayStereo.index()].as_mut() else {
                    bail!("native SkinDbStereo material unavailable for region");
                };
                data.apply(deg, sub, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_qyg {
                let deg = strengths[StageId::FaceDeoil.index()];
                let Some(Stage { data: StageData::QygV21(data), .. }) =
                    preview_cache.stages[StageId::FaceDeoil.index()].as_mut() else {
                    bail!("native QygV21 material unavailable for region");
                };
                data.apply(deg, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            if native_eyelid {
                let deg = strengths[StageId::EyelidEnhance.index()];
                let Some(Stage { data: StageData::EyelidV2(data), .. }) =
                    preview_cache.stages[StageId::EyelidEnhance.index()].as_mut() else {
                    bail!("native EyelidV2 material unavailable for region");
                };
                data.apply(deg, sub, &cancel)?;
                data.project(&mut output, display_canvas, [x, y], &cancel)?;
            }
            features::Teeth::project_frame(preview_cache, &native_teeth, &strengths,
                &mut output, display_canvas, [x, y], &cancel)?;
            if native_glasses {
                features::Glasses::project_frame(preview_cache, glasses_degree, &mut output, display_canvas, [x, y], &cancel)?;
            }
            return Ok(output);
        }
        let preview_cache = self.retouch.caches[View::Preview.slot()].as_ref();
        let prepared_hd = preview_cache.map(|c| {
            material.hd_rois.get_or_init(|| {
                let hd_details = gpu_compose::high_res_roi_details(c, &strengths, sub);
                Arc::new(gpu_compose::prepare_hd_rois(
                    &hd_details,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::INFINITY,
                ))
            })
        });
        let l1_base_rgba = preview_cache.map(|c| c.base.rgba.as_slice());
        let mut output = gpu_compose::project_region_residual_with_prepared_hd_rois(
            &material.reference,
            l1_base_rgba,
            &material.canonical,
            source,
            display_canvas,
            [x, y],
            &[],
            prepared_hd.map(|arc| arc.as_slice()),
            preview_cache.and_then(|c| gpu_compose::flyaway_guide(c, &strengths)),
            preview_cache.and_then(|c| features::GarmentGuard::new(c, &strengths, sub)),
        )?;
        if trace {
            eprintln!("[zoom-stage] hit={hit} setup_ms={:.3} source_ms={:.3} project_ms={:.3}",
                (prepared-started).as_secs_f64()*1000., (sampled-prepared).as_secs_f64()*1000.,
                sampled.elapsed().as_secs_f64()*1000.);
        }
        self.cancel.check()?;
        output.gpu_ms = self.diagnostics.timings.backend_wall_ms;
        self.diagnostics.timings.cache_status = "canonical_region_material".into();
        Ok(output)
    }
}

#[cfg(feature = "wgpu-backend")]
impl Session {
    /// Stage the already-composited portrait for subsequent display-only zooms.
    /// No inference, resolution changes or source raster generation are allowed here.
    pub fn warm_zoom_display(&self, recipe: &Recipe, device: &wgpu::Device) {
        if self.owns_renderer || self.tools.is_active() || recipe.params.retouch_textured_smooth > 1.0 || recipe.params.retouch_hair_smooth > 0.0
            || recipe.params.clothes_bands() != [[0.0; 2]; 2]
            || recipe.params.retouch_eye_bag > 0.1
            || recipe.params.retouch_jawline > 0.0
            || features::Glasses::active(self.retouch.caches[View::Preview.slot()].as_ref(), recipe.params.retouch_glasses_glare)
            || ((recipe.params.retouch_teeth_blemish > 0.0 || recipe.params.retouch_teeth_edge > 0.0)
                && !features::Teeth::active(self.retouch.caches[View::Preview.slot()].as_ref(), &self.retouch_degrees(&recipe.params)).is_empty())
            || (recipe.params.dark_circle > 0.1 && features::Hyq::enabled(self.config.retouch_models_dir.as_deref()))
            || (recipe.params.deoil > 0.0 && features::QygV21::enabled(self.config.retouch_models_dir.as_deref()))
            || (recipe.params.retouch_eyelid > 0.0 && features::EyelidV2::enabled(self.config.retouch_models_dir.as_deref()))
            || recipe.params.retouch_neutral_gray > 0.0
            || (recipe.params.skin_smooth > 0.0
                && features::SkinDbStage::enabled(self.config.retouch_models_dir.as_deref(), pm_ai::skin_db::Role::Flat768))
            || ((recipe.params.neutral_gray_stereoscopic > 0.0
                || recipe.params.retouch_feature_lighting > 0.0
                || recipe.params.retouch_contour_lighting > 0.0)
                && features::SkinDbStage::enabled(self.config.retouch_models_dir.as_deref(), pm_ai::skin_db::Role::Stereo768))
            || (recipe.params.retouch_double_chin > 0.0
                && features::SxbV2::enabled(self.config.retouch_models_dir.as_deref()))
            || (recipe.params.retouch_neck_wrinkles > 0.0
                && features::JwV6::enabled(self.config.retouch_models_dir.as_deref()))
            || ((recipe.params.retouch_nasolabial_folds > 0.0
                || recipe.params.retouch_nasolabial_folds_left > 0.0
                || recipe.params.retouch_nasolabial_folds_right > 0.0
                || recipe.params.retouch_forehead_wrinkles > 0.0
                || recipe.params.retouch_crow_feet > 0.0
                || recipe.params.retouch_marionette_lines > 0.0
                || recipe.params.retouch_frown_wrinkles > 0.0
                || recipe.params.retouch_nasal_wrinkles > 0.0
                || recipe.params.retouch_cheek_wrinkles > 0.0
                || recipe.params.retouch_perioral_wrinkles > 0.0)
                && features::Wrinkles323Stage::enabled(self.config.retouch_models_dir.as_deref()))
            || (recipe.params.retouch_lip_wrinkles > 0.0
                && features::CwV6::enabled(self.config.retouch_models_dir.as_deref()))
        { return; }
        let Some(material) = self.retouch.zoom_material.as_ref() else { return };
        if material.gpu.get().is_some() { return; }
        let Some(params) = self.sync.last_params.as_ref() else { return };
        let Some(cache) = self.retouch.caches[View::Preview.slot()].as_ref() else { return };
        let Ok(Some(full)) = self.engine.as_ref().map(|e| e.output_size(&backend_params(self, params))).transpose() else { return };
        if self.zoom_key(recipe, params, [full.0, full.1]).ok().flatten().as_ref() != Some(&material.key) { return; }
        material.gpu.get_or_init(|| {
            let strengths = self.retouch_degrees(params);
            let sub = SparseSubParams::from_params(params);
            let details = gpu_compose::high_res_roi_details(cache, &strengths, sub);
            let guide = gpu_compose::flyaway_guide(cache, &strengths);
            gpu_compose::zoom::ZoomProjector::new(device, &material.reference, &cache.base.rgba, &material.canonical, &details, guide)
                .map(|p| (device.clone(), p))
        });
    }

    pub(crate) fn project_zoom_display(
        &self, recipe: &Recipe, params: &AdjustParams, full: [u32; 2],
        tile: ([u32; 2], [u32; 4]), target: &wgpu::Texture, device: &wgpu::Device, queue: &wgpu::Queue,
    ) -> Result<bool> {
        if params.retouch_textured_smooth > 1.0 || params.retouch_hair_smooth > 0.0
            || params.clothes_bands() != [[0.0; 2]; 2]
            || params.retouch_eye_bag > 0.1
            || params.retouch_jawline > 0.0
            || features::Glasses::active(self.retouch.caches[View::Preview.slot()].as_ref(), params.retouch_glasses_glare)
            || ((params.retouch_teeth_blemish > 0.0 || params.retouch_teeth_edge > 0.0)
                && !features::Teeth::active(self.retouch.caches[View::Preview.slot()].as_ref(), &self.retouch_degrees(params)).is_empty())
            || (params.dark_circle > 0.1 && features::Hyq::enabled(self.config.retouch_models_dir.as_deref()))
            || (params.deoil > 0.0 && features::QygV21::enabled(self.config.retouch_models_dir.as_deref()))
            || (params.retouch_eyelid > 0.0 && features::EyelidV2::enabled(self.config.retouch_models_dir.as_deref()))
            || params.retouch_neutral_gray > 0.0
            || (params.skin_smooth > 0.0
                && features::SkinDbStage::enabled(self.config.retouch_models_dir.as_deref(), pm_ai::skin_db::Role::Flat768))
            || ((params.neutral_gray_stereoscopic > 0.0
                || params.retouch_feature_lighting > 0.0
                || params.retouch_contour_lighting > 0.0)
                && features::SkinDbStage::enabled(self.config.retouch_models_dir.as_deref(), pm_ai::skin_db::Role::Stereo768))
            || (params.retouch_double_chin > 0.0
                && features::SxbV2::enabled(self.config.retouch_models_dir.as_deref()))
            || (params.retouch_neck_wrinkles > 0.0
                && features::JwV6::enabled(self.config.retouch_models_dir.as_deref()))
            || ((params.retouch_nasolabial_folds > 0.0
                || params.retouch_nasolabial_folds_left > 0.0
                || params.retouch_nasolabial_folds_right > 0.0
                || params.retouch_forehead_wrinkles > 0.0
                || params.retouch_crow_feet > 0.0
                || params.retouch_marionette_lines > 0.0
                || params.retouch_frown_wrinkles > 0.0
                || params.retouch_nasal_wrinkles > 0.0
                || params.retouch_cheek_wrinkles > 0.0
                || params.retouch_perioral_wrinkles > 0.0)
                && features::Wrinkles323Stage::enabled(self.config.retouch_models_dir.as_deref()))
            || (params.retouch_lip_wrinkles > 0.0
                && features::CwV6::enabled(self.config.retouch_models_dir.as_deref()))
        { return Ok(false); }
        let native = self.retouch_native_params(params);
        let source_params = display_source_params(native).unwrap_or(native);
        let hp = backend_params(self, &crate::masks::strip_halide_vertical_stretch_if_pose(
            self.doc.analysis.as_deref(), &source_params,
        ));
        let engine = self.engine.as_deref().context("display renderer unavailable")?;
        if !self.retouch_enabled(params) {
            // Native beauty still needs its full-canvas statistics.
            if display_source_params(native).is_some() { return Ok(false); }
            match engine.render_display(target, &hp, Some(tile)) {
                Ok(()) => return Ok(true),
                Err(err) if err.downcast_ref::<pm_engine::DisplayRoiNotResident>().is_some() => {
                    return Ok(false);
                }
                Err(err) => return Err(err),
            }
        }
        let Some(material) = &self.retouch.zoom_material else { return Ok(false) };
        if tile.0[0] < material.canonical.width || tile.0[1] < material.canonical.height
            || self.zoom_key(recipe, params, full)?.as_ref() != Some(&material.key)
        { return Ok(false); }
        let Some(Some((owner, gpu))) = material.gpu.get() else { return Ok(false) };
        if owner != device { return Ok(false); }
        let target_size = target.size();
        let input = {
            let mut slot = material.zoom_input.lock().unwrap_or_else(|e| e.into_inner());
            let reuse = slot
                .as_ref()
                .filter(|(d, sz, _)| d == device && *sz == target_size)
                .map(|(_, _, tex)| tex.clone());
            if let Some(tex) = reuse {
                tex
            } else {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Zoom source before retouch"),
                    size: target_size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                *slot = Some((device.clone(), target_size, tex.clone()));
                tex
            }
        };
        match engine.render_display(&input, &hp, Some(tile)) {
            Ok(()) => {}
            Err(err) if err.downcast_ref::<pm_engine::DisplayRoiNotResident>().is_some() => {
                return Ok(false);
            }
            Err(err) => return Err(err),
        }
        gpu.submit(device, queue, &input, target, tile.0, [tile.1[0], tile.1[1]]);
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
