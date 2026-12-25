use super::*;
use std::sync::Mutex;

type PreviewCalls = Arc<Mutex<Vec<(u32, u32, bool)>>>;

struct SourceBackend {
    inner: Box<dyn RenderBackend>,
    source: Frame,
    previews: PreviewCalls,
}

impl pm_engine::backend::RawDenoiseBackend for SourceBackend {}
impl RenderBackend for SourceBackend {
    fn backend_identity(&self) -> &pm_render_contract::GpuIdentity { self.inner.backend_identity() }
    fn renderer_state(&self) -> Result<pm_render_contract::RendererState> { self.inner.renderer_state() }
    fn load_source(&self, _: &pm_engine::DecodedImage) -> Result<()> { Ok(()) }
    fn source_size(&self) -> Option<(u32, u32)> { Some((self.source.width, self.source.height)) }
    fn source_identity(&self) -> Option<(u64, u64)> { Some((1, 1)) }
    fn output_size(&self, _: &AdjustParams) -> Result<(u32, u32)> { Ok((self.source.width, self.source.height)) }
    fn set_curve_points(&self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        self.inner.set_curve_points(channel, points)
    }
    fn render_preview_rgba(&self, w: u32, h: u32, params: &AdjustParams) -> Result<Frame> {
        self.previews.lock().unwrap().push((w, h, params.face_hl_smooth != 0.0));
        Ok(grade(fit_frame_to(copy(&self.source), w, h), params))
    }
    fn render_region_rgba(&self, x: u32, y: u32, w: u32, h: u32, params: &AdjustParams) -> Result<Frame> {
        Ok(grade(Frame {
            width: w, height: h, rgba: crop_rgba_slice(&self.source.rgba, self.source.width, [x, y, w, h]),
            gpu_ms: 0.0, mip: 0,
        }, params))
    }
    fn export_rgba(&self, params: &AdjustParams) -> Result<Frame> {
        Ok(grade(copy(&self.source), params))
    }
}

fn copy(frame: &Frame) -> Frame {
    Frame { width: frame.width, height: frame.height, rgba: frame.rgba.clone(), gpu_ms: 0.0, mip: 0 }
}

fn grade(mut frame: Frame, params: &AdjustParams) -> Frame {
    // A global native effect depends on its full work canvas, so a local rerun is observably wrong.
    let global = params.face_hl_smooth / 100.0 * frame.height as f32 / 4.0;
    for pixel in frame.rgba.chunks_exact_mut(4) {
        for value in &mut pixel[..3] {
            *value = (*value as f32 + params.exposure * 10.0 + global).round().clamp(0.0, 255.0) as u8;
        }
    }
    frame
}

fn semantic_analysis() -> Arc<crate::PhotoAnalysis> {
    let (w, h) = (96u32, 128u32);
    let mut bank = vec![0; (w * h) as usize * 68];
    for pixel in bank.chunks_exact_mut(68) { pixel[3] = 255; }
    Arc::new(crate::PhotoAnalysis {
        context: pm_ai::AIContext { faces: vec![pm_ai::Face {
            bbox: [24.0, 16.0, 72.0, 64.0], score: 1.0, kps: [[0.0; 2]; 5],
            landmarks: vec![], landmarks_194: None, visibility_142: None, pose_euler: None, skin_tone: [0.5; 3],
            person_id: None, instance_id: None, regions: None,
        }], ..Default::default() },
        source_width: w, source_height: h, proxy_width: w, proxy_height: h,
        person_count: 1, face_mask_rgba: None, local_tone_bank: Some(bank), hat_mask: None, fine_masks: Default::default(),
        retouch_patches: vec![], slot_faces: [0, -1, -1, -1],
        person_previews: std::array::from_fn(|_| None), face_flows: vec![],
        face_smooth_flows: vec![], body_slim_flows: vec![], body_shaping_materials: vec![],
    })
}

#[test]
fn native_display_base_preserves_lens_geometry_color_filters_hdr_and_passive_controls() -> Result<()> {
    let mut params = AdjustParams {
        distortion: 37.0, chromatic_aberration: -23.0, keystone_v: 19.0, keystone_h: -13.0,
        body_height: 31.0, exposure: 2.5, radial_blur: 47.0, color_dispersion: 41.0,
        hdr_enabled: true, skin_smooth: 50.0, skin_texture: -17.0,
        face_hl_smooth: 50.0, retouch_body_hlsmooth: 50.0,
        ..AdjustParams::default()
    };
    params.crop.flip_h = true;
    let display = display_source_params(params).context("native effect must enter canonical correction")?;
    let mut expected = serde_json::to_value(params)?;
    for name in ["skinSmooth", "neutralGrayStereoscopic", "skinGlow", "blemish", "darkCircle",
        "deoil", "skinTexture", "faceSkinUniform", "bodySkinUniform", "skinClarity",
        "faceHlSmooth", "retouchBodyHLSmooth", "faceMoisturize", "bodyMoisturize"] {
        expected[name] = serde_json::json!(0.0);
    }
    assert_eq!(serde_json::to_value(display)?, expected,
        "only full-canvas native beauty may move from source rendering into canonical correction");
    assert!(display_source_params(display).is_none());
    assert!(display_source_params(AdjustParams { keep_texture: 100.0, face_hl_high: 73.0,
        body_hl_low: 91.0, ..AdjustParams::default() }).is_none());
    Ok(())
}

#[test]
fn half_strength_fit_zoom_pan_and_original_toggle_share_nonzero_canonical_layers() -> Result<()> {
    let full = (4096u32, 64u32);
    let canonical_extent = preview_extent(full.0, full.1);
    let source = Frame {
        width: full.0, height: full.1,
        rgba: (0..full.0 * full.1).flat_map(|i| {
            let v = if i % 2 == 0 { 60 } else { 160 };
            [v, 200 - v, v, (i % 251) as u8]
        }).collect(), gpu_ms: 0.0, mip: 0,
    };
    let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/stage_executor/canonical_region");
    fs::create_dir_all(&qa)?;
    let directory = tempfile::tempdir_in(qa)?;
    let path = directory.path().join("source.fixture");
    fs::write(&path, b"CPU source identity; no models or GPU")?;
    for (exposure, hlf) in [(0.0, 0.0), (1.0, 0.0), (1.0, 50.0)] {
        let (mut session, _, _) = crate::backend_tests::session(0, false);
        session.config.backend = crate::config::Backend::Cpu;
        session.doc.path = Some(path.clone());
        session.doc.source_stamp = Some(source_stamp(&path)?);
        session.doc.analysis = Some(semantic_analysis());
        let previews = PreviewCalls::default();
        session.engine = Some(Box::new(SourceBackend {
            inner: session.engine.take().unwrap(), source: copy(&source), previews: previews.clone(),
        }));
        session.config.retouch_models_dir = Some(directory.path().to_path_buf());
        let mut recipe = Recipe::default();
        recipe.params.retouch_blemish = 50.0;
        recipe.params.retouch_textured_smooth = 50.0;
        recipe.params.retouch_neutral_gray = 50.0;
        recipe.params.retouch_nasolabial_folds = 50.0;
        recipe.params.exposure = exposure;
        recipe.params.face_hl_smooth = hlf;
        seed_test_endpoint_base(&mut session, &recipe, full, directory.path())?;
        let strengths = released_degrees(&recipe.params, session.config.retouch_models_dir.as_deref());
        let sub = SparseSubParams::from_params(&recipe.params);
        let cache = session.retouch.caches[View::Preview.slot()].as_mut().unwrap();
        let cw = cache.base.width;
        let ch = cache.base.height;
        cache.features = Some(features::Context::new(
            session.doc.analysis.clone().unwrap(), &recipe.params, canonical_extent,
        )?);
        for id in [StageId::FaceBlemish, StageId::FaceTexturedSmooth, StageId::FaceNeutralGray, StageId::NasolabialFolds] {
            let data = if id.is_tiled() {
                let endpoint: Vec<f32> = cache.base.rgba.chunks_exact(4).enumerate().flat_map(|(i, px)| {
                    let amount = if (512..1536).contains(&(i as u32 % cw)) { 20.0 + id.index() as f32 * 5.0 } else { 0.0 };
                    [px[0], px[1], px[2]].map(|value| (value as f32 + amount) / 255.0)
                }).collect();
                StageData::Full(Pixels::Memory(endpoint.into()))
            } else {
                StageData::Sparse(vec![SparseDeltaPatch {
                    rect: [512, 0, 1536, ch], delta: vec![0.04; (1024 * ch * 3) as usize],
                    body_mask: None, wocan_mask: None, multihead_masks: None, high_freq_rgb: None,
                }])
            };
            cache.stages[id.index()] = Some(Stage::new(
                feature_upstream_for_view_mode_sub(&strengths, sub, id.index(), View::Preview, true), data,
            ));
        }
        cache.composed_l2 = None;
        let cache_key = cache.key.clone();
        let tags: Vec<_> = cache.stages.iter().filter_map(|stage| stage.as_ref().map(|s| s.gpu_tag)).collect();
        let fit = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, false, Some(full),
        )?;
        let canonical = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, false, Some(canonical_extent),
        )?;
        assert_ne!(fit.rgba, grade(copy(&source), &recipe.params).rgba, "Fit must actually contain beauty");
        previews.lock().unwrap().clear();
        for interactive in [false, true] {
            for rect in [[1100, 5, 240, 30], [2050, 11, 511, 32], [3000, 0, 317, 64], [0, 8, 129, 48]] {
                let [x, y, width, height] = rect;
                let view = View::Region { x, y, width, height };
                let edited = session.render_retouch_models_for_target(
                    &recipe, &recipe.params, view, interactive, None,
                )?;
                assert_eq!(edited.rgba, crop_rgba_slice(&fit.rgba, full.0, rect), "Fit and zoom must represent the same edited source coordinates");
                let original = session.engine.as_ref().unwrap().render_region_rgba(x, y, width, height, &recipe.params)?;
                if (1024..3072).contains(&x) { assert_ne!(edited.rgba, original.rgba, "zoom cannot silently become original"); }
                let restored = session.render_retouch_models_for_target(
                    &recipe, &recipe.params, view, interactive, None,
                )?;
                assert_eq!(restored.rgba, edited.rgba, "original toggle must restore all beauty layers");
            }
        }
        // Four independently rendered windows must retain one full-canvas coordinate system.
        let [origin_x, origin_y, total_w, total_h] = [1103u32, 7u32, 1201u32, 49u32];
        let mut assembled = vec![0u8; (total_w * total_h * 4) as usize];
        for (dx, dy, width, height) in [(0, 0, 503, 19), (503, 0, 698, 19), (0, 19, 503, 30), (503, 19, 698, 30)] {
            let tile = session.render_viewport_source_slice(&recipe, &recipe.params, full.0, full.1,
                origin_x + dx, origin_y + dy, width, height, width, height, false, false, false)?;
            for row in 0..height {
                let from = (row * width * 4) as usize;
                let to = (((dy + row) * total_w + dx) * 4) as usize;
                assembled[to..to + width as usize * 4].copy_from_slice(&tile.rgba[from..from + width as usize * 4]);
            }
        }
        assert_eq!(assembled, crop_rgba_slice(&fit.rgba, full.0, [origin_x, origin_y, total_w, total_h]),
            "four Native windows must not reset, double, or swap full-canvas origins");
        // A 2048px output tile can span more than 2048 source pixels at sub-native density.
        let rect = [503, 7, 3001, 49];
        let viewport = session.render_viewport_source_slice(&recipe, &recipe.params, full.0, full.1,
            rect[0], rect[1], rect[2], rect[3], 1001, 17, false, false, false)?;
        let expected = fit_frame_to(Frame {
            width: rect[2], height: rect[3], rgba: crop_rgba_slice(&fit.rgba, full.0, rect), gpu_ms: 0.0, mip: 0,
        }, 1001, 17);
        assert!(viewport.rgba == expected.rgba,
            "viewport must resample its whole logical source span, not stretch a silently capped fetch");
        let after = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, false, Some(canonical_extent),
        )?;
        assert_eq!(after.rgba, canonical.rgba, "canonical maxLSB remains zero");
        let cache = session.retouch.caches[View::Preview.slot()].as_ref().unwrap();
        assert_eq!((cache.base.width, cache.base.height), canonical_extent);
        assert_eq!(cache.key, cache_key);
        assert_eq!(cache.stages.iter().filter_map(|stage| stage.as_ref().map(|s| s.gpu_tag)).collect::<Vec<_>>(), tags);
        assert!(previews.lock().unwrap().iter().all(|&(w, h, active)| !active || (w, h) == canonical_extent),
            "global native effects must execute only on the canonical full canvas");
        assert!(session.retouch.region_caches.is_empty(), "zoom must not start a native-size model cache");
        assert_eq!(session.retouch_pool.resident_count(), 0, "synthetic producer files must never load or infer");
    }
    Ok(())
}
