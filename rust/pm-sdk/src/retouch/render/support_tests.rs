use super::*;
use super::coverage::skin_support_bounds;
use std::sync::Mutex;

struct WorkDomainBackend {
    inner: Box<dyn RenderBackend>,
    full: (u32, u32),
    calls: Arc<Mutex<Vec<(u32, u32)>>>,
    source: Option<Vec<u8>>,
}

impl pm_engine::backend::RawDenoiseBackend for WorkDomainBackend {}
impl RenderBackend for WorkDomainBackend {
    fn backend_identity(&self) -> &pm_render_contract::GpuIdentity { self.inner.backend_identity() }
    fn renderer_state(&self) -> Result<pm_render_contract::RendererState> { self.inner.renderer_state() }
    fn load_source(&self, image: &pm_engine::DecodedImage) -> Result<()> { self.inner.load_source(image) }
    fn source_size(&self) -> Option<(u32, u32)> { Some(self.full) }
    fn source_identity(&self) -> Option<(u64, u64)> { self.inner.source_identity() }
    fn output_size(&self, _: &AdjustParams) -> Result<(u32, u32)> { Ok(self.full) }
    fn set_curve_points(&self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        self.inner.set_curve_points(channel, points)
    }
    fn render_preview_rgba(&self, w: u32, h: u32, p: &AdjustParams) -> Result<Frame> {
        self.calls.lock().unwrap().push((w, h));
        if let Some(source) = &self.source {
            let mut frame = fit_frame_to(Frame {
                width: self.full.0, height: self.full.1, rgba: source.clone(), gpu_ms: 0.0, mip: 0,
            }, w, h);
            for pixel in frame.rgba.chunks_exact_mut(4) {
                for value in &mut pixel[..3] {
                    *value = (*value as f32 + p.exposure * 10.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            return Ok(frame);
        }
        self.inner.render_preview_rgba(w, h, p)
    }
    fn render_region_rgba(&self, _: u32, _: u32, w: u32, h: u32, p: &AdjustParams) -> Result<Frame> {
        self.render_preview_rgba(w, h, p)
    }
    fn export_rgba(&self, p: &AdjustParams) -> Result<Frame> {
        self.render_preview_rgba(self.full.0, self.full.1, p)
    }
}

fn work_domain_session(full: (u32, u32)) -> Result<(Session, Arc<Mutex<Vec<(u32, u32)>>>, tempfile::TempDir)> {
    let (mut session, _, _) = crate::backend_tests::session(0, false);
    session.config.backend = crate::config::Backend::Cpu;
    let calls = Arc::new(Mutex::new(Vec::new()));
    session.engine = Some(Box::new(WorkDomainBackend {
        inner: session.engine.take().unwrap(), full, calls: Arc::clone(&calls), source: None,
    }));
    let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/stable_work_domain");
    fs::create_dir_all(&qa)?;
    let source = tempfile::tempdir_in(qa)?;
    let path = source.path().join("source.fixture");
    fs::write(&path, b"CPU planner source identity; no model or GPU")?;
    session.doc.source_stamp = Some(source_stamp(&path)?);
    session.doc.path = Some(path);
    Ok((session, calls, source))
}

#[test]
fn preview_work_domain_is_stable_across_fidelity_and_display_extent() -> Result<()> {
    let (mut session, calls, _source) = work_domain_session((2048, 3072))?;
    let recipe = Recipe::default();
    let canonical = (1365, 2048);
    let display = (1027, 1540);
    let settled = session.render_retouch_models_for_target(
        &recipe, &recipe.params, View::Preview, false, None,
    )?;
    assert_eq!((settled.width, settled.height), canonical);
    let key = session.retouch.caches[0].as_ref().unwrap().key.clone();
    let geom_key = session.retouch.caches[0].as_ref().unwrap().geom_key.clone();
    let draft = session.render_retouch_models_for_target(
        &recipe, &recipe.params, View::Preview, true, Some(display),
    )?;
    assert_eq!((draft.width, draft.height), display);
    // Model inputs remain canonical. Both presentations sample the source at display size.
    let cache = session.retouch.caches[0].as_ref().unwrap();
    eprintln!("L1 calls: {:?}; canonical geometry: {}", calls.lock().unwrap(), geom_key);
    assert_eq!(cache.key, key);
    assert_eq!(cache.geom_key, geom_key);
    assert_eq!((cache.base.width, cache.base.height), canonical);
    assert_eq!(*calls.lock().unwrap(), [canonical, display], "drag should sample the source without recomputing canonical L1");
    let settled_again = session.render_retouch_models_for_target(
        &recipe, &recipe.params, View::Preview, false, Some(display),
    )?;
    assert_eq!((settled_again.width, settled_again.height), display);
    assert_eq!(*calls.lock().unwrap(), [canonical, display, display],
        "the settled base must not promote an interactive artifact");
    assert_eq!(draft.rgba, settled_again.rgba, "source pixels must not jump on release");
    let cache = session.retouch.caches[0].as_ref().unwrap();
    assert_eq!(cache.key, key);
    assert_eq!(cache.geom_key, geom_key);
    assert_eq!((cache.base.width, cache.base.height), canonical);
    Ok(())
}

#[test]
fn returning_to_zero_geometry_discards_region_and_full_semantic_context() -> Result<()> {
    for view in [View::Region { x: 19, y: 23, width: 29, height: 37 }, View::Full] {
        for lens in [false, true] {
            let (mut session, _, _source) = work_domain_session((127, 191))?;
            let analysis = Arc::new(PhotoAnalysis {
                context: pm_ai::AIContext::default(),
                source_width: 127, source_height: 191, proxy_width: 1, proxy_height: 1,
                person_count: 0, face_mask_rgba: None, local_tone_bank: Some(vec![0; 68]), hat_mask: None, fine_masks: Default::default(),
                retouch_patches: vec![], slot_faces: [-1; 4],
                person_previews: std::array::from_fn(|_| None),
                face_smooth_flows: vec![],
                body_shaping_materials: vec![],
            });
            session.doc.analysis = Some(Arc::clone(&analysis));
            let mut previous = Recipe::default();
            if lens { previous.params.distortion = 50.0; }
            else { previous.params.long_legs = 50.0; }
            session.render_retouch_models_for_target(&previous, &previous.params, view, false, None)?;
            let mut context = features::Context::new(analysis, &previous.params, (127, 191))?;
            let old = session.retouch.cache_mut(view).unwrap();
            context.origin = old.origin;
            old.features = Some(context);
            let mask_len = (old.base.width * old.base.height) as usize;
            old.skin_masks = [
                Some(Pixels::Memory(vec![0.25; mask_len].into())),
                Some(Pixels::Memory(vec![0.75; mask_len].into())),
            ];
            let old_geometry = old.geom_key.clone();

            let zero = Recipe::default();
            session.render_retouch_models_for_target(&zero, &zero.params, view, false, None)?;
            let current = session.retouch.cache_mut(view).unwrap();
            assert_ne!(current.geom_key, old_geometry);
            assert!(current.features.is_none(), "old geometry context survived view slot {}, lens={lens}", view.slot());
            assert!(current.skin_masks.iter().all(Option::is_none), "old skin masks survived geometry reset");
        }
    }
    Ok(())
}

#[inline(never)]
fn verify_work_domain_case(view: View, interactive: bool) -> Result<()> {
    let (mut session, _, _source) = work_domain_session((127, 191))?;
    let recipe = Box::new(Recipe::default());
    let out = session.render_retouch_models_for_target(
        &recipe, &recipe.params, view, interactive, Some((2, 3)),
    )?;
    let cache = session.retouch.cache_mut(view).unwrap();
    assert!(cache.geom_key.ends_with(":127x191"));
    if matches!(view, View::Region { .. }) {
        assert_eq!((out.width, out.height), (29, 37));
        assert_eq!(cache.origin, [16, 16]);
        assert_eq!((cache.base.width, cache.base.height), (32, 44));
    } else {
        assert_eq!((out.width, out.height), (127, 191));
        assert_eq!(cache.origin, [0, 0]);
        assert_eq!((cache.base.width, cache.base.height), (127, 191));
    }
    Ok(())
}

#[test]
fn display_hint_does_not_change_full_comparison_or_region_work_domain() -> Result<()> {
    for view in [View::Full, View::Comparison, View::Region { x: 19, y: 23, width: 29, height: 37 }] {
        for interactive in [false, true] {
            verify_work_domain_case(view, interactive)?;
        }
    }
    Ok(())
}

#[test]
fn cpu_output_fallback_resizes_crop_and_l3_without_resizing_cache() -> Result<()> {
    let (mut session, _, _) = crate::backend_tests::session(0, false);
    let duplicate = |frame: &Frame| Frame {
        width: frame.width, height: frame.height, rgba: frame.rgba.clone(),
        gpu_ms: frame.gpu_ms, mip: frame.mip,
    };
    let base = Frame { width: 5, height: 7, rgba: (0..140).map(|i| (i * 17) as u8).collect(), gpu_ms: 0.0, mip: 0 };
    session.retouch.caches[View::Preview.slot()] = Some(Cache {
        key: String::new(), geom_key: String::new(), mask_key: String::new(),
        non_face_l1_key: String::new(), origin: [0, 0], base_id: next_retouch_buffer_id(), base: duplicate(&base),
        stages: std::array::from_fn(|_| None), features: None, skin_masks: [None, None],
        composed_l2_id: 0, composed_l2: None, composed_l2_prefix: None, base_rgb_f32: None, roi_inputs: HashMap::new(), native_hd_roi_inputs: HashMap::new(), roi_masks: HashMap::new(),
    });
    let live = Frame { width: 3, height: 5, rgba: (0..60).map(|i| (i * 31) as u8).collect(), gpu_ms: 0.0, mip: 0 };
    for l3 in [None, Some(live)] {
        let native = session.compose_l2_and_transfer_l3_for_cache(
            View::Preview, None, l3.as_ref().map(duplicate), &[0.0; COUNT], SparseSubParams::default(),
            0.5, false, true, [1, 1, 3, 5], None,
        )?;
        let out = session.compose_l2_and_transfer_l3_for_cache(
            View::Preview, None, l3, &[0.0; COUNT], SparseSubParams::default(),
            0.5, false, true, [1, 1, 3, 5], Some([2, 3]),
        )?;
        assert_eq!((out.width, out.height), (2, 3));
        assert_eq!(out.rgba, fit_frame_to(native, 2, 3).rgba);
        let cache = session.retouch.caches[View::Preview.slot()].as_ref().unwrap();
        assert_eq!((cache.base.width, cache.base.height), (5, 7));
        assert_eq!(cache.base.rgba, base.rgba);
        assert_eq!(cache.composed_l2.as_ref().unwrap().3.len(), base.rgba.len());
    }
    Ok(())
}

#[test]
fn dpr2_display_recovers_source_detail_without_changing_canonical_cache() -> Result<()> {
    let full = (3072, 48); // 1536 CSS pixels at DPR 2, beyond the 2048 model canvas.
    let canonical = preview_extent(full.0, full.1);
    let source: Vec<u8> = (0..full.0 * full.1).flat_map(|i| {
        let v = if i % 2 == 0 { 40 } else { 180 };
        [v, 210 - v, v, (i % 251) as u8]
    }).collect();
    for exposure in [0.0, 1.0] {
        for view in [View::Preview, View::Comparison] {
            let (mut session, calls, _source) = work_domain_session(full)?;
            session.engine = Some(Box::new(WorkDomainBackend {
                inner: session.engine.take().unwrap(), full, calls: Arc::clone(&calls),
                source: Some(source.clone()),
            }));
            // Only the outer fixture records calls.
            calls.lock().unwrap().clear();
            let mut recipe = Recipe::default();
            recipe.params.exposure = exposure;
            let old = session.render_retouch_models_for_target(
                &recipe, &recipe.params, view, false, None,
            )?;
            let cache = session.retouch.caches[view.slot()].as_ref().unwrap();
            let key = cache.key.clone();
            let geom_key = cache.geom_key.clone();
            let base = cache.base.rgba.clone();
            let display = session.render_retouch_models_for_target(
                &recipe, &recipe.params, view, false, Some(full),
            )?;
            let mut expected = source.clone();
            for pixel in expected.chunks_exact_mut(4) {
                for value in &mut pixel[..3] { *value += (exposure * 10.0) as u8; }
            }
            assert_eq!(display.rgba, expected, "source high-frequency pixels and alpha must survive");
            assert_ne!(display.rgba, fit_frame_to(Frame {
                width: old.width, height: old.height, rgba: old.rgba.clone(), gpu_ms: 0.0, mip: 0,
            }, full.0, full.1).rgba, "returning more pixels must not disguise canonical upscale");
            let cache = session.retouch.caches[view.slot()].as_ref().unwrap();
            assert_eq!((cache.base.width, cache.base.height), canonical);
            assert_eq!(cache.key, key);
            assert_eq!(cache.geom_key, geom_key);
            assert_eq!(cache.base.rgba, base);
            let again = session.render_retouch_models_for_target(
                &recipe, &recipe.params, view, false, Some(canonical),
            )?;
            assert_eq!(again.rgba, old.rgba, "canonical old pixels must remain maxLSB 0");
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.iter().filter(|&&size| size == full).count(), 1);
            assert!(recorded.iter().all(|&size| size == full || size == canonical));
            drop(recorded);
            let mixed = (full.0, canonical.1 - 1);
            let display = session.render_retouch_models_for_target(
                &recipe, &recipe.params, view, true, Some(mixed),
            )?;
            let mut expected = fit_frame_to(Frame {
                width: full.0, height: full.1, rgba: source.clone(), gpu_ms: 0.0, mip: 0,
            }, mixed.0, mixed.1);
            for pixel in expected.rgba.chunks_exact_mut(4) {
                for value in &mut pixel[..3] { *value += (exposure * 10.0) as u8; }
            }
            assert_eq!(display.rgba, expected.rgba, "a shrinking axis must not permit a low-resolution base on the enlarged axis");
        }
    }
    Ok(())
}

#[test]
fn enlarged_display_reuses_exact_model_endpoint_and_projects_only_its_correction() -> Result<()> {
    let full = (3072, 48);
    let (mut session, calls, directory) = work_domain_session(full)?;
    let source: Vec<u8> = (0..full.0 * full.1).flat_map(|i| {
        let v = if i % 2 == 0 { 40 } else { 180 };
        [v, v, v, (i % 251) as u8]
    }).collect();
    session.engine = Some(Box::new(WorkDomainBackend {
        inner: session.engine.take().unwrap(), full, calls: Arc::clone(&calls), source: Some(source.clone()),
    }));
    session.config.retouch_models_dir = Some(directory.path().to_path_buf());
    session.doc.analysis = Some(Arc::new(PhotoAnalysis {
        context: pm_ai::AIContext::default(),
        source_width: full.0, source_height: full.1, proxy_width: 1, proxy_height: 1,
        person_count: 0, face_mask_rgba: None, local_tone_bank: Some(vec![0; 68]), hat_mask: None,
        fine_masks: Default::default(), retouch_patches: vec![], slot_faces: [-1; 4],
        person_previews: std::array::from_fn(|_| None),
        face_smooth_flows: vec![],
        body_shaping_materials: vec![],
    }));
    let mut recipe = Recipe::default();
    recipe.params.retouch_plump = 100.0;
    seed_test_endpoint_base(&mut session, &recipe, full, directory.path())?;
    let strengths = degrees_with_dir(&recipe.params, session.config.retouch_models_dir.as_deref());
    let cache = session.retouch.caches[0].as_mut().unwrap();
    let (cw, ch) = (cache.base.width, cache.base.height);
    let endpoint: Vec<f32> = cache.base.rgba.chunks_exact(4).enumerate().flat_map(|(i, px)| {
        let delta = if (512..1024).contains(&(i as u32 % cw)) { 10.0 } else { 0.0 };
        [px[0], px[1], px[2]].map(|v| (v as f32 + delta) / 255.0)
    }).collect();
    let stage = Stage::new(
        feature_upstream_for_view_mode(&strengths, 0.0, StageId::Plump.index(), View::Preview, true),
        StageData::Full(Pixels::Memory(Arc::new(endpoint))),
    );
    let tag = stage.gpu_tag;
    cache.stages[StageId::Plump.index()] = Some(stage);
    cache.composed_l2 = None;
    cache.composed_l2_prefix = None;
    let canonical = session.render_retouch_models_for_target(
        &recipe, &recipe.params, View::Preview, false, Some((cw, ch)),
    )?;
    for interactive in [false, true] {
        let display = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, interactive, Some(full),
        )?;
        for x in [0, 100, 900, 1200, 2000, 3071] {
            let i = x * 4;
            let delta = if (768..1536).contains(&x) { 10 } else { 0 };
            assert_eq!(&display.rgba[i..i + 3], &[source[i] + delta; 3]);
            assert_eq!(display.rgba[i + 3], source[i + 3]);
        }
        let cache = session.retouch.caches[0].as_ref().unwrap();
        assert_eq!((cache.base.width, cache.base.height), (cw, ch));
        assert_eq!(cache.stages[StageId::Plump.index()].as_ref().unwrap().gpu_tag, tag);
    }
    let after = session.render_retouch_models_for_target(
        &recipe, &recipe.params, View::Preview, false, Some((cw, ch)),
    )?;
    assert_eq!(canonical.rgba, after.rgba, "existing canonical endpoint pixels must stay maxLSB 0");
    assert_eq!(*calls.lock().unwrap(), [(cw, ch), full, full]);
    Ok(())
}

#[test]
fn support_preserves_soft_edges_and_empty_masks() {
    assert_eq!(skin_support_bounds(&[0.;12],4,3),None);
    let mut mask=[0.;12];mask[5]=0.00001;mask[11]=1.;
    assert_eq!(skin_support_bounds(&mask,4,3),Some([1,1,4,3]));
}
