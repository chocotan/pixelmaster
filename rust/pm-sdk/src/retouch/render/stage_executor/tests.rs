use super::*;

fn analysis() -> Arc<crate::PhotoAnalysis> {
    let (w, h) = (96, 128);
    let mut bank = vec![0; w * h * 68];
    for pixel in bank.chunks_exact_mut(68) {
        pixel[3] = 255;
    }
    Arc::new(crate::PhotoAnalysis {
        context: pm_ai::AIContext {
            faces: vec![pm_ai::Face {
                bbox: [24.0, 16.0, 72.0, 64.0],
                score: 1.0,
                kps: [[0.0; 2]; 5],
                landmarks: vec![],
                landmarks_194: None,
                visibility_142: None,
                pose_euler: None,
                skin_tone: [0.5; 3],
                person_id: None,
                instance_id: None,
                regions: Some(pm_ai::FaceRegions {
                    eye_l: [36.0, 42.0, 4.0],
                    eye_r: [60.0, 42.0, 4.0],
                    mouth: [0.0; 4],
                }),
            }],
            ..Default::default()
        },
        source_width: w as u32,
        source_height: h as u32,
        proxy_width: w as u32,
        proxy_height: h as u32,
        person_count: 1,
        face_mask_rgba: None,
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: vec![],
        slot_faces: [0, -1, -1, -1],
        person_previews: std::array::from_fn(|_| None),
        face_smooth_flows: vec![],
        body_shaping_materials: vec![],
    })
}

fn feature_session(params: &AdjustParams) -> Session {
    let mut session = session();
    session.retouch.seed_test_preview_cache(96, 128);
    let analysis = analysis();
    session.doc.analysis = Some(analysis.clone());
    session.retouch.cache_mut(View::Preview).unwrap().features =
        Some(features::Context::new(analysis, params, (96, 128)).unwrap());
    session
}

fn feature_frame<'a>(
    params: &'a AdjustParams,
    strengths: &'a [f32; COUNT],
    geom: &'a str,
    interactive: bool,
) -> FrameExchange<'a> {
    let mut frame = frame(params, strengths, geom, interactive);
    frame.request.canvas = (96, 128);
    frame.request.full = (96, 128);
    frame.rect = ViewportRect::new(0, 0, 96, 128);
    frame
}

fn session() -> Session {
    let (mut session, _, _) = crate::backend_tests::session(0, false);
    session.config.backend = crate::config::Backend::Cpu;
    session.retouch.seed_test_preview_cache(2, 2);
    session
}

fn frame<'a>(
    params: &'a AdjustParams,
    strengths: &'a [f32; COUNT],
    geom: &'a str,
    interactive: bool,
) -> FrameExchange<'a> {
    FrameExchange::new(
        StageRequest {
            routes: StageRoutes::resolve(strengths, None),
            params,
            strengths,
            canvas: (2, 2),
            full: (2, 2),
            view: View::Preview,
            interactive,
            caller_interactive: interactive,
            any_features: true,
            dir: None,
        },
        geom,
        ViewportRect::new(0, 0, 2, 2),
        SparseSubParams::default(),
        None,
        None,
    )
}

fn mock_compute(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
) -> Result<ProcessedStage> {
    StageCache::new(session).invalidate(frame, stage);
    let data = if stage.spec.id.is_tiled() {
        StageData::Full(Pixels::Memory(vec![0.6; 12].into()))
    } else {
        StageData::Sparse(vec![SparseDeltaPatch {
            rect: [0, 0, 2, 2],
            delta: vec![0.1; 12],
            body_mask: None,
            wocan_mask: None,
            multihead_masks: None,
            high_freq_rgb: None,
        }])
    };
    Ok(ProcessedStage {
        data,
        feature_deltas: None,
        provider: "Cpu".into(),
        fallback: false,
        raw_hit: false,
        _model: None,
    })
}

fn cached_delta(value: f32) -> features::CachedFeatureDelta512 {
    features::CachedFeatureDelta512 {
        roi_idx: 0,
        edge: 1,
        delta_512: vec![value; 3].into(),
        mask_512: vec![1.0].into(),
        wocan_512: None,
        multihead_masks_512: None,
        high_freq_512: None,
    }
}

#[test]
fn independent_roi_input_keeps_full_frame_unmaterialized() -> Result<()> {
    let mut session = session();
    let params = AdjustParams::default();
    let mut running = RunningInput::default();
    for (pos, &i) in EXEC_ORDER.iter().enumerate() {
        if is_tiled_stage(i) { continue; }
        let mut strengths = [0.0; COUNT];
        strengths[i] = 100.0;
        let request = frame(&params, &strengths, "g:2x2", false);
        let stage = request.stage(pos, STAGE_SPECS[i].id);
        let input = running.prepare(&mut session, &request, &stage)?;
        assert!(input.rgb.is_none(), "{} has no active upstream", stage.spec.id.component_id());
        assert_eq!(input.extent, (2, 2));
        assert!(session.retouch.cache_mut(View::Preview).unwrap().base_rgb_f32.is_none());
    }
    Ok(())
}

#[test]
fn all_registered_stages_enter_in_order_identity_is_not_a_cache_hit() -> Result<()> {
    let mut session = session();
    let params = AdjustParams::default();
    let strengths = [0.0; COUNT];
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        |_, _, _| panic!("identity must not infer"),
    )?;
    assert_eq!(session.diagnostics.stages.len(), COUNT);
    assert_eq!(session.diagnostics.timings.stage_hits, 0);
    for trace in &session.materials.trace {
        assert!(trace.materials.lookups.is_empty());
        assert!(trace.materials.inputs.is_empty());
        assert!(trace.materials.outputs.is_empty());
        assert!(trace.cache_lookups.is_empty());
        assert!(matches!(trace.state, crate::execution::StageState::Identity(_)));
    }
    for (record, &i) in session.diagnostics.stages.iter().zip(&EXEC_ORDER) {
        assert_eq!(record.stage_id, STAGE_SPECS[i].id.component_id());
        assert_eq!(record.cache_outcome, "identity");
    }
    Ok(())
}

#[test]
fn cached_raw_values_publish_postprocessed_stage_without_claiming_new_ort() -> Result<()> {
    let mut session = session();
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    strengths[StageId::FaceTexturedSmooth.index()] = 25.0;
    execute_with(&mut session, &frame(&params, &strengths, "g:2x2", false), |s, f, stage| {
        let mut output = mock_compute(s, f, stage)?;
        output.provider = "Cached".into();
        Ok(output)
    })?;
    let record = session.diagnostics.stages.iter().find(|record| record.execution_provider == "Cached").unwrap();
    assert_eq!(record.cache_outcome, "miss_computed");
    assert_eq!(record.hit_miss_reason, "postprocessed_without_ort_wave_0");
    assert!(session.retouch.cache_mut(View::Preview).unwrap().stages[StageId::FaceTexturedSmooth.index()].is_some());
    Ok(())
}

#[test]
fn same_request_hits_real_material_and_own_strength_only_recomposes() -> Result<()> {
    let mut session = session();
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    let i = StageId::FaceTexturedSmooth.index();
    strengths[i] = 25.0;
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        mock_compute,
    )?;
    let first_trace = session.materials.trace.iter().find(|trace|
        trace.stage_id == StageId::FaceTexturedSmooth.component_id()).unwrap().clone();
    let tag = session.retouch.cache_mut(View::Preview).unwrap().stages[i]
        .as_ref()
        .unwrap()
        .gpu_tag;
    let output_a = ensure_composed_l2(
        session.retouch.cache_mut(View::Preview).unwrap(),
        strengths,
        SparseSubParams::default(),
        0.5,
        View::Preview,
        true,
    )?;
    strengths[i] = 75.0;
    session.diagnostics.stages.clear();
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        |_, _, _| panic!("strength is compose-only"),
    )?;
    let cache = session.retouch.cache_mut(View::Preview).unwrap();
    assert_eq!(cache.stages[i].as_ref().unwrap().gpu_tag, tag);
    let output_b = ensure_composed_l2(
        cache,
        strengths,
        SparseSubParams::default(),
        0.5,
        View::Preview,
        true,
    )?;
    assert_ne!(output_a, output_b);
    assert!(session
        .diagnostics.stages
        .iter()
        .any(|r| r.cache_outcome == "ram_stage_hit"));
    let second_trace = session.materials.trace.iter().rev().find(|trace|
        trace.stage_id == StageId::FaceTexturedSmooth.component_id()).unwrap();
    assert_eq!(first_trace.materials.lookups[0].request, second_trace.materials.lookups[0].request);
    assert_eq!(first_trace.materials.outputs.last(), second_trace.materials.outputs.last());
    assert_eq!(second_trace.materials.outputs.last().unwrap().id(), Some(crate::execution::ArtifactId(tag)));
    assert_eq!(second_trace.materials.lookups[0].output, second_trace.materials.outputs.last().cloned());
    assert!(second_trace.contract.dependencies.contains(&"model"));
    assert_eq!(session.retouch_pool.resident_count(), 0);
    Ok(())
}

#[test]
fn exact_feature_material_reuses_across_own_strength_and_fidelity_only() -> Result<()> {
    let params = AdjustParams::default();
    let mut session = feature_session(&params);
    session.doc.source_sha256 = Some([7; 32]);
    let mut strengths = [0.0; COUNT];
    let i = StageId::EyeAegyosalRemove.index();
    strengths[StageId::EyeBag.index()] = 31.0;
    strengths[i] = 40.0;
    let mut calls = Vec::new();
    let compute = |s: &mut Session, f: &FrameExchange<'_>, st: &StageExchange, calls: &mut Vec<StageId>| {
        calls.push(st.spec.id);
        let mut output = mock_compute(s, f, st)?;
        output.feature_deltas = Some(vec![cached_delta(0.125)]);
        Ok(output)
    };
    execute_with(&mut session, &feature_frame(&params, &strengths, "g:96x128", false),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(calls, [StageId::EyeBag, StageId::EyeAegyosalRemove]);
    let tag = session.retouch.cache_mut(View::Preview).unwrap().stages[i].as_ref().unwrap().gpu_tag;

    strengths[i] = 71.0;
    session.diagnostics.stages.clear();
    execute_with(&mut session, &feature_frame(&params, &strengths, "g:96x128", true),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(calls.len(), 2, "warm own-strength draft must not invoke the provider");
    let stage = session.retouch.cache_mut(View::Preview).unwrap().stages[i].as_ref().unwrap();
    assert_eq!(stage.gpu_tag, tag);
    assert_eq!(stage.quality, StageQuality::Exact);
    assert!(session.diagnostics.stages.iter().filter(|r| r.execution_provider != "Identity")
        .all(|r| r.cache_outcome == "ram_stage_hit"));

    // Force feature_lookup rather than the resident-stage shortcut.
    session.retouch.cache_mut(View::Preview).unwrap().stages[i] = None;
    session.diagnostics.stages.clear();
    execute_with(&mut session, &feature_frame(&params, &strengths, "g:96x128", true),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(calls.len(), 2, "compatible Exact deltas must bind without provider work");
    assert_eq!(session.diagnostics.stages.iter()
        .find(|r| r.stage_id == StageId::EyeAegyosalRemove.component_id()).unwrap().cache_outcome,
        "ram_delta_hit");
    let stage = session.retouch.cache_mut(View::Preview).unwrap().stages[i].as_ref().unwrap();
    assert_eq!(stage.quality, StageQuality::Exact);
    assert!(matches!(&stage.data, StageData::Sparse(p) if !p.is_empty() && p.iter().any(|p| p.delta.iter().any(|v| *v != 0.0))));
    execute_with(&mut session, &feature_frame(&params, &strengths, "g:96x128", false),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(calls.len(), 2, "restored Exact remains Exact on settle");

    strengths[StageId::EyeBag.index()] = 31.000_01;
    session.diagnostics.stages.clear();
    let changed = feature_frame(&params, &strengths, "g:96x128", true);
    execute_with(&mut session, &changed, |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(calls.len(), 2, "existing interactive approximation policy stays independent");
    assert_eq!(session.diagnostics.stages.iter()
        .find(|r| r.stage_id == StageId::EyeAegyosalRemove.component_id()).unwrap().cache_outcome,
        "interactive_stage_approx_hit");
    assert!(!stage_matches(&session.retouch.cache_mut(View::Preview).unwrap().stages[i],
        &changed.stage(stage_exec_pos(i), StageId::EyeAegyosalRemove).upstream));
    execute_with(&mut session, &feature_frame(&params, &strengths, "g:96x128", false),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(calls, [StageId::EyeBag, StageId::EyeAegyosalRemove, StageId::EyeAegyosalRemove], "changed true upstream must miss Exact");

    session.retouch.cache_mut(View::Preview).unwrap().stages = std::array::from_fn(|_| None);
    execute_with(&mut session, &feature_frame(&params, &strengths, "changed:96x128", false),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(&calls[3..], [StageId::EyeBag, StageId::EyeAegyosalRemove], "changed geometry must miss both Exact deltas");

    let mut other_source = feature_session(&params);
    other_source.doc.source_sha256 = Some([8; 32]);
    let before = calls.len();
    execute_with(&mut other_source, &feature_frame(&params, &strengths, "g:96x128", true),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(&calls[before..], [StageId::EyeBag, StageId::EyeAegyosalRemove], "another source cannot inherit warm materials");
    assert_eq!(other_source.retouch.cache_mut(View::Preview).unwrap().stages[i].as_ref().unwrap().quality,
        StageQuality::InteractiveApprox);
    execute_with(&mut other_source, &feature_frame(&params, &strengths, "g:96x128", false),
        |s, f, st| compute(s, f, st, &mut calls))?;
    assert_eq!(calls.len(), before + 4, "cold draft still needs its independent Exact computation");
    assert_eq!(other_source.retouch.cache_mut(View::Preview).unwrap().stages[i].as_ref().unwrap().quality,
        StageQuality::Exact);
    eprintln!("provider stages: {calls:?}; warm own-strength/fidelity and RAM delta restore added zero calls");
    Ok(())
}

#[test]
fn changed_upstream_invalidates_same_domain_but_retains_disjoint_material() -> Result<()> {
    let mut session = session();
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    for id in [StageId::FaceTexturedSmooth, StageId::FaceDeoil, StageId::HairSmooth] {
        strengths[id.index()] = 31.0;
    }
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        mock_compute,
    )?;
    let before_trace = session.materials.trace.iter().find(|trace|
        trace.stage_id == StageId::FaceDeoil.component_id()).unwrap().clone();
    let hair_tag = session.retouch.cache_mut(View::Preview).unwrap().stages
        [StageId::HairSmooth.index()]
    .as_ref()
    .unwrap()
    .gpu_tag;
    strengths[StageId::FaceTexturedSmooth.index()] = 49.0;
    let mut computed = Vec::new();
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        |s, f, st| {
            computed.push(st.spec.id);
            mock_compute(s, f, st)
        },
    )?;
    assert_eq!(computed, vec![StageId::FaceDeoil]);
    let after_trace = session.materials.trace.iter().rev().find(|trace|
        trace.stage_id == StageId::FaceDeoil.component_id()).unwrap();
    assert_ne!(before_trace.materials.lookups[0].request, after_trace.materials.lookups[0].request);
    assert_ne!(before_trace.materials.outputs.last().unwrap().id(), after_trace.materials.outputs.last().unwrap().id());
    assert!(!after_trace.materials.inputs.is_empty());
    assert_eq!(
        session.retouch.cache_mut(View::Preview).unwrap().stages[StageId::HairSmooth.index()]
            .as_ref()
            .unwrap()
            .gpu_tag,
        hair_tag
    );
    Ok(())
}

#[test]
fn exact_feature_keys_keep_f32_dependencies_geometry_quality_and_wocan_bits() {
    let mut strengths = [0.0; COUNT];
    let i = StageId::EyeAegyosalRemove.index();
    strengths[StageId::EyeBag.index()] = 31.0;
    let key = feature_delta_key("g", &strengths, 0.500_01, i, StageQuality::Exact);
    assert_eq!(
        key,
        feature_delta_key("g", &strengths, 0.500_01, i, StageQuality::Exact)
    );
    strengths[StageId::EyeBag.index()] = 49.0;
    assert_ne!(
        key,
        feature_delta_key("g", &strengths, 0.500_01, i, StageQuality::Exact)
    );
    strengths[StageId::EyeBag.index()] = 31.0;
    assert_ne!(
        key,
        feature_delta_key("g", &strengths, 0.500_02, i, StageQuality::Exact)
    );
    assert_ne!(
        key,
        feature_delta_key(
            "other_geometry",
            &strengths,
            0.500_01,
            i,
            StageQuality::Exact
        )
    );
    assert_ne!(
        key,
        feature_delta_key(
            "g",
            &strengths,
            0.500_01,
            i,
            StageQuality::InteractiveApprox
        )
    );
    assert_ne!(dependency_bits(&[31.000_01]), dependency_bits(&[31.000_02]));
    let mut sub = SparseSubParams::default();
    sub.wocan_keep = 0.500_01;
    let a = compose_sub_key(sub);
    sub.wocan_keep = 0.500_02;
    assert_ne!(a, compose_sub_key(sub));
}

#[test]
fn interactive_material_cannot_be_promoted_to_exact_even_with_identical_dependencies() -> Result<()>
{
    let mut session = session();
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    let i = StageId::FaceTexturedSmooth.index();
    strengths[i] = 50.0;
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", true),
        mock_compute,
    )?;
    assert_eq!(
        session.retouch.cache_mut(View::Preview).unwrap().stages[i]
            .as_ref()
            .unwrap()
            .quality,
        StageQuality::InteractiveApprox
    );
    let mut calls = 0;
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        |s, f, st| {
            calls += 1;
            mock_compute(s, f, st)
        },
    )?;
    assert_eq!(calls, 1);
    assert_eq!(
        session.retouch.cache_mut(View::Preview).unwrap().stages[i]
            .as_ref()
            .unwrap()
            .quality,
        StageQuality::Exact
    );
    execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        |_, _, _| panic!("identical exact dependencies should hit"),
    )?;
    Ok(())
}

#[test]
fn partial_resume_uses_real_store_and_never_advertises_complete_after_cancel() -> Result<()> {
    let mut session = session();
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    strengths[StageId::EyeBag.index()] = 30.0;
    let frame = frame(&params, &strengths, "g:2x2", false);
    let error = execute_with(&mut session, &frame, |s, f, stage| {
        StageCache::new(s).invalidate(f, stage);
        let input = input::StageInput {
            origin: [0, 0],
            extent: (2, 2),
            rgb: None,
        };
        let (key, mut partial) = StageCache::new(s).take_partial(f, stage, &input);
        partial.push(cached_delta(0.125));
        StageCache::new(s).retain_partial(key, partial);
        s.cancel.cancel();
        s.cancel.check()?;
        unreachable!()
    })
    .unwrap_err();
    assert!(error.is::<crate::SdkCancellation>());
    assert_eq!(
        session.diagnostics.stages.last().unwrap().cache_outcome,
        "cancelled"
    );
    assert!(
        session.retouch.cache_mut(View::Preview).unwrap().stages[StageId::EyeBag.index()].is_none()
    );
    assert!(session.retouch.feature_delta_cache.is_empty());
    session.cancel.reset();
    execute_with(&mut session, &frame, |s, f, stage| {
        let input = input::StageInput {
            origin: [0, 0],
            extent: (2, 2),
            rgb: None,
        };
        let (_, partial) = StageCache::new(s).take_partial(f, stage, &input);
        assert_eq!(partial[0].delta_512.as_ref(), &[0.125; 3]);
        let mut output = mock_compute(s, f, stage)?;
        output.feature_deltas = Some(partial);
        Ok(output)
    })?;
    assert!(session.retouch.partial_feature_deltas.is_empty());
    let key = feature_delta_key(
        "g:2x2",
        &strengths,
        0.0,
        StageId::EyeBag.index(),
        StageQuality::Exact,
    );
    assert_eq!(
        session.retouch.feature_delta_cache[&key][0]
            .delta_512
            .as_ref(),
        &[0.125; 3]
    );
    Ok(())
}

#[test]
fn ram_delta_lookup_rejects_same_bucket_and_approximate_origins() -> Result<()> {
    let params = AdjustParams::default();
    let mut session = feature_session(&params);
    let mut strengths = [0.0; COUNT];
    strengths[StageId::EyeBag.index()] = 31.0;
    strengths[StageId::EyeAegyosalRemove.index()] = 40.0;
    let frame_a = feature_frame(&params, &strengths, "g:96x128", false);
    let stage_a = frame_a.stage(stage_exec_pos(StageId::EyeAegyosalRemove.index()), StageId::EyeAegyosalRemove);
    assert!(!session
        .retouch
        .cache_mut(View::Preview)
        .unwrap()
        .features
        .as_ref()
        .unwrap()
        .rois(StageId::EyeAegyosalRemove.index())
        .is_empty());
    let mut output = mock_compute(&mut session, &frame_a, &stage_a)?;
    output.feature_deltas = Some(vec![cached_delta(0.125)]);
    StageCache::new(&mut session).commit(&frame_a, &stage_a, output)?;
    session.retouch.cache_mut(View::Preview).unwrap().stages[stage_a.index()] = None;
    let mut different = strengths;
    different[StageId::EyeBag.index()] = 49.0;
    let frame_b = feature_frame(&params, &different, "g:96x128", false);
    let stage_b = frame_b.stage(stage_a.exec_pos, stage_a.spec.id);
    assert!(
        !StageCache::new(&mut session).lookup(&frame_b, &stage_b)?,
        "same coarse bucket must not create an exact hit"
    );
    let frame_geom = feature_frame(&params, &strengths, "changed:96x128", false);
    assert!(
        !StageCache::new(&mut session).lookup(&frame_geom, &stage_a)?,
        "geometry identity must isolate deltas"
    );
    assert!(StageCache::new(&mut session).lookup(&frame_a, &stage_a)?);
    assert_eq!(
        session.diagnostics.stages.last().unwrap().cache_outcome,
        "ram_delta_hit"
    );
    let cache = session.retouch.cache_mut(View::Preview).unwrap();
    assert_eq!(
        cache.stages[stage_a.index()].as_ref().unwrap().quality,
        StageQuality::Exact
    );
    let StageData::Sparse(patches) = &cache.stages[stage_a.index()].as_ref().unwrap().data else {
        panic!("real projected material required");
    };
    assert!(!patches.is_empty());
    assert!(patches.iter().any(|p| p.delta.iter().any(|v| *v != 0.0)));

    session.retouch.feature_delta_cache.clear();
    let draft = feature_frame(&params, &strengths, "g:96x128", true);
    let mut output = mock_compute(&mut session, &draft, &stage_a)?;
    output.feature_deltas = Some(vec![cached_delta(0.25)]);
    StageCache::new(&mut session).commit(&draft, &stage_a, output)?;
    session.retouch.cache_mut(View::Preview).unwrap().stages[stage_a.index()] = None;
    assert!(
        !StageCache::new(&mut session).lookup(&frame_a, &stage_a)?,
        "interactive delta cannot be relabelled as exact"
    );
    assert!(StageCache::new(&mut session).lookup(&draft, &stage_a)?);
    assert_eq!(
        session.diagnostics.stages.last().unwrap().cache_outcome,
        "interactive_delta_approx_hit"
    );
    Ok(())
}

#[test]
fn tiled_and_raw_cache_keys_keep_f32_dependencies() {
    let mut session = session();
    let first = TiledBlockKey {
        geom_key: "g".into(),
        stage: StageId::FaceTexturedSmooth.index(),
        upstream: dependency_bits(&[31.000_01]),
        gx: 0,
        gy: 0,
    };
    session
        .retouch
        .insert_tiled_block(first.clone(), Arc::new(vec![0.5; 3]));
    assert!(session.retouch.tiled_block_cache.contains_key(&first));
    let second = TiledBlockKey {
        upstream: dependency_bits(&[31.000_02]),
        ..first
    };
    assert!(!session.retouch.tiled_block_cache.contains_key(&second));
    assert_ne!(
        cache::raw_prefix("g", &[31.000_01]),
        cache::raw_prefix("g", &[31.000_02])
    );
}

#[test]
fn stage_cache_persists_and_restores_exact_deltas_without_loading_models() -> Result<()> {
    struct AmpleSpace;
    impl pm_cache::VolumeSpaceProbe for AmpleSpace {
        fn probe(&self, _: &Path) -> Result<pm_cache::VolumeSpace> {
            Ok(pm_cache::VolumeSpace {
                total_bytes: 500 << 30,
                available_bytes: 400 << 30,
            })
        }
    }
    let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/stage_executor");
    fs::create_dir_all(&qa)?;
    let fixture = tempfile::tempdir_in(qa)?;
    // EyeBag now has a native path. Exercise the 512-square persistent ROI contract.
    let models = fixture.path().join("models");
    let stage_id = StageId::FaceSkinUnify;
    let model =
        pm_ai::model_paths::resolve_retouch_paths(&models, stage_id.spec().preset.key()).model;
    fs::create_dir_all(model.parent().unwrap())?;
    fs::write(model, b"identity-only fixture; never loaded as a model")?;
    let store = Arc::new(pm_cache::CacheStore::open_with_probe(
        &fixture.path().join("cache"),
        Arc::new(AmpleSpace),
    )?);
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    strengths[stage_id.index()] = 30.0;
    let mut exact = feature_frame(&params, &strengths, "g:96x128", false);
    exact.request.dir = Some(&models);
    let stage = exact.stage(stage_exec_pos(stage_id.index()), stage_id);
    let delta = cached_delta(0.125);
    {
        let mut first = feature_session(&params);
        first.doc.source_sha256 = Some([7; 32]);
        Arc::get_mut(&mut first.cache_hub)
            .unwrap()
            .replace_store_for_test(store.clone());
        let mut output = mock_compute(&mut first, &exact, &stage)?;
        output.feature_deltas = Some(vec![delta.clone()]);
        StageCache::new(&mut first).commit(&exact, &stage, output)?;
        first.cache_hub.sparse_persistence().unwrap().flush();
        assert_eq!(first.retouch_pool.resident_count(), 0);
        assert!(first.cache_hub.request_cache_timings().persist_ms > 0.0);
    }
    let mut second = feature_session(&params);
    second.doc.source_sha256 = Some([7; 32]);
    Arc::get_mut(&mut second.cache_hub)
        .unwrap()
        .replace_store_for_test(store);
    let mut draft = feature_frame(&params, &strengths, "g:96x128", true);
    draft.request.dir = Some(&models);
    assert!(
        !StageCache::new(&mut second).lookup(&draft, &stage)?,
        "interactive request must not silently restore settled disk materials"
    );
    assert!(StageCache::new(&mut second).lookup(&exact, &stage)?);
    assert_eq!(
        second.diagnostics.stages.last().unwrap().cache_outcome,
        "disk_request_cache_hit"
    );
    let key = feature_delta_key(
        "g:96x128",
        &strengths,
        0.0,
        stage_id.index(),
        StageQuality::Exact,
    );
    assert_eq!(
        second.retouch.feature_delta_cache[&key][0]
            .delta_512
            .as_ref(),
        delta.delta_512.as_ref()
    );
    assert_eq!(second.retouch_pool.resident_count(), 0);
    Ok(())
}

#[test]
fn partial_roi_material_cannot_claim_a_new_region_or_preview_as_a_hit() -> Result<()> {
    let params = AdjustParams::default();
    let mut session = feature_session(&params);
    let id = StageId::EyeWhiten;
    let mut strengths = [0.0; COUNT];
    strengths[id.index()] = 50.0;
    let rois = session.retouch.caches[0].as_ref().unwrap().features.as_ref().unwrap().rois(id.index());
    assert!(rois.len() >= 2, "fixture needs separate left/right eye ROIs");
    let rect = rois[1].rect;
    let count = rois.len();
    let exact = feature_frame(&params, &strengths, "g:96x128", false);
    let stage = exact.stage(stage_exec_pos(id.index()), id);
    let key = feature_delta_key("g:96x128", &strengths, 0.0, id.index(), StageQuality::Exact);
    session.retouch.insert_feature_delta(key.clone(), vec![cached_delta(0.1)]);
    assert!(!StageCache::new(&mut session).lookup(&exact, &stage)?, "one eye is not a complete preview");
    let mut context = features::Context::new(analysis(), &params, (96, 128))?;
    context.origin = [rect[0], rect[1]];
    session.retouch.seed_test_preview_cache(rect[2] - rect[0], rect[3] - rect[1]);
    let mut region = session.retouch.caches[0].take().unwrap();
    region.key = "other-eye-region".into();
    region.origin = context.origin;
    region.features = Some(context);
    session.retouch.region_caches.push(region);
    let mut request = feature_frame(&params, &strengths, "g:96x128", false);
    request.request.view = View::Region { x: rect[0], y: rect[1], width: rect[2] - rect[0], height: rect[3] - rect[1] };
    request.rect = ViewportRect::new(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]);
    let stage = request.stage(stage_exec_pos(id.index()), id);
    assert!(!StageCache::new(&mut session).lookup(&request, &stage)?, "panning to the other eye cannot reuse the first eye as complete");
    assert!(session.retouch.region_caches.last().unwrap().stages[id.index()].is_none());
    let complete: Vec<_> = (0..count).map(|roi_idx| {
        let mut entry = cached_delta(0.1);
        entry.roi_idx = roi_idx;
        entry
    }).collect();
    session.retouch.insert_feature_delta(key, complete);
    assert!(StageCache::new(&mut session).lookup(&request, &stage)?);
    let cache = session.retouch.region_caches.last_mut().unwrap();
    let base = cache.base.rgba.clone();
    let pixels = ensure_composed_l2(cache, strengths, SparseSubParams::default(), 0.5, request.request.view, true)?;
    assert_ne!(pixels, base, "accepted material must really project a nonzero beauty layer");
    Ok(())
}

#[test]
fn interactive_region_uses_exact_canonical_material_before_model_execution() -> Result<()> {
    let params = AdjustParams::default();
    let mut session = feature_session(&params);
    let id = StageId::EyeWhiten;
    let mut strengths = [0.0; COUNT];
    strengths[id.index()] = 50.0;
    let context = features::Context::new(analysis(), &params, (192, 256))?;
    let complete: Vec<_> = (0..context.rois(id.index()).len()).map(|roi_idx| {
        let mut entry = cached_delta(0.1);
        entry.roi_idx = roi_idx;
        entry
    }).collect();
    assert!(complete.len() >= 2);
    session.retouch.insert_feature_delta(
        feature_delta_key("g:cross_scale", &strengths, 0.0, id.index(), StageQuality::Exact), complete,
    );
    session.retouch.seed_test_preview_cache(192, 256);
    let mut region = session.retouch.caches[0].take().unwrap();
    region.key = "interactive-region".into();
    region.features = Some(context);
    session.retouch.region_caches.push(region);
    let view = View::Region { x: 0, y: 0, width: 192, height: 256 };
    let frame = FrameExchange::new(StageRequest {
        routes: StageRoutes::resolve(&strengths, None),
        params: &params, strengths: &strengths, canvas: (192, 256), full: (192, 256),
        view, interactive: true, caller_interactive: true, any_features: true, dir: None,
    }, "g:192x256", ViewportRect::new(0, 0, 192, 256), SparseSubParams::default(), None, None);
    execute_with(&mut session, &frame, |_, _, _| panic!("zoom must not acquire/infer a model"))?;
    assert!(session.diagnostics.stages.iter().any(|record| record.cache_outcome == "preview_cross_scale_hit"));
    let cache = session.retouch.region_caches.last_mut().unwrap();
    assert_eq!(cache.stages[id.index()].as_ref().unwrap().quality, StageQuality::Exact);
    let base = cache.base.rgba.clone();
    assert_ne!(ensure_composed_l2(cache, strengths, SparseSubParams::default(), 0.5, view, true)?, base);
    assert_eq!(session.retouch_pool.resident_count(), 0);
    Ok(())
}

#[test]
fn hair_flyaway_change_does_not_invalidate_hair_strand_and_clothes_key_ignores_slider_degrees() -> Result<()> {
    let mut session = session();
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    strengths[StageId::HairFlyaway.index()] = 40.0;
    strengths[StageId::HairStrand.index()] = 60.0;
    execute_with(&mut session, &frame(&params, &strengths, "g:2x2", false), mock_compute)?;
    let strand_tag = session.retouch.cache_mut(View::Preview).unwrap().stages
        [StageId::HairStrand.index()]
        .as_ref()
        .unwrap()
        .gpu_tag;

    // Changing HairFlyaway strength must NOT invalidate or re-run HairStrand.
    strengths[StageId::HairFlyaway.index()] = 85.0;
    let mut recomputed = Vec::new();
    execute_with(&mut session, &frame(&params, &strengths, "g:2x2", false), |s, f, st| {
        recomputed.push(st.spec.id);
        mock_compute(s, f, st)
    })?;
    assert!(
        !recomputed.contains(&StageId::HairStrand),
        "HairFlyaway drag must not invalidate HairStrand: recomputed={recomputed:?}"
    );
    assert_eq!(
        session.retouch.cache_mut(View::Preview).unwrap().stages[StageId::HairStrand.index()]
            .as_ref()
            .unwrap()
            .gpu_tag,
        strand_tag
    );

    // ClothesWrinkle upstream signature must be independent of its 4 continuous slider weights.
    let mut s_clothes = [0.0; COUNT];
    s_clothes[StageId::ClothesWrinkle.index()] = 100.0;
    let sub_a = SparseSubParams {
        clothes_coarse_top: 0.2,
        clothes_coarse_bottom: 0.4,
        clothes_detail_top: 0.6,
        clothes_detail_bottom: 0.8,
        ..SparseSubParams::default()
    };
    let sub_b = SparseSubParams {
        clothes_coarse_top: 0.9,
        clothes_coarse_bottom: 0.1,
        clothes_detail_top: 0.3,
        clothes_detail_bottom: 0.5,
        ..SparseSubParams::default()
    };
    assert_eq!(
        feature_upstream_for_view_mode_sub(&s_clothes, sub_a, StageId::ClothesWrinkle.index(), View::Preview, true),
        feature_upstream_for_view_mode_sub(&s_clothes, sub_b, StageId::ClothesWrinkle.index(), View::Preview, true),
        "ClothesWrinkle stage key must not include its 4 continuous slider weights"
    );
    Ok(())
}

#[test]
fn errors_close_entered_stage_records_and_keep_successful_upstream() {
    let mut session = session();
    let params = AdjustParams::default();
    let mut strengths = [0.0; COUNT];
    strengths[StageId::FaceTexturedSmooth.index()] = 30.0;
    strengths[StageId::FaceDeoil.index()] = 30.0;
    let error = execute_with(
        &mut session,
        &frame(&params, &strengths, "g:2x2", false),
        |s, f, stage| {
            if stage.spec.id == StageId::FaceDeoil {
                bail!("mock provider failure");
            }
            mock_compute(s, f, stage)
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("mock provider failure"));
    assert!(
        session.retouch.cache_mut(View::Preview).unwrap().stages[StageId::FaceTexturedSmooth.index()]
            .is_some()
    );
    assert_eq!(
        session.diagnostics.stages.last().unwrap().cache_outcome,
        "failed"
    );
    assert_eq!(
        session
            .diagnostics.contract
            .stage_providers
            .last()
            .unwrap()
            .cache_outcome,
        "failed"
    );
}
