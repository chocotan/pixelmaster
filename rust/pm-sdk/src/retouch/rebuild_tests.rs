use super::*;

#[test]
fn hand_veins_and_downstream_proven_noop_move_into_viewport_never_crash_strict_upstream() {
    let (w, h) = (64u32, 64u32);
    let mut rt = RetouchRuntime::default();
    let view = View::Region {
        x: 0,
        y: 0,
        width: 32,
        height: 32,
    };
    let req_initial = pm_render_contract::ViewportRect::new(0, 0, 32, 32);
    let mut strengths = [0.0f32; COUNT];
    strengths[StageId::BodyBlemish.index()] = 30.0;
    strengths[StageId::HandVeins.index()] = 75.0;
    strengths[StageId::BodyNeutralGray.index()] = 40.0;
    let sub = SparseSubParams::default();

    let up_hv = feature_upstream_for_view_mode(
        &strengths,
        0.0,
        StageId::HandVeins.index(),
        view,
        true,
    );
    let up_bng = feature_upstream_for_view_mode(
        &strengths,
        0.0,
        StageId::BodyNeutralGray.index(),
        view,
        true,
    );
    let up_bb = feature_upstream_for_view_mode(
        &strengths,
        0.0,
        StageId::BodyBlemish.index(),
        view,
        true,
    );

    let mut stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
    stages[StageId::BodyBlemish.index()] = Some(Stage::new(
        up_bb.clone(),
        StageData::Sparse(vec![]),
    ));
    stages[StageId::HandVeins.index()] = Some(Stage::new(
        up_hv.clone(),
        StageData::Sparse(vec![]),
    ));
    stages[StageId::BodyNeutralGray.index()] = Some(Stage::new(
        up_bng.clone(),
        StageData::Sparse(vec![]),
    ));
    let ckey = String::from("region:initial");
    let geom_key = String::from("g0");
    rt.region_caches.push(Cache {
        key: ckey.clone(),
        geom_key: geom_key.clone(),
        mask_key: "m0".into(),
        non_face_l1_key: "nf0".into(),
        origin: [0, 0],
        base: Frame {
            width: w,
            height: h,
            rgba: vec![128; (w * h * 4) as usize],
            gpu_ms: 0.0,
            mip: 0,
        },
        stages,
        features: None,
        skin_masks: [None, None],
        composed_l2: None,
        base_rgb_f32: None,
        roi_inputs: HashMap::new(),
        native_hd_roi_inputs: HashMap::new(),
        roi_masks: HashMap::new(),
    });

    let scope = proven_noop_scope_digest(
        req_initial,
        0,
        &up_hv,
        &geom_key,
        StageId::HandVeins.index(),
    );
    rt.set_coverage(
        &ckey,
        StageId::HandVeins.index(),
        Some(pm_render_contract::StageCoverage::ProvenNoOp {
            valid_rect: req_initial,
            scope_digest: scope,
        }),
    );

    assert!(rt.stage_coverage_valid(
        rt.region_caches.last().unwrap(),
        StageId::HandVeins.index(),
        pm_render_contract::ViewportRect::new(4, 4, 24, 24),
        0,
        &up_hv
    ));
    let composed_init = ensure_composed_l2(
        rt.region_caches.last_mut().unwrap(),
        strengths,
        sub,
        0.0,
        view,
        true,
    )
    .unwrap();
    assert_eq!(composed_init.len(), (w * h * 4) as usize);

    let moved_req = pm_render_contract::ViewportRect::new(16, 16, 48, 48);
    assert!(!rt.stage_coverage_valid(
        rt.region_caches.last().unwrap(),
        StageId::HandVeins.index(),
        moved_req,
        0,
        &up_hv
    ));

    strengths[StageId::BodyBlemish.index()] = 60.0;
    rt.invalidate_stage_and_downstream(view, StageId::BodyBlemish.index());
    let cache_after_inv = rt.region_caches.last().unwrap();
    assert!(cache_after_inv.stages[StageId::HandVeins.index()].is_some());
    assert!(cache_after_inv.stages[StageId::BodyNeutralGray.index()].is_none());
    assert!(cache_after_inv.composed_l2.is_none());

    let new_up_bb =
        feature_upstream_for_view_mode(&strengths, 0.0, StageId::BodyBlemish.index(), view, true);
    let new_up_hv =
        feature_upstream_for_view_mode(&strengths, 0.0, StageId::HandVeins.index(), view, true);
    let new_up_bng = feature_upstream_for_view_mode(
        &strengths,
        0.0,
        StageId::BodyNeutralGray.index(),
        view,
        true,
    );
    {
        let c = rt.region_caches.last_mut().unwrap();
        c.stages[StageId::BodyBlemish.index()] = Some(Stage::new(
            new_up_bb,
            StageData::Sparse(vec![]),
        ));
        c.stages[StageId::HandVeins.index()] = Some(Stage::new(
            new_up_hv,
            StageData::Sparse(vec![SparseDeltaPatch {
                rect: [32, 32, 36, 36],
                delta: vec![0.1; 4 * 4 * 3],
                body_mask: Some(vec![1.0; 4 * 4]),
                wocan_mask: None,
                multihead_masks: None,
                high_freq_rgb: None,
            }]),
        ));
        c.stages[StageId::BodyNeutralGray.index()] = Some(Stage::new(
            new_up_bng,
            StageData::Sparse(vec![]),
        ));
    }
    let composed_moved = ensure_composed_l2(
        rt.region_caches.last_mut().unwrap(),
        strengths,
        sub,
        0.0,
        view,
        true,
    )
    .expect("strict_upstream compose must never fail after HandVeins moves into viewport");
    let hand_px = (33 * w as usize + 33) * 4;
    assert!(
        composed_moved[hand_px] > 128,
        "hand pixel must reflect HandVeins retouch once moved into viewport, got {}",
        composed_moved[hand_px]
    );
}

#[test]
fn eye_size_warp_decoupling_and_multihead_disjoint_batches() {
    let base = AdjustParams::default();
    let eye_only = AdjustParams {
        eye_size: 42.0,
        eye_width: 15.0,
        eye_tilt: -10.0,
        ..AdjustParams::default()
    };
    let delta = warp_delta_mask(&base, &eye_only);
    assert_eq!(delta, WarpZoneMask::EYE);

    assert!(stage_warp_footprint(StageId::EyeRedness.index()).intersects(delta));
    assert!(stage_warp_footprint(StageId::EyeWhiten.index()).intersects(delta));
    assert!(stage_warp_footprint(StageId::EyelidEnhance.index()).intersects(delta));
    for unchanged in [
        StageId::FaceBlemishLegacy,
        StageId::FaceBlemish,
        StageId::FaceTexturedSmooth,
        StageId::FaceNeutralGray,
        StageId::FaceSkinUnify,
        StageId::NasolabialFolds,
        StageId::FaceMole,
        StageId::LipWrinkles,
        StageId::MarionetteLines,
        StageId::PerioralWrinkles,
        StageId::TeethRepair,
        StageId::HairSmooth,
        StageId::HandVeins,
        StageId::BodyBlemish,
    ] {
        assert!(
            !stage_warp_footprint(unchanged.index()).intersects(delta),
            "stage {:?} should stay cached when only eyeSize changes",
            unchanged
        );
    }

    let dir = std::env::temp_dir().join("pm_sdk_multihead_route_only_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("retouch")).unwrap();
    std::fs::write(dir.join("retouch/face_blemish.onnx"), b"stub").unwrap();
    let p_multi = AdjustParams {
        retouch_blemish: 55.0,
        retouch_blemish_legacy: 30.0,
        ..AdjustParams::default()
    };
    let degs = degrees_with_dir(&p_multi, Some(&dir));
    assert_eq!(degs[StageId::FaceBlemishLegacy.index()], 0.0);
    assert!(degs[StageId::FaceBlemish.index()] > 55.0);
    let _ = std::fs::remove_dir_all(&dir);

    let mut active = [false; COUNT];
    active[StageId::FaceBlemish.index()] = true;
    active[StageId::FaceNeutralGray.index()] = true;
    active[StageId::HandVeins.index()] = true;
    active[StageId::EyeRedness.index()] = true;
    active[StageId::TeethRepair.index()] = true;
    active[StageId::HairSmooth.index()] = true;
    active[StageId::ClothesWrinkleDetail.index()] = true;
    let waves = consolidate_disjoint_domain_batches(&active);
    assert_eq!(waves.len(), 2);
    assert_eq!(waves[0].len(), 6);
    assert!(waves[0].contains(&StageId::FaceBlemish.index()));
    assert!(waves[0].contains(&StageId::HandVeins.index()));
    assert!(waves[0].contains(&StageId::EyeRedness.index()));
    assert!(waves[0].contains(&StageId::TeethRepair.index()));
    assert!(waves[0].contains(&StageId::HairSmooth.index()));
    assert!(waves[0].contains(&StageId::ClothesWrinkleDetail.index()));
    assert_eq!(waves[1], vec![StageId::FaceNeutralGray.index()]);
}
