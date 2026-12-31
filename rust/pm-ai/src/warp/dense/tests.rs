use super::semantic::{
    BANK_STRIDE, SEM_BACKGROUND, SEM_BODY_SKIN, SEM_CLOTHES, SEM_EYES, SEM_FACE_SKIN, SEM_HAIR,
    SEM_LIPS, SEM_WHOLE_PERSON,
};
use super::*;
use crate::face_flow::{fit_similarity_2d, FaceFlowField, FLOW_SIZE};
use crate::{AIContext, Face};

fn make_synthetic_analysis(yaw_right_scale: f32, bumpy_zygoma: bool) -> PhotoAnalysis {
    let sw = 1000u32;
    let sh = 1200u32;
    let mut lm = vec![[500.0f32, 560.0]; 106];
    for pt in &mut lm[33..=42] { *pt = [435.0, 470.0]; }
    for pt in &mut lm[43..=51] { *pt = [435.0, 428.0]; }
    for pt in &mut lm[52..=71] { *pt = [500.0, 645.0]; }
    for pt in &mut lm[72..=86] { *pt = [500.0, 565.0]; }
    for pt in &mut lm[87..=96] { *pt = [565.0, 470.0]; }
    for pt in &mut lm[97..=105] { *pt = [565.0, 428.0]; }
    lm[35] = [405.0, 470.0];
    lm[39] = [465.0, 470.0];
    lm[38] = [435.0, 470.0];
    lm[89] = [535.0, 470.0];
    lm[93] = [595.0, 470.0];
    lm[88] = [565.0, 470.0];
    lm[72] = [500.0, 465.0];
    lm[73] = [500.0, 505.0];
    lm[77] = [465.0, 580.0];
    lm[83] = [535.0, 580.0];
    lm[52] = [455.0, 645.0];
    lm[61] = [545.0, 645.0];
    lm[0] = [500.0, 750.0];

    // Realistic smooth oval left & right contour chains (16 stations each)
    let left_chain = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8];
    let right_chain = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19, 20, 21, 22, 23, 24];
    for (i, (&li, &ri)) in left_chain.iter().zip(right_chain.iter()).enumerate() {
        let t = i as f32 / 16.0;
        let y = 450.0 + t * 290.0;
        // Oval half-width peaking near 140px at cheek and tapering to chin
        let mut half = 140.0 * (1.0 - (t * 0.92).powf(2.2)).max(0.15);
        if bumpy_zygoma {
            // Add protruding zygoma bump at i=3..4 and hollow cheek dip at i=7..8
            if i == 3 || i == 4 {
                half += 22.0;
            } else if i == 7 || i == 8 {
                half -= 18.0;
            }
        }
        lm[li] = [500.0 - half, y];
        lm[ri] = [500.0 + half * yaw_right_scale, y];
    }

    let face = Face {
        bbox: [360.0, 380.0, 640.0, 760.0],
        score: 0.99,
        kps: [[435.0, 470.0], [565.0, 470.0], [500.0, 565.0], [455.0, 645.0], [545.0, 645.0]],
        landmarks: lm,
        landmarks_194: None,
        visibility_142: None,
        pose_euler: None,
        skin_tone: [0.6, 0.5, 0.45],
        regions: None,
        person_id: None,
        instance_id: None,
    };
    PhotoAnalysis {
        context: AIContext {
            faces: vec![face],
            poses: Vec::new(),
            ..AIContext::default()
        },
        source_width: sw,
        source_height: sh,
        proxy_width: 0,
        proxy_height: 0,
        person_count: 1,
        face_mask_rgba: None,
        local_tone_bank: None,
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces: [0, -1, -1, -1],
        person_previews: [None, None, None, None],
        face_smooth_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    }
}

#[test]
fn neural_smooth_flow_drives_face_fluency_without_double_stacking() {
    let mut a = make_synthetic_analysis(1.0, false);
    let tpl = [
        [95.7, 119.0],
        [160.3, 119.0],
        [128.0, 157.9],
        [98.7, 185.7],
        [157.3, 185.7],
    ];
    let (m, rot) = fit_similarity_2d(&a.context.faces[0].kps, &tpl).unwrap();
    let mut primary = vec![0.0f32; (FLOW_SIZE * FLOW_SIZE * 2) as usize];
    for y in 120..220 {
        for x in 40..110 {
            primary[(y * FLOW_SIZE as usize + x) * 2] = -4.0;
        }
        for x in 146..216 {
            primary[(y * FLOW_SIZE as usize + x) * 2] = 4.0;
        }
    }
    a.face_smooth_flows = vec![Some(FaceFlowField {
        width: FLOW_SIZE,
        height: FLOW_SIZE,
        flow_from_source: m,
        source_from_flow_rot: rot,
        primary_xy: primary,
        subtle_xy: Vec::new(),
    })];

    let mut p = LiquifyParams::default();
    p.face_fluency = 100.0;
    let wf = build_dense_warp_field(&a, &p, None).unwrap();
    let (ldx, _) = wf.sample_at_source(390.0, 620.0);
    let (rdx, _) = wf.sample_at_source(610.0, 620.0);
    assert!(ldx < -4.0, "left contour must smooth inward via neural flow, got {ldx}");
    assert!(rdx > 4.0, "right contour must smooth inward via neural flow, got {rdx}");
}

#[test]
fn semantic_mask_damps_background_and_locks_organs() {
    let mut a = make_synthetic_analysis(1.0, false);
    let pw = 250u32;
    let ph = 300u32;
    a.proxy_width = pw;
    a.proxy_height = ph;
    let mut bank = vec![0u8; (pw * ph) as usize * BANK_STRIDE];
    for y in 0..ph as usize {
        for x in 0..pw as usize {
            let sx = x as f32 * 4.0;
            let sy = y as f32 * 4.0;
            let base = (y * pw as usize + x) * BANK_STRIDE;
            let in_face = ((sx - 500.0) / 140.0).powi(2) + ((sy - 580.0) / 170.0).powi(2) < 1.0;
            if in_face {
                bank[base + SEM_FACE_SKIN] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            } else {
                bank[base + SEM_BACKGROUND] = 255;
            }
            // Place left eye organ lock
            if (sx - 435.0).hypot(sy - 470.0) < 25.0 {
                bank[base + SEM_EYES] = 255;
            }
        }
    }
    a.local_tone_bank = Some(bank);

    let mut p = LiquifyParams::default();
    p.hegu = -100.0;
    let wf = build_dense_warp_field(&a, &p, None).unwrap();
    // Left jawline at y=620 sits near x=396; pure background sits outside at x=310.
    let (jaw_dx, _) = wf.sample_at_source(396.0, 620.0);
    let (bg_dx, _) = wf.sample_at_source(310.0, 620.0);
    let (eye_dx, eye_dy) = wf.sample_at_source(435.0, 470.0);
    assert!(jaw_dx < -4.0, "jaw contour must slim decisively, got {jaw_dx}");
    assert!(
        bg_dx.abs() < jaw_dx.abs() * 0.20,
        "pure background outside jaw must be damped, jaw={jaw_dx}, bg={bg_dx}"
    );
    assert!(eye_dx.hypot(eye_dy) < 0.25, "eye organ must stay locked, got ({eye_dx}, {eye_dy})");
}

#[test]
fn profile_yaw_attenuates_occluded_far_side_to_zero() {
    // Strong 3/4 profile: right side compressed to 20% width
    let a = make_synthetic_analysis(0.20, false);
    let mut p = LiquifyParams::default();
    p.face_slim = 100.0;
    let wf = build_dense_warp_field(&a, &p, None).unwrap();
    // Left jaw at y=620 sits at x=396; right occluded contour sits at x=521.
    let (near_dx, _) = wf.sample_at_source(396.0, 620.0);
    let (far_dx, _) = wf.sample_at_source(521.0, 620.0);
    assert!(near_dx < -4.0, "visible near cheek should slim, got {near_dx}");
    assert!(
        far_dx.abs() < 0.35,
        "occluded far side on 3/4 profile must attenuate near zero, got {far_dx}"
    );
}

#[test]
fn facial_fluency_pulls_protruding_zygoma_and_lifts_hollow_cheek() {
    let a = make_synthetic_analysis(1.0, true);
    let mut p = LiquifyParams::default();
    p.face_fluency = 100.0;
    let wf = build_dense_warp_field(&a, &p, None).unwrap();
    // Left zygoma protrusion sits near y=515, x=350 -> should pull INWARD (backward dx < 0)
    let (zyg_dx, _) = wf.sample_at_source(350.0, 515.0);
    // Left hollow cheek dip sits near y=585, x=385 -> should lift OUTWARD (backward dx > 0)
    let (hol_dx, _) = wf.sample_at_source(385.0, 585.0);
    assert!(zyg_dx < -1.0, "protruding zygoma should pull inward (dx < 0), got {zyg_dx}");
    assert!(hol_dx > 0.5, "hollow cheek dip should lift outward (dx > 0), got {hol_dx}");
}

#[test]
fn jacobian_guard_keeps_stacked_sliders_fold_free() {
    let a = make_synthetic_analysis(1.0, false);
    let mut p = LiquifyParams::default();
    p.face_slim = 100.0;
    p.v_face = 100.0;
    p.hegu = 100.0;
    p.quangu = 100.0;
    p.face_small = 100.0;
    let wf = build_dense_warp_field(&a, &p, None).unwrap();
    assert!(wf.xy.iter().all(|v| v.is_finite()));
    let w = wf.width as usize;
    let h = wf.height as usize;
    let sx = wf.source_width as f32 / w as f32;
    let sy = wf.source_height as f32 / h as f32;
    let mut min_det = f32::INFINITY;
    let mut min_pt = (0usize, 0usize);
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let il = (y * w + (x - 1)) * 2;
            let ir = (y * w + (x + 1)) * 2;
            let iu = ((y - 1) * w + x) * 2;
            let id = ((y + 1) * w + x) * 2;
            let ddx_dx = (wf.xy[ir] - wf.xy[il]) / (2.0 * sx);
            let ddx_dy = (wf.xy[id] - wf.xy[iu]) / (2.0 * sy);
            let ddy_dx = (wf.xy[ir + 1] - wf.xy[il + 1]) / (2.0 * sx);
            let ddy_dy = (wf.xy[id + 1] - wf.xy[iu + 1]) / (2.0 * sy);
            let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
            if det < min_det {
                min_det = det;
                min_pt = (x, y);
            }
        }
    }
    let idx = (min_pt.1 * w + min_pt.0) * 2;
    assert!(
        min_det > 0.15,
        "stacked max sliders must remain fold-free, min det(J)={min_det} at {:?} (src=({:.1},{:.1}), d=({:.2},{:.2}))",
        min_pt,
        min_pt.0 as f32 * sx,
        min_pt.1 as f32 * sy,
        wf.xy[idx],
        wf.xy[idx + 1]
    );
}

#[test]
fn small_face_scales_isotropically_and_protects_body_skin_and_clothes() {
    let mut a = make_synthetic_analysis(1.0, false);
    let pw = 250usize;
    let ph = 300usize;
    a.proxy_width = pw as u32;
    a.proxy_height = ph as u32;
    let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
    for py in 0..ph {
        for px in 0..pw {
            let sx = px as f32 * 4.0;
            let sy = py as f32 * 4.0;
            let base = (py * pw + px) * BANK_STRIDE;
            let in_face = ((sx - 500.0) / 145.0).powi(2) + ((sy - 580.0) / 180.0).powi(2) < 1.0;
            if in_face {
                bank[base + SEM_FACE_SKIN] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            } else {
                bank[base + SEM_BACKGROUND] = 255;
            }
            if (sx - 435.0).hypot(sy - 470.0) < 25.0 || (sx - 565.0).hypot(sy - 470.0) < 25.0 {
                bank[base + SEM_EYES] = 255;
            }
            if (sx - 500.0).hypot(sy - 645.0) < 35.0 {
                bank[base + SEM_LIPS] = 255;
            }
            // V-sign finger touching right cheek edge at x=[645..730], y=[530..610]
            if (645.0..=730.0).contains(&sx) && (530.0..=610.0).contains(&sy) {
                bank[base + SEM_FACE_SKIN] = 0;
                bank[base + SEM_BACKGROUND] = 0;
                bank[base + SEM_BODY_SKIN] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            }
            // Shirt collar directly under chin at y >= 775
            if sy >= 775.0 && (380.0..=620.0).contains(&sx) {
                bank[base + SEM_FACE_SKIN] = 0;
                bank[base + SEM_BACKGROUND] = 0;
                bank[base + SEM_CLOTHES] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            }
        }
    }
    a.local_tone_bank = Some(bank);

    let mut p_pos = LiquifyParams::default();
    p_pos.face_small = 100.0;
    let wf = build_dense_warp_field(&a, &p_pos, None).unwrap();

    // Anchor center C is at x=500, y=0.55*470 + 0.45*505 = 485.75
    // Left eye (435, 470) & right eye (565, 470) should move symmetrically inward toward C
    // (backward dx < 0 for left eye, dx > 0 for right eye).
    let (le_dx, _) = wf.sample_at_source(435.0, 470.0);
    let (re_dx, _) = wf.sample_at_source(565.0, 470.0);
    assert!(le_dx < -3.0 && re_dx > 3.0, "eyes must scale isotropically with face_small: le={le_dx}, re={re_dx}");
    assert!((le_dx + re_dx).abs() < 0.5, "eye scaling must be bilaterally symmetric: le={le_dx}, re={re_dx}");

    // Chin (500, 720) & mouth (500, 645) should BOTH scale upward smoothly at the SAME ratio k = s/(1-s),
    // keeping mouth-to-chin ratio proportional (never squashing chin into lips!).
    let (_, mouth_dy) = wf.sample_at_source(500.0, 645.0);
    let (_, chin_dy) = wf.sample_at_source(500.0, 720.0);
    let k_mouth = mouth_dy / (645.0 - 485.75);
    let k_chin = chin_dy / (720.0 - 485.75);
    assert!(
        (k_mouth - k_chin).abs() < 0.015 && k_mouth > 0.05,
        "mouth and chin must share isotropic scale factor (no chin squash): k_mouth={k_mouth:.4}, k_chin={k_chin:.4}"
    );

    // Finger (SEM_BODY_SKIN) and collar (SEM_CLOTHES) must stay strongly protected!
    let (fin_dx, fin_dy) = wf.sample_at_source(690.0, 570.0);
    let (col_dx, col_dy) = wf.sample_at_source(500.0, 820.0);
    assert!(
        fin_dx.hypot(fin_dy) < 1.8,
        "finger (BodySkin) beside cheek must stay protected, got ({fin_dx:.2}, {fin_dy:.2})"
    );
    assert!(
        col_dx.hypot(col_dy) < 1.8,
        "shirt collar (Clothes) under chin must stay protected, got ({col_dx:.2}, {col_dy:.2})"
    );

    // Negative face_small = -100 enlarges symmetrically (opposite sign at eyes)
    let mut p_neg = LiquifyParams::default();
    p_neg.face_small = -100.0;
    let wf_neg = build_dense_warp_field(&a, &p_neg, None).unwrap();
    let (le_neg_dx, _) = wf_neg.sample_at_source(435.0, 470.0);
    assert!(le_neg_dx > 3.0, "negative face_small must enlarge symmetrically, got {le_neg_dx}");
}

#[test]
fn stacked_chin_sliders_stay_bounded_convex_and_protect_collar() {
    let mut a = make_synthetic_analysis(1.0, false);
    let pw = 250usize;
    let ph = 300usize;
    a.proxy_width = pw as u32;
    a.proxy_height = ph as u32;
    let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
    for py in 0..ph {
        for px in 0..pw {
            let sx = px as f32 * 4.0;
            let sy = py as f32 * 4.0;
            let base = (py * pw + px) * BANK_STRIDE;
            let in_face = ((sx - 500.0) / 145.0).powi(2) + ((sy - 580.0) / 180.0).powi(2) < 1.0;
            if in_face {
                bank[base + SEM_FACE_SKIN] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            } else {
                bank[base + SEM_BACKGROUND] = 255;
            }
            if sy >= 780.0 && (380.0..=620.0).contains(&sx) {
                bank[base + SEM_FACE_SKIN] = 0;
                bank[base + SEM_BACKGROUND] = 0;
                bank[base + SEM_CLOTHES] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            }
        }
    }
    a.local_tone_bank = Some(bank);
    let mut p = LiquifyParams::default();
    p.chin_sharp = 100.0;
    p.dianxiaba = 100.0;
    p.shouxiaba = 100.0;
    p.chin_len = 100.0;
    let wf = build_dense_warp_field(&a, &p, None).unwrap();

    // Face height fh ≈ 300px; stacked vertical chin stretch must stay <= 4.8% of fh (~14.5px),
    // never the broken 13-14% rubber stretch (~40px).
    let (_, chin_dy) = wf.sample_at_source(500.0, 745.0);
    assert!(
        chin_dy < -2.0 && chin_dy > -16.0,
        "stacked chin vertical stretch must stay natural & bounded, got chin_dy={chin_dy:.2}"
    );

    // Collar below chin must be protected (no horizontal tear across shirt collar).
    let (col_dx, col_dy) = wf.sample_at_source(500.0, 815.0);
    assert!(
        col_dx.hypot(col_dy) < 2.2,
        "collar below chin must stay shielded from chin elongation, got ({col_dx:.2}, {col_dy:.2})"
    );
}

#[test]
fn new_body_conditions_replace_legacy_flow_and_leave_face_only_identical() {
    let mut a = make_synthetic_analysis(1.0, false);
    let pose = crate::pose::PoseInstance {
        instance_id: None,
        person_id: 0,
        bbox: [300.0, 100.0, 700.0, 1100.0],
        score: 0.99,
        reliability: 1.0,
        face_index: Some(0),
        keypoints: [
            [500.0, 180.0, 0.99], // 0 nose
            [485.0, 170.0, 0.99], // 1 l_eye
            [515.0, 170.0, 0.99], // 2 r_eye
            [470.0, 175.0, 0.99], // 3 l_ear
            [530.0, 175.0, 0.99], // 4 r_ear
            [420.0, 300.0, 0.99], // 5 l_sh
            [580.0, 300.0, 0.99], // 6 r_sh
            [380.0, 460.0, 0.99], // 7 l_el
            [620.0, 460.0, 0.99], // 8 r_el
            [370.0, 600.0, 0.99], // 9 l_wr
            [630.0, 600.0, 0.99], // 10 r_wr
            [440.0, 620.0, 0.99], // 11 l_hip
            [560.0, 620.0, 0.99], // 12 r_hip
            [445.0, 850.0, 0.99], // 13 l_knee
            [555.0, 850.0, 0.99], // 14 r_knee
            [450.0, 1050.0, 0.99], // 15 l_ankle
            [550.0, 1050.0, 0.99], // 16 r_ankle
        ],
    };
    a.context.poses = vec![pose];

    let p_off = LiquifyParams { body_slim: 100.0, ..Default::default() };
    let missing = build_dense_warp_with_report(&a, &p_off, None, 256).unwrap();
    assert!(missing.field.is_identity(), "missing body shaping materials must stay identity");
    assert!(!missing.body_support.features[0].applied);
    a.proxy_width = a.source_width;
    a.proxy_height = a.source_height;
    let pose = &a.context.poses[0];
    let prepared = crate::body_shaping_v1_inputs::prepare_inputs(
        &vec![0; a.proxy_width as usize*a.proxy_height as usize*3],
        a.proxy_width as usize, a.proxy_height as usize, pose.bbox, &pose.keypoints).unwrap();
    a.body_shaping_materials = vec![crate::body_shaping_materials::BodyShapingPersonMaterial {
        pose_index: 0, source_bbox: pose.bbox, proxy_bbox: pose.bbox,
        normal_condition: Some(0), base_fields: Some(std::array::from_fn(|condition|
            crate::body_shaping_v1::BodyShapingFlowField::from_planar_output(
                &prepared, &[1,2,256,256], &vec![condition as f32+1.0; 2*256*256], condition as i64).unwrap())),
        feedback_scopes: Vec::new(), local_mask: None,
    }];
    let ordinary = build_dense_warp_field(&a, &p_off, None).unwrap();
    let p_on = LiquifyParams { pregnant_protect: 100.0, ..p_off };
    let pregnant = build_dense_warp_field(&a, &p_on, None).unwrap();
    let (ordinary_dx, _) = ordinary.sample_at_source(500.0, 498.0);
    let (pregnant_dx, _) = pregnant.sample_at_source(500.0, 498.0);
    assert!((pregnant_dx-3.0*ordinary_dx).abs() < 1e-4,
        "pregnancy selects condition 2 rather than multiplying an ellipse guard");
    let face_params = LiquifyParams { face_slim: 50.0, ..Default::default() };
    let face = build_face_only_dense(&a, &face_params, None, 256);
    let shared = build_dense_warp_field_with_max_edge(&a, &face_params, None, 256).unwrap();
    assert_eq!(shared.xy, face.xy, "face-only output remains byte-for-byte unchanged");
}

#[test]
fn face_fluency_with_cheek_occlusion_stays_smooth_protects_fingers_and_keeps_positive_jacobian() {
    let mut a = make_synthetic_analysis(1.0, true);
    let pw = 250usize;
    let ph = 300usize;
    a.proxy_width = pw as u32;
    a.proxy_height = ph as u32;
    let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
    for py in 0..ph {
        for px in 0..pw {
            let sx = px as f32 * 4.0;
            let sy = py as f32 * 4.0;
            let base = (py * pw + px) * BANK_STRIDE;
            let in_face = ((sx - 500.0) / 145.0).powi(2) + ((sy - 580.0) / 180.0).powi(2) < 1.0;
            if in_face {
                bank[base + SEM_FACE_SKIN] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            } else {
                bank[base + SEM_BACKGROUND] = 255;
            }
            if (sx - 435.0).hypot(sy - 470.0) < 25.0 || (sx - 565.0).hypot(sy - 470.0) < 25.0 {
                bank[base + SEM_EYES] = 255;
            }
            if (sx - 500.0).hypot(sy - 645.0) < 34.0 {
                bank[base + SEM_LIPS] = 255;
            }
            // Hair occluding upper right temple.
            if sx > 605.0 && sy < 475.0 {
                bank[base + SEM_FACE_SKIN] = 0;
                bank[base + SEM_HAIR] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            }
            // Hand/finger occluding mid-lower left cheek contour [335..398, 568..612].
            if (335.0..=398.0).contains(&sx) && (568.0..=612.0).contains(&sy) {
                bank[base + SEM_FACE_SKIN] = 0;
                bank[base + SEM_BACKGROUND] = 0;
                bank[base + SEM_BODY_SKIN] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            }
        }
    }
    a.local_tone_bank = Some(bank);

    // Also inject noisy neural smooth_flow that leaks spikes & crosses over the occluding finger
    // to prove Layer 1b Gaussian despiking + unobstructed cheek modulation never chops mid-cheek
    // and never leaks onto fingers/hair.
    let tpl = [
        [97.0, 120.5],
        [159.0, 120.5],
        [128.0, 159.0],
        [100.8, 185.0],
        [155.2, 185.0],
    ];
    let (m, rot) = fit_similarity_2d(&a.context.faces[0].kps, &tpl).unwrap();
    let mut smooth_xy = vec![0.0f32; (FLOW_SIZE * FLOW_SIZE * 2) as usize];
    for y in 110..220 {
        for x in 42..112 {
            let idx = (y * FLOW_SIZE as usize + x) * 2;
            smooth_xy[idx] = if (x + y) % 7 == 0 { -9.0 } else { -1.2 };
        }
    }
    a.face_smooth_flows = vec![Some(FaceFlowField {
        width: FLOW_SIZE,
        height: FLOW_SIZE,
        flow_from_source: m,
        source_from_flow_rot: rot,
        primary_xy: smooth_xy,
        subtle_xy: Vec::new(),
    })];

    for strength in [86.0f32, 100.0] {
        let mut p = LiquifyParams::default();
        p.face_fluency = strength;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();
        assert!(wf.xy.iter().all(|v| v.is_finite()));

        // Zero finger leakage at occluded cheek finger interior.
        let (fdx, fdy) = wf.sample_at_source(362.0, 590.0);
        assert!(
            fdx.hypot(fdy) < 0.35,
            "strength={strength} finger over cheek must stay locked, got ({fdx:.3}, {fdy:.3})"
        );
        // Zero hair leakage on occluded temple.
        let (hdx, hdy) = wf.sample_at_source(640.0, 445.0);
        assert!(
            hdx.hypot(hdy) < 0.35,
            "strength={strength} hair must stay locked, got ({hdx:.3}, {hdy:.3})"
        );

        // Smooth visible upper cheek contour curve (low 2nd-derivative roughness across 6px arc steps).
        let ys = [480.0f32, 486.0, 492.0, 498.0, 504.0, 510.0, 516.0, 522.0, 528.0];
        let dxs: Vec<f32> = ys
            .iter()
            .map(|&y| {
                let t = ((y - 450.0) / 290.0).clamp(0.0, 1.0);
                let half = 140.0 * (1.0 - (t * 0.92).powf(2.2)).max(0.15);
                wf.sample_at_source(500.0 - half + 12.0, y).0
            })
            .collect();
        let active_peak = dxs.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            active_peak > 0.8,
            "strength={strength} visible upper cheek contour must remain active (peak={active_peak:.3})"
        );
        let max_d2 = dxs
            .windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d2 < 0.50,
            "strength={strength} cheek contour curve must stay smooth (max 2nd diff={max_d2:.3}, dxs={dxs:?})"
        );
        // Smooth decay approaching the finger occlusion boundary before reaching zero at the finger.
        let pre_occ = wf.sample_at_source(378.0, 552.0).0.abs();
        assert!(
            pre_occ < active_peak && pre_occ >= fdx.hypot(fdy),
            "strength={strength} pre-occlusion taper must decay smoothly into finger guard: peak={active_peak:.3}, pre_occ={pre_occ:.3}, finger={:.3}",
            fdx.hypot(fdy)
        );

        // Positive Jacobian everywhere (no folds).
        let w = wf.width as usize;
        let h = wf.height as usize;
        let sx = wf.source_width as f32 / w as f32;
        let sy = wf.source_height as f32 / h as f32;
        let mut min_det = f32::INFINITY;
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let il = (y * w + (x - 1)) * 2;
                let ir = (y * w + (x + 1)) * 2;
                let iu = ((y - 1) * w + x) * 2;
                let id = ((y + 1) * w + x) * 2;
                let ddx_dx = (wf.xy[ir] - wf.xy[il]) / (2.0 * sx);
                let ddx_dy = (wf.xy[id] - wf.xy[iu]) / (2.0 * sy);
                let ddy_dx = (wf.xy[ir + 1] - wf.xy[il + 1]) / (2.0 * sx);
                let ddy_dy = (wf.xy[id + 1] - wf.xy[iu + 1]) / (2.0 * sy);
                let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                min_det = min_det.min(det);
            }
        }
        assert!(min_det > 0.15, "strength={strength} Jacobian must remain positive, min det={min_det}");
    }
}

#[test]
fn fluency_512_allow_keeps_cheek_and_adjacent_hairline_but_attenuates_outer_hair() {
    let mut a = make_synthetic_analysis(1.0, false);
    let pw = 250usize;
    let ph = 300usize;
    a.proxy_width = pw as u32;
    a.proxy_height = ph as u32;
    let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
    for py in 0..ph {
        for px in 0..pw {
            let sx = (px as f32 + 0.5) * (a.source_width as f32 / pw as f32);
            let sy = (py as f32 + 0.5) * (a.source_height as f32 / ph as f32);
            let base = (py * pw + px) * BANK_STRIDE;
            let nx = (sx - 500.0) / 140.0;
            let ny = (sy - 580.0) / 170.0;
            let in_face = nx * nx + ny * ny <= 1.0;
            // Thick voluminous hair curtain flanking both cheeks (extending 160 source px outward).
            let in_hair = !in_face
                && sy >= 360.0
                && sy <= 820.0
                && ((200.0..=380.0).contains(&sx) || (620.0..=800.0).contains(&sx));
            if in_face {
                bank[base + SEM_FACE_SKIN] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            } else if in_hair {
                bank[base + SEM_HAIR] = 255;
                bank[base + SEM_WHOLE_PERSON] = 255;
            } else {
                bank[base + SEM_BACKGROUND] = 255;
            }
        }
    }
    a.local_tone_bank = Some(bank);

    // Check guard mask directly at full field resolution (640x768).
    let (fw, fh) = super::face_field_dims(a.source_width, a.source_height, super::MAX_FIELD_EDGE);
    let guard = super::SemanticWarpGuard::from_analysis_cached(&a, fw as usize, fh as usize, None)
        .expect("semantic guard built");
    let fx_of = |sx: f32| (sx + 0.5) * (fw as f32 / a.source_width as f32) - 0.5;
    let fy_of = |sy: f32| (sy + 0.5) * (fh as f32 / a.source_height as f32) - 0.5;

    // 1. Cheek skin interior near contour (sx = 380, sy = 580; cheek edge at sx = 360): full allow.
    let cheek_allow = guard.fluency_512_at(fx_of(380.0), fy_of(580.0));
    assert!(
        cheek_allow > 0.90,
        "cheek skin should stay fully movable, got {cheek_allow:.3}"
    );
    // 2. Immediately adjacent hairline (sx = 356, ~2.5 field px outside cheek skin): stays movable
    //    so hairline moves smoothly with jaw without tearing.
    let adj_hair_allow = guard.fluency_512_at(fx_of(356.0), fy_of(580.0));
    assert!(
        adj_hair_allow > 0.70,
        "hair immediately adjacent to cheek must stay movable, got {adj_hair_allow:.3}"
    );
    // 3. Far outer hair (sx = 250, ~70 field px outside cheek skin): attenuated to ~0.
    let far_hair_allow = guard.fluency_512_at(fx_of(250.0), fy_of(580.0));
    assert!(
        far_hair_allow < 0.02,
        "far outer hair must be attenuated to ~0, got {far_hair_allow:.4}"
    );

    // Also verify end-to-end 512² FaceFlowField warp suppresses far outer hair while keeping cheek.
    let tpl512 = [
        [95.7 * 2.0, 119.0 * 2.0],
        [160.3 * 2.0, 119.0 * 2.0],
        [128.0 * 2.0, 157.9 * 2.0],
        [98.7 * 2.0, 185.7 * 2.0],
        [157.3 * 2.0, 185.7 * 2.0],
    ];
    let (m, rot) = fit_similarity_2d(&a.context.faces[0].kps, &tpl512).unwrap();
    let mut primary_512 = vec![0.0f32; 512 * 512 * 2];
    for y in 180..440 {
        for x in 20..220 {
            primary_512[(y * 512 + x) * 2] = -6.0;
        }
    }
    a.face_smooth_flows = vec![Some(FaceFlowField {
        width: 512,
        height: 512,
        flow_from_source: m,
        source_from_flow_rot: rot,
        primary_xy: primary_512,
        subtle_xy: Vec::new(),
    })];

    let mut p = LiquifyParams::default();
    p.face_fluency = 100.0;
    let wf = build_dense_warp_field(&a, &p, None).unwrap();
    let cheek_disp = wf.sample_at_source(380.0, 580.0).0.abs();
    let far_hair_disp = wf.sample_at_source(250.0, 580.0).0.abs();
    assert!(
        cheek_disp > 2.0,
        "512² fluency cheek displacement should stay strong, got {cheek_disp:.3}"
    );
    assert!(
        far_hair_disp < 0.10,
        "512² fluency must not pull far outer hair, got {far_hair_disp:.3}"
    );
}
