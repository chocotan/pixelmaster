use super::*;

const W: usize = 128;
const H: usize = 64;
const SOURCE: [u8; 4] = [180, 150, 140, 211];

pub(super) fn analysis() -> PhotoAnalysis {
    let mut bank = vec![0; W * H * BANK_STRIDE];
    let mut faces = Vec::new();
    for slot in 0..2 {
        let offset = slot * 64;
        for y in 0..H {
            for x in 0..64 {
                let mut put = |sem| {
                    bank[(y * W + offset + x) * BANK_STRIDE
                        + slot * LOCAL_TONE_SEMANTICS
                        + sem as usize] = 255
                };
                if (10..54).contains(&x) && (27..41).contains(&y) {
                    put(LocalToneSemantic::FaceSkin);
                }
                if (24..41).contains(&x) && (43..50).contains(&y) {
                    put(LocalToneSemantic::Lips);
                }
                if (31..34).contains(&x) && (46..49).contains(&y) {
                    put(LocalToneSemantic::Teeth);
                }
                if [20_i32, 44]
                    .iter()
                    .any(|cx| (x as i32 - cx).pow(2) + (y as i32 - 22).pow(2) <= 25)
                {
                    put(LocalToneSemantic::Iris);
                }
            }
        }
        faces.push(pm_ai::Face {
            bbox: [offset as f32 + 8., 8., offset as f32 + 56., 56.],
            score: 0.99,
            kps: [[0.; 2]; 5],
            landmarks: Vec::new(),
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.7, 0.58, 0.54],
            regions: Some(pm_ai::FaceRegions {
                eye_l: [offset as f32 + 20., 22., 5.],
                eye_r: [offset as f32 + 44., 22., 5.],
                mouth: [offset as f32 + 32., 46., 9., 5.],
            }),
            person_id: None,
            instance_id: None,
        });
    }
    PhotoAnalysis {
        source_width: W as u32,
        source_height: H as u32,
        proxy_width: W as u32,
        proxy_height: H as u32,
        context: pm_ai::AIContext {
            faces,
            ..Default::default()
        },
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        face_mask_rgba: None,
        slot_faces: [0, 1, -1, -1],
        person_count: 2,
        person_previews: [None, None, None, None],
        retouch_patches: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    }
}

fn render(analysis: &PhotoAnalysis, params: &AdjustParams) -> Vec<u8> {
    let mut rgba = SOURCE.repeat(W * H);
    apply_frame_overlays(
        &mut rgba,
        W as u32,
        H as u32,
        0,
        0,
        W as u32,
        H as u32,
        W as u32,
        H as u32,
        Some(analysis),
        params,
    )
    .unwrap();
    rgba
}

fn activated() -> AdjustParams {
    AdjustParams {
        makeup_lip_color: 2.,
        makeup_lip_amount: 55.,
        makeup_blush_color: 3.,
        makeup_blush_amount: 55.,
        makeup_contact_preset: 4.,
        makeup_contact_amount: 55.,
        ..Default::default()
    }
}

#[test]
fn theme_presets_and_degree_change_all_three_regions_on_an_activated_baseline() {
    let analysis = analysis();
    for (base, overridden) in [(AdjustParams::default(), false), (activated(), true)] {
        let baseline = render(&analysis, &base);
        let mut outputs = Vec::new();
        for theme in 1..=7 {
            let mut params = base.clone();
            params.makeup_theme = theme as f32;
            assert_eq!(
                render(&analysis, &params),
                baseline,
                "zero degree restores baseline"
            );
            params.makeup_theme_amount = 0.1;
            assert_eq!(
                render(&analysis, &params),
                baseline,
                "inactive threshold is identity"
            );
            params.makeup_theme_amount = 50.;
            let half = render(&analysis, &params);
            params.makeup_theme_amount = 100.;
            let full = render(&analysis, &params);
            for (region, x, y) in [("lips", 27, 45), ("cheek", 16, 35), ("iris", 21, 23)] {
                let i = (y * W + x) * 4;
                let distance = |frame: &[u8]| {
                    (0..3)
                        .map(|c| (i32::from(frame[i + c]) - i32::from(baseline[i + c])).abs())
                        .sum::<i32>()
                };
                if overridden {
                    assert_eq!(distance(&half), 0, "explicit {region} at half theme");
                    assert_eq!(distance(&full), 0, "explicit {region} at full theme");
                    continue;
                }
                assert!(
                    distance(&half) > 0,
                    "theme {theme} {region} degree50 must change RGB"
                );
                assert!(
                    distance(&full) > distance(&half),
                    "theme {theme} {region} degree100 must increase effect"
                );
            }
            for frame in [&half, &full] {
                for (i, px) in frame.chunks_exact(4).enumerate() {
                    assert_eq!(px[3], SOURCE[3], "alpha at {i}");
                }
                for (x, y) in [(2, 2), (32, 47), (28, 22), (20, 22)] {
                    let i = (y * W + x) * 4;
                    assert_eq!(
                        &frame[i..i + 4],
                        &SOURCE,
                        "background/teeth/sclera/pupil protected at {x},{y}"
                    );
                }
            }
            if overridden {
                assert_eq!(half, baseline, "all child controls own their layers");
                assert_eq!(full, baseline, "theme degree cannot scale explicit controls");
            } else {
                assert!(
                    !outputs.contains(&full),
                    "theme {theme} must have a distinct result"
                );
                outputs.push(full);
            }
            params.makeup_theme = 0.;
            assert_eq!(
                render(&analysis, &params),
                baseline,
                "theme none restores independent makeup"
            );
        }
    }
}

#[test]
fn theme_keeps_individual_controls_face_selection_and_region_stitching_effective() {
    let analysis = analysis();
    let mut params = activated();
    params.makeup_theme = 3.;
    params.makeup_theme_amount = 100.;
    params.active_face = 0.;
    let full = render(&analysis, &params);
    let mut theme_only = params.clone();
    theme_only.makeup_lip_color = 0.;
    theme_only.makeup_blush_color = 0.;
    theme_only.makeup_contact_preset = 0.;
    let mut independent = params.clone();
    independent.makeup_theme = 0.;
    let mut sequential = render(&analysis, &theme_only);
    assert_ne!(sequential, full, "custom layer must not be discarded");
    assert_eq!(
        render(&analysis, &independent),
        full,
        "explicit controls replace all three theme children"
    );
    apply_frame_overlays(
        &mut sequential,
        W as u32,
        H as u32,
        0,
        0,
        W as u32,
        H as u32,
        W as u32,
        H as u32,
        Some(&analysis),
        &independent,
    )
    .unwrap();
    assert_ne!(
        sequential, full,
        "drawing the theme under explicit choices would apply each effect twice"
    );
    let mut degrees_zero = params.clone();
    degrees_zero.makeup_lip_amount = 0.;
    degrees_zero.makeup_blush_amount = 0.;
    degrees_zero.makeup_contact_amount = 0.;
    assert_eq!(
        render(&analysis, &degrees_zero),
        SOURCE.repeat(W * H),
        "selected swatches at zero disable inherited layers"
    );
    assert!(!has_active_overlays(&degrees_zero));

    // Retain one explicit lip and let the theme own cheek and iris. Compare
    // every pixel against three separately resolved, non-overlapping owners.
    let mut mixed = theme_only.clone();
    mixed.makeup_lip_color = params.makeup_lip_color;
    mixed.makeup_lip_amount = params.makeup_lip_amount;
    let mut explicit_lip = independent.clone();
    explicit_lip.makeup_blush_color = 0.;
    explicit_lip.makeup_contact_preset = 0.;
    let mut inherited = mixed.clone();
    inherited.makeup_lip_amount = 0.;
    let mut expected = render(&analysis, &inherited);
    apply_frame_overlays(
        &mut expected,
        W as u32,
        H as u32,
        0,
        0,
        W as u32,
        H as u32,
        W as u32,
        H as u32,
        Some(&analysis),
        &explicit_lip,
    )
    .unwrap();
    assert_eq!(render(&analysis, &mixed), expected, "only the lip is replaced");
    assert_ne!(expected, full, "other children still inherit from the theme");

    degrees_zero.makeup_theme_amount = 0.;
    assert!(!has_active_overlays(&degrees_zero));
    assert_eq!(render(&analysis, &degrees_zero), SOURCE.repeat(W * H));
    theme_only.makeup_theme_amount = 0.;
    assert!(!has_active_overlays(&theme_only));
    assert_eq!(render(&analysis, &theme_only), SOURCE.repeat(W * H));
    theme_only.makeup_theme_amount = 100.;
    theme_only.makeup_theme = 0.;
    assert!(!has_active_overlays(&theme_only));
    assert_eq!(render(&analysis, &theme_only), SOURCE.repeat(W * H));
    for (x, y) in [(91, 45), (80, 35), (85, 23)] {
        let i = (y * W + x) * 4;
        assert_eq!(&full[i..i + 4], &SOURCE, "unselected face stays untouched");
    }
    for field in 0..3 {
        let mut adjusted = params.clone();
        match field {
            0 => adjusted.makeup_lip_color = 7.,
            1 => adjusted.makeup_blush_color = 7.,
            _ => adjusted.makeup_contact_preset = 7.,
        }
        assert_ne!(
            render(&analysis, &adjusted),
            full,
            "individual color {field} remains effective with active theme"
        );
    }
    let mut stitched = Vec::new();
    for origin_y in [0, 32] {
        let mut region = SOURCE.repeat(W * 32);
        apply_frame_overlays(
            &mut region,
            W as u32,
            32,
            0,
            origin_y,
            W as u32,
            32,
            W as u32,
            H as u32,
            Some(&analysis),
            &params,
        )
        .unwrap();
        stitched.extend(region);
    }
    assert_eq!(
        stitched, full,
        "region and full-frame routes must agree exactly"
    );
}
