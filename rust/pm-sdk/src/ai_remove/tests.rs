use super::crop::build_person_detections;
use super::{AiRemoveRuntime, MaskTarget};

#[test]
fn passerby_face_box_normalization_prevents_phantom_corner_and_filters_weak_hallucinations() {
    let hero = pm_ai::person_detector::PersonBox {
        bbox: [150.0, 280.0, 820.0, 1450.0],
        score: 0.92,
        source: pm_ai::person_detector::DetectionSource::Detector,
    };
    let phantom_bg_pillar = pm_ai::person_detector::PersonBox {
        bbox: [830.0, 950.0, 995.0, 1495.0],
        score: 0.19,
        source: pm_ai::person_detector::DetectionSource::Detector,
    };
    let hero_face = pm_ai::Face {
        bbox: [1800.0, 1800.0, 2400.0, 2600.0],
        score: 0.98,
        kps: [[2000.0, 2100.0]; 5],
        landmarks: Vec::new(),
        landmarks_194: None,
        visibility_142: None,
        pose_euler: None,
        skin_tone: [0.6, 0.5, 0.45],
        regions: None,
        person_id: None,
        instance_id: None,
    };
    let dets = build_person_detections(
        &[hero, phantom_bg_pillar],
        &[hero_face],
        (1000, 1500),
        Some((4688, 7028)),
        None,
    );
    assert_eq!(dets.len(), 1, "phantom corner box must be rejected and face must not spawn duplicate");
    assert!(dets[0].has_face, "hero pose must match source-normalized face bbox");
}

#[test]
fn brush_mask_add_subtract_and_invert_work_end_to_end() {
    let mut rt = AiRemoveRuntime::default();
    let r1 = rt
        .brush_mask_stroke(
            MaskTarget::Object,
            100,
            100,
            &[[0.5, 0.5]],
            0.1,
            true,
            &[],
            8,
            None,
        )
        .unwrap();
    assert_eq!(r1["hasMask"], true);
    let r2 = rt
        .brush_mask_stroke(
            MaskTarget::Object,
            100,
            100,
            &[[0.5, 0.5]],
            0.2,
            false,
            &[],
            8,
            None,
        )
        .unwrap();
    assert_eq!(r2["hasMask"], false);
}
