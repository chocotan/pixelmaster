//! Probe: does a local-tone mask actually modulate local exposure?

use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use std::path::PathBuf;

fn worker_path() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PM_HALIDE_WORKER") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    ProductHalideEngine::resolve_worker_path().ok()
}

fn synthetic_source(width: u32, height: u32) -> DecodedImage {
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let t = (x + y) as f32 / (width + height) as f32;
            for v in [0.10 + 0.50 * t, 0.20 + 0.30 * t, 0.30 + 0.20 * t, 1.0] {
                pixels.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16: pixels,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: ExifInfo::default(),
    }
}

fn half_subject_bank(width: usize, height: usize) -> Vec<u8> {
    let mut bank = vec![0u8; width * height * 68];
    for pixel in 0..width * height {
        if pixel % width < width / 2 {
            for channel in 0..68 {
                bank[pixel * 68 + channel] = 255;
            }
        }
    }
    bank
}

fn assert_left_changed_right_untouched(
    before: &pm_engine::Frame,
    after: &pm_engine::Frame,
    label: &str,
) {
    let mut changed = 0usize;
    for y in 0..48 {
        for x in 0..32 {
            let offset = (y * 64 + x) * 4;
            changed +=
                usize::from(before.rgba[offset..offset + 3] != after.rgba[offset..offset + 3]);
        }
        for x in 48..64 {
            let offset = (y * 64 + x) * 4;
            assert_eq!(
                &before.rgba[offset..offset + 3],
                &after.rgba[offset..offset + 3],
                "{label} leaked into distant background",
            );
        }
    }
    assert!(changed > 0, "{label} had no effect inside its mask");
}

#[test]
fn independent_background_channel_is_used() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    let mut bank = vec![0u8; 64 * 48 * 68];
    for y in 0..48 {
        for x in 0..64 {
            let pixel = y * 64 + x;
            if x < 32 {
                bank[pixel * 68] = 255;
            } else {
                bank[pixel * 68 + 11] = 255;
            }
        }
    }
    engine.set_local_mask_bank(64, 48, 68, &bank).unwrap();
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).unwrap();
    let mut adjusted = neutral.clone();
    adjusted.lt_adjustment_bank[17 * 12] = 1.5;
    let after = engine.render_rgba(64, 48, &adjusted).unwrap();
    let mut changed = 0usize;
    for y in 0..48 {
        for x in 0..32 {
            let offset = (y * 64 + x) * 4;
            assert_eq!(
                &before.rgba[offset..offset + 3],
                &after.rgba[offset..offset + 3]
            );
        }
        for x in 32..64 {
            let offset = (y * 64 + x) * 4;
            changed +=
                usize::from(before.rgba[offset..offset + 3] != after.rgba[offset..offset + 3]);
        }
    }
    assert!(changed > 0, "independent background channel had no effect");
}

#[test]
fn appended_face_semantics_reach_halide_records() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).unwrap();
    for semantic in [12usize, 14, 15, 16] {
        let mut bank = vec![0u8; 64 * 48 * 68];
        for y in 0..48 {
            for x in 0..32 {
                bank[(y * 64 + x) * 68 + semantic] = 255;
            }
        }
        engine.set_local_mask_bank(64, 48, 68, &bank).unwrap();
        let mut adjusted = neutral.clone();
        adjusted.lt_adjustment_bank[semantic * 12] = 1.0;
        let after = engine.render_rgba(64, 48, &adjusted).unwrap();
        assert_left_changed_right_untouched(&before, &after, &format!("semantic {semantic}"));
    }
}

#[test]
fn local_curve_stays_inside_the_mask() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    engine
        .set_local_mask_bank(64, 48, 68, &half_subject_bank(64, 48))
        .unwrap();
    engine
        .set_local_curve_points(0, 0, &[(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)])
        .unwrap();
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).unwrap();
    let mut adjusted = neutral.clone();
    adjusted.lt_curve_active[0] = 1;
    let after = engine.render_rgba(64, 48, &adjusted).unwrap();
    assert_left_changed_right_untouched(&before, &after, "local curve");
}

#[test]
fn local_hsl_stays_inside_the_mask() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    engine
        .set_local_mask_bank(64, 48, 68, &half_subject_bank(64, 48))
        .unwrap();
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).unwrap();
    let mut adjusted = neutral.clone();
    for sector in 0..8 {
        adjusted.lt_hsl_bank[sector * 3 + 1] = 100.0;
    }
    let after = engine.render_rgba(64, 48, &adjusted).unwrap();
    assert_left_changed_right_untouched(&before, &after, "local HSL");
}

#[test]
fn overlapping_custom_masks_normalize_identical_exposure() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    let mut custom = vec![0u8; 64 * 48 * 2];
    for y in 0..48 {
        for x in 0..32 {
            let pixel = y * 64 + x;
            custom[pixel * 2] = 255;
            custom[pixel * 2 + 1] = 255;
        }
    }
    engine.set_custom_mask_bank(64, 48, 2, &custom).unwrap();
    let mut one = AdjustParams::default();
    one.lt_adjustment_bank[102 * 12] = 1.0;
    let one_frame = engine.render_rgba(64, 48, &one).unwrap();
    let mut two = one.clone();
    two.lt_adjustment_bank[103 * 12] = 1.0;
    let two_frame = engine.render_rgba(64, 48, &two).unwrap();
    assert_eq!(one_frame.rgba, two_frame.rgba);
}

#[test]
fn custom_mask_stays_inside_its_channel() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    let mut custom = vec![0u8; 64 * 48];
    for y in 0..48 {
        custom[y * 64..y * 64 + 32].fill(255);
    }
    engine.set_custom_mask_bank(64, 48, 1, &custom).unwrap();
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).unwrap();
    let mut adjusted = neutral.clone();
    adjusted.lt_adjustment_bank[102 * 12] = 1.5;
    let after = engine.render_rgba(64, 48, &adjusted).unwrap();
    assert_left_changed_right_untouched(&before, &after, "custom mask");
}

#[test]
fn overlapping_curve_and_hsl_are_record_order_independent() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    engine
        .set_local_mask_bank(64, 48, 68, &half_subject_bank(64, 48))
        .unwrap();
    let curve = [(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)];
    let identity = [(0.0, 0.0), (1.0, 1.0)];
    engine.set_local_curve_points(0, 0, &curve).unwrap();
    let mut first = AdjustParams::default();
    first.lt_curve_active[0] = 1;
    for sector in 0..8 {
        first.lt_hsl_bank[(1 * 24) + sector * 3 + 1] = 60.0;
    }
    let first_frame = engine.render_rgba(64, 48, &first).unwrap();

    engine.set_local_curve_points(0, 0, &identity).unwrap();
    engine.set_local_curve_points(1, 0, &curve).unwrap();
    let mut swapped = AdjustParams::default();
    swapped.lt_curve_active[1] = 1;
    for sector in 0..8 {
        swapped.lt_hsl_bank[sector * 3 + 1] = 60.0;
    }
    let swapped_frame = engine.render_rgba(64, 48, &swapped).unwrap();
    assert_eq!(first_frame.rgba, swapped_frame.rgba);
}

#[test]
fn every_local_control_is_masked() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    engine
        .set_local_mask_bank(64, 48, 68, &half_subject_bank(64, 48))
        .unwrap();
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).unwrap();
    let values = [
        1.5, 70.0, 70.0, -70.0, 70.0, 70.0, -70.0, 70.0, 70.0, 70.0, 70.0, 70.0,
    ];
    for (control, value) in values.into_iter().enumerate() {
        let mut params = neutral.clone();
        params.lt_adjustment_bank[control] = value;
        let after = engine.render_rgba(64, 48, &params).unwrap();
        let mut subject_changed = 0usize;
        for y in 0..48 {
            for x in 0..32 {
                let offset = (y * 64 + x) * 4;
                subject_changed +=
                    usize::from(before.rgba[offset..offset + 3] != after.rgba[offset..offset + 3]);
            }
            for x in 48..64 {
                let offset = (y * 64 + x) * 4;
                assert_eq!(
                    &before.rgba[offset..offset + 3],
                    &after.rgba[offset..offset + 3],
                    "local control {control} leaked into distant background"
                );
            }
        }
        assert!(subject_changed > 0, "local control {control} had no effect");
    }
}

#[test]
fn banked_shadows_stay_inside_the_mask() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    engine
        .set_local_mask_bank(64, 48, 68, &half_subject_bank(64, 48))
        .unwrap();
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).unwrap();
    let mut adjusted = neutral.clone();
    adjusted.lt_adjustment_bank[4] = 80.0; // slot 0, shadows
    let after = engine.render_rgba(64, 48, &adjusted).unwrap();
    let left = (16 * 64 + 16) * 4;
    let right = (16 * 64 + 48) * 4;
    assert_ne!(&before.rgba[left..left + 3], &after.rgba[left..left + 3]);
    assert_eq!(
        &before.rgba[right..right + 3],
        &after.rgba[right..right + 3]
    );
}

#[test]
fn overlapping_masks_normalize_identical_exposure() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine.load_source(&synthetic_source(64, 48)).unwrap();
    engine
        .set_local_mask_bank(64, 48, 68, &half_subject_bank(64, 48))
        .unwrap();
    let mut one = AdjustParams::default();
    one.lt_adjustment_bank[0] = 1.0;
    let one_frame = engine.render_rgba(64, 48, &one).unwrap();
    let mut two = one.clone();
    two.lt_adjustment_bank[5 * 12] = 1.0; // same coverage, another semantic
    let two_frame = engine.render_rgba(64, 48, &two).unwrap();
    assert_eq!(one_frame.rgba, two_frame.rgba);
}

#[test]
fn bank_exposure_applies_across_selection() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping: worker not found");
        return;
    };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine
        .load_source(&synthetic_source(64, 48))
        .expect("load source");
    // Person occupies the left half (all 12 semantics at 255), background the
    // right half — matching a real photo instead of an all-255 bank where the
    // derived background coverage would be identically zero.
    let mut bank = vec![0u8; 64 * 48 * 68];
    for pixel in 0..64 * 48 {
        let x = pixel % 64;
        if x < 32 {
            for channel in 0..68 {
                bank[pixel * 68 + channel] = 255;
            }
        }
    }
    engine
        .set_local_mask_bank(64, 48, 68, &bank)
        .expect("local mask bank");
    let neutral = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &neutral).expect("render before");
    // Slot 0 (mask 1, semantic 0) carries +5 EV while the *selection* points
    // at the background (mask 2): the subject slot must still brighten the
    // person half of the image, and the background half must stay untouched.
    let mut banked = neutral.clone();
    banked.lt_mask = 2.0;
    banked.lt_adjustment_bank[0] = 5.0;
    let after = engine.render_rgba(64, 48, &banked).expect("render after");
    let subject_left = |f: &pm_engine::Frame| f.rgba[(16 * 64 + 16) * 4];
    let background_right = |f: &pm_engine::Frame| f.rgba[(16 * 64 + 48) * 4];
    eprintln!(
        "bank: subject {}->{} background {}->{}",
        subject_left(&before),
        subject_left(&after),
        background_right(&before),
        background_right(&after)
    );
    assert!(
        subject_left(&after) > subject_left(&before) + 20,
        "subject slot exposure must survive a background selection"
    );
    assert_eq!(
        background_right(&before),
        background_right(&after),
        "background pixels must be untouched by the subject slot"
    );
}

#[test]
fn local_exposure_changes_masked_pixels() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping: worker not found");
        return;
    };
    eprintln!("worker: {}", worker.display());
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine
        .load_source(&synthetic_source(64, 48))
        .expect("load source");
    let params = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &params).expect("render before");
    // 68-channel person-major bank (4 slots x 17 semantics), all slots full.
    engine
        .set_local_mask_bank(64, 48, 68, &vec![255u8; 64 * 48 * 68])
        .expect("local mask bank");
    let mut local = params.clone();
    local.lt_mask = 1.0; // all people
    local.lt_exposure = 5.0;
    let after = engine.render_rgba(64, 48, &local).expect("render after");
    let changed = before
        .rgba
        .iter()
        .zip(&after.rgba)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("changed bytes: {changed}");
    assert!(changed > 100, "local exposure must change masked pixels");
}
