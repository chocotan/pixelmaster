use super::*;
use super::super::tests::{analysis, synthetic_cache};

#[test]
fn foot_rois_isolate_bare_sides_and_owners_without_a_pose() -> Result<()> {
    use super::super::FootSide;
    use pm_ai::body_parser::{FineMasks, FineSemantic as Fine, LocalToneSemantic as Sem};
    use pm_render_contract::semantics::{BANK_STRIDE, SEMANTICS_PER_SLOT};

    let params = AdjustParams { retouch_foot_veins: 80.0, ..Default::default() };
    let stage = StageId::FootVeins.index();
    let mut a = (*analysis(64, 64)).clone();
    a.context.faces.clear();
    a.slot_faces = [-1; 4];
    assert!(Context::new(Arc::new(a.clone()), &params, (64, 64))?.rois(stage).is_empty());

    let mut fine = FineMasks { rect: [24, 34, 40, 54], data: vec![0; 16 * 20 * Fine::COUNT] };
    for (i, parts) in fine.data.chunks_exact_mut(Fine::COUNT).enumerate() {
        let part = match (i % 16 < 8, i / 16 < 12) {
            (true, true) => Fine::LeftLowLeg,
            (true, false) => Fine::LeftFoot,
            (false, true) => Fine::RightLowLeg,
            (false, false) => Fine::RightFoot,
        };
        parts[part as usize] = 255;
    }
    for (row, guard) in [Fine::LeftShoe, Fine::RightShoe, Fine::LeftSock, Fine::RightSock,
        Fine::UpperCloth, Fine::LowerCloth].into_iter().enumerate() {
        fine.data[((row + 3) * 16 + 3) * Fine::COUNT + guard as usize] = 255;
    }
    a.fine_masks.masks[0] = Some(Arc::new(fine));
    let bank = a.local_tone_bank.as_mut().unwrap();
    bank[(43 * 64 + 27) * BANK_STRIDE + Sem::Clothes as usize] = 255;
    bank[(44 * 64 + 27) * BANK_STRIDE + SEMANTICS_PER_SLOT + Sem::WholePerson as usize] = 255;
    let mut other = FineMasks { rect: [42, 48, 46, 52], data: vec![0; 16 * Fine::COUNT] };
    for (i, parts) in other.data.chunks_exact_mut(Fine::COUNT).enumerate() {
        parts[Fine::RightFoot as usize] = 255;
        let px = (48 + i / 4) * 64 + 42 + i % 4;
        bank[px * BANK_STRIDE + SEMANTICS_PER_SLOT + Sem::BodySkin as usize] = 255;
    }
    a.fine_masks.masks[1] = Some(Arc::new(other));
    let context = Context::new(Arc::new(a), &params, (64, 64))?;
    let rois = context.rois(stage);
    assert_eq!(rois.len(), 3);
    assert_eq!(rois[2].slot, 1);
    assert!(context.allowed(43.0, 50.0, rois[2]) > 0.0);
    assert_ne!(rois[0].mode.encode_parts(), rois[1].mode.encode_parts());
    for (roi, side, own, opposite) in [(rois[0], FootSide::Left, 27, 35), (rois[1], FootSide::Right, 35, 27)] {
        assert_eq!(roi.mode, MaskMode::FootLowerLegClean(side));
        let [l, t, r, b] = roi.rect.map(|v| v as usize);
        let mask = build_roi_mask_with_gate(&context, roi, roi.rect, 512, true, &|| Ok(()))?;
        let check = |x: usize, y: usize, allowed: bool| {
            let gx = (2 * (x - l) + 1) * 256 / (r - l);
            let gy = (2 * (y - t) + 1) * 256 / (b - t);
            assert_eq!(mask.mask_512.pixels()[gy * 512 + gx] > 0.0, allowed);
            assert_eq!(mask.gate_roi[(y - t) * (r - l) + x - l], u8::from(allowed));
        };
        check(own, 35, true);
        check(own, 50, true);
        check(opposite, 50, false);
        for y in 37..=44 { check(27, y, false); }
    }
    Ok(())
}

#[test]
fn parallel_standard_and_eye_masks_match_scalar_projection_bits() -> Result<()> {
    let mut a = (*analysis(37, 53)).clone();
    a.local_tone_bank = Some((0..37 * 53 * 68).map(|i| ((i * 47 + i / 68 * 11) % 256) as u8).collect());
    for lens in [0.0, 35.0] {
        let mut params = AdjustParams::default();
        params.distortion = lens;
        params.crop.flip_h = lens != 0.0;
        let context = Context::new(Arc::new(a.clone()), &params, (83, 97))?;
        for (mode, semantic, iris) in [(MaskMode::Standard, 4, false),
            (MaskMode::Standard, 13, false), (MaskMode::Standard, 15, true),
            (MaskMode::EyeSclera, 15, true)] {
            let rect = [3, 7, 79, 91];
            let roi = Roi { rect, slot: 0, semantic, iris, mode };
            let edge = 31;
            let actual = build_roi_mask_with_gate(&context, roi, rect, edge, false, &|| Ok(()))?;
            for y in 0..edge {
                for x in 0..edge {
                    let px = 3.0 + (x as f64 + 0.5) * 76.0 / edge as f64 - 0.5;
                    let py = 7.0 + (y as f64 + 0.5) * 84.0 / edge as f64 - 0.5;
                    let m = |s| context.mask(px, py, 0, s);
                    let (expected, core) = if mode == MaskMode::EyeSclera {
                        super::super::rois::eye_sclera_and_iris_core(m(15), m(16),
                            m(3).max(m(5)).max(m(6)).max(m(11)))
                    } else {
                        let v = if iris && m(16) > 0.0 { 0.0 } else if semantic == 4 {
                            (m(4) * (1.0 - (m(12) * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0)
                        } else { m(semantic) };
                        (v, m(16))
                    };
                    assert_eq!(actual.mask_512.pixels()[y * edge + x].to_bits(), expected.to_bits());
                    if iris {
                        assert_eq!(actual.preserved_512.as_ref().unwrap().pixels()[y * edge + x].to_bits(), core.to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn direct_roi_preserves_resident_and_streaming_rounding_and_reuses_material() -> Result<()> {
    let context = Context::new(analysis(96, 128), &AdjustParams::default(), (96, 128))?;
    let mut cache = synthetic_cache(96, 128, context, [0, 0, 0, 255]);
    for (i, pixel) in cache.base.rgba.chunks_exact_mut(4).enumerate() {
        pixel.copy_from_slice(&[(i % 256) as u8, ((i * 47) % 256) as u8,
            ((i * 71 + 19) % 256) as u8, ((i * 13) % 256) as u8]);
    }
    let rects = [[0, 0, 96, 128], [3, 7, 81, 100], [95, 127, 96, 128], [7, 9, 8, 87]];
    for resident in [false, true] {
        let rgb: Vec<f32> = cache.base.rgba.chunks_exact(4).flat_map(|p| {
            p[..3].iter().map(|&v| if resident { v as f32 * (1.0f32 / 255.0) } else { v as f32 / 255.0 })
        }).collect();
        for rect in rects {
            for edge in [1, 17, 256, 512] {
                let actual = resize_base_roi(&cache, rect, edge, resident)?;
                let expected = resize_roi_from_rgb(&rgb, 96, rect, edge)?;
                assert!(actual.pixels().iter().zip(expected.pixels()).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "resident={resident} rect={rect:?} edge={edge}");
            }
        }
    }
    let strengths = [0.0; COUNT];
    let first = resized_source_for_stage(&mut cache, StageId::NasolabialFolds.index(), &strengths,
        SparseSubParams::default(), None, rects[1], 256)?;
    let second = resized_source_for_stage(&mut cache, StageId::NasolabialFolds.index(), &strengths,
        SparseSubParams::default(), None, rects[1], 256)?;
    assert!(Arc::ptr_eq(&first, &second));
    assert!(cache.base_rgb_f32.is_none());
    Ok(())
}

#[test]
fn shared_hair_channels_match_scalar_semantics_with_crop_flip_warp_and_leg_stretch() -> Result<()> {
    let mut a = (*analysis(37, 53)).clone();
    a.source_width = 370;
    a.source_height = 530;
    a.local_tone_bank = Some((0..37 * 53 * 68).map(|i| ((i * 47 + i / 68 * 11) % 256) as u8).collect());
    for turn in 0..4 {
        for flip in [false, true] {
            let mut params = AdjustParams::default();
            params.crop.quarter_turns = turn;
            params.crop.flip_h = flip;
            for warp in [false, true] {
                params.face_slim = if warp { 50.0 } else { 0.0 };
                params.distortion = if warp { 25.0 } else { 0.0 };
                params.keystone_v = if warp { -17.0 } else { 0.0 };
                let context = Context::new(Arc::new(a.clone()), &params, (83, 97))?;
                for slot in 0..4 {
                    for y in [-3.5, 0.0, 0.25, 18.7, 55.125, 97.5] {
                        for x in [-4.0, 0.0, 0.125, 29.333, 68.75, 84.0] {
                            let got = hair_mask_channels(&context, x, y, slot);
                            let face = [3, 12, 6, 7, 8, 9, 10, 14, 15, 16].into_iter()
                                .map(|s| context.mask(x, y, slot, s)).reduce(f32::max).unwrap();
                            let other = (0..4).filter(|&s| s != slot)
                                .map(|s| context.mask(x, y, s, 0)).fold(0.0f32, f32::max);
                            let expected = [context.mask(x, y, slot, 5), face,
                                context.mask(x, y, slot, 1), other];
                            assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits),
                                "turn={turn} flip={flip} warp={warp} slot={slot} x={x} y={y}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn parallel_grid_and_exact_pixel_gates_match_scalar_reference_in_regions() -> Result<()> {
    let mut a = (*analysis(48, 64)).clone();
    let bank = a.local_tone_bank.as_mut().unwrap();
    for y in 8..60 {
        for x in 4..46 {
            bank[(y * 48 + x) * 68 + 5] = 230;
            if (20..28).contains(&x) && (32..38).contains(&y) {
                bank[(y * 48 + x) * 68 + 9] = 255;
            }
        }
    }
    let context = Context::new(Arc::new(a), &AdjustParams::default(), (96, 128))?;
    let mut cache = synthetic_cache(63, 79, context, [128, 128, 128, 255]);
    cache.features.as_mut().unwrap().origin = [11, 17];
    for (mode, semantic, iris) in [
        (MaskMode::HairHalo, 5, false), (MaskMode::HairPersonHalo, 5, false),
        (MaskMode::HairDilated(3), 5, false), (MaskMode::TeethDilated(5), 9, false),
        (MaskMode::StrictMole, 3, false), (MaskMode::EyeSclera, 15, true),
        (MaskMode::UpperEyelidOnly, 3, false), (MaskMode::Standard, 4, false),
    ] {
        let rect = [2, 3, 61, 76];
        let roi = Roi { rect: [13, 20, 72, 93], slot: 0, semantic, iris, mode };
        let cached = roi_mask_cached_with_gate(&mut cache, roi, rect, 32, true)?;
        let context = cache.features.as_ref().unwrap();
        let grid_gate = mode != MaskMode::Standard;
        if !cached.any_nonzero { assert!(cached.gate_roi.is_empty()); continue; }
        for y in 0..73usize {
            for x in 0..59usize {
                let expected = if grid_gate {
                    let fx = (x as f64 + 0.5) * 32.0 / 59.0 - 0.5;
                    let fy = (y as f64 + 0.5) * 32.0 / 73.0 - 0.5;
                    bilinear(fx, fy, 32, 32, |px, py| cached.mask_512.pixels()[py * 32 + px]) > 0.0
                } else {
                    context.allowed((13 + x) as f64, (20 + y) as f64, roi) > 0.0
                };
                assert_eq!(cached.gate_roi[y * 59 + x], u8::from(expected), "{mode:?}: {x},{y}");
            }
        }
    }
    Ok(())
}
