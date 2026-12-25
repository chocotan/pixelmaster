mod display_residual_tests {
    use anyhow::Result;
    use std::sync::Arc;

    #[cfg(feature = "wgpu-backend")]
    use pm_engine::backend::RetouchBlendMode;

    #[cfg(feature = "wgpu-backend")]
    use super::super::blend_policy::{resolve_roi_blend, ResolvedRoiBlend};
    use super::super::{
        apply_stage_to_cpu_input, materialize_gpu512_stages, project_display_residual,
        project_region_residual,
    };
    use crate::retouch::features;
    use crate::retouch::l3_transfer::crop_rgba_slice;
    use crate::retouch::params::SparseSubParams;
    use crate::retouch::registry::{StageId, COUNT};
    use crate::retouch::stages::apply_single_stage_mem;
    use crate::retouch::{feature_upstream_for_view_mode, Gpu512Batch, Stage, StageData, View};
    use crate::{AdjustParams, CancellationToken, Frame};

    #[test]
    fn cpu_model_input_preserves_gpu512_endpoint_and_matches_materialized_pixels() -> Result<()> {
        let (mut session, _, _) = crate::backend_tests::session(0, false);
        session.retouch.seed_test_preview_cache(96, 128);
        let params = AdjustParams::default();
        let mut bank = vec![0; 96 * 128 * 68];
        for pixel in bank.chunks_exact_mut(68) {
            pixel[3] = 255;
            pixel[12] = 255;
            pixel[15] = 255;
        }
        let analysis = Arc::new(crate::PhotoAnalysis {
            context: pm_ai::AIContext { faces: vec![pm_ai::Face {
                bbox: [24.0, 16.0, 72.0, 64.0], score: 1.0, kps: [[0.0; 2]; 5],
                landmarks: vec![], landmarks_194: None, visibility_142: None, pose_euler: None, skin_tone: [0.5; 3],
                person_id: None, instance_id: None,
                regions: Some(pm_ai::FaceRegions { eye_l: [36.0, 42.0, 4.0],
                    eye_r: [60.0, 42.0, 4.0], mouth: [0.0; 4] }),
            }], ..Default::default() },
            source_width: 96, source_height: 128, proxy_width: 96, proxy_height: 128,
            person_count: 1, face_mask_rgba: None, local_tone_bank: Some(bank), hat_mask: None, fine_masks: Default::default(),
            retouch_patches: vec![], slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None), face_flows: vec![],
            face_smooth_flows: vec![], body_slim_flows: vec![], body_shaping_materials: vec![],
        });
        let cache = session.retouch.cache_mut(View::Preview).unwrap();
        cache.features = Some(features::Context::new(analysis, &params, (96, 128))?);
        let idx = StageId::EyeBag.index();
        let rois = cache.features.as_ref().unwrap().rois(idx);
        assert!(!rois.is_empty(), "regression must exercise a real eye ROI");
        let full_roi_rects = rois.iter().map(|r| r.rect).collect();
        let delta: Arc<[f32]> = (0..27).map(|i| (i as f32 - 9.0) / 127.0).collect::<Vec<_>>().into();
        let entries = (0..rois.len()).map(|roi_idx| features::CachedFeatureDelta512 {
            roi_idx, edge: 3, delta_512: delta.clone(), mask_512: vec![1.0; 9].into(),
            wocan_512: Some(vec![0.25; 9].into()), multihead_masks_512: None, high_freq_512: None,
        }).collect();
        let mut strengths = [0.0; COUNT];
        strengths[idx] = 50.0;
        let sub = SparseSubParams::default();
        cache.stages[idx] = Some(Stage::new(feature_upstream_for_view_mode(
            &strengths, sub.wocan_keep, idx, View::Preview, true,
        ), StageData::Gpu512(Gpu512Batch { full_roi_rects, deltas: entries })));
        let tag = cache.stages[idx].as_ref().unwrap().gpu_tag;
        let original = vec![0.5; 96 * 128 * 3];
        let cancel = CancellationToken::default();
        let mut first = original.clone();
        apply_stage_to_cpu_input(cache, &mut first, idx, &strengths, sub, View::Preview, true, &cancel)?;
        assert_ne!(first, original, "regression must apply nonzero corrections");
        for _ in 0..2 {
            let stage = cache.stages[idx].as_ref().unwrap();
            assert_eq!(stage.gpu_tag, tag);
            let StageData::Gpu512(batch) = &stage.data else { panic!("CPU input changed GPU representation") };
            assert!(Arc::ptr_eq(&batch.deltas[0].delta_512, &delta));
            let mut repeated = original.clone();
            apply_stage_to_cpu_input(cache, &mut repeated, idx, &strengths, sub, View::Preview, true, &cancel)?;
            assert_eq!(first.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                repeated.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        let mut stale = strengths;
        stale[StageId::FaceBlemishLegacy.index()] = 50.0;
        assert!(apply_stage_to_cpu_input(cache, &mut original.clone(), idx, &stale, sub,
            View::Preview, true, &cancel).is_err());
        assert!(matches!(&cache.stages[idx].as_ref().unwrap().data, StageData::Gpu512(_)));
        assert_eq!(cache.stages[idx].as_ref().unwrap().gpu_tag, tag);
        materialize_gpu512_stages(cache, &strengths, None, &cancel)?;
        let mut reference = original;
        apply_single_stage_mem(&mut reference, 96, idx, &mut cache.stages[idx], &mut cache.skin_masks,
            &strengths, sub, View::Preview, true)?;
        assert_eq!(first.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        Ok(())
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn under_eye_gpu_blend_preserves_endpoint_support_and_explicit_wocan() {
        for sparse in [false, true] {
            for stage in [StageId::EyeDarkCircles, StageId::EyeBag] {
                for has_wocan in [false, true] {
                    for keep in [0.0, 0.5, 1.0] {
                        for strength in [0.0, 50.0, 100.0] {
                            let ResolvedRoiBlend {
                                mode,
                                degree,
                                wocan_keep: wk,
                                sub_params: _,
                                do_feather: feather,
                                mask_div_080: div080,
                            } = resolve_roi_blend(
                                stage, strength, keep, SparseSubParams::default(), 1, false, has_wocan, false, sparse,
                            );
                            assert_eq!(mode, RetouchBlendMode::MaskSupportOnly);
                            assert_eq!(degree, strength / 100.0);
                            assert_eq!(wk, if has_wocan { keep } else { 0.0 });
                            assert!(!feather && !div080);
                        }
                    }
                }
            }
            for stage in [StageId::EyeAegyosalRemove, StageId::HairSmooth, StageId::FaceSkinUnify, StageId::BodySkinUnify] {
                let ResolvedRoiBlend { mode, mask_div_080: div080, .. } = resolve_roi_blend(
                    stage, 100.0, 1.0, SparseSubParams::default(), 1, false, stage == StageId::EyeAegyosalRemove, false, sparse,
                );
                assert_eq!(mode, if stage == StageId::EyeAegyosalRemove { RetouchBlendMode::WocanKeep } else { RetouchBlendMode::Standard });
                assert_eq!(div080, !sparse);
            }
            let ResolvedRoiBlend { mode, mask_div_080: div080, .. } = resolve_roi_blend(StageId::FaceBlemish,
                100.0, 0.0, SparseSubParams::default(), 1, false, false, true, sparse);
            assert_eq!(mode, RetouchBlendMode::BlemishMultiHead);
            assert!(!div080);
        }
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn removal_gpu_blend_keeps_support_mask_and_beard_protection_for_direct_and_sparse() {
        for sparse in [false, true] {
            for stage in [StageId::TattooRemove, StageId::BeardShadow, StageId::BeardStubble] {
                let sub = SparseSubParams { huxu_protect: 1.0, ..Default::default() };
                let ResolvedRoiBlend {
                    mode,
                    degree,
                    wocan_keep: _,
                    sub_params: params,
                    do_feather: feather,
                    mask_div_080: div080,
                } = resolve_roi_blend(
                    stage, 100.0, 0.0, sub, 2, false, stage != StageId::TattooRemove, false, sparse,
                );
                assert_eq!(mode, if stage == StageId::TattooRemove {
                    RetouchBlendMode::MaskSupportOnly
                } else { RetouchBlendMode::QhqProtect });
                assert_eq!(degree, 1.0);
                assert!(!div080);
                assert_eq!(feather, stage == StageId::TattooRemove && !sparse);
                if stage != StageId::TattooRemove { assert_eq!(params[1], 1.0); }
            }
        }
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn neutral_gray_body_gpu_selects_saturating_mode_for_direct_and_sparse_rois() {
        for sparse in [false, true] {
            let ResolvedRoiBlend { mode, degree: deg, mask_div_080: div080, .. } = resolve_roi_blend(
                StageId::BodyNeutralGray, 50.0, 0.0, SparseSubParams::default(), 1,
                sparse, false, false, sparse,
            );
            assert_eq!(mode, RetouchBlendMode::BodyNeutralGraySat);
            assert_eq!(deg, 0.5);
            assert!(!div080);
        }
    }

    #[test]
    fn four_windows_match_full_projection_at_odd_extents_and_signed_pixel_centers() -> Result<()> {
        let reference = [100, 100, 100, 91].repeat(6);
        let canonical = Frame {
            width: 3, height: 2,
            rgba: (0..6).flat_map(|i| {
                let delta = 10 + 2 * (i % 3) + 6 * (i / 3);
                [100 + delta, 100 - delta, 100, 233]
            }).collect(), gpu_ms: 0.0, mip: 0,
        };
        let source = Frame {
            width: 9, height: 7,
            rgba: (0..63).flat_map(|i| [40 + i, 160 - i, 90, i]).collect(),
            gpu_ms: 0.0, mip: 0,
        };
        let full = project_display_residual(&reference, &canonical, Frame {
            width: 9, height: 7, rgba: source.rgba.clone(), gpu_ms: 0.0, mip: 0,
        })?;
        let mut assembled = vec![0; source.rgba.len()];
        for [x, y, w, h] in [[0, 0, 4, 3], [4, 0, 5, 3], [0, 3, 4, 4], [4, 3, 5, 4]] {
            let tile = project_region_residual(&reference, &canonical, Frame {
                width: w, height: h, rgba: crop_rgba_slice(&source.rgba, 9, [x, y, w, h]),
                gpu_ms: 0.0, mip: 0,
            }, [9, 7], [x, y])?;
            for row in 0..h as usize {
                let to = ((y as usize + row) * 9 + x as usize) * 4;
                let from = row * w as usize * 4;
                assembled[to..to + w as usize * 4].copy_from_slice(&tile.rgba[from..from + w as usize * 4]);
            }
        }
        assert_eq!(assembled, full.rgba);
        for (i, pixel) in full.rgba.chunks_exact(4).enumerate() {
            let cx = ((i % 9) as f64 / 3.0 - 1.0 / 3.0).clamp(0.0, 2.0);
            let cy = ((i / 9) as f64 * 2.0 / 7.0 - 5.0 / 14.0).clamp(0.0, 1.0);
            let delta = (10.0 + 2.0 * cx + 6.0 * cy) as f32;
            assert_eq!(pixel, [
                (source.rgba[i * 4] as f32 + delta).round() as u8,
                (source.rgba[i * 4 + 1] as f32 - delta).round() as u8, 90, i as u8,
            ], "global pixel center {i}");
        }
        assert!(project_region_residual(&reference, &canonical, source, [9, 7], [1, 0]).is_err());
        Ok(())
    }

    #[test]
    fn signed_roi_correction_uses_pixel_centers_and_preserves_source_outside_support() -> Result<()> {
        let reference = [100, 100, 100, 255].repeat(3);
        let canonical = Frame {
            width: 3, height: 1,
            rgba: vec![100, 100, 100, 255, 120, 80, 100, 255, 100, 100, 100, 255],
            gpu_ms: 0.0, mip: 0,
        };
        let source = Frame {
            width: 6, height: 2,
            rgba: (0..12).flat_map(|i| [40 + i, 160 - i, 90, i]).collect(),
            gpu_ms: 0.0, mip: 0,
        };
        let original = source.rgba.clone();
        let got = project_display_residual(&reference, &canonical, source)?;
        // A canonical one-pixel ROI maps to a symmetric [0, 5, 15, 15, 5, 0] display field.
        for (i, pixel) in got.rgba.chunks_exact(4).enumerate() {
            let delta = [0, 5, 15, 15, 5, 0][i % 6];
            assert_eq!(pixel, [original[i * 4] + delta, original[i * 4 + 1] - delta, 90, i as u8]);
        }
        assert!(project_display_residual(&reference[..4], &canonical, got).is_err());
        Ok(())
    }
}

#[cfg(feature = "wgpu-backend")]
mod output_resize_tests {
    use anyhow::Result;
    use pm_engine::backend::{
        GpuRetouchOp, RetouchAtlasHostSlices, RetouchColorSpace, RetouchPatchDesc,
    };
    use pm_engine::{RenderBackend, WgpuBackend};

    use crate::retouch::fit_frame_to;
    use crate::retouch::l3_transfer::crop_rgba_slice;
    use crate::Frame;

    #[test]
    fn unsupported_backend_rejects_display_resize() {
        let (session, _, _) = crate::backend_tests::session(0, false);
        let engine = session.engine.as_deref().unwrap();
        let error = engine.composite_retouch_sequence_rgba8_for_display(
            [2, 2], &[127; 16], &[], None, RetouchColorSpace::CanonicalSrgb,
            None, [0, 0, 2, 2], Some([1, 1]),
        ).unwrap_err();
        assert!(error.to_string().contains("final RGBA8 display resize"));
        for (display, live, expected) in [
            (None, None, "with keep_texture"),
            (Some([2, 2]), None, "with keep_texture"),
            (Some([1, 1]), Some((&[127u8; 4][..], [1, 1], [0, 0], true)), "with keep_texture"),
            (Some([2, 2]), Some((&[127u8; 4][..], [1, 1], [0, 0], true)), "final RGBA8 display resize"),
        ] {
            let error = engine.composite_retouch_sequence_rgba8_for_display(
                [2, 2], &[127; 16], &[], None, RetouchColorSpace::CanonicalSrgb,
                live, [0, 0, 2, 2], display,
            ).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    fn pattern(w: u32, h: u32, kind: u32) -> Vec<u8> {
        (0..h).flat_map(|y| (0..w).flat_map(move |x| {
            match kind {
                0 => [17, 127, 251, 69],
                1 => {
                    let v = if (x + y) % 2 == 0 { 0 } else { 255 };
                    [v, 255 - v, v, 255 - v]
                }
                2 => [(x * 17) as u8, (y * 31) as u8, (x * 7 + y * 11) as u8, (x * 13 + y * 23) as u8],
                _ => std::array::from_fn(|c| {
                    let mut v = (y * w + x).wrapping_mul(0x9e3779b9).wrapping_add(c as u32 * 65537);
                    v ^= v >> 16;
                    v = v.wrapping_mul(0x85ebca6b);
                    (v >> 24) as u8
                }),
            }
        })).collect()
    }

    fn reference(rgba: Vec<u8>, source: [u32; 2], target: [u32; 2]) -> Vec<u8> {
        fit_frame_to(Frame { width: source[0], height: source[1], rgba, gpu_ms: 0.0, mip: 0 }, target[0], target[1]).rgba
    }

    fn compare(label: &str, got: &[u8], expected: &[u8]) {
        assert_eq!(got.len(), expected.len(), "{label} output byte count");
        let max = got.iter().zip(expected).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let different = got.iter().zip(expected).filter(|(a, b)| a != b).count();
        let abs_sum: u64 = got.iter().zip(expected).map(|(&a, &b)| u64::from(a.abs_diff(b))).sum();
        eprintln!("{label}: channels={} max_lsb={max} different={different} mean_abs={:.9}", got.len(), abs_sum as f64 / got.len() as f64);
        assert_eq!(max, 0, "{label} RGBA8 resize must match CPU bytes");
    }

    #[test]
    #[ignore = "requires an explicitly selected GPU; compares final byte-domain resize to the actual SDK CPU reference, no inference"]
    fn gpu_output_resize_matches_cpu_rgba8() -> Result<()> {
        let engine = WgpuBackend::new()?;
        eprintln!("gpu_output_resize device={:?} precision=RGBA8/f32 (no f16/TF32)", engine.backend_identity());
        let cases = [
            ([7, 5], [3, 2]), ([13, 17], [7, 11]), ([31, 19], [1, 7]),
            ([1, 17], [1, 5]), ([17, 1], [5, 1]), ([73, 41], [1, 1]),
            ([1, 1], [7, 9]), ([1, 7], [1, 19]), ([7, 1], [19, 1]),
            ([17, 13], [17, 7]), ([17, 13], [7, 13]),
            ([7, 5], [13, 11]), ([3, 11], [8, 4]),
            ([11, 3], [4, 8]), ([7, 5], [7, 5]), ([2, 2], [1, 1]),
            ([1365, 2048], [1027, 1540]),
        ];
        for (source, target) in cases {
            for kind in 0..4 {
                let bytes = pattern(source[0], source[1], kind);
                let got = engine.composite_retouch_sequence_rgba8_for_display(
                    source, &bytes, &[], None, RetouchColorSpace::CanonicalSrgb,
                    None, [0, 0, source[0], source[1]], Some(target),
                )?;
                compare(&format!("source={source:?} target={target:?} pattern={kind}"), &got,
                    &reference(bytes, source, target));
            }
        }
        for seed in 0..32 {
            let source = [1 + seed * 17 % 89, 1 + seed * 23 % 83];
            let target = [1 + seed * 29 % 97, 1 + seed * 31 % 91];
            for kind in 0..4 {
                let bytes = pattern(source[0], source[1], kind);
                let got = engine.composite_retouch_sequence_rgba8_for_display(
                    source, &bytes, &[], None, RetouchColorSpace::CanonicalSrgb,
                    None, [0, 0, source[0], source[1]], Some(target),
                )?;
                compare(&format!("sweep={seed} source={source:?} target={target:?} pattern={kind}"),
                    &got, &reference(bytes, source, target));
            }
        }
        // Crop and L3 output extents, not the full working canvas, define resize coordinates.
        let base = pattern(19, 13, 3);
        let cropped = crop_rgba_slice(&base, 19, [3, 2, 11, 7]);
        let got = engine.composite_retouch_sequence_rgba8_for_display(
            [19, 13], &base, &[], None, RetouchColorSpace::CanonicalSrgb,
            None, [3, 2, 11, 7], Some([5, 3]),
        )?;
        compare("crop", &got, &reference(cropped, [11, 7], [5, 3]));
        let l3 = pattern(11, 7, 2);
        let got = engine.composite_retouch_sequence_rgba8_for_display(
            [19, 13], &base, &[], None, RetouchColorSpace::CanonicalSrgb,
            Some((&l3, [11, 7], [3, 2], true)), [0, 0, 19, 13], Some([5, 3]),
        )?;
        compare("empty-op L3", &got, &reference(l3.clone(), [11, 7], [5, 3]));

        let delta: Vec<f32> = (0..19 * 13 * 3).map(|i| ((i % 23) as f32 - 11.0) / 510.0).collect();
        let desc = RetouchPatchDesc::standard([2, 1, 17, 12], [19, 13], 43.0);
        let mask_u8: Vec<u8> = (0..19 * 13).map(|i| (i * 17) as u8).collect();
        let mask_f32: Vec<f32> = mask_u8.iter().map(|&v| v as f32 / 255.0).collect();
        for color_space in [RetouchColorSpace::CanonicalSrgb, RetouchColorSpace::LinearSrgb] {
            for use_f32_delta in [false, true] {
                for mask in 0..3 {
                    let ops = [GpuRetouchOp { atlas_key: 0x5253495a45, desc, host_slices: Some(RetouchAtlasHostSlices {
                        extent: [19, 13], delta_f32: &delta,
                        mask_f32: (mask == 1).then_some(mask_f32.as_slice()),
                        mask_u8: (mask == 2).then_some(mask_u8.as_slice()),
                        body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None,
                        high_freq_f32: None, use_f32_delta,
                    }) }];
                    for live in [None, Some((l3.as_slice(), [11, 7], [3, 2], true))] {
                        let native = engine.composite_retouch_sequence_rgba8_with_keep_texture(
                            [19, 13], &base, &ops, None, color_space, live, [3, 2, 11, 7],
                        )?;
                        let cached = [GpuRetouchOp { host_slices: None, ..ops[0] }];
                        for target in [[5, 3], [17, 11], [11, 7], [5, 11]] {
                            let got = engine.composite_retouch_sequence_rgba8_for_display(
                                [19, 13], &base, &cached, None, color_space,
                                live, [3, 2, 11, 7], Some(target),
                            )?;
                            compare(&format!("quantize-before-resize color={color_space:?} f32_atlas={use_f32_delta} mask={mask} L3={} target={target:?}", live.is_some()),
                                &got, &reference(native.clone(), [11, 7], target));
                        }
                    }
                }
            }
        }
        assert!(engine.composite_retouch_sequence_rgba8_for_display(
            [19, 13], &base, &[], None, RetouchColorSpace::CanonicalSrgb,
            None, [0, 0, 19, 13], Some([0, 1]),
        ).is_err());
        Ok(())
    }
}
