use super::*;

#[test]
fn gpu_core_pipeline_retouch_hook_executes_before_s3_to_s7() {
    use crate::uniforms::{
        color::ColorParams, denoise::DenoiseParams, geometry::GeometryParams, tone::ToneParams,
    };
    let engine = WgpuRenderEngine::new().unwrap();
    let (w, h) = (64u32, 64u32);
    let f16_bytes: Vec<u8> = (0..w * h)
        .flat_map(|_| [srgb_to_lin(0.45), srgb_to_lin(0.45), srgb_to_lin(0.45), 1.0])
        .flat_map(|v| f16::from_f32(v).to_le_bytes())
        .collect();
    engine.load_source(w, h, &f16_bytes, SourceEncoding::LinearSrgb).unwrap();

    let (pw, ph) = (16u32, 16u32);
    let delta: Vec<f32> = (0..pw * ph).flat_map(|_| [0.25f32, -0.10, -0.10]).collect();
    let mask: Vec<f32> = vec![1.0f32; (pw * ph) as usize];
    let atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
        extent: [pw, ph], delta_f32: &delta, mask_f32: Some(&mask), mask_u8: None,
        body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
    }).unwrap();
    let ops = [RetouchCompositeOp {
        desc: RetouchPatchDesc::standard([16, 16, 48, 48], [pw, ph], 100.0),
        atlas: &atlas,
    }];
    let params = RenderParams {
        geometry: GeometryParams { full_size: [w, h], canvas_size: [w, h], ..Default::default() },
        denoise: DenoiseParams {
            luminance_amount: 0., chroma_amount: 0., luminance_detail: 50.,
            luminance_contrast: 0., color_detail: 50., color_smoothness: 50.,
            dehaze: 0., tone_high_ev: 0., input_origin: [0; 2], padding: [0; 2],
        },
        tone: ToneParams::default(),
        color: ColorParams::default(),
        ..Default::default()
    };
    let base_frame = engine.render_adjusted_roi_rgba_with_retouch(
        &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None, None,
    ).unwrap();
    let retouch = RetouchPipelineStage {
        ops: &ops,
        color_space: RetouchColorSpace::LinearSrgb,
        l3_transfer: None,
        revision_fingerprint: 42,
    };
    let patched_frame = engine.render_adjusted_roi_rgba_with_retouch(
        &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None, Some(&retouch),
    ).unwrap();
    // Outside ROI (2,2): identical; inside ROI (32,32): brighter red, lower green/blue
    let out_px = (2 * w as usize + 2) * 4;
    assert_eq!(&base_frame.rgba[out_px..out_px + 4], &patched_frame.rgba[out_px..out_px + 4]);
    let in_px = (32 * w as usize + 32) * 4;
    assert!(patched_frame.rgba[in_px] > base_frame.rgba[in_px] + 40);
    assert!(patched_frame.rgba[in_px + 1] < base_frame.rgba[in_px + 1] - 15);
}

#[test]
fn gpu_composite_sequence_rgba8_lerp_and_sparse_with_atlas_lru_and_l3() {
    let engine = WgpuRenderEngine::new().unwrap();
    let (bw, bh) = (128u32, 96u32);
    let (pw, ph) = (48u32, 48u32);
    let n_base = (bw * bh) as usize;
    let n_patch = (pw * ph) as usize;

    let base_rgba8: Vec<u8> = (0..n_base)
        .flat_map(|i| {
            let x = (i % bw as usize) as f32 / bw as f32;
            let y = (i / bw as usize) as f32 / bh as f32;
            [
                srgb_u8(0.24 + 0.44 * x),
                srgb_u8(0.22 + 0.38 * y),
                srgb_u8(0.20 + 0.34 * (1.0 - x)),
                231,
            ]
        })
        .collect();
    let base_f32: Vec<f32> = base_rgba8.iter().map(|&v| f32::from(v) / 255.0).collect();

    // Full-frame LerpEndpoint (StageData::Full) + makeup_protect LerpEndpoint
    let mut full_ep = vec![0.0f32; n_base * 3];
    let mut full_skin_mask = vec![0.0f32; n_base];
    let mut makeup_base = vec![0.0f32; n_base * 3];
    let mut makeup_mask = vec![0.0f32; n_base];
    for y in 0..bh as usize {
        for x in 0..bw as usize {
            let i = y * bw as usize + x;
            let fx = x as f32 / bw as f32 - 0.5;
            let fy = y as f32 / bh as f32 - 0.5;
            let dist = (fx * fx + fy * fy).sqrt();
            full_skin_mask[i] = (1.0 - dist * 1.9).clamp(0.0, 1.0);
            full_ep[i * 3] = (base_f32[i * 4] + 0.14).clamp(0.0, 1.0);
            full_ep[i * 3 + 1] = (base_f32[i * 4 + 1] + 0.08).clamp(0.0, 1.0);
            full_ep[i * 3 + 2] = (base_f32[i * 4 + 2] - 0.04).clamp(0.0, 1.0);

            makeup_base[i * 3] = base_f32[i * 4];
            makeup_base[i * 3 + 1] = base_f32[i * 4 + 1];
            makeup_base[i * 3 + 2] = base_f32[i * 4 + 2];
            // Protect eye/lip-like band
            let mx = (x as f32 - 64.0) / 16.0;
            let my = (y as f32 - 42.0) / 8.0;
            makeup_mask[i] = if mx * mx + my * my <= 1.0 { 0.85 } else { 0.0 };
        }
    }

    // Sparse patches (Standard, BlemishMultiHead, Sxb)
    let mut std_delta = vec![0.0f32; n_patch * 3];
    let mut std_mask_u8 = vec![0u8; n_patch];
    let mut blemish_delta = vec![0.0f32; n_patch * 3];
    let mut blemish_mask = vec![0.0f32; n_patch];
    let mut blemish_mh = vec![0.0f32; n_patch * 3];
    let mut blemish_hf = vec![0.0f32; n_patch * 3];
    let mut sxb_delta = vec![0.0f32; n_patch * 3];
    let mut sxb_body = vec![0.0f32; n_patch];
    let mut sxb_jaw = vec![0.0f32; n_patch];
    for y in 0..ph as usize {
        for x in 0..pw as usize {
            let i = y * pw as usize + x;
            let fx = x as f32 / pw as f32 - 0.5;
            let fy = y as f32 / ph as f32 - 0.5;
            let m = (1.0 - (fx * fx + fy * fy).sqrt() * 2.1).clamp(0.0, 1.0);
            std_mask_u8[i] = (m * 255.0).round() as u8;
            std_delta[i * 3] = 0.08 * (0.5 - fx);
            std_delta[i * 3 + 1] = -0.05 * fy;
            std_delta[i * 3 + 2] = 0.03;

            blemish_mask[i] = m;
            blemish_delta[i * 3] = 0.11;
            blemish_delta[i * 3 + 1] = -0.04;
            blemish_delta[i * 3 + 2] = -0.02;
            blemish_mh[i * 3] = m;
            blemish_mh[i * 3 + 1] = (m * 0.85).clamp(0.0, 1.0);
            blemish_mh[i * 3 + 2] = (m * 0.45).clamp(0.0, 1.0);
            blemish_hf[i * 3] = 0.025 * fx;
            blemish_hf[i * 3 + 1] = -0.015 * fy;
            blemish_hf[i * 3 + 2] = 0.01;

            sxb_body[i] = (m * 0.9).clamp(0.0, 1.0);
            sxb_jaw[i] = (0.7 * m).clamp(0.0, 1.0);
            sxb_delta[i * 3] = 0.07;
            sxb_delta[i * 3 + 1] = 0.05;
            sxb_delta[i * 3 + 2] = 0.02;
        }
    }
    let std_mask_f32: Vec<f32> = std_mask_u8.iter().map(|&v| f32::from(v) / 255.0).collect();

    let descs = [
        RetouchPatchDesc {
            roi_rect: [0, 0, bw as i32, bh as i32],
            patch_extent: [bw, bh],
            mode: RetouchBlendMode::LerpEndpoint,
            degree: 0.75,
            wocan_keep: 0.0,
            sub_params: [0.0; 4],
            do_feather: false,
            mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            do_feather: true,
            ..RetouchPatchDesc::standard([8, 6, 92, 74], [pw, ph], 80.0)
        },
        RetouchPatchDesc {
            roi_rect: [16, 8, 112, 88],
            patch_extent: [pw, ph],
            mode: RetouchBlendMode::BlemishMultiHead,
            degree: 0.90,
            wocan_keep: 0.0,
            sub_params: [0.80, 0.55, 0.70, 0.0],
            do_feather: false,
            mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [24, 14, 108, 86],
            patch_extent: [pw, ph],
            mode: RetouchBlendMode::Sxb,
            degree: 1.0,
            wocan_keep: 0.0,
            sub_params: [0.85, 0.60, 0.70, 0.0],
            do_feather: false,
            mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [0, 0, bw as i32, bh as i32],
            patch_extent: [bw, bh],
            mode: RetouchBlendMode::LerpEndpoint,
            degree: 1.0,
            wocan_keep: 0.0,
            sub_params: [0.0; 4],
            do_feather: false,
            mask_alpha_div_080: false,
        },
    ];

    let mut cpu_l2 = base_f32.clone();
    let cpu_patches = [
        CpuPatch { desc: descs[0], delta: &full_ep, mask: Some(&full_skin_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[1], delta: &std_delta, mask: Some(&std_mask_f32), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[2], delta: &blemish_delta, mask: Some(&blemish_mask), body_mask: None, wocan_mask: None, multihead: Some(&blemish_mh), high_freq: Some(&blemish_hf) },
        CpuPatch { desc: descs[3], delta: &sxb_delta, mask: None, body_mask: Some(&sxb_body), wocan_mask: Some(&sxb_jaw), multihead: None, high_freq: None },
        CpuPatch { desc: descs[4], delta: &makeup_base, mask: Some(&makeup_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
    ];
    for cp in &cpu_patches {
        cpu_apply_patch(bw as usize, bh as usize, &mut cpu_l2, cp);
    }

    let keys = [101u64, 102, 103, 104, 105];
    let ops_with_slices = vec![
        GpuRetouchOp {
            atlas_key: keys[0],
            desc: descs[0],
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [bw, bh], delta_f32: &full_ep, mask_f32: Some(&full_skin_mask), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
            }),
        },
        GpuRetouchOp {
            atlas_key: keys[1],
            desc: descs[1],
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &std_delta, mask_f32: None, mask_u8: Some(&std_mask_u8),
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
            }),
        },
        GpuRetouchOp {
            atlas_key: keys[2],
            desc: descs[2],
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &blemish_delta, mask_f32: Some(&blemish_mask), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: Some(&blemish_mh), high_freq_f32: Some(&blemish_hf), use_f32_delta: false,
            }),
        },
        GpuRetouchOp {
            atlas_key: keys[3],
            desc: descs[3],
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &sxb_delta, mask_f32: None, mask_u8: None,
                body_mask_f32: Some(&sxb_body), wocan_mask_f32: Some(&sxb_jaw), multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
            }),
        },
        GpuRetouchOp {
            atlas_key: keys[4],
            desc: descs[4],
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [bw, bh], delta_f32: &makeup_base, mask_f32: Some(&makeup_mask), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
            }),
        },
    ];

    // 1) First call uploads atlases into GPU LRU and crops L2 without TransferL3
    let crop = [12u32, 10, 96, 72];
    let gpu_crop_u8 = engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &ops_with_slices,
            RetouchColorSpace::CanonicalSrgb,
            None,
            crop,
        )
        .unwrap();
    assert_eq!(engine.retouch_atlas_count(), 5);
    assert_eq!(engine.has_retouch_atlases(&keys), vec![true; 5]);
    assert!(keys.iter().all(|&k| engine.has_retouch_atlas(k)));
    let mut max_crop_lsb = 0u8;
    for y in 0..crop[3] as usize {
        for x in 0..crop[2] as usize {
            let gi = (y * crop[2] as usize + x) * 4;
            let ci = ((crop[1] as usize + y) * bw as usize + (crop[0] as usize + x)) * 4;
            for c in 0..3 {
                max_crop_lsb = max_crop_lsb.max(gpu_crop_u8[gi + c].abs_diff(srgb_u8(cpu_l2[ci + c])));
            }
            assert_eq!(gpu_crop_u8[gi + 3], base_rgba8[ci + 3]);
        }
    }
    assert!(max_crop_lsb <= 1, "crop L2 sRGB LSB diff exceeded 1: {max_crop_lsb}");

    // 2) Second call passes `host_slices: None` (GPU LRU cache hit!) + fused `TransferL3Pass`
    let (l3_w, l3_h) = (80u32, 64u32);
    let (ox, oy) = (16u32, 12u32);
    let mut l3_rgba8 = vec![0u8; (l3_w * l3_h * 4) as usize];
    for y in 0..l3_h as usize {
        for x in 0..l3_w as usize {
            let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
            let oi = (y * l3_w as usize + x) * 4;
            if y == 4 {
                l3_rgba8[oi] = base_rgba8[bi];
                l3_rgba8[oi + 1] = base_rgba8[bi + 1];
                l3_rgba8[oi + 2] = base_rgba8[bi + 2];
            } else if y == 10 {
                let gray = ((0.2126 * base_f32[bi] + 0.7152 * base_f32[bi + 1] + 0.0722 * base_f32[bi + 2]) * 255.0).round() as u8;
                l3_rgba8[oi] = gray.saturating_add(1);
                l3_rgba8[oi + 1] = gray;
                l3_rgba8[oi + 2] = gray;
            } else {
                l3_rgba8[oi] = srgb_u8(lin_to_srgb((srgb_to_lin(base_f32[bi]) * 1.18).clamp(0.0, 1.0)));
                l3_rgba8[oi + 1] = srgb_u8(lin_to_srgb((srgb_to_lin(base_f32[bi + 1]) * 1.04).clamp(0.0, 1.0)));
                l3_rgba8[oi + 2] = srgb_u8(lin_to_srgb((srgb_to_lin(base_f32[bi + 2]) * 0.90).clamp(0.0, 1.0)));
            }
            l3_rgba8[oi + 3] = 201;
        }
    }
    let ops_cached: Vec<GpuRetouchOp<'_>> = descs
        .iter()
        .zip(keys)
        .map(|(&desc, atlas_key)| GpuRetouchOp {
            atlas_key,
            desc,
            host_slices: None,
        })
        .collect();
    let gpu_l3_u8 = engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &ops_cached,
            RetouchColorSpace::CanonicalSrgb,
            Some((&l3_rgba8, [l3_w, l3_h], [ox, oy], true)),
            [0, 0, bw, bh],
        )
        .unwrap();
    let cpu_l3_u8 = cpu_transfer_l3_rgba8_ref(
        &base_rgba8,
        bw as usize,
        &cpu_l2,
        &l3_rgba8,
        l3_w as usize,
        l3_h as usize,
        ox as usize,
        oy as usize,
        true,
    );
    let cpu_l3_from_f32 = {
        // Compute L3 reference directly from float cpu_l2 (without intermediate u8 quantization)
        let mut out = l3_rgba8.to_vec();
        const EPS: f32 = 0.004;
        const RING: [(isize, isize); 16] = [
            (-8, 0), (8, 0), (0, -8), (0, 8), (-6, -6), (6, -6), (-6, 6), (6, 6),
            (-16, 0), (16, 0), (0, -16), (0, 16), (-11, -11), (11, -11), (-11, 11), (11, 11),
        ];
        for y in 0..l3_h as usize {
            for x in 0..l3_w as usize {
                let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
                let oi = (y * l3_w as usize + x) * 4;
                let (l1r, l1g, l1b) = (srgb_to_lin(base_f32[bi]), srgb_to_lin(base_f32[bi + 1]), srgb_to_lin(base_f32[bi + 2]));
                let (s2r, s2g, s2b) = (cpu_l2[bi], cpu_l2[bi + 1], cpu_l2[bi + 2]);
                let (l2r, l2g, l2b) = (srgb_to_lin(s2r), srgb_to_lin(s2g), srgb_to_lin(s2b));
                let (l3r, l3g, l3b) = (srgb_to_lin(l3_rgba8[oi] as f32 / 255.0), srgb_to_lin(l3_rgba8[oi + 1] as f32 / 255.0), srgb_to_lin(l3_rgba8[oi + 2] as f32 / 255.0));
                if (l2r - l1r).abs() < 1e-6 && (l2g - l1g).abs() < 1e-6 && (l2b - l1b).abs() < 1e-6 {
                    continue;
                }
                if (l3r - l1r).abs() < 1e-6 && (l3g - l1g).abs() < 1e-6 && (l3b - l1b).abs() < 1e-6 {
                    out[oi] = srgb_u8(s2r);
                    out[oi + 1] = srgb_u8(s2g);
                    out[oi + 2] = srgb_u8(s2b);
                    continue;
                }
                let mut mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
                let mut mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
                let mut mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);
                let l2_diff = (s2r - base_f32[bi]).abs().max((s2g - base_f32[bi + 1]).abs()).max((s2b - base_f32[bi + 2]).abs());
                if l2_diff > 0.025 {
                    let center_l3_mag = (l3r - l1r).abs().max((l3g - l1g).abs()).max((l3b - l1b).abs());
                    let is_double_lift = mr.max(mg).max(mb) > 2.8 && l2_diff > 0.15;
                    let mr_sum = (mr + mg + mb).max(EPS);
                    let (mr_nr, mr_ng, mr_nb) = (mr / mr_sum, mg / mr_sum, mb / mr_sum);
                    let (mut w_sum, mut smr, mut smg, mut smb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for &(dx, dy) in &RING {
                        let nx = (x as isize + dx).clamp(0, l3_w as isize - 1) as usize;
                        let ny = (y as isize + dy).clamp(0, l3_h as isize - 1) as usize;
                        let nbi = ((oy as usize + ny) * bw as usize + (ox as usize + nx)) * 4;
                        let noi = (ny * l3_w as usize + nx) * 4;
                        let (nl1r, nl1g, nl1b) = (srgb_to_lin(base_f32[nbi]), srgb_to_lin(base_f32[nbi + 1]), srgb_to_lin(base_f32[nbi + 2]));
                        let (nl3r, nl3g, nl3b) = (srgb_to_lin(l3_rgba8[noi] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 1] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 2] as f32 / 255.0));
                        let nb_l3_mag = (nl3r - nl1r).abs().max((nl3g - nl1g).abs()).max((nl3b - nl1b).abs());
                        if center_l3_mag > 0.015 && nb_l3_mag < 0.004 {
                            continue;
                        }
                        let nb_change = (cpu_l2[nbi] - base_f32[nbi]).abs().max((cpu_l2[nbi + 1] - base_f32[nbi + 1]).abs()).max((cpu_l2[nbi + 2] - base_f32[nbi + 2]).abs());
                        let nb_col = ((cpu_l2[nbi] - s2r).abs() + (cpu_l2[nbi + 1] - s2g).abs() + (cpu_l2[nbi + 2] - s2b).abs()) / 3.0;
                        let nb_mr = ((nl3r + EPS) / (nl1r + EPS)).min(16.0);
                        let nb_mg = ((nl3g + EPS) / (nl1g + EPS)).min(16.0);
                        let nb_mb = ((nl3b + EPS) / (nl1b + EPS)).min(16.0);
                        let mr_diff = if is_double_lift {
                            let ns = (nb_mr + nb_mg + nb_mb).max(EPS);
                            (nb_mr / ns - mr_nr).abs() + (nb_mg / ns - mr_ng).abs() + (nb_mb / ns - mr_nb).abs()
                        } else {
                            (nb_mr - mr).abs() + (nb_mg - mg).abs() + (nb_mb - mb).abs()
                        };
                        let w = (-nb_change * 32.0 - nb_col * 12.0).exp() * (-mr_diff * 2.5).exp();
                        if w > 1e-3 {
                            smr += w * nb_mr;
                            smg += w * nb_mg;
                            smb += w * nb_mb;
                            w_sum += w;
                        }
                    }
                    if w_sum > 0.15 {
                        let t = ((l2_diff - 0.025) / 0.060).clamp(0.0, 1.0);
                        let smooth = t * t * (3.0 - 2.0 * t);
                        let conf = ((w_sum - 0.15) / 1.35).clamp(0.0, 1.0);
                        let blend = smooth * conf;
                        mr += (smr / w_sum - mr) * blend;
                        mg += (smg / w_sum - mg) * blend;
                        mb += (smb / w_sum - mb) * blend;
                    }
                }
                let (mut or, mut og, mut ob) = ((l2r + EPS) * mr - EPS, (l2g + EPS) * mg - EPS, (l2b + EPS) * mb - EPS);
                let c1 = l1r.max(l1g).max(l1b) - l1r.min(l1g).min(l1b);
                let c3 = l3r.max(l3g).max(l3b) - l3r.min(l3g).min(l3b);
                if c1 > EPS && c3 < c1 * 0.25 {
                    let sr = (c3 / (c1 * 0.25)).clamp(0.0, 1.0);
                    let y_out = 0.2126 * or + 0.7152 * og + 0.0722 * ob;
                    or = y_out + (or - y_out) * sr;
                    og = y_out + (og - y_out) * sr;
                    ob = y_out + (ob - y_out) * sr;
                }
                out[oi] = srgb_u8(lin_to_srgb(or.max(0.0)));
                out[oi + 1] = srgb_u8(lin_to_srgb(og.max(0.0)));
                out[oi + 2] = srgb_u8(lin_to_srgb(ob.max(0.0)));
            }
        }
        out
    };
    let mut max_l3_lsb = 0u8;
    let mut max_l3_f32_lsb = 0u8;
    for (i, (&g, &c)) in gpu_l3_u8.iter().zip(&cpu_l3_u8).enumerate() {
        if i % 4 == 3 {
            assert_eq!(g, c, "alpha mismatch at byte {i}");
        } else {
            max_l3_lsb = max_l3_lsb.max(g.abs_diff(c));
            max_l3_f32_lsb = max_l3_f32_lsb.max(g.abs_diff(cpu_l3_from_f32[i]));
        }
    }
    assert!(max_l3_lsb <= 1, "fused composite + TransferL3Pass sRGB LSB diff vs u8 CPU ref exceeded 1: {max_l3_lsb}");
    assert!(max_l3_f32_lsb <= 1, "fused composite + TransferL3Pass sRGB LSB diff vs f32 CPU ref exceeded 1: {max_l3_f32_lsb}");

    // 3) Verify typed error on missing atlas key with host_slices: None
    let miss_err = engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &[GpuRetouchOp {
                atlas_key: 999_999,
                desc: descs[1],
                host_slices: None,
            }],
            RetouchColorSpace::CanonicalSrgb,
            None,
            [0, 0, bw, bh],
        )
        .unwrap_err();
    assert_eq!(miss_err.to_string(), "retouch atlas cache miss: 999999");
    assert_eq!(
        miss_err.downcast_ref::<RetouchAtlasCacheMissError>(),
        Some(&RetouchAtlasCacheMissError { atlas_key: 999_999 })
    );

    // 4) Verify clear_retouch_atlases clears LRU cleanly
    engine.clear_retouch_atlases();
    assert_eq!(engine.retouch_atlas_count(), 0);
    assert!(!engine.has_retouch_atlas(keys[0]));
    assert!(engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &ops_cached,
            RetouchColorSpace::CanonicalSrgb,
            None,
            [0, 0, bw, bh],
        )
        .is_err());

    // 5) Verify load_source clears LRU automatically + bounded LRU evicts oldest beyond 96
    let tiny_delta = vec![0.05f32; 4 * 4 * 3];
    let tiny_base = vec![128u8; 8 * 8 * 4];
    let tiny_desc = RetouchPatchDesc::standard([0, 0, 8, 8], [4, 4], 50.0);
    for k in 1000u64..1100u64 {
        let op = GpuRetouchOp {
            atlas_key: k,
            desc: tiny_desc,
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [4, 4],
                delta_f32: &tiny_delta,
                mask_f32: None,
                mask_u8: None,
                body_mask_f32: None,
                wocan_mask_f32: None,
                multihead_f32: None,
                high_freq_f32: None,
                use_f32_delta: false,
            }),
        };
        engine
            .composite_retouch_sequence_rgba8(
                [8, 8],
                &tiny_base,
                &[op],
                RetouchColorSpace::CanonicalSrgb,
                None,
                [0, 0, 8, 8],
            )
            .unwrap();
    }
    assert_eq!(engine.retouch_atlas_count(), 96);
    assert!(!engine.has_retouch_atlas(1000));
    assert!(!engine.has_retouch_atlas(1003));
    assert!(engine.has_retouch_atlas(1004));
    assert!(engine.has_retouch_atlas(1099));

    let f16_src: Vec<u8> = (0..8 * 8 * 4)
        .flat_map(|_| f16::from_f32(0.5).to_le_bytes())
        .collect();
    engine
        .load_source(8, 8, &f16_src, SourceEncoding::LinearSrgb)
        .unwrap();
    assert_eq!(engine.retouch_atlas_count(), 0);
    assert!(!engine.has_retouch_atlas(1099));

    // 6) Verify empty ops fast paths, LinearSrgb sequence parity, and validation errors
    let empty_crop = engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &[],
            RetouchColorSpace::CanonicalSrgb,
            None,
            crop,
        )
        .unwrap();
    assert_eq!(empty_crop.len(), (crop[2] * crop[3] * 4) as usize);
    let empty_l3 = engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &[],
            RetouchColorSpace::CanonicalSrgb,
            Some((&l3_rgba8, [l3_w, l3_h], [ox, oy], true)),
            [0, 0, bw, bh],
        )
        .unwrap();
    assert_eq!(empty_l3, l3_rgba8);

    let linear_crop = engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &ops_with_slices,
            RetouchColorSpace::LinearSrgb,
            None,
            crop,
        )
        .unwrap();
    let lin_base: Vec<f32> = base_rgba8
        .chunks_exact(4)
        .flat_map(|px| [
            srgb_to_lin(f32::from(px[0]) / 255.0),
            srgb_to_lin(f32::from(px[1]) / 255.0),
            srgb_to_lin(f32::from(px[2]) / 255.0),
            f32::from(px[3]) / 255.0,
        ])
        .collect();
    let lin_atlases: Vec<_> = ops_with_slices
        .iter()
        .map(|op| engine.create_retouch_delta_atlas(&op.host_slices.unwrap()).unwrap())
        .collect();
    let lin_ops: Vec<_> = descs
        .iter()
        .zip(&lin_atlases)
        .map(|(&desc, atlas)| RetouchCompositeOp { desc, atlas })
        .collect();
    let lin_ref = engine
        .composite_retouch_patches_f32(bw, bh, &lin_base, RetouchColorSpace::LinearSrgb, &lin_ops, true)
        .unwrap();
    let mut max_lin_lsb = 0u8;
    for y in 0..crop[3] as usize {
        for x in 0..crop[2] as usize {
            let gi = (y * crop[2] as usize + x) * 4;
            let ri = ((crop[1] as usize + y) * bw as usize + (crop[0] as usize + x)) * 4;
            for c in 0..3 {
                max_lin_lsb = max_lin_lsb.max(linear_crop[gi + c].abs_diff(srgb_u8(lin_to_srgb(lin_ref[ri + c]))));
            }
            assert_eq!(linear_crop[gi + 3], srgb_u8(lin_ref[ri + 3]));
        }
    }
    assert!(max_lin_lsb <= 1, "LinearSrgb sequence LSB diff exceeded 1: {max_lin_lsb}");

    assert!(engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8[..12],
            &[],
            RetouchColorSpace::CanonicalSrgb,
            None,
            crop,
        )
        .is_err());
    assert!(engine
        .composite_retouch_sequence_rgba8(
            [bw, bh],
            &base_rgba8,
            &[],
            RetouchColorSpace::CanonicalSrgb,
            None,
            [bw - 4, 0, 8, 8],
        )
        .is_err());
}
