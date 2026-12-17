use super::*;

#[test]
fn removal_compositor_shader_validates_all_working_formats_without_device() {
    for format in [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float] {
        let source = format_shader(format).unwrap();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap();
        assert_eq!(RetouchBlendMode::MaskSupportOnly as u32, 10);
        assert!(source.contains("const MODE_MASK_SUPPORT_ONLY: u32 = 10u;"));
    }
}

#[test]
fn under_eye_endpoint_cpu_reference_keeps_signed_delta_support_and_wocan() {
    let delta: Vec<_> = (0..48).map(|i| [0.125, -0.0625, 0.03125][i % 3]).collect();
    let mask: Vec<_> = (0..16).map(|i| [0.0, 0.01, 0.25, 0.8, 1.0][i % 5]).collect();
    let wocan: Vec<_> = (0..16).map(|i| (i % 3) as f32 * 0.5).collect();
    for mode in [RetouchBlendMode::MaskSupportOnly, RetouchBlendMode::WocanKeep] {
        for degree in [0.0, 0.5, 1.0] {
            for keep in [0.0, 0.5, 1.0] {
                for feather in [false, true] {
                    let mut rgba = [0.5, 0.5, 0.5, 0.3125].repeat(16);
                    let patch = CpuPatch {
                        desc: RetouchPatchDesc { roi_rect: [0, 0, 4, 4], patch_extent: [4, 4], mode, degree,
                            wocan_keep: keep, sub_params: [0.0; 4], do_feather: feather, mask_alpha_div_080: true },
                        delta: &delta, mask: Some(&mask), body_mask: None,
                        wocan_mask: Some(&wocan), multihead: None, high_freq: None,
                    };
                    cpu_apply_patch(4, 4, &mut rgba, &patch);
                    for (i, pixel) in rgba.chunks_exact(4).enumerate() {
                        let mut weight = if mask[i] == 0.0 { 0.0 } else if mode == RetouchBlendMode::MaskSupportOnly {
                            1.0
                        } else { (mask[i] / 0.8).clamp(0.0, 1.0) };
                        if feather {
                            let tx = ((i % 4) as f32 + 0.5).min(3.5 - (i % 4) as f32) / 2.0;
                            let ty = ((i / 4) as f32 + 0.5).min(3.5 - (i / 4) as f32) / 2.0;
                            weight *= tx * tx * (3.0 - 2.0 * tx) * ty * ty * (3.0 - 2.0 * ty);
                        }
                        for c in 0..3 {
                            let expected = 0.5 + delta[i * 3 + c] * weight * degree * (1.0 - keep * wocan[i]);
                            assert!((pixel[c] - expected).abs() < 1e-7, "{mode:?} pixel {i} channel {c}");
                        }
                        assert_eq!(pixel[3].to_bits(), 0.3125f32.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn removal_endpoint_cpu_reference_keeps_zero_support_degrees_alpha_and_beard_protection() {
    let delta = [0.125; 4 * 4 * 3];
    let core = [1.0; 16];
    for mode in [RetouchBlendMode::MaskSupportOnly, RetouchBlendMode::QhqProtect, RetouchBlendMode::Standard] {
        for mask_value in [0.0, 0.01, 0.25, 0.8, 1.0] {
            let mask = [mask_value; 16];
            for degree in [0.0, 0.5, 1.0] {
                for protection in [0.0, 1.0] {
                    let mut rgba = [0.5, 0.5, 0.5, 0.3125].repeat(16);
                    let patch = CpuPatch {
                        desc: RetouchPatchDesc { roi_rect: [0, 0, 4, 4], patch_extent: [4, 4], mode, degree,
                            wocan_keep: 0.0, sub_params: [0.0, protection, 0.0, 0.0],
                            do_feather: false, mask_alpha_div_080: true },
                        delta: &delta, mask: Some(&mask), body_mask: None,
                        wocan_mask: Some(&core), multihead: None, high_freq: None,
                    };
                    cpu_apply_patch(4, 4, &mut rgba, &patch);
                    let gate = if mask_value == 0.0 { 0.0 } else if mode == RetouchBlendMode::Standard {
                        (mask_value / 0.8_f32).clamp(0.0, 1.0)
                    } else { 1.0 };
                    let keep = if mode == RetouchBlendMode::QhqProtect { 1.0 - 0.88 * protection } else { 1.0 };
                    for pixel in rgba.chunks_exact(4) {
                        assert!((pixel[0] - (0.5 + 0.125 * gate * degree * keep)).abs() < 1e-7);
                        assert_eq!(pixel[3], 0.3125);
                    }
                }
            }
        }
    }
}

#[test]
fn gpu_retouch_composite_matches_cpu_f32_reference_sequential() {
    let ctx = GpuContext::new().unwrap();
    let (w, h) = (128u32, 96u32);
    let (pw, ph) = (48u32, 48u32);
    let n_canvas = (w * h) as usize;
    let n_patch = (pw * ph) as usize;

    let base_rgba: Vec<f32> = (0..n_canvas)
        .flat_map(|i| {
            let x = (i % w as usize) as f32 / w as f32;
            let y = (i / w as usize) as f32 / h as f32;
            [0.25 + 0.45 * x, 0.22 + 0.40 * y, 0.20 + 0.35 * (1.0 - x), 0.9]
        })
        .collect();

    let mk_patch = |scale: f32| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut delta = vec![0.0f32; n_patch * 3];
        let mut mask = vec![0.0f32; n_patch];
        let mut wocan = vec![0.0f32; n_patch];
        let mut body = vec![0.0f32; n_patch];
        let mut mh = vec![0.0f32; n_patch * 3];
        let mut hf = vec![0.0f32; n_patch * 3];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let i = y * pw as usize + x;
                let fx = x as f32 / pw as f32 - 0.5;
                let fy = y as f32 / ph as f32 - 0.5;
                let dist = (fx * fx + fy * fy).sqrt();
                let m = (1.0 - dist * 2.2).clamp(0.0, 1.0);
                mask[i] = m;
                body[i] = m * 0.9;
                wocan[i] = if fx > 0.0 { 0.8 * m } else { 0.1 * m };
                delta[i * 3] = scale * (0.12 - 0.08 * fx);
                delta[i * 3 + 1] = scale * (-0.06 + 0.09 * fy);
                delta[i * 3 + 2] = scale * (0.04 * (fx + fy));
                mh[i * 3] = m;
                mh[i * 3 + 1] = (m * 0.85).clamp(0.0, 1.0);
                mh[i * 3 + 2] = (m * 0.45).clamp(0.0, 1.0);
                hf[i * 3] = 0.03 * fx;
                hf[i * 3 + 1] = -0.02 * fy;
                hf[i * 3 + 2] = 0.015 * (fx - fy);
            }
        }
        (delta, mask, body, wocan, mh, hf)
    };

    let p1 = mk_patch(1.0);
    let p2 = mk_patch(-0.8);
    let p3 = mk_patch(0.9);
    let p4 = mk_patch(-0.6);
    let p5 = mk_patch(1.1);
    let mut p6_ep = vec![0.0f32; n_patch * 3];
    for i in 0..n_patch {
        let fx = (i % pw as usize) as f32 / pw as f32;
        let fy = (i / pw as usize) as f32 / ph as f32;
        p6_ep[i * 3] = (0.15 + 0.70 * fx).clamp(0.0, 1.0);
        p6_ep[i * 3 + 1] = (0.20 + 0.65 * fy).clamp(0.0, 1.0);
        p6_ep[i * 3 + 2] = (0.80 - 0.55 * fx).clamp(0.0, 1.0);
    }
    let mask_u8: Vec<u8> = p2.1.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    let mask_u8_f32: Vec<f32> = mask_u8.iter().map(|v| f32::from(*v) / 255.0).collect();

    let atlases = [
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &p1.0, mask_f32: Some(&p1.1), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &p2.0, mask_f32: None, mask_u8: Some(&mask_u8),
            body_mask_f32: None, wocan_mask_f32: Some(&p2.3), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &p3.0, mask_f32: Some(&p3.1), mask_u8: None,
            body_mask_f32: Some(&p3.2), wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &p4.0, mask_f32: Some(&p4.1), mask_u8: None,
            body_mask_f32: Some(&p4.2), wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &p5.0, mask_f32: Some(&p5.1), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: Some(&p5.4), high_freq_f32: Some(&p5.5), use_f32_delta: true,
        }).unwrap(),
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &p6_ep, mask_f32: Some(&p1.1), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &p3.0, mask_f32: None, mask_u8: None,
            body_mask_f32: Some(&p3.2), wocan_mask_f32: Some(&p2.3), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
    ];

    let descs = [
        RetouchPatchDesc { do_feather: true, ..RetouchPatchDesc::standard([8, 6, 92, 74], [pw, ph], 82.0) },
        RetouchPatchDesc {
            roi_rect: [20, 12, 118, 86], patch_extent: [pw, ph], mode: RetouchBlendMode::WocanKeep,
            degree: 0.78, wocan_keep: 0.75, sub_params: [0.0; 4], do_feather: true, mask_alpha_div_080: true,
        },
        RetouchPatchDesc {
            roi_rect: [4, 16, 108, 90], patch_extent: [pw, ph], mode: RetouchBlendMode::BodyMask080,
            degree: 0.70, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: true, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [10, 10, 122, 92], patch_extent: [pw, ph], mode: RetouchBlendMode::BodyNeutralGraySat,
            degree: 0.60, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: true, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [16, 8, 112, 88], patch_extent: [pw, ph], mode: RetouchBlendMode::BlemishMultiHead,
            degree: 0.90, wocan_keep: 0.0, sub_params: [0.80, 0.55, 0.70, 0.0], do_feather: false, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [12, 10, 108, 84], patch_extent: [pw, ph], mode: RetouchBlendMode::LerpEndpoint,
            degree: 0.65, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [24, 14, 108, 86], patch_extent: [pw, ph], mode: RetouchBlendMode::Sxb,
            degree: 1.0, wocan_keep: 0.0, sub_params: [0.85, 0.60, 0.70, 0.0], do_feather: false, mask_alpha_div_080: false,
        },
    ];

    let mut cpu_ref = base_rgba.clone();
    let cpu_patches = [
        CpuPatch { desc: descs[0], delta: &p1.0, mask: Some(&p1.1), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[1], delta: &p2.0, mask: Some(&mask_u8_f32), body_mask: None, wocan_mask: Some(&p2.3), multihead: None, high_freq: None },
        CpuPatch { desc: descs[2], delta: &p3.0, mask: Some(&p3.1), body_mask: Some(&p3.2), wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[3], delta: &p4.0, mask: Some(&p4.1), body_mask: Some(&p4.2), wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[4], delta: &p5.0, mask: Some(&p5.1), body_mask: None, wocan_mask: None, multihead: Some(&p5.4), high_freq: Some(&p5.5) },
        CpuPatch { desc: descs[5], delta: &p6_ep, mask: Some(&p1.1), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[6], delta: &p3.0, mask: None, body_mask: Some(&p3.2), wocan_mask: Some(&p2.3), multihead: None, high_freq: None },
    ];
    for cp in &cpu_patches {
        cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, cp);
    }

    let ops: Vec<_> = descs.iter().zip(&atlases).map(|(desc, atlas)| RetouchCompositeOp { desc: *desc, atlas }).collect();

    // Check exact Rgba32Float parity <= 1e-4
    let pass_f32 = RetouchCompositePass::with_format_cached(&ctx.device, wgpu::TextureFormat::Rgba32Float, None).unwrap();
    let ping_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let pong_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    upload_rgba_f32_tex(&ctx, &ping_f32, &base_rgba);
    let mut enc_f32 = ctx.device.create_command_encoder(&Default::default());
    let in_ping = pass_f32.encode_sequence(&ctx.device, &mut enc_f32, &ping_f32, &pong_f32, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
    let gpu_f32 = read_rgba_tex(&ctx, enc_f32, if in_ping { &ping_f32 } else { &pong_f32 });

    let mut max_abs = 0.0f32;
    for (a, b) in gpu_f32.iter().zip(&cpu_ref) {
        max_abs = max_abs.max((a - b).abs());
    }
    assert!(max_abs <= 1e-4, "RetouchCompositePass F32 vs CPU parity exceeded 1e-4: max_abs={max_abs}");

    // Check Rgba16Float production F16 ping-pong parity <= 1 LSB after sRGB quantization
    let pass_f16 = RetouchCompositePass::new(&ctx.device).unwrap();
    let ping_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    let pong_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    upload_rgba_f32_tex(&ctx, &ping_f16, &base_rgba);
    let mut enc_f16 = ctx.device.create_command_encoder(&Default::default());
    let in_ping_16 = pass_f16.encode_sequence(&ctx.device, &mut enc_f16, &ping_f16, &pong_f16, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
    let gpu_f16 = read_rgba_tex(&ctx, enc_f16, if in_ping_16 { &ping_f16 } else { &pong_f16 });
    let max_lsb = gpu_f16.iter().zip(&cpu_ref).map(|(a, b)| srgb_u8(*a).abs_diff(srgb_u8(*b))).max().unwrap();
    assert!(max_lsb <= 1, "RetouchCompositePass F16 sRGB LSB parity failed: max_lsb={max_lsb}");
}

#[test]
fn gpu_retouch_sxb_qsf_hair_strand_and_tiled_parity() {
    let ctx = GpuContext::new().unwrap();
    let (w, h) = (96u32, 80u32);
    let (pw, ph) = (40u32, 40u32);
    let n_canvas = (w * h) as usize;
    let n_patch = (pw * ph) as usize;

    let base_rgba: Vec<f32> = (0..n_canvas)
        .flat_map(|i| {
            let x = (i % w as usize) as f32 / w as f32;
            let y = (i / w as usize) as f32 / h as f32;
            [0.28 + 0.42 * x, 0.24 + 0.36 * y, 0.22 + 0.30 * (1.0 - y), 0.92]
        })
        .collect();

    // 1) TiledFullFrame (LerpEndpoint): Blemish -> NeutralGray (zero mask outside ellipse -> exact identity)
    let mut full_blemish = vec![0.0f32; n_canvas * 3];
    let mut full_ng = vec![0.0f32; n_canvas * 3];
    let mut all_skin = vec![0.0f32; n_canvas];
    let mut face_skin = vec![0.0f32; n_canvas];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = y * w as usize + x;
            let fx = (x as f32 - 48.0) / 30.0;
            let fy = (y as f32 - 40.0) / 26.0;
            let d2 = fx * fx + fy * fy;
            all_skin[i] = if d2 < 1.0 { (1.0 - d2).clamp(0.0, 1.0) } else { 0.0 };
            face_skin[i] = if d2 < 0.7 { (0.85 - d2).clamp(0.0, 1.0) } else { 0.0 };
            full_blemish[i * 3] = (base_rgba[i * 4] + 0.10).clamp(0.0, 1.0);
            full_blemish[i * 3 + 1] = (base_rgba[i * 4 + 1] + 0.06).clamp(0.0, 1.0);
            full_blemish[i * 3 + 2] = (base_rgba[i * 4 + 2] - 0.04).clamp(0.0, 1.0);
            full_ng[i * 3] = (base_rgba[i * 4] + 0.05).clamp(0.0, 1.0);
            full_ng[i * 3 + 1] = (base_rgba[i * 4 + 1] + 0.09).clamp(0.0, 1.0);
            full_ng[i * 3 + 2] = (base_rgba[i * 4 + 2] + 0.03).clamp(0.0, 1.0);
        }
    }

    // 2) Sxb variants: body_mask + wocan_mask, sxb_master=0 + sxb_cd>0, and mask_tex fallback with mask_alpha_div_080=false
    let mut sxb_delta = vec![0.0f32; n_patch * 3];
    let mut sxb_body = vec![0.0f32; n_patch];
    let mut sxb_wocan = vec![0.0f32; n_patch];
    // 3) Qsf (unmasked sparse) & HairStrand (hard-gated binary mask, mask_alpha_div_080=false)
    let mut qsf_delta = vec![0.0f32; n_patch * 3];
    let mut hair_delta = vec![0.0f32; n_patch * 3];
    let mut hair_mask = vec![0.0f32; n_patch];
    for y in 0..ph as usize {
        for x in 0..pw as usize {
            let i = y * pw as usize + x;
            let fx = x as f32 / pw as f32 - 0.5;
            let fy = y as f32 / ph as f32 - 0.5;
            let inside = (fx * fx + fy * fy).sqrt() < 0.42;
            sxb_body[i] = if inside && y > 4 { (0.9 - fx.abs()).clamp(0.0, 1.0) } else { 0.0 };
            sxb_wocan[i] = if inside && y > 8 { 0.75 } else { 0.0 };
            sxb_delta[i * 3] = 0.08 * (0.5 - fy);
            sxb_delta[i * 3 + 1] = 0.06;
            sxb_delta[i * 3 + 2] = 0.03 * fx;

            qsf_delta[i * 3] = if inside { -0.07 } else { 0.0 };
            qsf_delta[i * 3 + 1] = if inside { -0.05 } else { 0.0 };
            qsf_delta[i * 3 + 2] = if inside { 0.09 * fx } else { 0.0 };

            hair_mask[i] = if x >= 6 && x < 34 && y >= 6 && y < 34 { 1.0 } else { 0.0 };
            hair_delta[i * 3] = 0.11 * (0.5 + fx);
            hair_delta[i * 3 + 1] = -0.04;
            hair_delta[i * 3 + 2] = 0.06;
        }
    }

    let atlases = [
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [w, h], delta_f32: &full_blemish, mask_f32: Some(&all_skin), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [w, h], delta_f32: &full_ng, mask_f32: Some(&face_skin), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        // Sxb with body_mask + wocan_mask
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &sxb_delta, mask_f32: None, mask_u8: None,
            body_mask_f32: Some(&sxb_body), wocan_mask_f32: Some(&sxb_wocan), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        // Sxb with mask_tex fallback (body_mask=None) and sxb_master=0, sxb_cd=0.7, sxb_yy=0.6
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &sxb_delta, mask_f32: Some(&sxb_body), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: Some(&sxb_wocan), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        // Qsf sparse unmasked
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &qsf_delta, mask_f32: None, mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
        // HairStrand binary-gated mask with mask_alpha_div_080=false
        RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &hair_delta, mask_f32: Some(&hair_mask), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap(),
    ];

    let descs = [
        RetouchPatchDesc {
            roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
            degree: 0.72, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
            degree: 0.85, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [12, 16, 68, 66], patch_extent: [pw, ph], mode: RetouchBlendMode::Sxb,
            degree: 1.0, wocan_keep: 0.0, sub_params: [0.85, 0.50, 0.70, 0.0], do_feather: false, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [28, 20, 84, 72], patch_extent: [pw, ph], mode: RetouchBlendMode::Sxb,
            degree: 0.70, wocan_keep: 0.0, sub_params: [0.0, 0.70, 0.60, 0.0], do_feather: false, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [8, 8, 56, 56], patch_extent: [pw, ph], mode: RetouchBlendMode::Standard,
            degree: 0.80, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        },
        RetouchPatchDesc {
            roi_rect: [44, 10, 92, 62], patch_extent: [pw, ph], mode: RetouchBlendMode::Standard,
            degree: 0.65, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        },
    ];

    let mut cpu_ref = base_rgba.clone();
    let cpu_patches = [
        CpuPatch { desc: descs[0], delta: &full_blemish, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[1], delta: &full_ng, mask: Some(&face_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[2], delta: &sxb_delta, mask: None, body_mask: Some(&sxb_body), wocan_mask: Some(&sxb_wocan), multihead: None, high_freq: None },
        CpuPatch { desc: descs[3], delta: &sxb_delta, mask: Some(&sxb_body), body_mask: None, wocan_mask: Some(&sxb_wocan), multihead: None, high_freq: None },
        CpuPatch { desc: descs[4], delta: &qsf_delta, mask: None, body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        CpuPatch { desc: descs[5], delta: &hair_delta, mask: Some(&hair_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
    ];
    for cp in &cpu_patches {
        cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, cp);
    }

    let ops: Vec<_> = descs.iter().zip(&atlases).map(|(&desc, atlas)| RetouchCompositeOp { desc, atlas }).collect();

    // F32 parity check (<= 1e-4)
    let pass_f32 = RetouchCompositePass::with_format_cached(&ctx.device, wgpu::TextureFormat::Rgba32Float, None).unwrap();
    let ping_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let pong_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    upload_rgba_f32_tex(&ctx, &ping_f32, &base_rgba);
    let mut enc_f32 = ctx.device.create_command_encoder(&Default::default());
    let in_ping = pass_f32.encode_sequence(&ctx.device, &mut enc_f32, &ping_f32, &pong_f32, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
    let gpu_f32 = read_rgba_tex(&ctx, enc_f32, if in_ping { &ping_f32 } else { &pong_f32 });
    let max_abs = gpu_f32.iter().zip(&cpu_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_abs <= 1e-4, "Sxb/Qsf/HairStrand/Tiled F32 parity exceeded 1e-4: max_abs={max_abs}");

    // Exact zero-mask corner identity check (pixel (0, 0) is outside every mask/ROI)
    assert_eq!(&gpu_f32[0..4], &base_rgba[0..4], "zero-mask corner pixel mutated");

    // F16 parity check (<= 1 LSB)
    let pass_f16 = RetouchCompositePass::new(&ctx.device).unwrap();
    let ping_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    let pong_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    upload_rgba_f32_tex(&ctx, &ping_f16, &base_rgba);
    let mut enc_f16 = ctx.device.create_command_encoder(&Default::default());
    let in_ping_16 = pass_f16.encode_sequence(&ctx.device, &mut enc_f16, &ping_f16, &pong_f16, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
    let gpu_f16 = read_rgba_tex(&ctx, enc_f16, if in_ping_16 { &ping_f16 } else { &pong_f16 });
    let max_lsb = gpu_f16.iter().zip(&cpu_ref).map(|(a, b)| srgb_u8(*a).abs_diff(srgb_u8(*b))).max().unwrap();
    assert!(max_lsb <= 1, "Sxb/Qsf/HairStrand/Tiled F16 LSB parity failed: max_lsb={max_lsb}");
}
