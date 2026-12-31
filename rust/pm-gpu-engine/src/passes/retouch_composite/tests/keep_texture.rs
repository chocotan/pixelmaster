use super::atlas::upload_scalar_mask;
use super::*;

fn cpu_apply_keep_texture(
    post_rgba: &mut [f32],
    pre_rgba: Option<&[f32]>,
    face_mask: Option<&[f32]>,
    w: usize,
    h: usize,
    ng_degree: f32,
    keep_texture: f32,
) {
    let Some((gain, is_soften)) = keep_texture_gain_and_soften(ng_degree, keep_texture) else {
        return;
    };
    if w < 3 || h < 3 {
        return;
    }
    let n = w * h;
    let src_buf: Vec<f32> = if !is_soften {
        pre_rgba.unwrap_or(post_rgba).to_vec()
    } else {
        post_rgba.to_vec()
    };
    let mut tmp = vec![0.0f32; n * 4];
    let mut low = vec![0.0f32; n * 4];
    let r = 2usize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let inv_cnt = 1.0 / (x1 - x0 + 1) as f32;
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for nx in x0..=x1 {
                let p = (row + nx) * 4;
                sr += src_buf[p];
                sg += src_buf[p + 1];
                sb += src_buf[p + 2];
            }
            let d = (row + x) * 4;
            tmp[d] = sr * inv_cnt;
            tmp[d + 1] = sg * inv_cnt;
            tmp[d + 2] = sb * inv_cnt;
        }
    }
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        let inv_cnt = 1.0 / (y1 - y0 + 1) as f32;
        for x in 0..w {
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for ny in y0..=y1 {
                let p = (ny * w + x) * 4;
                sr += tmp[p];
                sg += tmp[p + 1];
                sb += tmp[p + 2];
            }
            let d = (y * w + x) * 4;
            low[d] = sr * inv_cnt;
            low[d + 1] = sg * inv_cnt;
            low[d + 2] = sb * inv_cnt;
        }
    }
    for i in 0..n {
        let m = face_mask.map_or(1.0, |ms| ms[i]);
        if m <= 1e-4 {
            continue;
        }
        let w_px = (gain * m).clamp(0.0, 0.85);
        let p = i * 4;
        if !is_soften {
            for c in 0..3 {
                let hf = (src_buf[p + c] - low[p + c]).clamp(-0.12, 0.12);
                post_rgba[p + c] = (post_rgba[p + c] + hf * w_px).clamp(0.0, 1.0);
            }
        } else {
            for c in 0..3 {
                post_rgba[p + c] =
                    (post_rgba[p + c] + (low[p + c] - post_rgba[p + c]) * w_px).clamp(0.0, 1.0);
            }
        }
    }
}

#[test]
fn gpu_keep_texture_matches_cpu_reference_f32_and_f16() {
    let engine = WgpuRenderEngine::new().unwrap();
    let (w, h) = (64u32, 48u32);
    let n = (w * h) as usize;

    // Deterministic micro-textured portrait canvas (borders included to verify 5x5 edge normalization)
    let mut base_rgba8 = vec![0u8; n * 4];
    let mut base_f32 = vec![0.0f32; n * 4];
    let mut blemish_ep = vec![0.0f32; n * 3];
    let mut ng_ep = vec![0.0f32; n * 3];
    let mut skin_unify_ep = vec![0.0f32; n * 3];
    let mut face_mask = vec![0.0f32; n];
    let mut all_skin = vec![0.0f32; n];

    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = y * w as usize + x;
            // High-frequency pore checkerboard + smooth skin gradient
            let pore = if ((x + y) % 2) == 0 { 0.045 } else { -0.045 };
            let r = (0.52 + 0.14 * (x as f32 / w as f32) + pore).clamp(0.0, 1.0);
            let g = (0.42 + 0.10 * (y as f32 / h as f32) + pore * 0.8).clamp(0.0, 1.0);
            let b = (0.36 + 0.08 * (1.0 - x as f32 / w as f32) + pore * 0.6).clamp(0.0, 1.0);
            base_rgba8[i * 4] = srgb_u8(r);
            base_rgba8[i * 4 + 1] = srgb_u8(g);
            base_rgba8[i * 4 + 2] = srgb_u8(b);
            base_rgba8[i * 4 + 3] = 240;

            for c in 0..3 {
                base_f32[i * 4 + c] = f32::from(base_rgba8[i * 4 + c]) / 255.0;
            }
            base_f32[i * 4 + 3] = f32::from(base_rgba8[i * 4 + 3]) / 255.0;

            // Blemish alters skin slightly; NeutralGray smooths pores strongly; FaceSkinUnify shifts tone
            blemish_ep[i * 3] = (base_f32[i * 4] - 0.02).clamp(0.0, 1.0);
            blemish_ep[i * 3 + 1] = (base_f32[i * 4 + 1] + 0.015).clamp(0.0, 1.0);
            blemish_ep[i * 3 + 2] = (base_f32[i * 4 + 2] + 0.01).clamp(0.0, 1.0);

            ng_ep[i * 3] = 0.56;
            ng_ep[i * 3 + 1] = 0.45;
            ng_ep[i * 3 + 2] = 0.39;

            skin_unify_ep[i * 3] = (ng_ep[i * 3] + 0.04).clamp(0.0, 1.0);
            skin_unify_ep[i * 3 + 1] = (ng_ep[i * 3 + 1] + 0.02).clamp(0.0, 1.0);
            skin_unify_ep[i * 3 + 2] = (ng_ep[i * 3 + 2] - 0.03).clamp(0.0, 1.0);

            // Include borders (x=0, y=0) inside mask as well as a zero-mask quadrant (x >= 48 && y >= 32)
            if x >= 48 && y >= 32 {
                face_mask[i] = 0.0;
                all_skin[i] = 0.0;
            } else if x < 16 {
                face_mask[i] = 0.45;
                all_skin[i] = 0.65;
            } else {
                face_mask[i] = 1.0;
                all_skin[i] = 1.0;
            }
        }
    }

    let blemish_desc = RetouchPatchDesc {
        roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
        degree: 0.70, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
    };
    let ng_desc = RetouchPatchDesc {
        roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
        degree: 0.85, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
    };
    let unify_desc = RetouchPatchDesc {
        roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
        degree: 0.50, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
    };

    let ctx = &engine.context;
    let blemish_atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
        extent: [w, h], delta_f32: &blemish_ep, mask_f32: Some(&all_skin), mask_u8: None,
        body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
    }).unwrap();
    let ng_atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
        extent: [w, h], delta_f32: &ng_ep, mask_f32: Some(&face_mask), mask_u8: None,
        body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
    }).unwrap();
    let unify_atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
        extent: [w, h], delta_f32: &skin_unify_ep, mask_f32: Some(&face_mask), mask_u8: None,
        body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
    }).unwrap();

    let ops_f32 = [
        RetouchCompositeOp { desc: blemish_desc, atlas: &blemish_atlas },
        RetouchCompositeOp { desc: ng_desc, atlas: &ng_atlas },
        RetouchCompositeOp { desc: unify_desc, atlas: &unify_atlas },
    ];
    let ops_ng_first = [
        RetouchCompositeOp { desc: ng_desc, atlas: &ng_atlas },
        RetouchCompositeOp { desc: unify_desc, atlas: &unify_atlas },
    ];

    // 1) Direct RetouchKeepTexturePass parity: Rgba32Float <= 1e-4 and Rgba16Float <= 1e-3
    for &(kt_val, ng_deg) in &[(0.0f32, 0.85f32), (0.5, 0.85), (1.0, 0.85), (1.0, 0.0)] {
        let mut cpu_direct = ng_ep
            .chunks_exact(3)
            .enumerate()
            .flat_map(|(i, px)| [px[0], px[1], px[2], base_f32[i * 4 + 3]])
            .collect::<Vec<f32>>();
        let pre_direct = base_f32.clone();
        cpu_apply_keep_texture(
            &mut cpu_direct,
            Some(&pre_direct),
            Some(&face_mask),
            w as usize,
            h as usize,
            ng_deg,
            kt_val,
        );
        let mask_tex = upload_scalar_mask(
            &ctx.device,
            &ctx.queue,
            "KeepTextureTest::mask",
            [w, h],
            Some(&face_mask),
            None,
        )
        .unwrap();
        for (fmt, tol) in [
            (wgpu::TextureFormat::Rgba32Float, 1e-4f32),
            (wgpu::TextureFormat::Rgba16Float, 1e-3f32),
        ] {
            let pass = RetouchKeepTexturePass::with_format_cached(&ctx.device, fmt, None).unwrap();
            let post_t = create_rw_tex(&ctx.device, w, h, fmt);
            let pre_t = create_rw_tex(&ctx.device, w, h, fmt);
            let out_t = create_rw_tex(&ctx.device, w, h, fmt);
            let post_init: Vec<f32> = ng_ep
                .chunks_exact(3)
                .enumerate()
                .flat_map(|(i, px)| [px[0], px[1], px[2], base_f32[i * 4 + 3]])
                .collect();
            upload_rgba_f32_tex(ctx, &post_t, &post_init);
            upload_rgba_f32_tex(ctx, &pre_t, &pre_direct);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            pass.encode(
                &ctx.device,
                &mut enc,
                &RetouchKeepTextureInputs {
                    post_ng: &post_t,
                    pre_ng: Some(&pre_t),
                    face_mask: Some(&mask_tex),
                    mask_roi_rect: None,
                    ng_degree: ng_deg,
                    keep_texture: kt_val,
                    color_space: RetouchColorSpace::CanonicalSrgb,
                },
                &out_t,
            )
            .unwrap();
            let gpu_out = read_rgba_tex(ctx, enc, &out_t);
            let max_abs = gpu_out
                .iter()
                .zip(&cpu_direct)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= tol,
                "Direct RetouchKeepTexturePass parity failed (fmt={fmt:?}, kt={kt_val}, ng_deg={ng_deg}): max_abs={max_abs} > {tol}"
            );
        }
    }

    // 2) Multi-stage sequence: kt = 0.0 (soften), kt = 0.5 (neutral), kt = 1.0 (restore)
    // on Rgba32Float (<= 1e-4) and Rgba16Float (<= 1 LSB sRGB)
    for &kt_val in &[0.0f32, 0.5, 1.0] {
        for &(after_idx, use_ng_first) in &[(1usize, false), (0usize, true)] {
            let seq_ops = if use_ng_first { &ops_ng_first[..] } else { &ops_f32[..] };
            let mut cpu_ref = base_f32.clone();
            if use_ng_first {
                let pre_ng = cpu_ref.clone();
                cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                    desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                });
                cpu_apply_keep_texture(&mut cpu_ref, Some(&pre_ng), Some(&face_mask), w as usize, h as usize, ng_desc.degree, kt_val);
                cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                    desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                });
            } else {
                cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                    desc: blemish_desc, delta: &blemish_ep, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                });
                let pre_ng = cpu_ref.clone();
                cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                    desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                });
                cpu_apply_keep_texture(&mut cpu_ref, Some(&pre_ng), Some(&face_mask), w as usize, h as usize, ng_desc.degree, kt_val);
                cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                    desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                });
            }

            let kt_stage = RetouchKeepTextureStage {
                after_op_index: after_idx,
                ng_degree: ng_desc.degree,
                keep_texture: kt_val,
                face_mask: None,
            };
            let gpu_f32 = engine.composite_retouch_patches_f32_with_keep_texture(
                w, h, &base_f32, RetouchColorSpace::CanonicalSrgb, seq_ops, Some(&kt_stage), true,
            ).unwrap();
            let max_abs_f32 = gpu_f32.iter().zip(&cpu_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_abs_f32 <= 1e-4,
                "KeepTexture F32 parity failed (kt={kt_val}, ng_first={use_ng_first}): max_abs={max_abs_f32}"
            );
            // Zero-mask quadrant check
            let z_idx = (36 * w as usize + 52) * 4;
            assert_eq!(&gpu_f32[z_idx..z_idx + 4], &base_f32[z_idx..z_idx + 4]);

            let gpu_f16 = engine.composite_retouch_patches_f32_with_keep_texture(
                w, h, &base_f32, RetouchColorSpace::CanonicalSrgb, seq_ops, Some(&kt_stage), false,
            ).unwrap();
            let max_lsb_f16 = gpu_f16
                .iter()
                .zip(&cpu_ref)
                .map(|(a, b)| srgb_u8(*a).abs_diff(srgb_u8(*b)))
                .max()
                .unwrap();
            assert!(
                max_lsb_f16 <= 1,
                "KeepTexture F16 sRGB LSB parity failed (kt={kt_val}, ng_first={use_ng_first}): max_lsb={max_lsb_f16}"
            );
        }
    }

    // 3) Full RGBA8 sequence (`composite_retouch_sequence_rgba8_with_keep_texture`) in Crop & L3 modes
    let mut cpu_l2 = base_f32.clone();
    cpu_apply_patch(w as usize, h as usize, &mut cpu_l2, &CpuPatch {
        desc: blemish_desc, delta: &blemish_ep, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });
    let pre_ng = cpu_l2.clone();
    cpu_apply_patch(w as usize, h as usize, &mut cpu_l2, &CpuPatch {
        desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });
    cpu_apply_keep_texture(&mut cpu_l2, Some(&pre_ng), Some(&face_mask), w as usize, h as usize, ng_desc.degree, 1.0);
    cpu_apply_patch(w as usize, h as usize, &mut cpu_l2, &CpuPatch {
        desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });

    let gpu_ops = [
        GpuRetouchOp {
            atlas_key: 7001,
            desc: blemish_desc,
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [w, h], delta_f32: &blemish_ep, mask_f32: Some(&all_skin), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }),
        },
        GpuRetouchOp {
            atlas_key: 7002,
            desc: ng_desc,
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [w, h], delta_f32: &ng_ep, mask_f32: Some(&face_mask), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }),
        },
        GpuRetouchOp {
            atlas_key: 7003,
            desc: unify_desc,
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [w, h], delta_f32: &skin_unify_ep, mask_f32: Some(&face_mask), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }),
        },
    ];

    let gpu_crop = engine.composite_retouch_sequence_rgba8_with_keep_texture(
        [w, h],
        &base_rgba8,
        &gpu_ops,
        RetouchColorSpace::CanonicalSrgb,
        None,
        [0, 0, w, h],
        Some(&GpuRetouchKeepTexture {
            after_op_index: 1,
            ng_degree: ng_desc.degree,
            keep_texture: 1.0,
            face_mask_f32: None,
        }),
    ).unwrap();
    let max_crop_lsb = gpu_crop
        .chunks_exact(4)
        .zip(cpu_l2.chunks_exact(4))
        .map(|(g, c)| g[0].abs_diff(srgb_u8(c[0])).max(g[1].abs_diff(srgb_u8(c[1]))).max(g[2].abs_diff(srgb_u8(c[2]))))
        .max()
        .unwrap();
    assert!(max_crop_lsb <= 1, "sequence_rgba8_with_keep_texture Crop LSB diff exceeded 1: {max_crop_lsb}");

    // L3 mode with cached atlases (host_slices: None) + explicit kt=0.0 soften
    let mut l3_rgba8 = base_rgba8.clone();
    for px in l3_rgba8.chunks_exact_mut(4) {
        px[0] = px[0].saturating_add(12);
        px[1] = px[1].saturating_add(4);
        px[2] = px[2].saturating_sub(8);
    }
    let mut cpu_l2_soft = base_f32.clone();
    cpu_apply_patch(w as usize, h as usize, &mut cpu_l2_soft, &CpuPatch {
        desc: blemish_desc, delta: &blemish_ep, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });
    cpu_apply_patch(w as usize, h as usize, &mut cpu_l2_soft, &CpuPatch {
        desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });
    cpu_apply_keep_texture(&mut cpu_l2_soft, None, Some(&face_mask), w as usize, h as usize, ng_desc.degree, 0.0);
    cpu_apply_patch(w as usize, h as usize, &mut cpu_l2_soft, &CpuPatch {
        desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });
    let cpu_l3_ref = cpu_transfer_l3_rgba8_ref(&base_rgba8, w as usize, &cpu_l2_soft, &l3_rgba8, w as usize, h as usize, 0, 0, true);
    let ops_cached: Vec<GpuRetouchOp<'_>> = gpu_ops
        .iter()
        .map(|o| GpuRetouchOp { atlas_key: o.atlas_key, desc: o.desc, host_slices: None })
        .collect();
    let gpu_l3 = engine.composite_retouch_sequence_rgba8_with_keep_texture(
        [w, h],
        &base_rgba8,
        &ops_cached,
        RetouchColorSpace::CanonicalSrgb,
        Some((&l3_rgba8, [w, h], [0, 0], true)),
        [0, 0, w, h],
        Some(&GpuRetouchKeepTexture {
            after_op_index: 1,
            ng_degree: ng_desc.degree,
            keep_texture: 0.0,
            face_mask_f32: Some(&face_mask),
        }),
    ).unwrap();
    let max_l3_lsb = gpu_l3
        .chunks_exact(4)
        .zip(cpu_l3_ref.chunks_exact(4))
        .map(|(g, c)| g[0].abs_diff(c[0]).max(g[1].abs_diff(c[1])).max(g[2].abs_diff(c[2])))
        .max()
        .unwrap();
    assert!(max_l3_lsb <= 1, "sequence_rgba8_with_keep_texture L3 soften LSB diff exceeded 1: {max_l3_lsb}");

    // 4) LinearSrgb KeepTexture pass parity check & CorePipeline keep_texture integration check
    let lin_base: Vec<f32> = base_f32.chunks_exact(4).flat_map(|px| [srgb_to_lin(px[0]), srgb_to_lin(px[1]), srgb_to_lin(px[2]), px[3]]).collect();
    let gpu_lin = engine.composite_retouch_patches_f32_with_keep_texture(
        w, h, &lin_base, RetouchColorSpace::LinearSrgb, &ops_ng_first,
        Some(&RetouchKeepTextureStage { after_op_index: 0, ng_degree: ng_desc.degree, keep_texture: 1.0, face_mask: None }),
        true,
    ).unwrap();
    let mut cpu_lin_ref = base_f32.clone();
    let pre_ng_lin = cpu_lin_ref.clone();
    cpu_apply_patch(w as usize, h as usize, &mut cpu_lin_ref, &CpuPatch {
        desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });
    cpu_apply_keep_texture(&mut cpu_lin_ref, Some(&pre_ng_lin), Some(&face_mask), w as usize, h as usize, ng_desc.degree, 1.0);
    cpu_apply_patch(w as usize, h as usize, &mut cpu_lin_ref, &CpuPatch {
        desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
    });
    let max_lin_abs = gpu_lin.chunks_exact(4).zip(cpu_lin_ref.chunks_exact(4))
        .map(|(g, c)| (lin_to_srgb(g[0]) - c[0]).abs().max((lin_to_srgb(g[1]) - c[1]).abs()).max((lin_to_srgb(g[2]) - c[2]).abs()))
        .fold(0.0f32, f32::max);
    assert!(max_lin_abs <= 1e-4, "LinearSrgb KeepTexture parity exceeded 1e-4: {max_lin_abs}");

    {
        use crate::uniforms::{
            color::ColorParams, denoise::DenoiseParams, geometry::GeometryParams, tone::ToneParams,
        };
        let f16_src: Vec<u8> = base_f32
            .chunks_exact(4)
            .flat_map(|px| [srgb_to_lin(px[0]), srgb_to_lin(px[1]), srgb_to_lin(px[2]), px[3]])
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect();
        engine.load_source(w, h, &f16_src, SourceEncoding::LinearSrgb).unwrap();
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
        let retouch = RetouchPipelineStage {
            ops: &ops_f32,
            color_space: RetouchColorSpace::LinearSrgb,
            l3_transfer: None,
            revision_fingerprint: 99,
        };
        let neutral_frame = engine.render_adjusted_roi_rgba_with_retouch_and_keep_texture(
            &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None,
            Some(&retouch),
            Some(&RetouchKeepTextureStage { after_op_index: 1, ng_degree: ng_desc.degree, keep_texture: 0.5, face_mask: None }),
        ).unwrap();
        let restored_frame = engine.render_adjusted_roi_rgba_with_retouch_and_keep_texture(
            &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None,
            Some(&retouch),
            Some(&RetouchKeepTextureStage { after_op_index: 1, ng_degree: ng_desc.degree, keep_texture: 1.0, face_mask: None }),
        ).unwrap();
        // Inside textured face_skin region (24,24), keep_texture=1.0 differs from neutral 0.5;
        // inside zero-mask region (56,40), pixels remain identical!
        let in_idx = (24 * w as usize + 24) * 4;
        let z_idx = (40 * w as usize + 56) * 4;
        assert_eq!(&neutral_frame.rgba[z_idx..z_idx + 4], &restored_frame.rgba[z_idx..z_idx + 4]);
        let pore_delta = neutral_frame.rgba[in_idx].abs_diff(restored_frame.rgba[in_idx]);
        assert!(pore_delta >= 3, "CorePipeline keep_texture=1.0 should restore pore contrast inside face_mask, delta={pore_delta}");
    }

    let _ = ctx;
}
