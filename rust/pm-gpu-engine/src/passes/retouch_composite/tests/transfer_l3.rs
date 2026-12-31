use super::*;

#[test]
fn gpu_transfer_l3_matches_cpu_f32_reference() {
    let ctx = GpuContext::new().unwrap();
    let (bw, bh) = (96u32, 96u32);
    let (ow, oh) = (64u32, 64u32);
    let (ox, oy) = (16u32, 14u32);
    let nb = (bw * bh) as usize;
    let no = (ow * oh) as usize;

    let mut l1 = vec![0.0f32; nb * 4];
    let mut l2 = vec![0.0f32; nb * 4];
    let mut l3 = vec![0.0f32; no * 4];
    for y in 0..bh as usize {
        for x in 0..bw as usize {
            let i = (y * bw as usize + x) * 4;
            let r1 = 0.35 + 0.30 * (x as f32 / bw as f32);
            let g1 = 0.25 + 0.25 * (y as f32 / bh as f32);
            let b1 = 0.20 + 0.20 * ((x + y) as f32 / (bw + bh) as f32);
            l1[i] = r1; l1[i + 1] = g1; l1[i + 2] = b1; l1[i + 3] = 1.0;
            // Distinct retouch deltas triggering clean neighborhood ring (l2_diff > 0.025)
            let patch = ((x >= 32 && x < 64 && y >= 32 && y < 64) as i32) as f32;
            l2[i] = (r1 + 0.09 * patch).clamp(0.0, 1.0);
            l2[i + 1] = (g1 + 0.05 * patch).clamp(0.0, 1.0);
            l2[i + 2] = (b1 - 0.02 * patch).clamp(0.0, 1.0);
            l2[i + 3] = 1.0;
        }
    }
    for y in 0..oh as usize {
        for x in 0..ow as usize {
            let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
            let oi = (y * ow as usize + x) * 4;
            // Grade shift + one row near monochromizing guard
            if y == 4 {
                l3[oi] = l1[bi];
                l3[oi + 1] = l1[bi + 1];
                l3[oi + 2] = l1[bi + 2];
            } else if y == 10 {
                let gray = 0.2126 * l1[bi] + 0.7152 * l1[bi + 1] + 0.0722 * l1[bi + 2];
                l3[oi] = gray + 0.005;
                l3[oi + 1] = gray;
                l3[oi + 2] = gray;
            } else {
                l3[oi] = (l1[bi] * 1.15).clamp(0.0, 1.0);
                l3[oi + 1] = (l1[bi + 1] * 1.05).clamp(0.0, 1.0);
                l3[oi + 2] = (l1[bi + 2] * 0.88).clamp(0.0, 1.0);
            }
            l3[oi + 3] = 0.85;
        }
    }

    // Exact CPU reference matching linear-light TransferL3
    const EPS: f32 = 0.004;
    const RING: [(isize, isize); 16] = [
        (-8, 0), (8, 0), (0, -8), (0, 8), (-6, -6), (6, -6), (-6, 6), (6, 6),
        (-16, 0), (16, 0), (0, -16), (0, 16), (-11, -11), (11, -11), (-11, 11), (11, 11),
    ];
    let mut cpu_out = l3.clone();
    for y in 0..oh as usize {
        for x in 0..ow as usize {
            let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
            let oi = (y * ow as usize + x) * 4;
            let (l1r, l1g, l1b) = (l1[bi], l1[bi + 1], l1[bi + 2]);
            let (l2r, l2g, l2b) = (l2[bi], l2[bi + 1], l2[bi + 2]);
            let (l3r, l3g, l3b) = (l3[oi], l3[oi + 1], l3[oi + 2]);
            if (l2r - l1r).abs() < 1e-6 && (l2g - l1g).abs() < 1e-6 && (l2b - l1b).abs() < 1e-6 {
                continue;
            }
            if (l3r - l1r).abs() < 1e-6 && (l3g - l1g).abs() < 1e-6 && (l3b - l1b).abs() < 1e-6 {
                cpu_out[oi] = l2r;
                cpu_out[oi + 1] = l2g;
                cpu_out[oi + 2] = l2b;
                continue;
            }
            let mut mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
            let mut mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
            let mut mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);
            let (s1r, s1g, s1b) = (lin_to_srgb(l1r), lin_to_srgb(l1g), lin_to_srgb(l1b));
            let (s2r, s2g, s2b) = (lin_to_srgb(l2r), lin_to_srgb(l2g), lin_to_srgb(l2b));
            let l2_diff = (s2r - s1r).abs().max((s2g - s1g).abs()).max((s2b - s1b).abs());
            if l2_diff > 0.025 {
                let center_l3_mag = (l3r - l1r).abs().max((l3g - l1g).abs()).max((l3b - l1b).abs());
                let is_double_lift = mr.max(mg).max(mb) > 2.8 && l2_diff > 0.15;
                let mr_sum = (mr + mg + mb).max(EPS);
                let (mr_nr, mr_ng, mr_nb) = (mr / mr_sum, mg / mr_sum, mb / mr_sum);
                let (mut w_sum, mut smr, mut smg, mut smb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &(dx, dy) in &RING {
                    let nx = (x as isize + dx).clamp(0, ow as isize - 1) as usize;
                    let ny = (y as isize + dy).clamp(0, oh as isize - 1) as usize;
                    let nbi = ((oy as usize + ny) * bw as usize + (ox as usize + nx)) * 4;
                    let noi = (ny * ow as usize + nx) * 4;
                    let nb_l3_mag = (l3[noi] - l1[nbi])
                        .abs()
                        .max((l3[noi + 1] - l1[nbi + 1]).abs())
                        .max((l3[noi + 2] - l1[nbi + 2]).abs());
                    if center_l3_mag > 0.015 && nb_l3_mag < 0.004 {
                        continue;
                    }
                    let (ns1r, ns1g, ns1b) = (lin_to_srgb(l1[nbi]), lin_to_srgb(l1[nbi + 1]), lin_to_srgb(l1[nbi + 2]));
                    let (ns2r, ns2g, ns2b) = (lin_to_srgb(l2[nbi]), lin_to_srgb(l2[nbi + 1]), lin_to_srgb(l2[nbi + 2]));
                    let nb_change = (ns2r - ns1r).abs().max((ns2g - ns1g).abs()).max((ns2b - ns1b).abs());
                    let nb_col = ((ns2r - s2r).abs() + (ns2g - s2g).abs() + (ns2b - s2b).abs()) / 3.0;
                    let nb_mr = ((l3[noi] + EPS) / (l1[nbi] + EPS)).min(16.0);
                    let nb_mg = ((l3[noi + 1] + EPS) / (l1[nbi + 1] + EPS)).min(16.0);
                    let nb_mb = ((l3[noi + 2] + EPS) / (l1[nbi + 2] + EPS)).min(16.0);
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
            cpu_out[oi] = or.max(0.0);
            cpu_out[oi + 1] = og.max(0.0);
            cpu_out[oi + 2] = ob.max(0.0);
        }
    }

    let t_pass = TransferL3Pass::with_format_cached(&ctx.device, wgpu::TextureFormat::Rgba32Float, None).unwrap();
    let l1_t = create_rw_tex(&ctx.device, bw, bh, wgpu::TextureFormat::Rgba32Float);
    let l2_t = create_rw_tex(&ctx.device, bw, bh, wgpu::TextureFormat::Rgba32Float);
    let l3_t = create_rw_tex(&ctx.device, ow, oh, wgpu::TextureFormat::Rgba32Float);
    let out_t = create_rw_tex(&ctx.device, ow, oh, wgpu::TextureFormat::Rgba32Float);
    upload_rgba_f32_tex(&ctx, &l1_t, &l1);
    upload_rgba_f32_tex(&ctx, &l2_t, &l2);
    upload_rgba_f32_tex(&ctx, &l3_t, &l3);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    t_pass.encode(&ctx.device, &mut enc, &TransferL3Inputs {
        l1_base: &l1_t, l2_retouched: &l2_t, l3_live: &l3_t,
        l2_offset: [ox, oy], clean_neighborhood: true, color_space: RetouchColorSpace::LinearSrgb,
    }, &out_t).unwrap();
    let gpu_out = read_rgba_tex(&ctx, enc, &out_t);
    let max_abs = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_abs <= 1e-4, "TransferL3Pass F32 vs CPU parity exceeded 1e-4: max_abs={max_abs}");
}

#[test]
fn gpu_transfer_l3_preserves_localized_teeth_white_without_lip_bleed() {
    let ctx = GpuContext::new().unwrap();
    let (w, h) = (48u32, 48u32);
    let n = (w * h) as usize;
    let mut l1 = vec![0.0f32; n * 4];
    let mut l2 = vec![0.0f32; n * 4];
    let mut l3 = vec![0.0f32; n * 4];

    // Narrow 8px-tall tooth strip at y in 20..28, x in 14..34 surrounded by warm lips/oral pixels.
    // TeethBlemish modifies L2 on the tooth strip (l2_diff > 0.025), while S6 teeth_white whitens
    // L3 ONLY on the tooth strip (leaving surrounding lips unmodified or tinted in a different L3 domain).
    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = (y * w as usize + x) * 4;
            let is_tooth = (20..28).contains(&y) && (14..34).contains(&x);
            let is_lip = !is_tooth && (12..36).contains(&y) && (10..38).contains(&x);
            let (sr, sg, sb) = if is_tooth {
                (0.72f32, 0.68, 0.56) // slightly warm tooth
            } else if is_lip {
                (0.70, 0.44, 0.42) // lip surrounding teeth
            } else {
                (0.74, 0.62, 0.54) // skin
            };
            l1[i] = srgb_to_lin(sr);
            l1[i + 1] = srgb_to_lin(sg);
            l1[i + 2] = srgb_to_lin(sb);
            l1[i + 3] = 1.0;

            if is_tooth {
                // L2 TeethBlemish smooths/lifts a dark spot on the tooth (l2_diff ~ 0.08 > 0.025)
                l2[i] = srgb_to_lin(sr + 0.06);
                l2[i + 1] = srgb_to_lin(sg + 0.07);
                l2[i + 2] = srgb_to_lin(sb + 0.08);
                // L3 teeth_white brightens & desaturates teeth strongly
                l3[i] = srgb_to_lin((sr + 0.14).min(1.0));
                l3[i + 1] = srgb_to_lin((sg + 0.16).min(1.0));
                l3[i + 2] = srgb_to_lin((sb + 0.24).min(1.0));
            } else {
                l2[i] = l1[i];
                l2[i + 1] = l1[i + 1];
                l2[i + 2] = l1[i + 2];
                if is_lip && y < 20 {
                    // Upper lip has lipstick L3 tint (different L3 ratio from teeth!)
                    l3[i] = srgb_to_lin((sr + 0.10).min(1.0));
                    l3[i + 1] = srgb_to_lin((sg - 0.12).max(0.0));
                    l3[i + 2] = srgb_to_lin((sb - 0.10).max(0.0));
                } else {
                    // Lower lip / skin unmodified in L3 (nb_l3_mag == 0)
                    l3[i] = l1[i];
                    l3[i + 1] = l1[i + 1];
                    l3[i + 2] = l1[i + 2];
                }
            }
            l2[i + 3] = 1.0;
            l3[i + 3] = 1.0;
        }
    }

    let t_pass = TransferL3Pass::with_format_cached(&ctx.device, wgpu::TextureFormat::Rgba32Float, None).unwrap();
    let l1_t = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let l2_t = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let l3_t = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let out_clean = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let out_raw = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    upload_rgba_f32_tex(&ctx, &l1_t, &l1);
    upload_rgba_f32_tex(&ctx, &l2_t, &l2);
    upload_rgba_f32_tex(&ctx, &l3_t, &l3);

    let mut enc = ctx.device.create_command_encoder(&Default::default());
    t_pass.encode(&ctx.device, &mut enc, &TransferL3Inputs {
        l1_base: &l1_t, l2_retouched: &l2_t, l3_live: &l3_t,
        l2_offset: [0, 0], clean_neighborhood: true, color_space: RetouchColorSpace::LinearSrgb,
    }, &out_clean).unwrap();
    let gpu_clean = read_rgba_tex(&ctx, enc, &out_clean);

    let mut enc = ctx.device.create_command_encoder(&Default::default());
    t_pass.encode(&ctx.device, &mut enc, &TransferL3Inputs {
        l1_base: &l1_t, l2_retouched: &l2_t, l3_live: &l3_t,
        l2_offset: [0, 0], clean_neighborhood: false, color_space: RetouchColorSpace::LinearSrgb,
    }, &out_raw).unwrap();
    let gpu_raw = read_rgba_tex(&ctx, enc, &out_raw);

    // Center of tooth strip must retain whitening cleanly without erasure or red lip-tint bleed.
    let center = (24 * w as usize + 24) * 4;
    let out_b = lin_to_srgb(gpu_clean[center + 2]);
    let raw_b = lin_to_srgb(gpu_raw[center + 2]);
    let l2_b = lin_to_srgb(l2[center + 2]);
    assert!(
        (out_b - raw_b).abs() < 0.02 && out_b > l2_b + 0.15,
        "teeth_white was erased or lip-tinted on clean_neighborhood: out_b={out_b} raw_b={raw_b} l2_b={l2_b}"
    );
    let out_r = lin_to_srgb(gpu_clean[center]);
    let raw_r = lin_to_srgb(gpu_raw[center]);
    assert!(
        (out_r - raw_r).abs() < 0.02,
        "lip red tint bled onto tooth pixel: out_r={out_r} raw_r={raw_r}"
    );
}
