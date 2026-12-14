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
                let (mut w_sum, mut smr, mut smg, mut smb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &(dx, dy) in &RING {
                    let nx = (x as isize + dx).clamp(0, ow as isize - 1) as usize;
                    let ny = (y as isize + dy).clamp(0, oh as isize - 1) as usize;
                    let nbi = ((oy as usize + ny) * bw as usize + (ox as usize + nx)) * 4;
                    let noi = (ny * ow as usize + nx) * 4;
                    let (ns1r, ns1g, ns1b) = (lin_to_srgb(l1[nbi]), lin_to_srgb(l1[nbi + 1]), lin_to_srgb(l1[nbi + 2]));
                    let (ns2r, ns2g, ns2b) = (lin_to_srgb(l2[nbi]), lin_to_srgb(l2[nbi + 1]), lin_to_srgb(l2[nbi + 2]));
                    let nb_change = (ns2r - ns1r).abs().max((ns2g - ns1g).abs()).max((ns2b - ns1b).abs());
                    let nb_col = ((ns2r - s2r).abs() + (ns2g - s2g).abs() + (ns2b - s2b).abs()) / 3.0;
                    let w = (-nb_change * 32.0 - nb_col * 12.0).exp();
                    if w > 1e-3 {
                        smr += w * ((l3[noi] + EPS) / (l1[nbi] + EPS)).min(16.0);
                        smg += w * ((l3[noi + 1] + EPS) / (l1[nbi + 1] + EPS)).min(16.0);
                        smb += w * ((l3[noi + 2] + EPS) / (l1[nbi + 2] + EPS)).min(16.0);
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
