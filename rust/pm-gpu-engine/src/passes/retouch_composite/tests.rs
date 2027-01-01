mod composite;
mod keep_texture;
mod sequence;
mod transfer_l3;

use super::*;
use crate::{
    uniforms::{color::ColorSidecars, portrait::PortraitParams, RenderParams},
    GpuContext, SourceEncoding, WgpuRenderEngine,
};
use half::f16;

fn create_rw_tex(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("RetouchCompositeTest tex"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}

fn upload_rgba_f32_tex(ctx: &GpuContext, t: &wgpu::Texture, data: &[f32]) {
    let is_f32 = t.format() == wgpu::TextureFormat::Rgba32Float;
    let bpp = if is_f32 { 16u32 } else { 8u32 };
    let bytes: Vec<u8> = if is_f32 {
        bytemuck::cast_slice(data).to_vec()
    } else {
        data.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect()
    };
    ctx.queue.write_texture(
        t.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(t.width() * bpp), rows_per_image: Some(t.height()) },
        t.size(),
    );
}

fn read_rgba_tex(ctx: &GpuContext, mut enc: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<f32> {
    let (w, h) = (t.width(), t.height());
    let is_f32 = t.format() == wgpu::TextureFormat::Rgba32Float;
    let bpp = if is_f32 { 16u32 } else { 8u32 };
    let pitch = (w * bpp).div_ceil(256) * 256;
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(pitch) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &b,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: Some(h) },
        },
        t.size(),
    );
    ctx.queue.submit(Some(enc.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    b.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let map = b.slice(..).get_mapped_range();
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for row in map.chunks_exact(pitch as usize) {
        let valid = &row[..(w * bpp) as usize];
        if is_f32 {
            for c in valid.chunks_exact(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
        } else {
            for c in valid.chunks_exact(2) {
                out.push(f16::from_le_bytes(c.try_into().unwrap()).to_f32());
            }
        }
    }
    drop(map);
    b.unmap();
    ctx.check().unwrap();
    out
}

fn srgb_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

fn srgb_to_lin(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn lin_to_srgb(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

struct CpuPatch<'a> {
    desc: RetouchPatchDesc,
    delta: &'a [f32],
    mask: Option<&'a [f32]>,
    body_mask: Option<&'a [f32]>,
    wocan_mask: Option<&'a [f32]>,
    multihead: Option<&'a [f32]>,
    high_freq: Option<&'a [f32]>,
}

fn cpu_apply_patch(w: usize, h: usize, rgba: &mut [f32], p: &CpuPatch<'_>) {
    let [rl, rt, rr, rb] = p.desc.roi_rect;
    let [pw, ph] = [p.desc.patch_extent[0] as usize, p.desc.patch_extent[1] as usize];
    let full_rw = (rr - rl) as f64;
    let full_rh = (rb - rt) as f64;
    let bw = ((rr - rl) as f32 * 0.12).max(2.0);
    let bh = ((rb - rt) as f32 * 0.12).max(2.0);
    let cl = rl.max(0) as usize;
    let ct = rt.max(0) as usize;
    let cr = rr.min(w as i32) as usize;
    let cb = rb.min(h as i32) as usize;

    for y in ct..cb {
        let full_ly = (y as i32 - rt) as f64;
        let fy = ((full_ly + 0.5) * ph as f64 / full_rh - 0.5).clamp(0.0, (ph - 1) as f64);
        let iy0 = fy.floor() as usize;
        let iy1 = (iy0 + 1).min(ph - 1);
        let ty = (fy - iy0 as f64) as f32;
        let ity = 1.0 - ty;
        let wy = if p.desc.do_feather {
            let dy = (full_ly as f32 + 0.5).min((full_rh as f32 - full_ly as f32) - 0.5);
            let t = (dy / bh).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        } else {
            1.0
        };

        for x in cl..cr {
            let full_lx = (x as i32 - rl) as f64;
            let fx = ((full_lx + 0.5) * pw as f64 / full_rw - 0.5).clamp(0.0, (pw - 1) as f64);
            let ix0 = fx.floor() as usize;
            let ix1 = (ix0 + 1).min(pw - 1);
            let tx = (fx - ix0 as f64) as f32;
            let itx = 1.0 - tx;

            let sample1 = |buf: &[f32]| -> f32 {
                let a = buf[iy0 * pw + ix0];
                let b = buf[iy0 * pw + ix1];
                let c = buf[iy1 * pw + ix0];
                let d = buf[iy1 * pw + ix1];
                (a * itx + b * tx) * ity + (c * itx + d * tx) * ty
            };
            let sample3 = |buf: &[f32]| -> [f32; 3] {
                std::array::from_fn(|ch| {
                    let a = buf[(iy0 * pw + ix0) * 3 + ch];
                    let b = buf[(iy0 * pw + ix1) * 3 + ch];
                    let c = buf[(iy1 * pw + ix0) * 3 + ch];
                    let d = buf[(iy1 * pw + ix1) * 3 + ch];
                    (a * itx + b * tx) * ity + (c * itx + d * tx) * ty
                })
            };

            let mask_val = if let Some(m) = p.mask {
                let a = m[iy0 * pw + ix0];
                let b = m[iy0 * pw + ix1];
                let c = m[iy1 * pw + ix0];
                let d = m[iy1 * pw + ix1];
                if a <= 0.0 && b <= 0.0 && c <= 0.0 && d <= 0.0 {
                    continue;
                }
                let mv = (a * itx + b * tx) * ity + (c * itx + d * tx) * ty;
                if mv <= 0.0 {
                    continue;
                }
                mv
            } else {
                1.0
            };

            let feather = if p.desc.do_feather {
                let dx = (full_lx as f32 + 0.5).min((full_rw as f32 - full_lx as f32) - 0.5);
                let t = (dx / bw).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t) * wy
            } else {
                1.0
            };

            let base_alpha = if matches!(
                p.desc.mode,
                RetouchBlendMode::QhqProtect
                    | RetouchBlendMode::MaskSupportOnly
                    | RetouchBlendMode::FlwLeftRight
            ) {
                feather
            } else if p.mask.is_some() && p.desc.mask_alpha_div_080 {
                (mask_val / 0.80).clamp(0.0, 1.0) * feather
            } else {
                mask_val * feather
            };
            let d_raw = sample3(p.delta);
            let idx = (y * w + x) * 4;
            let deg = p.desc.degree;

            match p.desc.mode {
                RetouchBlendMode::BlemishMultiHead => {
                    if let Some(mh) = p.multihead {
                        let mm = sample3(mh).map(|v| v.clamp(0.0, 1.0));
                        let (a_val, f_val, t_val) = (
                            p.desc.sub_params[0].clamp(0.0, 1.0),
                            p.desc.sub_params[1].clamp(0.0, 1.0),
                            p.desc.sub_params[2].clamp(0.0, 1.0),
                        );
                        let confidence = |m: f32| {
                            let t = ((m - 0.12) / 0.14).clamp(0.0, 1.0);
                            m * t * t * (3.0 - 2.0 * t)
                        };
                        let total = confidence(mm[0].max(mm[1]).max(mm[2]));
                        let spot = confidence(mm[2]);
                        let mt = ((mask_val - 0.04) / (0.45 - 0.04)).clamp(0.0, 1.0);
                        let mask_gate = mt * mt * (3.0 - 2.0 * mt);
                        let eff_p = ((total - spot) * a_val + spot * f_val) * mask_gate;
                        let alpha = (deg * eff_p).clamp(0.0, 1.0) * feather;
                        if alpha > 1e-4 {
                            let hf = p.high_freq.filter(|_| t_val > 0.0).map(sample3).unwrap_or([0.0; 3]);
                            for c in 0..3 {
                                rgba[idx + c] = (rgba[idx + c] + d_raw[c] * alpha + hf[c] * (0.45 * t_val * alpha)).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
                RetouchBlendMode::BodyMask080 => {
                    let bm = p.body_mask.map(&sample1).unwrap_or(mask_val) * feather;
                    let ratio = (bm / 0.80).clamp(0.0, 1.0) * deg;
                    if ratio > 1e-4 {
                        for c in 0..3 {
                            rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * feather) * ratio).clamp(0.0, 1.0);
                        }
                    }
                }
                RetouchBlendMode::BodyNeutralGraySat => {
                    let bm = p.body_mask.map(&sample1).unwrap_or(mask_val) * feather;
                    if bm > 1e-6 && deg > 0.0 {
                        let ratio = deg.clamp(0.0, 1.0);
                        for c in 0..3 {
                            rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * feather) * ratio).clamp(0.0, 1.0);
                        }
                    }
                }
                RetouchBlendMode::WocanKeep | RetouchBlendMode::MaskSupportOnly => {
                    let wk = p.desc.wocan_keep.clamp(0.0, 1.0);
                    let wm = p.wocan_mask.map(&sample1).map(|v| v.clamp(0.0, 1.0)).unwrap_or(0.0);
                    let eff = deg * (1.0 - wk * wm).clamp(0.0, 1.0);
                    if eff > 0.0 && d_raw != [0.0; 3] {
                        for c in 0..3 {
                            rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * base_alpha) * eff).clamp(0.0, 1.0);
                        }
                    }
                }
                RetouchBlendMode::Sxb => {
                    if deg > 0.0 {
                        let has_body = p.body_mask.is_some();
                        let has_mask = p.mask.is_some();
                        let gate = if let Some(bm) = p.body_mask {
                            sample1(bm).clamp(0.0, 1.0)
                        } else if has_mask {
                            base_alpha.clamp(0.0, 1.0)
                        } else {
                            feather
                        };
                        if gate > 1e-4 {
                            let sxb_master = p.desc.sub_params[0].clamp(0.0, 1.0);
                            let rem = sxb_master * p.desc.sub_params[1].clamp(0.0, 1.0);
                            let sxb_yy = sxb_master * p.desc.sub_params[2].clamp(0.0, 1.0);
                            let mut rgb = [rgba[idx], rgba[idx + 1], rgba[idx + 2]];
                            if rem > 0.0 && d_raw != [0.0; 3] {
                                let rg = if has_body {
                                    rem * gate * base_alpha
                                } else {
                                    rem * gate
                                };
                                for c in 0..3 {
                                    rgb[c] = (rgb[c] + d_raw[c] * rg).clamp(0.0, 1.0);
                                }
                            }
                            if sxb_yy > 0.0 {
                                if let Some(jm) = p.wocan_mask {
                                    let jv = sample1(jm).clamp(0.0, 1.0);
                                    let yy_mask = if has_body && has_mask {
                                        gate * base_alpha.clamp(0.0, 1.0)
                                    } else {
                                        gate
                                    };
                                    let sw = (sxb_yy * jv * yy_mask).clamp(0.0, 1.0);
                                    if sw > 1e-4 {
                                        let lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
                                        let ht = ((lum - 0.04) / 0.18).clamp(0.0, 1.0);
                                        let head = ht * ht * (3.0 - 2.0 * ht);
                                        let eff = sw * head;
                                        let k = [0.125f32, 0.148, 0.162];
                                        for c in 0..3 {
                                            rgb[c] = (rgb[c] * (1.0 - k[c] * eff)).clamp(0.0, 1.0);
                                        }
                                    }
                                }
                            }
                            rgba[idx..idx + 3].copy_from_slice(&rgb);
                        }
                    }
                }
                RetouchBlendMode::QhqProtect => {
                    let hp = p.desc.sub_params[1].clamp(0.0, 1.0);
                    let eff = if hp > 0.005 {
                        p.wocan_mask.map_or(deg, |m| deg * (1.0 - 0.88 * hp * sample1(m).clamp(0.0, 1.0)).clamp(0.0, 1.0))
                    } else { deg };
                    if eff > 1e-4 && d_raw != [0.0; 3] {
                        for c in 0..3 {
                            rgba[idx + c] = (rgba[idx + c] + d_raw[c] * base_alpha * eff).clamp(0.0, 1.0);
                        }
                    }
                }
                RetouchBlendMode::LerpEndpoint => {
                    let alpha = (deg * base_alpha).clamp(0.0, 1.0);
                    if alpha > 0.0 {
                        for c in 0..3 {
                            rgba[idx + c] = (rgba[idx + c] + (d_raw[c] - rgba[idx + c]) * alpha).clamp(0.0, 1.0);
                        }
                    }
                }
                _ => {
                    if d_raw != [0.0; 3] && deg > 0.0 {
                        for c in 0..3 {
                            rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * base_alpha) * deg).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
    }
}

fn cpu_transfer_l3_rgba8_ref(
    base_rgba8: &[u8],
    base_w: usize,
    l2_rgba_f32: &[f32],
    l3_rgba8: &[u8],
    l3_w: usize,
    l3_h: usize,
    ox: usize,
    oy: usize,
    clean_nb: bool,
) -> Vec<u8> {
    const EPS: f32 = 0.004;
    const RING: [(isize, isize); 16] = [
        (-8, 0), (8, 0), (0, -8), (0, 8), (-6, -6), (6, -6), (-6, 6), (6, 6),
        (-16, 0), (16, 0), (0, -16), (0, 16), (-11, -11), (11, -11), (-11, 11), (11, 11),
    ];
    let l2_u8: Vec<u8> = l2_rgba_f32.iter().map(|&v| srgb_u8(v)).collect();
    let mut out = l3_rgba8.to_vec();
    for y in 0..l3_h {
        for x in 0..l3_w {
            let bi = ((oy + y) * base_w + (ox + x)) * 4;
            let oi = (y * l3_w + x) * 4;
            let (r1, g1, b1) = (base_rgba8[bi], base_rgba8[bi + 1], base_rgba8[bi + 2]);
            let (r2, g2, b2) = (l2_u8[bi], l2_u8[bi + 1], l2_u8[bi + 2]);
            if r2 == r1 && g2 == g1 && b2 == b1 {
                continue;
            }
            let (r3, g3, b3) = (l3_rgba8[oi], l3_rgba8[oi + 1], l3_rgba8[oi + 2]);
            if r3 == r1 && g3 == g1 && b3 == b1 {
                out[oi] = r2;
                out[oi + 1] = g2;
                out[oi + 2] = b2;
                continue;
            }
            let (l1r, l1g, l1b) = (srgb_to_lin(r1 as f32 / 255.0), srgb_to_lin(g1 as f32 / 255.0), srgb_to_lin(b1 as f32 / 255.0));
            let (l2r, l2g, l2b) = (srgb_to_lin(r2 as f32 / 255.0), srgb_to_lin(g2 as f32 / 255.0), srgb_to_lin(b2 as f32 / 255.0));
            let (l3r, l3g, l3b) = (srgb_to_lin(r3 as f32 / 255.0), srgb_to_lin(g3 as f32 / 255.0), srgb_to_lin(b3 as f32 / 255.0));
            let mut mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
            let mut mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
            let mut mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);
            if clean_nb && l3_w >= 8 && l3_h >= 8 {
                let l2_diff = (r2 as i32 - r1 as i32).abs()
                    .max((g2 as i32 - g1 as i32).abs())
                    .max((b2 as i32 - b1 as i32).abs()) as f32 / 255.0;
                if l2_diff > 0.025 {
                    let center_l3_mag = (l3r - l1r).abs().max((l3g - l1g).abs()).max((l3b - l1b).abs());
                    let is_double_lift = mr.max(mg).max(mb) > 2.8 && l2_diff > 0.15;
                    let mr_sum = (mr + mg + mb).max(EPS);
                    let (mr_nr, mr_ng, mr_nb) = (mr / mr_sum, mg / mr_sum, mb / mr_sum);
                    let (mut w_sum, mut smr, mut smg, mut smb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for &(dx, dy) in &RING {
                        let nx = (x as isize + dx).clamp(0, l3_w as isize - 1) as usize;
                        let ny = (y as isize + dy).clamp(0, l3_h as isize - 1) as usize;
                        let nbi = ((oy + ny) * base_w + (ox + nx)) * 4;
                        let noi = (ny * l3_w + nx) * 4;
                        let (nr1, ng1, nb1) = (base_rgba8[nbi], base_rgba8[nbi + 1], base_rgba8[nbi + 2]);
                        let (nl1r, nl1g, nl1b) = (srgb_to_lin(nr1 as f32 / 255.0), srgb_to_lin(ng1 as f32 / 255.0), srgb_to_lin(nb1 as f32 / 255.0));
                        let (nl3r, nl3g, nl3b) = (srgb_to_lin(l3_rgba8[noi] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 1] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 2] as f32 / 255.0));
                        let nb_l3_mag = (nl3r - nl1r).abs().max((nl3g - nl1g).abs()).max((nl3b - nl1b).abs());
                        if center_l3_mag > 0.015 && nb_l3_mag < 0.004 {
                            continue;
                        }
                        let (nr2, ng2, nb2) = (l2_u8[nbi], l2_u8[nbi + 1], l2_u8[nbi + 2]);
                        let nb_change = (nr2 as i32 - nr1 as i32).abs()
                            .max((ng2 as i32 - ng1 as i32).abs())
                            .max((nb2 as i32 - nb1 as i32).abs()) as f32 / 255.0;
                        let nb_col = ((nr2 as i32 - r2 as i32).abs()
                            + (ng2 as i32 - g2 as i32).abs()
                            + (nb2 as i32 - b2 as i32).abs()) as f32 / (3.0 * 255.0);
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
}

#[test]
fn gpu_rgba8_codec_roundtrips_f16_and_f32_both_color_spaces() {
    let ctx = GpuContext::new().unwrap();
    let (w, h) = (32u32, 24u32);
    let src_bytes: Vec<u8> = (0..(w * h) as usize)
        .flat_map(|i| {
            [
                ((i * 7) % 256) as u8,
                ((i * 13 + 31) % 256) as u8,
                ((i * 29 + 97) % 256) as u8,
                ((i * 19 + 5) % 256) as u8,
            ]
        })
        .collect();

    for work_fmt in [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float] {
        let pass = RetouchRgba8Pass::with_format_cached(&ctx.device, work_fmt, None).unwrap();
        assert_eq!(pass.work_format(), work_fmt);
        for cs in [RetouchColorSpace::CanonicalSrgb, RetouchColorSpace::LinearSrgb] {
            let u8_in = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("u8_in"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            ctx.queue.write_texture(
                u8_in.as_image_copy(),
                &src_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                u8_in.size(),
            );
            let work = create_rw_tex(&ctx.device, w, h, work_fmt);
            let crop = [5u32, 4, 17, 13];
            let u8_out = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("u8_out"),
                size: wgpu::Extent3d { width: crop[2], height: crop[3], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            pass.encode_u8_to_work(&ctx.device, &mut enc, &u8_in, &work, cs).unwrap();
            pass.encode_work_to_u8(&ctx.device, &mut enc, &work, &u8_out, [crop[0], crop[1]], cs).unwrap();

            let mut staging = crate::staging_ring::StagingRing::default();
            let readback = staging.read_rgba(&ctx.device, &ctx.queue, enc, &u8_out, crop[2], crop[3]).unwrap();
            for y in 0..crop[3] as usize {
                for x in 0..crop[2] as usize {
                    let gi = (y * crop[2] as usize + x) * 4;
                    let si = ((crop[1] as usize + y) * w as usize + (crop[0] as usize + x)) * 4;
                    for c in 0..4 {
                        assert_eq!(readback[gi + c], src_bytes[si + c], "fmt={work_fmt:?} cs={cs:?} ({x},{y}) ch={c}");
                    }
                }
            }
        }
    }
}
