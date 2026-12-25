//! 3-Step "Seam Shield" for touching hero/clutter/passerby boundaries in AI Removal.
//!
//! Operates strictly inside a localized `seam_bbox` (`contact_zone ± 28 px`) in O(N_seam) time:
//! - Step A: Color-affinity rim trim (`<= 3.5 px`) + foreground rescue + O(N) luma guided filter
//!   (`r=5, eps=1.5e-3`) + hard core lock (`> 4 px` inside original hero locked to `1.0`).
//! - Step B: Hero-shielded LaMa hole mask (`roi_mask ∪ dilate_disk(hero_alpha > 0.03, 5)`, with
//!   `36 px` contact-band fallback when pure background `< 24%`).
//! - Step C: 5-step masked-mean inward color decontamination + soft alpha composite over `clean_bg`,
//!   guaranteeing `0.00 u8` pixel change inside the hero core (`hero_alpha >= 0.995`).

use image::{GrayImage, RgbImage, RgbaImage};

use crate::inpaint::{dilate_disk_mask, edt_sq_2d};

pub(crate) struct SeamShieldPlan {
    /// Localized `[x0, y0, x1, y1]` in ROI space where seam trim/decontamination applies.
    pub seam_bbox: [u32; 4],
    /// Soft hero alpha in `[0, 1]` on the ROI grid (`w * h`).
    pub hero_alpha: Vec<f32>,
    /// Refined erasable mask (trimmed rim added, `hero_alpha >= 0.65` excluded).
    pub work_mask: GrayImage,
    /// Mask passed to Big-LaMa (`work_mask ∪ hero_shield`) so zero hero pixels enter FFC context.
    pub lama_mask: GrayImage,
}

/// Fast separable box mean on a single-channel `f32` plane of size `w x h` with radius `r`.
fn box_mean_f32(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0_f32; w * h];
    for y in 0..h {
        let s = &src[y * w..(y + 1) * w];
        let d = &mut tmp[y * w..(y + 1) * w];
        let mut sum = 0.0_f32;
        let mut cnt = 0usize;
        let init_hi = r.min(w - 1);
        for &v in &s[..=init_hi] {
            sum += v;
            cnt += 1;
        }
        for x in 0..w {
            d[x] = sum / cnt as f32;
            if x >= r {
                sum -= s[x - r];
                cnt -= 1;
            }
            let next = x + r + 1;
            if next < w {
                sum += s[next];
                cnt += 1;
            }
        }
    }
    let mut out = vec![0.0_f32; w * h];
    for x in 0..w {
        let mut sum = 0.0_f32;
        let mut cnt = 0usize;
        let init_hi = r.min(h - 1);
        for y in 0..=init_hi {
            sum += tmp[y * w + x];
            cnt += 1;
        }
        for y in 0..h {
            out[y * w + x] = sum / cnt as f32;
            if y >= r {
                sum -= tmp[(y - r) * w + x];
                cnt -= 1;
            }
            let next = y + r + 1;
            if next < h {
                sum += tmp[next * w + x];
                cnt += 1;
            }
        }
    }
    out
}

/// Masked separable box mean for RGB channels (`r` radius) returning `[mean_r, mean_g, mean_b, valid]`.
fn masked_box_mean_rgb(
    rgb: &[f32],
    mask: &[f32],
    w: usize,
    h: usize,
    r: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let n = w * h;
    let mut ch = [vec![0.0_f32; n], vec![0.0_f32; n], vec![0.0_f32; n]];
    for i in 0..n {
        let m = mask[i];
        if m > 0.0 {
            ch[0][i] = rgb[i * 3] * m;
            ch[1][i] = rgb[i * 3 + 1] * m;
            ch[2][i] = rgb[i * 3 + 2] * m;
        }
    }
    let mw = box_mean_f32(mask, w, h, r);
    let mr = box_mean_f32(&ch[0], w, h, r);
    let mg = box_mean_f32(&ch[1], w, h, r);
    let mb = box_mean_f32(&ch[2], w, h, r);
    let mut out = vec![[0.0_f32; 3]; n];
    for i in 0..n {
        if mw[i] > 1e-5 {
            let inv = 1.0 / mw[i];
            out[i] = [mr[i] * inv, mg[i] * inv, mb[i] * inv];
        }
    }
    (out, mw)
}

/// O(N) luma guided filter (`r = 5`, `eps = 1.5e-3`).
fn guided_filter_luma(guide: &[f32], p: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    let mean_i = box_mean_f32(guide, w, h, r);
    let mean_p = box_mean_f32(p, w, h, r);
    let mut ii = vec![0.0_f32; n];
    let mut ip = vec![0.0_f32; n];
    for i in 0..n {
        ii[i] = guide[i] * guide[i];
        ip[i] = guide[i] * p[i];
    }
    let mean_ii = box_mean_f32(&ii, w, h, r);
    let mean_ip = box_mean_f32(&ip, w, h, r);
    let mut a = vec![0.0_f32; n];
    let mut b = vec![0.0_f32; n];
    for i in 0..n {
        let var_i = (mean_ii[i] - mean_i[i] * mean_i[i]).max(0.0);
        let cov_ip = mean_ip[i] - mean_i[i] * mean_p[i];
        let ai = cov_ip / (var_i + eps);
        a[i] = ai;
        b[i] = mean_p[i] - ai * mean_i[i];
    }
    let mean_a = box_mean_f32(&a, w, h, r);
    let mean_b = box_mean_f32(&b, w, h, r);
    let mut q = vec![0.0_f32; n];
    for i in 0..n {
        q[i] = (mean_a[i] * guide[i] + mean_b[i]).clamp(0.0, 1.0);
    }
    q
}

/// Detect whether `roi_raw_erase` and `roi_hero_prior` contact within 12 px, and if so run Step A
/// (rim trim + luma guided filter + core lock) and Step B (hero-shielded LaMa hole mask).
/// Returns `None` when the erase mask does not touch the hero (zero overhead fast path).
pub(crate) fn plan_seam_shield(
    roi_img: &RgbImage,
    roi_erase: &GrayImage,
    roi_hero_prior: &GrayImage,
) -> Option<SeamShieldPlan> {
    let (w, h) = roi_img.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let n = wu * hu;
    if w < 8 || h < 8 {
        return None;
    }

    let d_erase_sq = edt_sq_2d(roi_erase);
    let d_hero_sq = edt_sq_2d(roi_hero_prior);

    // Contact zone: pixels within 12 px of BOTH erase and hero.
    let mut sx0 = w;
    let mut sy0 = h;
    let mut sx1 = 0u32;
    let mut sy1 = 0u32;
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            let i = row + x as usize;
            if d_erase_sq[i] <= 144.0 && d_hero_sq[i] <= 144.0 {
                sx0 = sx0.min(x);
                sy0 = sy0.min(y);
                sx1 = sx1.max(x + 1);
                sy1 = sy1.max(y + 1);
            }
        }
    }
    if sx1 <= sx0 || sy1 <= sy0 {
        return None;
    }

    // Localized seam_bbox (`contact_zone ± 28 px`).
    let bx0 = sx0.saturating_sub(28);
    let by0 = sy0.saturating_sub(28);
    let bx1 = (sx1 + 28).min(w);
    let by1 = (sy1 + 28).min(h);
    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    let bn = bw * bh;

    // Extract localized RGB (0..255), luma (0..1), and pure interior seeds for Step A.
    let mut sub_rgb = vec![0.0_f32; bn * 3];
    let mut sub_luma = vec![0.0_f32; bn];
    let mut seed_h = vec![0.0_f32; bn];
    let mut seed_e = vec![0.0_f32; bn];
    let mut hero_trimmed = vec![0.0_f32; bn];
    let mut erase_trimmed = vec![0u8; bn];

    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            let px = roi_img.get_pixel(gx as u32, gy as u32).0;
            sub_rgb[li * 3] = f32::from(px[0]);
            sub_rgb[li * 3 + 1] = f32::from(px[1]);
            sub_rgb[li * 3 + 2] = f32::from(px[2]);
            sub_luma[li] = (0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2])) / 255.0;
            let is_h = roi_hero_prior.get_pixel(gx as u32, gy as u32)[0] > 127;
            let is_e = roi_erase.get_pixel(gx as u32, gy as u32)[0] > 127;
            if is_h {
                hero_trimmed[li] = 1.0;
                if d_erase_sq[gi] > 25.0 {
                    seed_h[li] = 1.0;
                }
            }
            if is_e {
                erase_trimmed[li] = 255;
                if d_hero_sq[gi] > 25.0 {
                    seed_e[li] = 1.0;
                }
            }
        }
    }

    // Distance inside hero (from !hero_prior) to bound rim trim to outermost <= 3.5 px.
    let mut sub_inv_hero = GrayImage::new(bw as u32, bh as u32);
    for ly in 0..bh {
        for lx in 0..bw {
            let is_h = hero_trimmed[ly * bw + lx] > 0.5;
            sub_inv_hero.put_pixel(lx as u32, ly as u32, image::Luma([if is_h { 0 } else { 255 }]));
        }
    }
    let d_in_hero_sq = edt_sq_2d(&sub_inv_hero);

    let (mu_h, w_h) = masked_box_mean_rgb(&sub_rgb, &seed_h, bw, bh, 16);
    let (mu_e, w_e) = masked_box_mean_rgb(&sub_rgb, &seed_e, bw, bh, 16);

    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            if w_h[li] <= 1e-4 || w_e[li] <= 1e-4 {
                continue;
            }
            let r = sub_rgb[li * 3];
            let g = sub_rgb[li * 3 + 1];
            let b = sub_rgb[li * 3 + 2];
            let d_h = ((r - mu_h[li][0]).powi(2) + (g - mu_h[li][1]).powi(2) + (b - mu_h[li][2]).powi(2)).sqrt();
            let d_e = ((r - mu_e[li][0]).powi(2) + (g - mu_e[li][1]).powi(2) + (b - mu_e[li][2]).powi(2)).sqrt();

            // Strip <= 3.5 px contaminated passerby/clutter rim absorbed into hero_prior.
            if hero_trimmed[li] > 0.5 && d_in_hero_sq[li] <= 12.25 && d_erase_sq[gi] <= 49.0 {
                if d_e + 10.0 < 0.85 * d_h {
                    hero_trimmed[li] = 0.0;
                    erase_trimmed[li] = 255;
                }
            }
            // Rescue sharp foreground accidentally touched by erase within <= 7 px of hero.
            else if erase_trimmed[li] > 127 && d_hero_sq[gi] <= 49.0 && d_h + 12.0 < 0.75 * d_e {
                hero_trimmed[li] = 1.0;
                erase_trimmed[li] = 0;
            }
        }
    }

    // O(N) Luma Guided Filter (`r = 5, eps = 1.5e-3`) + hard core lock (`> 4 px` inside original hero = 1.0).
    let guided = guided_filter_luma(&sub_luma, &hero_trimmed, bw, bh, 5, 1.5e-3);

    let mut hero_alpha = vec![0.0_f32; n];
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            if roi_hero_prior.get_pixel(x, y)[0] > 127 {
                hero_alpha[row + x as usize] = 1.0;
            }
        }
    }

    let mut work_mask = roi_erase.clone();
    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            let alpha = if d_in_hero_sq[li] > 16.0 {
                // Hard invariant: > 4 px inside original hero is locked to 1.0 (0.00 u8 change).
                1.0
            } else if d_hero_sq[gi] > 16.0 {
                0.0
            } else {
                guided[li]
            };
            hero_alpha[gi] = alpha;
            if alpha >= 0.65 {
                work_mask.put_pixel(gx as u32, gy as u32, image::Luma([0]));
            } else if erase_trimmed[li] > 127 {
                work_mask.put_pixel(gx as u32, gy as u32, image::Luma([255]));
            }
        }
    }
    // Also subtract hero core outside seam_bbox.
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            if hero_alpha[row + x as usize] >= 0.65 {
                work_mask.put_pixel(x, y, image::Luma([0]));
            }
        }
    }

    // Step B: Hero-Shielded LaMa Hole Mask (`work_mask ∪ dilate_disk(hero_alpha > 0.03, 5)`).
    let mut hero_bin = GrayImage::new(w, h);
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            if hero_alpha[row + x as usize] > 0.03 {
                hero_bin.put_pixel(x, y, image::Luma([255]));
            }
        }
    }
    let hero_shield = dilate_disk_mask(&hero_bin, 5);
    let mut lama_mask = work_mask.clone();
    let mut masked_cnt = 0usize;
    for y in 0..h {
        for x in 0..w {
            if work_mask.get_pixel(x, y)[0] > 127 || hero_shield.get_pixel(x, y)[0] > 127 {
                lama_mask.put_pixel(x, y, image::Luma([255]));
                masked_cnt += 1;
            }
        }
    }
    // Graceful 36 px contact-band fallback if full hero shield leaves < 24% pure background.
    let pure_bg_frac = 1.0 - (masked_cnt as f32 / n.max(1) as f32);
    if pure_bg_frac < 0.24 {
        let near_erase = dilate_disk_mask(&work_mask, 36);
        lama_mask = work_mask.clone();
        for y in 0..h {
            for x in 0..w {
                if hero_shield.get_pixel(x, y)[0] > 127 && near_erase.get_pixel(x, y)[0] > 127 {
                    lama_mask.put_pixel(x, y, image::Luma([255]));
                }
            }
        }
    }

    Some(SeamShieldPlan {
        seam_bbox: [bx0, by0, bx1, by1],
        hero_alpha,
        work_mask,
        lama_mask,
    })
}

/// 5-round 5x5 masked-mean outward color propagation for Step C color decontamination.
fn propagate_masked_rgb(
    rgb: &[[f32; 3]],
    valid: &[bool],
    w: usize,
    h: usize,
    rounds: usize,
) -> (Vec<[f32; 3]>, Vec<bool>) {
    let mut cur = rgb.to_vec();
    let mut known = valid.to_vec();
    let mut next_rgb = cur.clone();
    let mut next_known = known.clone();
    for _ in 0..rounds {
        let mut changed = false;
        for y in 0..h {
            let y0 = y.saturating_sub(2);
            let y1 = (y + 2).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                if known[i] {
                    continue;
                }
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(w - 1);
                let mut acc = [0.0_f32; 3];
                let mut cnt = 0.0_f32;
                for py in y0..=y1 {
                    let prow = py * w;
                    for px in x0..=x1 {
                        let pi = prow + px;
                        if known[pi] {
                            acc[0] += cur[pi][0];
                            acc[1] += cur[pi][1];
                            acc[2] += cur[pi][2];
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    next_rgb[i] = [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt];
                    next_known[i] = true;
                    changed = true;
                }
            }
        }
        cur.copy_from_slice(&next_rgb);
        known.copy_from_slice(&next_known);
        if !changed {
            break;
        }
    }
    (cur, known)
}

/// Step C: Inward color decontamination + soft alpha composite along the hero seam, while keeping
/// the outer non-hero hole boundary on `compose_patch_outward` cosine feathering and hero interior
/// (`alpha >= 0.995`) strictly `alpha_patch = 0` (`0.00 u8` pixel change).
pub(crate) fn compose_patch_seam_shield(
    original: &RgbImage,
    clean_bg: &RgbImage,
    plan: &SeamShieldPlan,
    feather_r: u32,
) -> RgbaImage {
    let (w, h) = original.dimensions();
    let wu = w as usize;
    let feather_f = feather_r.max(1) as f32;
    let dist_sq = edt_sq_2d(&plan.work_mask);
    let max_d = feather_f + 2.0;
    let max_d2 = max_d * max_d;

    let [bx0, by0, bx1, by1] = plan.seam_bbox;
    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    let bn = bw * bh;

    let mut seed_fg = vec![[0.0_f32; 3]; bn];
    let mut known_fg = vec![false; bn];
    let mut seed_bg = vec![[0.0_f32; 3]; bn];
    let mut known_bg = vec![false; bn];
    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            let px = original.get_pixel(gx as u32, gy as u32).0;
            let rgb = [f32::from(px[0]), f32::from(px[1]), f32::from(px[2])];
            let alpha = plan.hero_alpha[gi];
            let is_erase = plan.work_mask.get_pixel(gx as u32, gy as u32)[0] > 127;
            if alpha >= 0.96 && !is_erase {
                seed_fg[li] = rgb;
                known_fg[li] = true;
            }
            if is_erase && alpha <= 0.12 {
                seed_bg[li] = rgb;
                known_bg[li] = true;
            }
        }
    }
    let (f_inward, has_fg) = propagate_masked_rgb(&seed_fg, &known_fg, bw, bh, 5);
    let (c_old, has_bg) = propagate_masked_rgb(&seed_bg, &known_bg, bw, bh, 5);

    let mut output = RgbaImage::new(w, h);
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            let gi = row + x as usize;
            let src = original.get_pixel(x, y).0;
            let ha = plan.hero_alpha[gi];
            if ha >= 0.995 {
                output.put_pixel(x, y, image::Rgba([src[0], src[1], src[2], 0]));
                continue;
            }
            let bg = clean_bg.get_pixel(x, y).0;
            let in_seam = x >= bx0 && x < bx1 && y >= by0 && y < by1 && ha > 0.005;
            if in_seam {
                let li = (y - by0) as usize * bw + (x - bx0) as usize;
                let mut f_hat = [f32::from(src[0]), f32::from(src[1]), f32::from(src[2])];
                if has_fg[li] && has_bg[li] {
                    let denom = ha.max(0.30);
                    let w_alpha = ((ha - 0.15) / 0.70).clamp(0.0, 1.0);
                    for c in 0..3 {
                        let unmix = ((f32::from(src[c]) - (1.0 - ha) * c_old[li][c]) / denom)
                            .clamp(f_inward[li][c] - 26.0, f_inward[li][c] + 26.0);
                        f_hat[c] = w_alpha * unmix + (1.0 - w_alpha) * f_inward[li][c];
                    }
                } else if has_fg[li] {
                    f_hat = f_inward[li];
                }
                let mut comp = [0u8; 3];
                for c in 0..3 {
                    comp[c] = (ha * f_hat[c] + (1.0 - ha) * f32::from(bg[c]))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                let d2 = dist_sq[gi];
                let patch_alpha = if d2 <= max_d2 {
                    let d = d2.sqrt();
                    if d <= feather_f {
                        let t = (d / feather_f).clamp(0.0, 1.0);
                        let w_cos = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                        (w_cos * 255.0).round().clamp(0.0, 255.0) as u8
                    } else {
                        ((1.0 - ha) * 255.0).round().clamp(0.0, 255.0) as u8
                    }
                } else {
                    0
                };
                output.put_pixel(x, y, image::Rgba([comp[0], comp[1], comp[2], patch_alpha]));
                continue;
            }
            let d2 = dist_sq[gi];
            if d2 == 0.0 {
                output.put_pixel(x, y, image::Rgba([bg[0], bg[1], bg[2], 255]));
            } else if d2 <= max_d2 {
                let d = d2.sqrt();
                if d <= feather_f {
                    let t = (d / feather_f).clamp(0.0, 1.0);
                    let w_cos = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                    let alpha = (w_cos * 255.0).round().clamp(0.0, 255.0) as u8;
                    output.put_pixel(x, y, image::Rgba([bg[0], bg[1], bg[2], alpha]));
                } else {
                    output.put_pixel(x, y, image::Rgba([bg[0], bg[1], bg[2], 0]));
                }
            } else {
                output.put_pixel(x, y, image::Rgba([src[0], src[1], src[2], 0]));
            }
        }
    }
    output
}
