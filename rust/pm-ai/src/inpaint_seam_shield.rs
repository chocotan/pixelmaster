//! 3-Step "Seam Shield" for touching hero/clutter/passerby boundaries in AI Removal.
//!
//! Operates strictly inside a localized `seam_bbox` (`contact_zone ± 36 px`) in O(N_seam) time:
//! - Step A: Strictly bounded 4-neighbor color-affinity coarse-overshoot trim + automatic neural
//!   or RGB Guided Filter boundary matting (`pm_ai::matting_refine::refine_mask_auto_with_config`)
//!   + unconditional deep-hero core invariant (`0.00 u8` interior hero modification).
//! - Step B: Adaptive hero-shielded LaMa hole mask (`work_mask ∪ hero_shield` with localized 56 px
//!   contact fallback when a huge hero leaves < 34% pure background).
//! - Step C: Clean-room multi-level foreground/background color decontamination (Germer et al. 2020,
//!   coarse-to-fine pyramid closed-form 2x2 Gauss-Seidel solver with active-tile skipping) +
//!   transparency-weighted brightness-adaptive highlight preservation + soft alpha composite over
//!   `clean_bg`, guaranteeing `0.00 u8` pixel change inside the hero core (`hero_alpha >= 0.995`).

use std::collections::VecDeque;

use image::{GrayImage, RgbImage, RgbaImage};

use crate::guided_filter::box_mean_f32;
use crate::geometry::edt_sq_2d;
use crate::inpaint::dilate_disk_mask;
use crate::matting_refine::{refine_mask_auto_with_config, MattingRefineConfig, MattingRefiner};

pub(crate) struct SeamShieldPlan {
    /// Localized `[x0, y0, x1, y1]` in ROI space where seam trim/decontamination applies.
    pub seam_bbox: [u32; 4],
    /// Soft hero alpha in `[0, 1]` on the ROI grid (`w * h`).
    pub hero_alpha: Vec<f32>,
    /// Refined erasable mask (trimmed overshoot rim added, overlapping under `hero_alpha < 0.92`).
    pub work_mask: GrayImage,
    /// Mask passed to Big-LaMa (`work_mask ∪ hero_shield`) so hero colors never bleed outward.
    pub lama_mask: GrayImage,
}

/// Masked separable box mean for RGB channels (`r` radius) returning `(mean_rgb, mask_weight)`.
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

/// Detect whether `roi_erase` and `roi_hero_prior` contact within 16 px, and if so run Step A
/// (strictly bounded overshoot trim + neural/guided boundary matting + deep-hero core lock) and
/// Step B (rim-overlapping `work_mask` + adaptive hero-shielded LaMa hole mask).
/// Returns `None` when the erase mask does not touch the hero (zero-overhead fast path).
pub(crate) fn plan_seam_shield(
    roi_img: &RgbImage,
    roi_erase: &GrayImage,
    roi_hero_prior: &GrayImage,
    matting_refiner: Option<&mut MattingRefiner>,
) -> Option<SeamShieldPlan> {
    let (w, h) = roi_img.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let n = wu * hu;
    if w < 8 || h < 8 {
        return None;
    }

    let d_erase_sq = edt_sq_2d(roi_erase);
    let d_hero_sq = edt_sq_2d(roi_hero_prior);

    // Contact zone: pixels within 16 px of BOTH erase and hero.
    let mut sx0 = w;
    let mut sy0 = h;
    let mut sx1 = 0u32;
    let mut sy1 = 0u32;
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            let i = row + x as usize;
            if d_erase_sq[i] <= 256.0 && d_hero_sq[i] <= 256.0 {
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

    let roi_scale = (w.max(h) as f32 / 1024.0).clamp(0.5, 2.0);
    let pad = (36.0 * roi_scale).round().clamp(28.0, 48.0) as u32;
    let bx0 = sx0.saturating_sub(pad);
    let by0 = sy0.saturating_sub(pad);
    let bx1 = (sx1 + pad).min(w);
    let by1 = (sy1 + pad).min(h);
    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    let bn = bw * bh;

    // Strictly bounded coarse-overshoot trim radii so deep hero clothing can never be eaten:
    // soft/uncertain rims trim up to 5.5..8.5 px, solid hero priors trim at most 3.0..4.5 px,
    // and pixels >= core_lock_px (5.5..8.5 px) inside the prior are unconditionally locked to 1.0.
    let max_trim_px = (6.5 * roi_scale).clamp(5.5, 8.5);
    let max_trim_sq = max_trim_px * max_trim_px;
    let solid_trim_px = (4.0 * roi_scale).clamp(3.0, 4.5);
    let solid_trim_sq = solid_trim_px * solid_trim_px;
    let core_lock_px = (7.0 * roi_scale).clamp(5.5, 8.5);
    let core_lock_sq = core_lock_px * core_lock_px;
    let deep_seed_sq = (max_trim_px * 1.25).powi(2);
    let erase_reach_sq = (max_trim_px + 5.0).powi(2);

    let mut sub_rgb = vec![0.0_f32; bn * 3];
    let mut sub_rgb_img = RgbImage::new(bw as u32, bh as u32);
    let mut seed_h_deep = vec![0.0_f32; bn];
    let mut seed_h_near = vec![0.0_f32; bn];
    let mut seed_e_deep = vec![0.0_f32; bn];
    let mut seed_e_near = vec![0.0_f32; bn];
    let mut hero_init = vec![0.0_f32; bn];
    let mut hero_trimmed = vec![0.0_f32; bn];
    let mut erase_trimmed = vec![0u8; bn];

    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            let px = roi_img.get_pixel(gx as u32, gy as u32).0;
            sub_rgb_img.put_pixel(lx as u32, ly as u32, image::Rgb(px));
            sub_rgb[li * 3] = f32::from(px[0]);
            sub_rgb[li * 3 + 1] = f32::from(px[1]);
            sub_rgb[li * 3 + 2] = f32::from(px[2]);

            let h_soft = f32::from(roi_hero_prior.get_pixel(gx as u32, gy as u32)[0]) / 255.0;
            let is_e = roi_erase.get_pixel(gx as u32, gy as u32)[0] > 127;
            hero_init[li] = h_soft;
            hero_trimmed[li] = h_soft;

            if h_soft >= 0.85 && d_erase_sq[gi] > deep_seed_sq {
                seed_h_deep[li] = 1.0;
            }
            if h_soft >= 0.5 && d_erase_sq[gi] > 25.0 {
                seed_h_near[li] = 1.0;
            }
            if is_e {
                erase_trimmed[li] = 255;
                if d_hero_sq[gi] > 25.0 {
                    seed_e_deep[li] = 1.0;
                }
                if d_hero_sq[gi] > 4.0 {
                    seed_e_near[li] = 1.0;
                }
            }
        }
    }

    // Distance inward from `!hero_prior` (`hero_init < 0.5`) inside `seam_bbox`.
    let mut sub_inv_hero = GrayImage::new(bw as u32, bh as u32);
    for ly in 0..bh {
        for lx in 0..bw {
            let is_h = hero_init[ly * bw + lx] >= 0.5;
            sub_inv_hero.put_pixel(
                lx as u32,
                ly as u32,
                image::Luma([if is_h { 0 } else { 255 }]),
            );
        }
    }
    let d_in_hero_sq = edt_sq_2d(&sub_inv_hero);

    let r_col = (12.0 * roi_scale).round().clamp(10.0, 16.0) as usize;
    let (mu_h_deep, w_h_deep) = masked_box_mean_rgb(&sub_rgb, &seed_h_deep, bw, bh, r_col);
    let (mu_h_near, w_h_near) = masked_box_mean_rgb(&sub_rgb, &seed_h_near, bw, bh, 10);
    let (mu_e_deep, w_e_deep) = masked_box_mean_rgb(&sub_rgb, &seed_e_deep, bw, bh, r_col);
    let (mu_e_near, w_e_near) = masked_box_mean_rgb(&sub_rgb, &seed_e_near, bw, bh, 10);

    // Precompute per-pixel coarse-overshoot trim candidates (strictly bounded, never expanding
    // the hero outward into `roi_erase` so touching passersby are never un-erased).
    let mut trim_candidate = vec![false; bn];
    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            if hero_init[li] <= 0.15
                || d_in_hero_sq[li] > max_trim_sq
                || d_erase_sq[gi] > erase_reach_sq
            {
                continue;
            }

            let (mu_h, has_h) = if w_h_deep[li] > 1e-4 {
                (mu_h_deep[li], true)
            } else if w_h_near[li] > 1e-4 {
                (mu_h_near[li], true)
            } else {
                ([0.0; 3], false)
            };
            let (mu_e, has_e) = if w_e_deep[li] > 1e-4 {
                (mu_e_deep[li], true)
            } else if w_e_near[li] > 1e-4 {
                (mu_e_near[li], true)
            } else {
                ([0.0; 3], false)
            };
            if !has_h || !has_e {
                continue;
            }

            let r = sub_rgb[li * 3];
            let g = sub_rgb[li * 3 + 1];
            let b = sub_rgb[li * 3 + 2];
            let d_h =
                ((r - mu_h[0]).powi(2) + (g - mu_h[1]).powi(2) + (b - mu_h[2]).powi(2)).sqrt();
            let d_e =
                ((r - mu_e[0]).powi(2) + (g - mu_e[1]).powi(2) + (b - mu_e[2]).powi(2)).sqrt();
            let sep_he = ((mu_h[0] - mu_e[0]).powi(2)
                + (mu_h[1] - mu_e[1]).powi(2)
                + (mu_h[2] - mu_e[2]).powi(2))
            .sqrt();
            if sep_he <= 22.0 {
                continue;
            }

            let solid_hero = hero_init[li] >= 0.88;
            let within_solid_rim = d_in_hero_sq[li] <= solid_trim_sq;
            if (within_solid_rim && d_e + 12.0 < 0.78 * d_h)
                || (!solid_hero && !within_solid_rim && d_e + 16.0 < 0.72 * d_h)
                || (hero_init[li] < 0.5 && d_e + 6.0 < 0.90 * d_h)
            {
                trim_candidate[li] = true;
            }
        }
    }

    // Connected 4-neighbor BFS from `roi_erase` into `trim_candidate` so only genuine boundary
    // overshoots contiguous with the touching passerby/clutter are peeled back.
    let mut visited_trim = vec![false; bn];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    for ly in 0..bh {
        for lx in 0..bw {
            let li = ly * bw + lx;
            let gi = (by0 as usize + ly) * wu + (bx0 as usize + lx);
            if erase_trimmed[li] > 127 || (hero_init[li] <= 0.15 && d_erase_sq[gi] <= 9.0) {
                visited_trim[li] = true;
                queue.push_back((lx, ly));
            }
        }
    }
    while let Some((cx, cy)) = queue.pop_front() {
        for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || (nx as usize) >= bw || (ny as usize) >= bh {
                continue;
            }
            let (nxu, nyu) = (nx as usize, ny as usize);
            let ni = nyu * bw + nxu;
            if !visited_trim[ni] && trim_candidate[ni] {
                visited_trim[ni] = true;
                hero_trimmed[ni] = 0.0;
                erase_trimmed[ni] = 255;
                queue.push_back((nxu, nyu));
            }
        }
    }

    // Distance inward/outward relative to the trimmed hero silhouette.
    let mut sub_trimmed_bin = GrayImage::new(bw as u32, bh as u32);
    let mut sub_trimmed_inv = GrayImage::new(bw as u32, bh as u32);
    for ly in 0..bh {
        for lx in 0..bw {
            let is_h = hero_trimmed[ly * bw + lx] >= 0.5;
            sub_trimmed_bin.put_pixel(
                lx as u32,
                ly as u32,
                image::Luma([if is_h { 255 } else { 0 }]),
            );
            sub_trimmed_inv.put_pixel(
                lx as u32,
                ly as u32,
                image::Luma([if is_h { 0 } else { 255 }]),
            );
        }
    }
    let d_from_trimmed_sq = edt_sq_2d(&sub_trimmed_bin);
    let d_in_trimmed_sq = edt_sq_2d(&sub_trimmed_inv);

    // Automatic neural boundary matting (`models/custom/matting_refine.onnx` when deployed) with
    // seamless 3-channel RGB Guided Filter fallback on localized `seam_bbox`.
    let gf_r = (5.0 * roi_scale).round().clamp(4.0, 7.0) as usize;
    let refine_cfg = MattingRefineConfig {
        two_stage_high_res: false,
        fallback_radius: gf_r,
        fallback_eps: 1.2e-3,
        ..MattingRefineConfig::default()
    };
    let (refined_alpha, refine_stats) =
        refine_mask_auto_with_config(matting_refiner, &sub_rgb_img, &hero_trimmed, &refine_cfg);

    // Initialize full-ROI hero_alpha preserving upstream soft alpha outside `seam_bbox`.
    let mut hero_alpha = vec![0.0_f32; n];
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            hero_alpha[row + x as usize] =
                f32::from(roi_hero_prior.get_pixel(x, y)[0]) / 255.0;
        }
    }

    // Tight outward clamp prevents translucent hero ghosts from leaking into the erase region,
    // while `d_in_hero_sq >= core_lock_sq` guarantees 0.00 u8 deep hero-core modification.
    let max_out_px = if refine_stats.used_neural { 2.5_f32 } else { 2.0_f32 };
    let max_out_sq = max_out_px * max_out_px;
    let mut work_mask = roi_erase.clone();
    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            let alpha = if d_in_hero_sq[li] >= core_lock_sq
                || (d_in_trimmed_sq[li] > 9.0 && d_in_hero_sq[li] > 9.0)
            {
                1.0
            } else if d_from_trimmed_sq[li] > max_out_sq {
                0.0
            } else {
                let mut a = if refine_stats.used_neural {
                    ((refined_alpha[li] - 0.03) / 0.94).clamp(0.0, 1.0)
                } else {
                    ((refined_alpha[li] - 0.12) / 0.80).clamp(0.0, 1.0)
                };
                if d_from_trimmed_sq[li] > 0.0 {
                    let d_out = d_from_trimmed_sq[li].sqrt();
                    let taper = (1.0 - d_out / max_out_px).clamp(0.0, 1.0);
                    a *= taper;
                }
                a
            };
            hero_alpha[gi] = alpha;

            // Allow `work_mask` to overlap cleanly across the soft transition rim (`alpha < 0.92`)
            // so LaMa fills clean background underneath anti-aliased hair/shoulder/fur edges.
            if alpha >= 0.92 {
                work_mask.put_pixel(gx as u32, gy as u32, image::Luma([0]));
            } else if erase_trimmed[li] > 127 {
                work_mask.put_pixel(gx as u32, gy as u32, image::Luma([255]));
            }
        }
    }

    // Close any 1–2 px gap along the contact seam inside `seam_bbox` under `hero_alpha < 0.92`.
    let seam_work_dil = dilate_disk_mask(&work_mask, 2);
    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            if hero_alpha[gi] < 0.92
                && seam_work_dil.get_pixel(gx as u32, gy as u32)[0] > 127
                && d_from_trimmed_sq[ly * bw + lx] <= 9.0
            {
                work_mask.put_pixel(gx as u32, gy as u32, image::Luma([255]));
            }
        }
    }

    // Exclude solid hero core outside `seam_bbox`.
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            if hero_alpha[row + x as usize] >= 0.92 {
                work_mask.put_pixel(x, y, image::Luma([0]));
            }
        }
    }

    let lama_mask = build_lama_hole_mask(&work_mask, &hero_alpha, w, h);

    Some(SeamShieldPlan {
        seam_bbox: [bx0, by0, bx1, by1],
        hero_alpha,
        work_mask,
        lama_mask,
    })
}

/// Step B: Build an adaptive hero-shielded LaMa hole mask (`work_mask ∪ hero_shield`).
///
/// When the hero is large enough that full hero shielding leaves `< 34%` pure background in the
/// ROI, restricts the shield to a generous 56 px contact band around `work_mask` so distant
/// background texture stays intact for LaMa's global FFC context without leaking hero color.
fn build_lama_hole_mask(work_mask: &GrayImage, hero_alpha: &[f32], w: u32, h: u32) -> GrayImage {
    let wu = w as usize;
    let n = wu * h as usize;
    let mut hero_bin = GrayImage::new(w, h);
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            if hero_alpha[row + x as usize] > 0.03 {
                hero_bin.put_pixel(x, y, image::Luma([255]));
            }
        }
    }
    let hero_shield = dilate_disk_mask(&hero_bin, 6);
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
    let pure_bg_frac = 1.0 - (masked_cnt as f32 / n.max(1) as f32);
    if pure_bg_frac < 0.34 {
        let near_erase = dilate_disk_mask(work_mask, 56);
        lama_mask = work_mask.clone();
        for y in 0..h {
            for x in 0..w {
                if hero_shield.get_pixel(x, y)[0] > 127 && near_erase.get_pixel(x, y)[0] > 127 {
                    lama_mask.put_pixel(x, y, image::Luma([255]));
                }
            }
        }
    }
    lama_mask
}

/// Clean-room Fast Multi-Level Foreground Estimation (Germer, Uelwer, Conrad, Harmeling, 2020).
///
/// Solves `I = alpha * F + (1 - alpha) * B` with edge-aware smoothness weights
/// `w_k = |alpha_k - alpha_c| + r` (`r = 0.005`) on a coarse-to-fine pyramid inside `seam_bbox`.
/// Fine levels skip pure-opaque (`min >= 0.995`) and pure-transparent (`max <= 0.005`) `16x16`
/// blocks while keeping `F = I` on opaque pixels and `B = I` on transparent pixels (never
/// corrupting the upsampled complementary layer).
fn estimate_foreground_multilevel(
    rgb_01: &[[f32; 3]],
    alpha: &[f32],
    w: usize,
    h: usize,
) -> Vec<[f32; 3]> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    // Build coarse-to-fine image + alpha pyramid down to min(w, h) <= 4.
    let mut pyr_w = vec![w];
    let mut pyr_h = vec![h];
    let mut pyr_img: Vec<Vec<[f32; 3]>> = vec![rgb_01.to_vec()];
    let mut pyr_alpha: Vec<Vec<f32>> = vec![alpha.to_vec()];
    while *pyr_w.last().unwrap() > 4 && *pyr_h.last().unwrap() > 4 && pyr_w.len() < 9 {
        let pw = *pyr_w.last().unwrap();
        let ph = *pyr_h.last().unwrap();
        let nw = (pw + 1) / 2;
        let nh = (ph + 1) / 2;
        let prev_i = pyr_img.last().unwrap();
        let prev_a = pyr_alpha.last().unwrap();
        let mut next_i = vec![[0.0_f32; 3]; nw * nh];
        let mut next_a = vec![0.0_f32; nw * nh];
        for cy in 0..nh {
            let y0 = (cy * 2).min(ph - 1);
            let y1 = (y0 + 1).min(ph - 1);
            for cx in 0..nw {
                let x0 = (cx * 2).min(pw - 1);
                let x1 = (x0 + 1).min(pw - 1);
                let idx = [y0 * pw + x0, y0 * pw + x1, y1 * pw + x0, y1 * pw + x1];
                let ci = cy * nw + cx;
                next_a[ci] = 0.25 * (prev_a[idx[0]] + prev_a[idx[1]] + prev_a[idx[2]] + prev_a[idx[3]]);
                for c in 0..3 {
                    next_i[ci][c] = 0.25
                        * (prev_i[idx[0]][c]
                            + prev_i[idx[1]][c]
                            + prev_i[idx[2]][c]
                            + prev_i[idx[3]][c]);
                }
            }
        }
        pyr_w.push(nw);
        pyr_h.push(nh);
        pyr_img.push(next_i);
        pyr_alpha.push(next_a);
    }

    let levels = pyr_w.len();
    let mut fg = pyr_img[levels - 1].clone();
    let mut bg = pyr_img[levels - 1].clone();
    const REG: f32 = 0.005;

    for lvl in (0..levels).rev() {
        let lw = pyr_w[lvl];
        let lh = pyr_h[lvl];
        if lvl + 1 < levels {
            let cw = pyr_w[lvl + 1];
            let ch = pyr_h[lvl + 1];
            fg = upsample_rgb_bilinear(&fg, cw, ch, lw, lh);
            bg = upsample_rgb_bilinear(&bg, cw, ch, lw, lh);
        }
        let img = &pyr_img[lvl];
        let alp = &pyr_alpha[lvl];

        // Pin exact known observations without corrupting the complementary layer.
        for i in 0..(lw * lh) {
            if alp[i] >= 0.995 {
                fg[i] = img[i];
            } else if alp[i] <= 0.005 {
                bg[i] = img[i];
            }
        }

        let iters = if lw.max(lh) <= 32 {
            10
        } else if lw.max(lh) <= 128 {
            4
        } else {
            2
        };

        // Precompute active 16x16 blocks on fine levels to skip pure interior/exterior tiles.
        let use_blocks = lw.max(lh) > 64;
        let bw_blk = (lw + 15) / 16;
        let bh_blk = (lh + 15) / 16;
        let mut active_blk = if use_blocks {
            vec![false; bw_blk * bh_blk]
        } else {
            Vec::new()
        };
        if use_blocks {
            for by in 0..bh_blk {
                let y0 = by * 16;
                let y1 = (y0 + 16).min(lh);
                for bx in 0..bw_blk {
                    let x0 = bx * 16;
                    let x1 = (x0 + 16).min(lw);
                    let mut min_a = 1.0_f32;
                    let mut max_a = 0.0_f32;
                    for y in y0..y1 {
                        let row = y * lw;
                        for x in x0..x1 {
                            let a = alp[row + x];
                            min_a = min_a.min(a);
                            max_a = max_a.max(a);
                        }
                    }
                    if max_a > 0.005 && min_a < 0.995 {
                        // Also wake 1-block halo so boundary propagation stays seamless.
                        let by0 = by.saturating_sub(1);
                        let by1 = (by + 1).min(bh_blk - 1);
                        let bx0 = bx.saturating_sub(1);
                        let bx1 = (bx + 1).min(bw_blk - 1);
                        for nby in by0..=by1 {
                            for nbx in bx0..=bx1 {
                                active_blk[nby * bw_blk + nbx] = true;
                            }
                        }
                    }
                }
            }
        }

        for _ in 0..iters {
            for y in 0..lh {
                let row = y * lw;
                let by_off = if use_blocks { (y / 16) * bw_blk } else { 0 };
                for x in 0..lw {
                    if use_blocks && !active_blk[by_off + x / 16] {
                        continue;
                    }
                    let i = row + x;
                    let a0 = alp[i];
                    let a1 = 1.0 - a0;

                    let mut w_sum = 0.0_f32;
                    let mut sum_f = [0.0_f32; 3];
                    let mut sum_b = [0.0_f32; 3];

                    if x > 0 {
                        let ni = i - 1;
                        let wk = (alp[ni] - a0).abs() + REG;
                        w_sum += wk;
                        for c in 0..3 {
                            sum_f[c] += wk * fg[ni][c];
                            sum_b[c] += wk * bg[ni][c];
                        }
                    }
                    if x + 1 < lw {
                        let ni = i + 1;
                        let wk = (alp[ni] - a0).abs() + REG;
                        w_sum += wk;
                        for c in 0..3 {
                            sum_f[c] += wk * fg[ni][c];
                            sum_b[c] += wk * bg[ni][c];
                        }
                    }
                    if y > 0 {
                        let ni = i - lw;
                        let wk = (alp[ni] - a0).abs() + REG;
                        w_sum += wk;
                        for c in 0..3 {
                            sum_f[c] += wk * fg[ni][c];
                            sum_b[c] += wk * bg[ni][c];
                        }
                    }
                    if y + 1 < lh {
                        let ni = i + lw;
                        let wk = (alp[ni] - a0).abs() + REG;
                        w_sum += wk;
                        for c in 0..3 {
                            sum_f[c] += wk * fg[ni][c];
                            sum_b[c] += wk * bg[ni][c];
                        }
                    }

                    let a00 = a0 * a0 + w_sum;
                    let a01 = a0 * a1;
                    let a11 = a1 * a1 + w_sum;
                    let inv_det = 1.0 / (a00 * a11 - a01 * a01).max(1e-10);
                    let obs = img[i];
                    for c in 0..3 {
                        let b0 = a0 * obs[c] + sum_f[c];
                        let b1 = a1 * obs[c] + sum_b[c];
                        fg[i][c] = ((a11 * b0 - a01 * b1) * inv_det).clamp(0.0, 1.0);
                        bg[i][c] = ((a00 * b1 - a01 * b0) * inv_det).clamp(0.0, 1.0);
                    }
                }
            }
        }
    }

    fg
}

fn upsample_rgb_bilinear(
    src: &[[f32; 3]],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<[f32; 3]> {
    let mut dst = vec![[0.0_f32; 3]; dw * dh];
    let sx_scale = sw as f32 / dw.max(1) as f32;
    let sy_scale = sh as f32 / dh.max(1) as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy_scale - 0.5;
        let y0 = (fy.floor().max(0.0) as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let row = y * dw;
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sx_scale - 0.5;
            let x0 = (fx.floor().max(0.0) as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let i00 = y0 * sw + x0;
            let i10 = y0 * sw + x1;
            let i01 = y1 * sw + x0;
            let i11 = y1 * sw + x1;
            for c in 0..3 {
                let top = src[i00][c] * (1.0 - tx) + src[i10][c] * tx;
                let bot = src[i01][c] * (1.0 - tx) + src[i11][c] * tx;
                dst[row + x][c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    dst
}

/// Step C: Multi-level foreground color decontamination + transparency-weighted brightness-adaptive
/// highlight preservation + soft alpha composite over `clean_bg`, while keeping outer non-hero
/// hole boundaries on smooth outward raised-cosine feathering and hero core strictly
/// `patch_alpha = 0` (`0.00 u8` pixel change).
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

    let mut sub_rgb_01 = vec![[0.0_f32; 3]; bn];
    let mut sub_alpha = vec![0.0_f32; bn];
    for ly in 0..bh {
        let gy = by0 as usize + ly;
        for lx in 0..bw {
            let gx = bx0 as usize + lx;
            let gi = gy * wu + gx;
            let li = ly * bw + lx;
            let px = original.get_pixel(gx as u32, gy as u32).0;
            sub_rgb_01[li] = [
                f32::from(px[0]) * (1.0 / 255.0),
                f32::from(px[1]) * (1.0 / 255.0),
                f32::from(px[2]) * (1.0 / 255.0),
            ];
            sub_alpha[li] = plan.hero_alpha[gi];
        }
    }
    let f_est = estimate_foreground_multilevel(&sub_rgb_01, &sub_alpha, bw, bh);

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
                let fe = f_est[li];
                let orig_01 = sub_rgb_01[li];
                // Full multi-level decontamination throughout the high-spill semi-transparent zone
                // (`alpha <= 0.80`), transitioning smoothly to brightness-adaptive highlight
                // preservation as `alpha -> 0.995` (dark hair preserves specular sheen slightly
                // earlier than bright hair/veil, while reaching 0.00 u8 change at `alpha = 0.995`).
                let w_fg = if ha <= 0.80 {
                    1.0_f32
                } else {
                    let t = ((ha - 0.80) / 0.195).clamp(0.0, 1.0);
                    let v = fe[0].max(fe[1]).max(fe[2]);
                    let power = 0.85 + 0.65 * (v / 0.60).clamp(0.0, 1.0);
                    (1.0 - t.powf(power)).clamp(0.0, 1.0)
                };
                let mut comp = [0u8; 3];
                for c in 0..3 {
                    let f_out = (w_fg * fe[c] + (1.0 - w_fg) * orig_01[c]) * 255.0;
                    comp[c] = (ha * f_out + (1.0 - ha) * f32::from(bg[c]))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                let d2 = dist_sq[gi];
                let patch_alpha = if d2 == 0.0 {
                    255
                } else if d2 <= max_d2 {
                    let d = d2.sqrt();
                    if d <= feather_f {
                        let t = (d / feather_f).clamp(0.0, 1.0);
                        let w_cos = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                        (w_cos * 255.0).round().clamp(0.0, 255.0) as u8
                    } else {
                        0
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
