use super::*;

// Frozen pre-parallel preparation loops and composition for bitwise regression checks.
pub(super) fn semantic_arrays(
    ctx: &RefineCtx<'_>,
    sem_keep: &mut [f32],
    clothes_raw: &mut [f32],
    mouth_raw: &mut [f32],
) {
    let edge = ctx.edge;
    let [l, t, r, b] = ctx.rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let ox = (l + ctx.context.origin[0]) as f64;
    let oy = (t + ctx.context.origin[1]) as f64;
    let edge_f = edge as f64;
    for y in 0..edge {
        let gy = oy + (y as f64 + 0.5) * rh / edge_f - 0.5;
        let row = y * edge;
        for x in 0..edge {
            let gx = ox + (x as f64 + 0.5) * rw / edge_f - 0.5;
            let (sk, cl, mo) = eval_semantic_keep(ctx.context, gx, gy, ctx.roi.slot);
            sem_keep[row + x] = sk;
            clothes_raw[row + x] = cl;
            mouth_raw[row + x] = mo;
        }
    }
}

pub(super) fn safety_arrays(
    ctx: &RefineCtx<'_>,
    sem_keep: &[f32],
    geom: &JawSubmentalGeom,
    hands: &[HandCapsule],
    fold_safety: &mut [f32],
    yy_safety: &mut [f32],
    skin_ref_w: &mut [f32],
    raw_yy: &mut [f32],
) {
    let edge = ctx.edge;
    let mask_px = ctx.mask_px;
    for y in 0..edge {
        let py = y as f32 + 0.5;
        let row = y * edge;
        for x in 0..edge {
            let i = row + x;
            let m = mask_px[i];
            let sk = sem_keep[i];
            if m <= 0.02 || sk <= 1e-4 {
                continue;
            }
            let px = x as f32 + 0.5;
            let hk = eval_hand_keep(hands, px, py);
            if hk <= 1e-4 {
                continue;
            }
            let clean = (sk * hk).clamp(0.0, 1.0);
            skin_ref_w[i] = (m * clean).clamp(0.0, 1.0);
            let (bf, by, rib) = geom.eval(px, py);
            fold_safety[i] = (bf * clean).clamp(0.0, 1.0);
            yy_safety[i] = (by * clean).clamp(0.0, 1.0);
            if rib > 1e-4 && m > 0.05 {
                raw_yy[i] = (rib * m * clean).clamp(0.0, 1.0);
            }
        }
    }
}

pub(super) fn refine(ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
    let edge = ctx.edge;
    let n = edge * edge;
    let input_px = ctx.input_px;
    let [l, t, r, b] = ctx.rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let ox = (l + ctx.context.origin[0]) as f64;
    let oy = (t + ctx.context.origin[1]) as f64;
    let edge_f = edge as f64;
    let mut sem_keep = vec![0.0f32; n];
    let mut clothes_raw = vec![0.0f32; n];
    let mut mouth_raw = vec![0.0f32; n];
    semantic_arrays(ctx, &mut sem_keep, &mut clothes_raw, &mut mouth_raw);
    let clothes_dil = dilate_blur_2d(&clothes_raw, edge, 3, 2);
    let mouth_dil = dilate_blur_2d(&mouth_raw, edge, 3, 2);
    for i in 0..n {
        if sem_keep[i] <= 0.0 {
            continue;
        }
        let cl_b = 1.0 - smoothstep(0.02, 0.30, clothes_dil[i]);
        let mo_b = 1.0 - smoothstep(0.02, 0.30, mouth_dil[i]);
        sem_keep[i] *= cl_b * mo_b;
    }
    let Some(lm) = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, edge) else {
        for i in 0..n {
            let keep = sem_keep[i];
            if keep < 1.0 {
                let p = i * 3;
                delta_512[p] *= keep;
                delta_512[p + 1] *= keep;
                delta_512[p + 2] *= keep;
            }
        }
        return None;
    };
    let Some(geom) = JawSubmentalGeom::from_landmarks(&lm) else {
        return None;
    };
    HeadRollBelt::KeepBelow {
        v_zero: 0.0,
        v_full: geom.mouth_proj,
    }
    .apply(&geom.frame, edge, delta_512);
    let hands = hand_capsules(
        ctx.context,
        ctx.roi,
        |src_xy| {
            let uv = ctx.context.source_to_output(src_xy)?;
            let gx = uv[0] * ctx.context.canvas.0 as f64;
            let gy = uv[1] * ctx.context.canvas.1 as f64;
            Some([
                ((gx - ox) * edge_f / rw) as f32,
                ((gy - oy) * edge_f / rh) as f32,
            ])
        },
        geom.jaw_w,
    );
    let mut fold_safety = vec![0.0f32; n];
    let mut yy_safety = vec![0.0f32; n];
    let mut skin_ref_w = vec![0.0f32; n];
    let mut raw_yy = vec![0.0f32; n];
    safety_arrays(
        ctx,
        &sem_keep,
        &geom,
        &hands,
        &mut fold_safety,
        &mut yy_safety,
        &mut skin_ref_w,
        &mut raw_yy,
    );
    let mut cur_rgb = vec![0.0f32; n * 3];
    for i in 0..n {
        let p = i * 3;
        let fs = fold_safety[i];
        for c in 0..3 {
            cur_rgb[p + c] = (input_px[p + c] + delta_512[p + c] * fs).clamp(0.0, 1.0);
        }
    }
    let r_fine = (geom.jaw_w * 0.032).round().clamp(4.0, 12.0) as usize;
    let r_wide = (geom.jaw_w * 0.16).round().clamp(18.0, 48.0) as usize;
    let (fine_rgb, fine_den) = normalized_masked_blur_rgb(&cur_rgb, &skin_ref_w, edge, r_fine);
    let (wide_rgb, wide_den) = normalized_masked_blur_rgb(&cur_rgb, &skin_ref_w, edge, r_wide);
    for i in 0..n {
        let fs = fold_safety[i];
        let p = i * 3;
        if fs <= 1e-4 {
            delta_512[p] = 0.0;
            delta_512[p + 1] = 0.0;
            delta_512[p + 2] = 0.0;
            continue;
        }
        let mut r = cur_rgb[p];
        let mut g = cur_rgb[p + 1];
        let mut b = cur_rgb[p + 2];
        if fine_den[i] > 1e-4 && wide_den[i] > 1e-4 {
            let fine_y = luma(fine_rgb[p], fine_rgb[p + 1], fine_rgb[p + 2]).max(0.04);
            let (wr, wg, wb) = (wide_rgb[p], wide_rgb[p + 1], wide_rgb[p + 2]);
            let wide_y = luma(wr, wg, wb).max(0.04);
            let deficit = (wide_y - fine_y).max(0.0);
            if deficit > 1e-4 {
                let cliff_keep = sunlit_cliff_keep(deficit, 0.28, 0.20);
                let lift_y = (deficit * 0.72 * cliff_keep * fs).clamp(0.0, 0.22);
                r = (r + lift_y * (wr / wide_y)).clamp(0.0, 1.0);
                g = (g + lift_y * (wg / wide_y)).clamp(0.0, 1.0);
                b = (b + lift_y * (wb / wide_y)).clamp(0.0, 1.0);
            }
        }
        delta_512[p] = (r - input_px[p]) * fs;
        delta_512[p + 1] = (g - input_px[p + 1]) * fs;
        delta_512[p + 2] = (b - input_px[p + 2]) * fs;
    }
    let mut neck_sum = 0.0f32;
    let mut neck_cnt = 0u32;
    for i in 0..n {
        if skin_ref_w[i] > 0.5 && yy_safety[i] > 0.25 {
            let p = i * 3;
            let y = luma(cur_rgb[p], cur_rgb[p + 1], cur_rgb[p + 2]);
            if y > 0.14 && y < 0.88 {
                neck_sum += y;
                neck_cnt += 1;
            }
        }
    }
    let neck_ref_y = if neck_cnt >= 16 {
        neck_sum / neck_cnt as f32
    } else {
        0.48
    };
    let mut blurred = box_blur_gray_2d(&raw_yy, edge, 3);
    for i in 0..n {
        let p = i * 3;
        let px_y = luma(cur_rgb[p], cur_rgb[p + 1], cur_rgb[p + 2]);
        let headroom = smoothstep(0.14, 0.46, px_y)
            * (0.55 + 0.45 * smoothstep(neck_ref_y * 0.70, neck_ref_y * 1.05, px_y));
        let v = (blurred[i] * yy_safety[i] * headroom).clamp(0.0, 1.0);
        blurred[i] = if v < 1e-4 { 0.0 } else { v };
    }
    Some(blurred)
}
