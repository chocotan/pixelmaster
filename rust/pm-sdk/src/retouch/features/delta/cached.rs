use super::*;

/// Project cached 512x512 (or 256x256) feature deltas onto a clipped full-resolution region tile.
/// Samples using full-ROI UV coordinates so adjacent tiles are sub-pixel seamless without
/// expanding the region cache beyond its requested viewport bounds.
pub(in crate::retouch) fn sparse_deltas_from_cached(
    cache: &Cache,
    stage: usize,
    cached_deltas: &[CachedFeatureDelta512],
    cancel: &CancellationToken,
) -> Result<Vec<SparseDeltaPatch>> {
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let normalize_multi_roi = matches!(
        stage_id.spec().exec,
        ExecKind::RoiPatch {
            normalize_multi_roi: true,
            ..
        }
    );
    let rois = context.rois(stage);
    let is_qsf_multi = matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand) && rois.len() > 1;
    let do_feather = stage_id == StageId::ArmpitFold
        || ((normalize_multi_roi || matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand)) && rois.len() > 1);
    let origin = context.origin;
    let (w, h) = (cache.base.width, cache.base.height);
    let reg_x0 = origin[0];
    let reg_y0 = origin[1];
    let reg_x1 = reg_x0 + w;
    let reg_y1 = reg_y0 + h;
    let mut patches = Vec::new();
    let mut patch_meta = Vec::new();
    let mut qsf_weights: Vec<Vec<f32>> = Vec::new();
    let projection_started = Instant::now();
    for entry in cached_deltas {
        cancel.check()?;
        let Some(&roi) = rois.get(entry.roi_idx) else {
            continue;
        };
        let role_scale = context.slot_stage_scale(roi.slot, stage_id);
        if role_scale <= 1e-4 {
            continue;
        }
        let [rl, rt, rr, rb] = roi.rect;
        if rr <= rl || rb <= rt {
            continue;
        }
        let cl = rl.max(reg_x0);
        let ct = rt.max(reg_y0);
        let cr = rr.min(reg_x1);
        let cb = rb.min(reg_y1);
        if cr <= cl || cb <= ct {
            continue;
        }
        let edge = entry.edge;
        let edge_f = edge as f64;
        let max_e = edge.saturating_sub(1);
        let full_rw = (rr - rl) as usize;
        let full_rh = (rb - rt) as usize;
        let full_rw_f = full_rw as f64;
        let full_rh_f = full_rh as f64;
        let cw = (cr - cl) as usize;
        let ch = (cb - ct) as usize;
        let off_x = (cl - rl) as usize;
        let off_y = (ct - rt) as usize;

        let mut x0s = Vec::with_capacity(cw);
        let mut x1s = Vec::with_capacity(cw);
        let mut xts = Vec::with_capacity(cw);
        for dx in 0..cw {
            let full_lx = off_x + dx;
            let fx = ((full_lx as f64 + 0.5) * edge_f / full_rw_f - 0.5).clamp(0.0, max_e as f64);
            let ix0 = fx.floor() as usize;
            x0s.push(ix0);
            x1s.push((ix0 + 1).min(max_e));
            xts.push((fx - ix0 as f64) as f32);
        }
        let bw_f = (full_rw as f32 * 0.12).max(2.0);
        let bh_f = (full_rh as f32 * 0.12).max(2.0);
        let delta_512 = &entry.delta_512;
        let mask_px = &entry.mask_512;

        let mut delta_clip = vec![0.0f32; cw * ch * 3];
        let mut body_mask_clip = if stage_id == StageId::BodyNeutralGray
            || (stage_id == StageId::FaceBlemish && entry.multihead_masks_512.is_some())
        {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut wocan_mask_clip = if entry.wocan_512.is_some() {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut multihead_masks_clip = if entry.multihead_masks_512.is_some() {
            Some(vec![0.0f32; cw * ch * 3])
        } else {
            None
        };
        let mut high_freq_clip = if entry.high_freq_512.is_some() {
            Some(vec![0.0f32; cw * ch * 3])
        } else {
            None
        };
        if let (Some(mm_clip), Some(hf_clip), Some(mm_512), Some(hf_512)) = (
            &mut multihead_masks_clip,
            &mut high_freq_clip,
            entry.multihead_masks_512.as_deref(),
            entry.high_freq_512.as_deref(),
        ) {
            let mut bm_fallback = Vec::new();
            let bm_slice = body_mask_clip.as_deref_mut().unwrap_or(&mut bm_fallback);
            let has_bm = bm_slice.len() == cw * ch;
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(mm_clip.par_chunks_exact_mut(cw * 3))
                .zip(hf_clip.par_chunks_exact_mut(cw * 3))
                .enumerate()
                .for_each(|(dy, ((d_row, m_row), h_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5)
                        .clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let d_top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let d_bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = d_top * ity + d_bot * ty;

                            let m_top = mm_512[i00 + c] * itx + mm_512[i10 + c] * tx;
                            let m_bot = mm_512[i01 + c] * itx + mm_512[i11 + c] * tx;
                            m_row[dst + c] = (m_top * ity + m_bot * ty).clamp(0.0, 1.0);

                            let h_top = hf_512[i00 + c] * itx + hf_512[i10 + c] * tx;
                            let h_bot = hf_512[i01 + c] * itx + hf_512[i11 + c] * tx;
                            h_row[dst + c] = h_top * ity + h_bot * ty;
                        }
                    }
                });
            if has_bm {
                bm_slice
                    .par_chunks_exact_mut(cw)
                    .enumerate()
                    .for_each(|(dy, bm_row)| {
                        let full_ly = off_y + dy;
                        let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5)
                            .clamp(0.0, max_e as f64);
                        let iy0 = fy.floor() as usize;
                        let iy1 = (iy0 + 1).min(max_e);
                        let ty = (fy - iy0 as f64) as f32;
                        let ity = 1.0 - ty;
                        let row0 = iy0 * edge;
                        let row1 = iy1 * edge;
                        for dx in 0..cw {
                            let ix0 = x0s[dx];
                            let ix1 = x1s[dx];
                            let m00 = mask_px[row0 + ix0];
                            let m10 = mask_px[row0 + ix1];
                            let m01 = mask_px[row1 + ix0];
                            let m11 = mask_px[row1 + ix1];
                            if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                                continue;
                            }
                            let tx = xts[dx];
                            let itx = 1.0 - tx;
                            bm_row[dx] = ((m00 * itx + m10 * tx) * ity
                                + (m01 * itx + m11 * tx) * ty)
                                .clamp(0.0, 1.0);
                        }
                    });
            }
        } else if let Some(bm) = &mut body_mask_clip {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(bm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, bm_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5)
                        .clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let wy = if do_feather {
                        let dy_e = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
                        let t_y = (dy_e / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        if mask_val <= 0.0 {
                            continue;
                        }
                        // The live body-gray projection also checks the target pixel. An
                        // interpolated mask can cross a garment or another person's boundary.
                        if stage_id == StageId::BodyNeutralGray
                            && context.allowed((cl + dx as u32) as f64, (ct + dy as u32) as f64, roi) <= 0.0
                        {
                            continue;
                        }
                        let feather = if do_feather {
                            let full_lx = off_x + dx;
                            let dx_e = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
                            let t_x = (dx_e / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * feather;
                        }
                        bm_row[dx] = mask_val * feather;
                    }
                });
        } else if let Some(wm) = &mut wocan_mask_clip {
            let w_src = entry.wocan_512.as_deref().unwrap();
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(wm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, w_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5)
                        .clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let wy = if do_feather {
                        let dy_e = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
                        let t_y = (dy_e / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        let alpha = endpoint_alpha(stage_id, mask_val);
                        if alpha <= 0.0 {
                            continue;
                        }
                        let feather = if do_feather {
                            let full_lx = off_x + dx;
                            let dx_e = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
                            let t_x = (dx_e / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let weight = alpha * feather;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * weight;
                        }
                        let w00 = w_src[row0 + ix0];
                        let w10 = w_src[row0 + ix1];
                        let w01 = w_src[row1 + ix0];
                        let w11 = w_src[row1 + ix1];
                        w_row[dx] = ((w00 * itx + w10 * tx) * ity + (w01 * itx + w11 * tx) * ty)
                            .clamp(0.0, 1.0);
                    }
                });
        } else {
            let clip_rect_pre = [cl - reg_x0, ct - reg_y0, cr - reg_x0, cb - reg_y0];
            let target_gate_clip: Option<Vec<u8>> = if matches!(
                roi.mode,
                MaskMode::EyelidCrease | MaskMode::BodySkinFillInkHoles | MaskMode::FootLowerLegClean(_)
                    | MaskMode::StretchMarks | MaskMode::ArmpitFold | MaskMode::ClavicleChest
            ) {
                let mut g = vec![1u8; cw * ch];
                let ox = (clip_rect_pre[0] + origin[0]) as f64;
                let oy = (clip_rect_pre[1] + origin[1]) as f64;
                g.par_chunks_exact_mut(cw).enumerate().for_each(|(dy, row)| {
                    let gy = oy + dy as f64;
                    for (dx, dst) in row.iter_mut().enumerate() {
                        let gx = ox + dx as f64;
                        let pt = context.semantic_point(gx, gy);
                        let allow = match roi.mode {
                            MaskMode::FootLowerLegClean(side) => pt.foot_output_allowed(roi.slot, side, gx, gy),
                            MaskMode::StretchMarks => pt.stretch_allowed(roi.slot),
                            MaskMode::ArmpitFold => pt.armpit_allowed(roi.slot),
                            MaskMode::ClavicleChest => pt.clavicle_parts(roi.slot).0,
                            MaskMode::EyelidCrease => {
                                !(pt.mask(roi.slot, 15) > 0.18
                                    || pt.mask(roi.slot, 16) > 0.12
                                    || pt.mask(roi.slot, 6) > 0.45
                                    || pt.mask(roi.slot, 3) < 0.15)
                            }
                            MaskMode::BodySkinFillInkHoles => pt.tattoo_allowed(roi.slot),
                            _ => true,
                        };
                        *dst = u8::from(allow);
                    }
                });
                Some(g)
            } else {
                None
            };
            upsample_standard_patch(
                &UpsampleStdParams {
                    stage_id,
                    edge,
                    full_rw,
                    full_rh,
                    cw,
                    ch,
                    off_x,
                    off_y,
                    bw_f,
                    bh_f,
                    do_feather,
                    is_qsf_multi,
                    mask_px,
                    delta_512,
                    gate_roi: target_gate_clip.as_deref(),
                    x0s: &x0s,
                    x1s: &x1s,
                    xts: &xts,
                },
                &mut delta_clip,
                &mut qsf_weights,
            );
            if matches!(stage_id, StageId::FaceDeoil | StageId::FaceMole) && full_rw.max(full_rh) > edge {
                let src = if let Some(base_rgb) = cache.base_rgb_f32.as_deref() {
                    qyg_hd_glint::HdSourceCanvas::RgbF32 {
                        rgb: base_rgb,
                        canvas_w: w as usize,
                    }
                } else {
                    qyg_hd_glint::HdSourceCanvas::RgbaU8 {
                        rgba: &cache.base.rgba,
                        canvas_w: w as usize,
                    }
                };
                if stage_id == StageId::FaceDeoil {
                    qyg_hd_glint::apply_qyg_hd_glint_to_patch(
                        &mut delta_clip,
                        src,
                        clip_rect_pre,
                        off_x,
                        off_y,
                        full_rw,
                        full_rh,
                        edge,
                        &x0s,
                        &x1s,
                        &xts,
                    );
                } else {
                    qyg_hd_glint::apply_quzhi_hd_dark_core_to_patch(
                        &mut delta_clip,
                        src,
                        clip_rect_pre,
                        off_x,
                        off_y,
                        full_rw,
                        full_rh,
                        edge,
                        &x0s,
                        &x1s,
                        &xts,
                    );
                }
            }
        }
        let clip_rect = [cl - reg_x0, ct - reg_y0, cr - reg_x0, cb - reg_y0];
        if stage_id == StageId::DoubleChin {
            let mut safety = vec![0.0f32; cw * ch];
            crate::retouch::refiners::face_double_chin::apply_sxb_target_safety_gate(
                context,
                roi,
                clip_rect,
                &mut delta_clip,
                wocan_mask_clip.as_deref_mut(),
                &mut safety,
            );
            body_mask_clip = Some(safety);
        } else if stage_id == StageId::GlassesGlare {
            crate::retouch::refiners::face_eyes::apply_yjfg_target_pupil_gate(
                context,
                roi,
                clip_rect,
                &cache.base.rgba,
                cache.base.width,
                &mut delta_clip,
            );
        }
        if role_scale < 0.9999 {
            for v in &mut delta_clip {
                *v *= role_scale;
            }
            if stage_id != StageId::FaceBlemish {
                if let Some(bm) = &mut body_mask_clip {
                    for v in bm {
                        *v *= role_scale;
                    }
                }
            }
            if let Some(mm) = &mut multihead_masks_clip {
                for v in mm {
                    *v *= role_scale;
                }
            }
        }
        patch_meta.push(PatchOverlapMeta {
            rect: clip_rect,
            off_x,
            off_y,
            full_rw,
            full_rh,
        });
        patches.push(SparseDeltaPatch {
            rect: clip_rect,
            delta: delta_clip,
            body_mask: body_mask_clip,
            wocan_mask: wocan_mask_clip,
            multihead_masks: multihead_masks_clip,
            high_freq_rgb: high_freq_clip,
        });
    }
    trace_cpu_phase(stage_id, "delta_projection_cached", projection_started, 0.0);
    let normalize_started = Instant::now();
    if is_qsf_multi {
        normalize_qsf_patches(&mut patches, &qsf_weights);
    } else {
        normalize_overlapping_patches(&mut patches, &patch_meta, do_feather);
    }
    trace_cpu_phase(stage_id, "overlap_normalize_cached", normalize_started, 0.0);
    Ok(patches)
}
