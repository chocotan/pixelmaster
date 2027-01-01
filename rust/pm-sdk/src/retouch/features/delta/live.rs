use super::*;

#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn sparse_deltas(
    model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&ModelOutputServices>,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    completed: &mut Vec<CachedFeatureDelta512>,
    raw_wrinkles: Option<(&mut HashMap<u64, Vec<f32>>, u64)>,
    cancel: &CancellationToken,
) -> Result<(Vec<SparseDeltaPatch>, Vec<CachedFeatureDelta512>)> {
    let w = cache.base.width;
    let rois = cache
        .features
        .as_ref()
        .context("missing feature mask context")?
        .rois(stage)
        .to_vec();
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let (edge, normalize_multi_roi) = match stage_id.spec().exec {
        ExecKind::RoiPatch { .. } if stage_id.spec().square_edge().is_none() =>
            anyhow::bail!("Aligned142 requires native Textured composition"),
        ExecKind::RoiPatch {
            edge,
            normalize_multi_roi,
        } => (edge, normalize_multi_roi),
        ExecKind::TiledFullFrame { .. } => (512, false),
    };
    let rois_len = rois.len();
    let is_qsf_multi = matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand) && rois_len > 1;
    let do_feather = stage_id == StageId::ArmpitFold
        || ((normalize_multi_roi || matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand)) && rois_len > 1);
    let mut patches = Vec::with_capacity(rois_len);
    let mut patch_meta = Vec::with_capacity(rois_len);
    let mut qsf_weights: Vec<Vec<f32>> = if is_qsf_multi {
        Vec::with_capacity(rois_len)
    } else {
        Vec::new()
    };
    let computed_rois = collect_or_compute_rois_512(
        model,
        outputs,
        cache,
        &rois,
        RoiRequest {
            stage: stage_id,
            edge,
            strengths,
            sub,
            running_rgb,
            need_gate: true,
            cancel,
        },
        completed,
        raw_wrinkles,
    )?;
    let projection_started = Instant::now();
    for ComputedRoi512 {
        entry_idx,
        roi,
        rect,
        mask_ref: cached_mask,
    } in computed_rois
    {
        cancel.check()?;
        let [l, t, r, b] = rect;
        let entry = &completed[entry_idx];
        let delta_512 = &entry.delta_512;
        let wocan_512 = entry.wocan_512.as_deref();

        let rw = (r - l) as usize;
        let rh = (b - t) as usize;
        let area = PatchOverlapMeta {
            rect,
            off_x: 0,
            off_y: 0,
            full_rw: rw,
            full_rh: rh,
        };
        if stage_id == StageId::FaceBlemish && entry.multihead_masks_512.is_some() {
            let scale = entry.role_scale(cache.features.as_ref(), stage_id);
            if scale > 1e-4 {
                patches.push(blemish::project(
                    entry,
                    area,
                    Some(&cached_mask.gate_roi),
                    scale,
                )?);
                patch_meta.push(area);
            }
            continue;
        }
        let mut delta_roi = vec![0.0f32; rw * rh * 3];
        let mut body_mask_roi = if stage_id == StageId::BodyNeutralGray {
            Some(vec![0.0f32; rw * rh])
        } else {
            None
        };
        let mut wocan_mask_roi = if wocan_512.is_some() {
            Some(vec![0.0f32; rw * rh])
        } else {
            None
        };
        let mask_px = cached_mask.mask_512.pixels();
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        let max_e = edge - 1;

        // Precompute x upsampling indices/weights once
        let mut x0s = Vec::with_capacity(rw);
        let mut x1s = Vec::with_capacity(rw);
        let mut xts = Vec::with_capacity(rw);
        for lx in 0..rw {
            let fx = ((lx as f64 + 0.5) * edge_f / rw_f - 0.5).clamp(0.0, max_e as f64);
            let ix0 = fx.floor() as usize;
            x0s.push(ix0);
            x1s.push((ix0 + 1).min(max_e));
            xts.push((fx - ix0 as f64) as f32);
        }
        let bw_f = feather_width_px(rw);
        let bh_f = feather_width_px(rh);

        let gate_roi = &cached_mask.gate_roi;
        let delta_512_ref = delta_512.as_ref();
        if let Some(bm) = &mut body_mask_roi {
            delta_roi
                .par_chunks_exact_mut(rw * 3)
                .zip(bm.par_chunks_exact_mut(rw))
                .enumerate()
                .for_each(|(ly, (d_row, bm_row))| {
                    let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let gate_row = ly * rw;
                    let wy = if do_feather {
                        let dy = (ly as f32 + 0.5).min((rh - ly) as f32 - 0.5);
                        let t_y = (dy / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for lx in 0..rw {
                        if gate_roi[gate_row + lx] == 0 {
                            continue;
                        }
                        let ix0 = x0s[lx];
                        let ix1 = x1s[lx];
                        let tx = xts[lx];
                        let itx = 1.0 - tx;
                        let feather = if do_feather {
                            let dx = (lx as f32 + 0.5).min((rw - lx) as f32 - 0.5);
                            let t_x = (dx / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = lx * 3;
                        for c in 0..3 {
                            let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                            let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * feather;
                        }
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        bm_row[lx] =
                            ((m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty) * feather;
                    }
                });
        } else {
            let wocan_512_ref = wocan_512;
            if let Some(wm) = &mut wocan_mask_roi {
                let w_src = wocan_512_ref.unwrap();
                delta_roi
                    .par_chunks_exact_mut(rw * 3)
                    .zip(wm.par_chunks_exact_mut(rw))
                    .enumerate()
                    .for_each(|(ly, (d_row, w_row))| {
                        let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                        let iy0 = fy.floor() as usize;
                        let iy1 = (iy0 + 1).min(max_e);
                        let ty = (fy - iy0 as f64) as f32;
                        let ity = 1.0 - ty;
                        let row0 = iy0 * edge;
                        let row1 = iy1 * edge;
                        let gate_row = ly * rw;
                        let wy = if do_feather {
                            let dy = (ly as f32 + 0.5).min((rh - ly) as f32 - 0.5);
                            let t_y = (dy / bh_f).clamp(0.0, 1.0);
                            t_y * t_y * (3.0 - 2.0 * t_y)
                        } else {
                            1.0
                        };
                        for lx in 0..rw {
                            if gate_roi[gate_row + lx] == 0 {
                                continue;
                            }
                            let ix0 = x0s[lx];
                            let ix1 = x1s[lx];
                            let tx = xts[lx];
                            let itx = 1.0 - tx;
                            let m00 = mask_px[row0 + ix0];
                            let m10 = mask_px[row0 + ix1];
                            let m01 = mask_px[row1 + ix0];
                            let m11 = mask_px[row1 + ix1];
                            let mask_val =
                                (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                            let alpha = endpoint_alpha(stage_id, mask_val);
                            if alpha <= 0.0 {
                                continue;
                            }
                            let feather = if do_feather {
                                let dx = (lx as f32 + 0.5).min((rw - lx) as f32 - 0.5);
                                let t_x = (dx / bw_f).clamp(0.0, 1.0);
                                (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                            } else {
                                1.0
                            };
                            let weight = alpha * feather;
                            let i00 = (row0 + ix0) * 3;
                            let i10 = (row0 + ix1) * 3;
                            let i01 = (row1 + ix0) * 3;
                            let i11 = (row1 + ix1) * 3;
                            let dst = lx * 3;
                            for c in 0..3 {
                                let top =
                                    delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                                let bot =
                                    delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                                d_row[dst + c] = (top * ity + bot * ty) * weight;
                            }
                            let w00 = w_src[row0 + ix0];
                            let w10 = w_src[row0 + ix1];
                            let w01 = w_src[row1 + ix0];
                            let w11 = w_src[row1 + ix1];
                            w_row[lx] = ((w00 * itx + w10 * tx) * ity
                                + (w01 * itx + w11 * tx) * ty)
                                .clamp(0.0, 1.0);
                        }
                    });
            } else {
                upsample_standard_patch(
                    &UpsampleStdParams {
                        stage_id,
                        edge,
                        full_rw: rw,
                        full_rh: rh,
                        cw: rw,
                        ch: rh,
                        off_x: 0,
                        off_y: 0,
                        bw_f,
                        bh_f,
                        do_feather,
                        is_qsf_multi,
                        mask_px,
                        delta_512: delta_512_ref,
                        gate_roi: Some(gate_roi.as_slice()),
                        x0s: &x0s,
                        x1s: &x1s,
                        xts: &xts,
                    },
                    &mut delta_roi,
                    &mut qsf_weights,
                );
                if matches!(stage_id, StageId::FaceDeoil | StageId::FaceMole) && rw.max(rh) > edge {
                    let src = if let Some(full_rgb) = running_rgb {
                        qyg_hd_glint::HdSourceCanvas::RgbF32 {
                            rgb: full_rgb,
                            canvas_w: w as usize,
                        }
                    } else if let Some(base_rgb) = cache.base_rgb_f32.as_deref() {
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
                            &mut delta_roi,
                            src,
                            rect,
                            0,
                            0,
                            rw,
                            rh,
                            edge,
                            &x0s,
                            &x1s,
                            &xts,
                        );
                    } else {
                        qyg_hd_glint::apply_quzhi_hd_dark_core_to_patch(
                            &mut delta_roi,
                            src,
                            rect,
                            0,
                            0,
                            rw,
                            rh,
                            edge,
                            &x0s,
                            &x1s,
                            &xts,
                        );
                    }
                }
            }
        }
        if stage_id == StageId::DoubleChin {
            let mut safety = vec![0.0f32; rw * rh];
            let context = cache
                .features
                .as_ref()
                .context("missing feature mask context")?;
            crate::retouch::refiners::face_double_chin::apply_sxb_target_safety_gate(
                context,
                roi,
                rect,
                &mut delta_roi,
                wocan_mask_roi.as_deref_mut(),
                &mut safety,
            );
            body_mask_roi = Some(safety);
        } else if stage_id == StageId::GlassesGlare {
            let context = cache
                .features
                .as_ref()
                .context("missing feature mask context")?;
            crate::retouch::refiners::face_eyes::apply_yjfg_target_pupil_gate(
                context,
                roi,
                rect,
                &cache.base.rgba,
                cache.base.width,
                &mut delta_roi,
            );
        }
        patch_meta.push(area);
        patches.push(SparseDeltaPatch {
            rect,
            delta: delta_roi,
            body_mask: body_mask_roi,
            wocan_mask: wocan_mask_roi,
            multihead_masks: None,
            high_freq_rgb: None,
        });
    }
    trace_cpu_phase(stage_id, "delta_projection", projection_started, 0.0);
    let normalize_started = Instant::now();
    if is_qsf_multi {
        normalize_qsf_patches(&mut patches, &qsf_weights);
    } else {
        normalize_overlapping_patches(&mut patches, &patch_meta, do_feather);
    }
    trace_cpu_phase(stage_id, "overlap_normalize", normalize_started, 0.0);
    Ok((patches, std::mem::take(completed)))
}
