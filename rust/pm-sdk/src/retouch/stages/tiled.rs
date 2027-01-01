use super::*;

/// Crop a rectangle `[left, top, right, bottom]` directly from a live full-frame `running_rgb`.
fn crop_running_rgb_rect(running_rgb: &[f32], full_w: usize, rect: [u32; 4]) -> Result<SourceRgb> {
    let [left, top, right, bottom] = rect;
    let w = (right - left) as usize;
    let h = (bottom - top) as usize;
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in top..bottom {
        let start = (y as usize * full_w + left as usize) * 3;
        rgb.extend_from_slice(&running_rgb[start..start + w * 3]);
    }
    SourceRgb::new(w, h, rgb)
}

/// Streaming ordered input builder for giant >20MP exports: applies every active earlier
/// same-domain stage in `EXEC_ORDER` (both Full Tiled and Sparse ROI) row-by-row up to `stop_stage`.
#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn stage_input_ordered(
    base: &Frame,
    context: Option<&features::Context>,
    stages: &mut [Option<Stage>; COUNT],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    stop_stage: usize,
    rect: [u32; 4],
) -> Result<SourceRgb> {
    let [left, top, right, bottom] = rect;
    let w = (right - left) as usize;
    let stop_stage = registry::input_anchor(stop_stage);
    let stop_dom = stage_domains(stop_stage);
    let mut rgb = Vec::with_capacity(w * (bottom - top) as usize * 3);
    for y in top..bottom {
        let start = (y as usize * base.width as usize + left as usize) * 4;
        let mut row: Vec<f32> = base.rgba[start..start + w * 4]
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect();
        let row_off = (y as usize * base.width as usize + left as usize) * 3;
        let mut restore = makeup_protect::GroupRestore::default();
        for &earlier in &EXEC_ORDER {
            if earlier == stop_stage {
                break;
            }
            let deg = strengths[earlier];
            if deg != 0.0 && stage_domains(earlier).intersects(stop_dom) {
                restore.begin(earlier, strengths, context, &row);
                let is_full = matches!(
                    stages[earlier].as_ref().map(|s| &s.data),
                    Some(StageData::Full(_))
                );
                if is_full {
                    apply_single_full_stage_slice(
                        &mut row,
                        earlier,
                        &mut stages[earlier],
                        skin_masks,
                        deg,
                        row_off,
                    )?;
                } else if let Some(Stage {
                    data: StageData::Sparse(patches),
                    ..
                }) = stages[earlier].as_ref()
                {
                    apply_sparse_patches_row(&mut row, y, left, w, earlier, patches, deg, sub);
                }
            }
            restore.finish(
                earlier, context, &mut row, &base.rgba[start..start + w * 4],
                w, [left as usize, y as usize],
            );
        }
        rgb.extend(row);
    }
    SourceRgb::new(w, (bottom - top) as usize, rgb)
}
pub(in crate::retouch) fn block_has_active_mask(
    skin_mask: &Option<Pixels>,
    width: usize,
    height: usize,
    origin: [u32; 2],
    x: u32,
    y: u32,
    x_end: u32,
    y_end: u32,
    pad: u32,
    feature_rects: &[[u32; 4]],
) -> bool {
    let bx0 = x.saturating_sub(pad);
    let by0 = y.saturating_sub(pad);
    let bx1 = (x_end + pad).min(width as u32);
    let by1 = (y_end + pad).min(height as u32);
    let gx0 = origin[0] + bx0;
    let gy0 = origin[1] + by0;
    let gx1 = origin[0] + bx1;
    let gy1 = origin[1] + by1;
    if feature_rects
        .iter()
        .any(|r| r[2] > gx0 && r[0] < gx1 && r[3] > gy0 && r[1] < gy1)
    {
        return true;
    }
    let Some(Pixels::Memory(mask)) = skin_mask else {
        return true;
    };
    for py in by0 as usize..by1 as usize {
        let row = &mask[py * width + bx0 as usize..py * width + bx1 as usize];
        if row.iter().any(|&v| v > 0.0) {
            return true;
        }
    }
    false
}
pub(in crate::retouch) struct TiledBlockCtx<'a> {
    pub(in crate::retouch) geom_key: &'a str,
    pub(in crate::retouch) upstream_bits: &'a [u32],
    pub(in crate::retouch) full_w: u32,
    pub(in crate::retouch) full_h: u32,
    pub(in crate::retouch) hits: &'a HashMap<TiledBlockKey, std::sync::Arc<Vec<f32>>>,
    pub(in crate::retouch) new_blocks: Vec<(TiledBlockKey, std::sync::Arc<Vec<f32>>)>,
}

pub(in crate::retouch) fn tiled_endpoint(
    model: &mut RetouchEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    need_rect: Option<[u32; 4]>,
    future_halo: u32,
    feature_rects: &[[u32; 4]],
    mut block_ctx: Option<&mut TiledBlockCtx<'_>>,
    cancel: &CancellationToken,
) -> Result<Pixels> {
    let (width, height) = (cache.base.width, cache.base.height);
    let n = (width as usize)
        .checked_mul(height as usize)
        .context("retouch extent overflow")?;
    anyhow::ensure!(
        cache.base.rgba.len() == n * 4,
        "retouch frame extent mismatch"
    );
    let mut pixels = Pixels::new(n * 3)?;
    let mask_idx = StageId::from_index(stage)
        .and_then(|id| match id.spec().exec {
            ExecKind::TiledFullFrame { mask_slot } => Some(mask_slot.index()),
            ExecKind::RoiPatch { .. } => None,
        })
        .unwrap_or(SkinMaskSlot::FaceSkin.index());

    let fetch_rect = |cache: &mut Cache, rect: [u32; 4]| -> Result<SourceRgb> {
        if let Some(full) = running_rgb {
            crop_running_rgb_rect(full, width as usize, rect)
        } else {
            stage_input_ordered(
                &cache.base,
                cache.features.as_ref(),
                &mut cache.stages,
                &mut cache.skin_masks,
                strengths,
                sub,
                stage,
                rect,
            )
        }
    };

    // Match the admitted BFC bound on both axes. A narrow, long crop is not
    // equivalent to one tile with the same area. Use real neighbouring pixels
    // for short edge windows, never an extra synthetic calibration run.
    let [nl, nt, nr, nb] = need_rect.unwrap_or([0, 0, width, height]);
    let gpu = model.prefers_cuda();
    let expand = |start: u32, end: u32, extent: u32| {
        let edge = (CORE + 2 * HALO).min(extent);
        if gpu && end.saturating_sub(start) <= edge {
            let left = start.min(extent - edge);
            (left, left + edge)
        } else {
            (start, end)
        }
    };
    let (pad_l, pad_r) = expand(nl.saturating_sub(HALO), (nr + HALO).min(width), width);
    let (pad_t, pad_b) = expand(nt.saturating_sub(HALO), (nb + HALO).min(height), height);
    let fits_single_pass = (pad_r - pad_l).max(pad_b - pad_t) <= CORE + 2 * HALO;
    if nr > nl && nb > nt && fits_single_pass {
        cancel.check()?;
        let active = block_has_active_mask(
            &cache.skin_masks[mask_idx],
            width as usize,
            height as usize,
            cache.origin,
            nl,
            nt,
            nr,
            nb,
            future_halo,
            feature_rects,
        );
        if !active {
            let passthrough = fetch_rect(cache, [nl, nt, nr, nb])?;
            let len = (nr - nl) as usize;
            let src = passthrough.pixels();
            for py in nt..nb {
                let from = (py - nt) as usize * len * 3;
                pixels.write(
                    (py as usize * width as usize + nl as usize) * 3,
                    &src[from..from + len * 3],
                )?;
            }
            return Ok(pixels);
        }
        let source = fetch_rect(cache, [pad_l, pad_t, pad_r, pad_b])?;
        let prepared = model.prepare(&source)?;
        let endpoint = prepared.endpoint().pixels();
        let tile_width = (pad_r - pad_l) as usize;
        let len = (nr - nl) as usize;
        for py in nt..nb {
            let from = ((py - pad_t) as usize * tile_width + (nl - pad_l) as usize) * 3;
            pixels.write(
                (py as usize * width as usize + nl as usize) * 3,
                &endpoint[from..from + len * 3],
            )?;
        }
        if let Some(bctx) = block_ctx.as_deref_mut() {
            let [cx, cy] = cache.origin;
            let (g_pad_l, g_pad_t, g_pad_r, g_pad_b) =
                (cx + pad_l, cy + pad_t, cx + pad_r, cy + pad_b);
            let (g_nl, g_nt, g_nr, g_nb) = (cx + nl, cy + nt, cx + nr, cy + nb);
            let mut gy = (g_nt / CORE) * CORE;
            while gy < g_nb {
                let gy_end = (gy + CORE).min(bctx.full_h);
                let mut gx = (g_nl / CORE) * CORE;
                while gx < g_nr {
                    let gx_end = (gx + CORE).min(bctx.full_w);
                    let req_l = gx.saturating_sub(HALO);
                    let req_t = gy.saturating_sub(HALO);
                    let req_r = (gx_end + HALO).min(bctx.full_w);
                    let req_b = (gy_end + HALO).min(bctx.full_h);
                    if gx >= g_nl
                        && gx_end <= g_nr
                        && gy >= g_nt
                        && gy_end <= g_nb
                        && g_pad_l <= req_l
                        && g_pad_r >= req_r
                        && g_pad_t <= req_t
                        && g_pad_b >= req_b
                    {
                        let blk_w = (gx_end - gx) as usize;
                        let blk_h = (gy_end - gy) as usize;
                        let bkey = TiledBlockKey {
                            geom_key: bctx.geom_key.to_string(),
                            stage,
                            upstream: bctx.upstream_bits.to_vec(),
                            gx,
                            gy,
                        };
                        if !bctx.hits.contains_key(&bkey) {
                            let mut blk = vec![0.0f32; blk_w * blk_h * 3];
                            let bx_off = (gx - g_pad_l) as usize;
                            let by_off = (gy - g_pad_t) as usize;
                            for row in 0..blk_h {
                                let from = ((by_off + row) * tile_width + bx_off) * 3;
                                let to = row * blk_w * 3;
                                blk[to..to + blk_w * 3]
                                    .copy_from_slice(&endpoint[from..from + blk_w * 3]);
                            }
                            bctx.new_blocks.push((bkey, std::sync::Arc::new(blk)));
                        }
                    }
                    gx += CORE;
                }
                gy += CORE;
            }
        }
        return Ok(pixels);
    }

    if let (Some([nl, nt, nr, nb]), Some(bctx)) = (need_rect, block_ctx.as_deref_mut()) {
        if nr > nl && nb > nt {
            let [cx, cy] = cache.origin;
            let (g_nl, g_nt, g_nr, g_nb) = (cx + nl, cy + nt, cx + nr, cy + nb);
            let mut gy = (g_nt / CORE) * CORE;
            while gy < g_nb {
                let gy_cell_end = (gy + CORE).min(bctx.full_h);
                let iy0 = gy.max(g_nt) - cy;
                let iy1 = gy_cell_end.min(g_nb) - cy;
                let mut gx = (g_nl / CORE) * CORE;
                while gx < g_nr {
                    let gx_cell_end = (gx + CORE).min(bctx.full_w);
                    let ix0 = gx.max(g_nl) - cx;
                    let ix1 = gx_cell_end.min(g_nr) - cx;
                    if ix1 > ix0 && iy1 > iy0 {
                        cancel.check()?;
                        let bkey = TiledBlockKey {
                            geom_key: bctx.geom_key.to_string(),
                            stage,
                            upstream: bctx.upstream_bits.to_vec(),
                            gx,
                            gy,
                        };
                        let blk_w = (gx_cell_end - gx) as usize;
                        let copy_w = (ix1 - ix0) as usize;
                        if let Some(cached) = bctx.hits.get(&bkey) {
                            let sx0 = (cx + ix0 - gx) as usize;
                            let sy0 = (cy + iy0 - gy) as usize;
                            for py in iy0..iy1 {
                                let from = ((sy0 + (py - iy0) as usize) * blk_w + sx0) * 3;
                                let to = (py as usize * width as usize + ix0 as usize) * 3;
                                pixels.write(to, &cached[from..from + copy_w * 3])?;
                            }
                        } else {
                            let active = block_has_active_mask(
                                &cache.skin_masks[mask_idx],
                                width as usize,
                                height as usize,
                                cache.origin,
                                ix0,
                                iy0,
                                ix1,
                                iy1,
                                future_halo,
                                feature_rects,
                            );
                            if !active {
                                let passthrough = fetch_rect(cache, [ix0, iy0, ix1, iy1])?;
                                let src = passthrough.pixels();
                                for py in iy0..iy1 {
                                    let from = (py - iy0) as usize * copy_w * 3;
                                    pixels.write(
                                        (py as usize * width as usize + ix0 as usize) * 3,
                                        &src[from..from + copy_w * 3],
                                    )?;
                                }
                            } else {
                                let g_pad_l = gx.saturating_sub(HALO);
                                let g_pad_t = gy.saturating_sub(HALO);
                                let g_pad_r = (gx_cell_end + HALO).min(bctx.full_w);
                                let g_pad_b = (gy_cell_end + HALO).min(bctx.full_h);
                                let full_halo_fit = g_pad_l >= cx
                                    && g_pad_r <= cx + width
                                    && g_pad_t >= cy
                                    && g_pad_b <= cy + height;
                                let [pad_l, pad_t, pad_r, pad_b] = if full_halo_fit {
                                    [g_pad_l - cx, g_pad_t - cy, g_pad_r - cx, g_pad_b - cy]
                                } else {
                                    [
                                        ix0.saturating_sub(HALO),
                                        iy0.saturating_sub(HALO),
                                        (ix1 + HALO).min(width),
                                        (iy1 + HALO).min(height),
                                    ]
                                };
                                let source = fetch_rect(cache, [pad_l, pad_t, pad_r, pad_b])?;
                                let prepared = model.prepare(&source)?;
                                let endpoint = prepared.endpoint().pixels();
                                let tile_width = (pad_r - pad_l) as usize;
                                for py in iy0..iy1 {
                                    let from = ((py - pad_t) as usize * tile_width
                                        + (ix0 - pad_l) as usize)
                                        * 3;
                                    pixels.write(
                                        (py as usize * width as usize + ix0 as usize) * 3,
                                        &endpoint[from..from + copy_w * 3],
                                    )?;
                                }
                                if full_halo_fit {
                                    let blk_h = (gy_cell_end - gy) as usize;
                                    let mut blk = vec![0.0f32; blk_w * blk_h * 3];
                                    let bx_off = (gx - cx - pad_l) as usize;
                                    let by_off = (gy - cy - pad_t) as usize;
                                    for row in 0..blk_h {
                                        let from = ((by_off + row) * tile_width + bx_off) * 3;
                                        let to = row * blk_w * 3;
                                        blk[to..to + blk_w * 3]
                                            .copy_from_slice(&endpoint[from..from + blk_w * 3]);
                                    }
                                    bctx.new_blocks.push((bkey, std::sync::Arc::new(blk)));
                                }
                            }
                        }
                    }
                    gx += CORE;
                }
                gy += CORE;
            }
            return Ok(pixels);
        }
    }

    for y in (0..height).step_by(CORE as usize) {
        let y_end = (y + CORE).min(height);
        if let Some([_, nt, _, nb]) = need_rect {
            if y_end <= nt || y >= nb {
                continue;
            }
        }
        for x in (0..width).step_by(CORE as usize) {
            let x_end = (x + CORE).min(width);
            if let Some([nl, _, nr, _]) = need_rect {
                if x_end <= nl || x >= nr {
                    continue;
                }
            }
            cancel.check()?;
            let active = block_has_active_mask(
                &cache.skin_masks[mask_idx],
                width as usize,
                height as usize,
                cache.origin,
                x,
                y,
                x_end,
                y_end,
                future_halo,
                feature_rects,
            );
            if !active {
                let passthrough = fetch_rect(cache, [x, y, x_end, y_end])?;
                let len = (x_end - x) as usize;
                let src = passthrough.pixels();
                for py in y..y_end {
                    let from = (py - y) as usize * len * 3;
                    pixels.write(
                        (py as usize * width as usize + x as usize) * 3,
                        &src[from..from + len * 3],
                    )?;
                }
                continue;
            }
            let [left, top, right, bottom] = tile_bounds(width, height, x, y);
            let (left, right) = expand(left, right, width);
            let (top, bottom) = expand(top, bottom, height);
            let source = fetch_rect(cache, [left, top, right, bottom])?;
            let prepared = model.prepare(&source)?;
            let endpoint = prepared.endpoint().pixels();
            let tile_width = (right - left) as usize;
            let len = x_end as usize - x as usize;
            for py in y..y_end {
                let from = ((py - top) as usize * tile_width + (x - left) as usize) * 3;
                pixels.write(
                    (py as usize * width as usize + x as usize) * 3,
                    &endpoint[from..from + len * 3],
                )?;
            }
        }
    }
    Ok(pixels)
}
pub(in crate::retouch) fn tile_bounds(w: u32, h: u32, x: u32, y: u32) -> [u32; 4] {
    [
        x.saturating_sub(HALO),
        y.saturating_sub(HALO),
        (x + CORE + HALO).min(w),
        (y + CORE + HALO).min(h),
    ]
}
