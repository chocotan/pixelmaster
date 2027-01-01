//! Native-resolution crop reuse, readback clustering and resampling.
use super::*;

/// Populate native full-resolution L1 RGB crops into `cache.native_hd_roi_inputs` for
/// face and hair patches smaller than their model input
/// when `cache.base` is a downscaled preview canvas (`PREVIEW_EDGE`).
pub(super) fn populate_native_hd_roi_inputs(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
) -> Result<()> {
    if !stage.spec.id.supports_native_hd_roi()
        || !matches!(frame.request.view, View::Preview | View::Comparison)
    {
        return Ok(());
    }
    let Some(edge) = stage.spec.square_edge() else {
        return Ok(());
    };
    let (full_w, full_h) = frame.request.full;
    let mut cpu_reused: Vec<([u32; 4], Arc<SourceRgb>)> = Vec::new();
    let pending: Vec<([u32; 4], [u32; 4])> = {
        let Some(cache) = session.retouch.caches[frame.request.view.slot()].as_ref() else {
            return Ok(());
        };
        let (base_w, base_h) = (cache.base.width, cache.base.height);
        if full_w <= base_w && full_h <= base_h {
            return Ok(());
        }
        let Some(ctx) = cache.features.as_ref() else {
            return Ok(());
        };
        let origin = ctx.origin;
        ctx.rois(stage.index())
            .iter()
            .filter_map(|roi| {
                let rect = [
                    roi.rect[0].saturating_sub(origin[0]),
                    roi.rect[1].saturating_sub(origin[1]),
                    roi.rect[2].saturating_sub(origin[0]).min(base_w),
                    roi.rect[3].saturating_sub(origin[1]).min(base_h),
                ];
                if rect[2] <= rect[0] || rect[3] <= rect[1] {
                    return None;
                }
                if (rect[2] - rect[0]).max(rect[3] - rect[1]) >= edge as u32 {
                    return None;
                }
                if cache.native_hd_roi_inputs.contains_key(&(rect, edge)) {
                    return None;
                }
                // Reuse an already-fetched higher-resolution native HD crop for the same rect
                // (e.g. 1024px Blemish -> 512px Qyg) via fast CPU area downsample, avoiding a
                // redundant GPU region readback.
                if let Some((_, higher)) = cache
                    .native_hd_roi_inputs
                    .iter()
                    .find(|((r, e), _)| *r == rect && *e > edge)
                {
                    if let Ok(down) = downsample_source_rgb_area(higher, edge) {
                        cpu_reused.push((rect, Arc::new(down)));
                        return None;
                    }
                }
                let sx0 = ((rect[0] as f64 * full_w as f64 / base_w as f64).floor() as u32)
                    .min(full_w.saturating_sub(1));
                let sy0 = ((rect[1] as f64 * full_h as f64 / base_h as f64).floor() as u32)
                    .min(full_h.saturating_sub(1));
                let sx1 = ((rect[2] as f64 * full_w as f64 / base_w as f64).ceil() as u32)
                    .clamp(sx0 + 1, full_w);
                let sy1 = ((rect[3] as f64 * full_h as f64 / base_h as f64).ceil() as u32)
                    .clamp(sy0 + 1, full_h);
                if (sx1 - sx0) <= (rect[2] - rect[0]) && (sy1 - sy0) <= (rect[3] - rect[1]) {
                    return None;
                }
                Some((rect, [sx0, sy0, sx1 - sx0, sy1 - sy0]))
            })
            .collect()
    };
    if !cpu_reused.is_empty() {
        if let Some(cache) = session.retouch.caches[frame.request.view.slot()].as_mut() {
            for (rect, rgb) in cpu_reused {
                cache.native_hd_roi_inputs.insert((rect, edge), rgb);
            }
        }
    }
    if pending.is_empty() {
        return Ok(());
    }
    // Ensure neutral curves before rendering L1 native crops (matching `prepare_retouch_base`).
    let neutral_curves = Recipe::default().curves;
    let empty_local = HashMap::new();
    apply_curves_if_changed(session, &neutral_curves, &empty_local)?;
    let l1_p = l1_params(frame.request.params);
    let l1_hp = backend_params(
        session,
        &crate::masks::strip_halide_vertical_stretch_if_pose(
            session.doc.analysis.as_deref(),
            &l1_p,
        ),
    );
    // Cluster spatially adjacent native HD crops (e.g. tiled BodyBlemish) into <= 2200px source
    // regions so GPU L1 readbacks run in 2-3 batches instead of one round-trip per tile.
    let clusters = cluster_native_hd_pending(&pending, 2200);
    let mut prepared = Vec::with_capacity(pending.len());
    for cluster in clusters {
        session.cancel.check()?;
        let [cx, cy, cw, ch] = cluster.source_box;
        let region = run_with_renderer_retry(session, &l1_hp, |engine| {
            super::super::base::render_base_region(engine, cx, cy, cw, ch, &l1_hp)
        })?;
        let reg_w = region.width as usize;
        let reg_h = region.height as usize;
        for &idx in &cluster.indices {
            let (rect, [sx, sy, sw, sh]) = pending[idx];
            let rgb = if cluster.indices.len() == 1 && sx == cx && sy == cy && sw == cw && sh == ch
            {
                resample_rgba_to_source_rgb(&region.rgba, reg_w, reg_h, edge)?
            } else {
                let ox = (sx - cx) as usize;
                let oy = (sy - cy) as usize;
                let sub_w = (sw as usize).min(reg_w.saturating_sub(ox));
                let sub_h = (sh as usize).min(reg_h.saturating_sub(oy));
                let mut sub_rgba = vec![0u8; sub_w * sub_h * 4];
                for y in 0..sub_h {
                    let src_off = ((oy + y) * reg_w + ox) * 4;
                    let dst_off = y * sub_w * 4;
                    sub_rgba[dst_off..dst_off + sub_w * 4]
                        .copy_from_slice(&region.rgba[src_off..src_off + sub_w * 4]);
                }
                resample_rgba_to_source_rgb(&sub_rgba, sub_w, sub_h, edge)?
            };
            prepared.push((rect, Arc::new(rgb)));
        }
    }
    if let Some(cache) = session.retouch.caches[frame.request.view.slot()].as_mut() {
        for (rect, rgb) in prepared {
            cache.native_hd_roi_inputs.insert((rect, edge), rgb);
        }
    }
    Ok(())
}

struct NativeHdCluster {
    source_box: [u32; 4], // [x, y, w, h]
    indices: Vec<usize>,
}

fn cluster_native_hd_pending(
    pending: &[([u32; 4], [u32; 4])],
    max_span: u32,
) -> Vec<NativeHdCluster> {
    let mut clusters: Vec<NativeHdCluster> = Vec::new();
    for (idx, &(_, [sx, sy, sw, sh])) in pending.iter().enumerate() {
        let sx1 = sx.saturating_add(sw);
        let sy1 = sy.saturating_add(sh);
        let mut best: Option<(usize, u64, [u32; 4])> = None;
        for (ci, c) in clusters.iter().enumerate() {
            let [cx, cy, cw, ch] = c.source_box;
            let nx0 = cx.min(sx);
            let ny0 = cy.min(sy);
            let nx1 = cx.saturating_add(cw).max(sx1);
            let ny1 = cy.saturating_add(ch).max(sy1);
            let nw = nx1 - nx0;
            let nh = ny1 - ny0;
            if nw <= max_span && nh <= max_span {
                let merged_area = nw as u64 * nh as u64;
                let sum_area = cw as u64 * ch as u64 + sw as u64 * sh as u64;
                // Only merge when the bounding box does not waste > 2.2x pixels in empty space.
                if merged_area * 10 <= sum_area * 22 {
                    let overhead = merged_area.saturating_sub(sum_area);
                    if best.is_none_or(|b| overhead < b.1) {
                        best = Some((ci, overhead, [nx0, ny0, nw, nh]));
                    }
                }
            }
        }
        if let Some((ci, _, merged_box)) = best {
            clusters[ci].source_box = merged_box;
            clusters[ci].indices.push(idx);
        } else {
            clusters.push(NativeHdCluster {
                source_box: [sx, sy, sw, sh],
                indices: vec![idx],
            });
        }
    }
    clusters
}

/// Area-averaging downsample from a higher-resolution `SourceRgb` into `edge x edge`.
fn downsample_source_rgb_area(src: &SourceRgb, edge: usize) -> Result<SourceRgb> {
    let (sw, sh) = (src.width(), src.height());
    anyhow::ensure!(sw > 0 && sh > 0 && edge > 0, "invalid SourceRgb downsample");
    let px_in = src.pixels();
    let mut pixels = vec![0.0f32; edge * edge * 3];
    let sx_scale = sw as f64 / edge as f64;
    let sy_scale = sh as f64 / edge as f64;
    pixels
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let y0 = y as f64 * sy_scale;
            let y1 = (y as f64 + 1.0) * sy_scale;
            let iy0 = y0.floor() as usize;
            let iy1 = (y1.ceil() as usize).min(sh);
            for x in 0..edge {
                let x0 = x as f64 * sx_scale;
                let x1 = (x as f64 + 1.0) * sx_scale;
                let ix0 = x0.floor() as usize;
                let ix1 = (x1.ceil() as usize).min(sw);
                let mut sum = [0.0f64; 3];
                let mut wsum = 0.0f64;
                for py in iy0..iy1 {
                    let wy = (y1.min(py as f64 + 1.0) - y0.max(py as f64)).max(0.0);
                    let row_off = py * sw;
                    for px in ix0..ix1 {
                        let w = wy * (x1.min(px as f64 + 1.0) - x0.max(px as f64)).max(0.0);
                        let i = (row_off + px) * 3;
                        sum[0] += w * px_in[i] as f64;
                        sum[1] += w * px_in[i + 1] as f64;
                        sum[2] += w * px_in[i + 2] as f64;
                        wsum += w;
                    }
                }
                let inv = if wsum > 0.0 { (1.0 / wsum) as f32 } else { 0.0 };
                row[x * 3] = (sum[0] as f32 * inv).clamp(0.0, 1.0);
                row[x * 3 + 1] = (sum[1] as f32 * inv).clamp(0.0, 1.0);
                row[x * 3 + 2] = (sum[2] as f32 * inv).clamp(0.0, 1.0);
            }
        });
    SourceRgb::new(edge, edge, pixels)
}

/// Area-averaging downsample (or bilinear upsample) from an RGBA region into `edge x edge` `SourceRgb`.
fn resample_rgba_to_source_rgb(
    rgba: &[u8],
    sw: usize,
    sh: usize,
    edge: usize,
) -> Result<SourceRgb> {
    anyhow::ensure!(
        sw > 0 && sh > 0 && edge > 0 && rgba.len() == sw * sh * 4,
        "invalid native ROI frame"
    );
    let inv255 = 1.0f32 / 255.0;
    let mut pixels = vec![0.0f32; edge * edge * 3];
    let sx_scale = sw as f64 / edge as f64;
    let sy_scale = sh as f64 / edge as f64;
    let use_area = sx_scale > 1.0 || sy_scale > 1.0;
    pixels
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, row)| {
            if use_area {
                let y0 = y as f64 * sy_scale;
                let y1 = (y as f64 + 1.0) * sy_scale;
                let iy0 = y0.floor() as usize;
                let iy1 = (y1.ceil() as usize).min(sh);
                for x in 0..edge {
                    let x0 = x as f64 * sx_scale;
                    let x1 = (x as f64 + 1.0) * sx_scale;
                    let ix0 = x0.floor() as usize;
                    let ix1 = (x1.ceil() as usize).min(sw);
                    let mut sum = [0.0f64; 3];
                    let mut wsum = 0.0f64;
                    for py in iy0..iy1 {
                        let wy = (y1.min(py as f64 + 1.0) - y0.max(py as f64)).max(0.0);
                        let row_off = py * sw;
                        for px in ix0..ix1 {
                            let w = wy * (x1.min(px as f64 + 1.0) - x0.max(px as f64)).max(0.0);
                            let i = (row_off + px) * 4;
                            sum[0] += w * rgba[i] as f64;
                            sum[1] += w * rgba[i + 1] as f64;
                            sum[2] += w * rgba[i + 2] as f64;
                            wsum += w;
                        }
                    }
                    let inv = if wsum > 0.0 {
                        (1.0 / (wsum * 255.0)) as f32
                    } else {
                        0.0
                    };
                    row[x * 3] = (sum[0] as f32 * inv).clamp(0.0, 1.0);
                    row[x * 3 + 1] = (sum[1] as f32 * inv).clamp(0.0, 1.0);
                    row[x * 3 + 2] = (sum[2] as f32 * inv).clamp(0.0, 1.0);
                }
            } else {
                let fy = ((y as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f64);
                let iy0 = fy.floor() as usize;
                let iy1 = (iy0 + 1).min(sh - 1);
                let ty = (fy - iy0 as f64) as f32;
                for x in 0..edge {
                    let fx = ((x as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f64);
                    let ix0 = fx.floor() as usize;
                    let ix1 = (ix0 + 1).min(sw - 1);
                    let tx = (fx - ix0 as f64) as f32;
                    let i00 = (iy0 * sw + ix0) * 4;
                    let i10 = (iy0 * sw + ix1) * 4;
                    let i01 = (iy1 * sw + ix0) * 4;
                    let i11 = (iy1 * sw + ix1) * 4;
                    for c in 0..3 {
                        let top = rgba[i00 + c] as f32 * (1.0 - tx) + rgba[i10 + c] as f32 * tx;
                        let bot = rgba[i01 + c] as f32 * (1.0 - tx) + rgba[i11 + c] as f32 * tx;
                        // Interpolating saturated u8 taps in f32 can round one ULP
                        // above 255. Keep the same unit interval as the area path.
                        row[x * 3 + c] = ((top * (1.0 - ty) + bot * ty) * inv255).clamp(0.0, 1.0);
                    }
                }
            }
        });
    SourceRgb::new(edge, edge, pixels)
}
