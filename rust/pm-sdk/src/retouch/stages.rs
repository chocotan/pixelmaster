use super::*;

pub(super) fn stage_matches(stage: &Option<Stage>, upstream: &[f32]) -> bool {
    stage.as_ref().is_some_and(|s| s.upstream == upstream)
}
pub(super) fn mix_stage(source: &mut [f32], endpoint: &[f32], degree: f32) {
    for (s, &e) in source.iter_mut().zip(endpoint) {
        *s = if degree == 100.0 {
            e
        } else {
            (*s + (e - *s) * (degree / 100.0)).clamp(0.0, 1.0)
        };
    }
}
pub(super) fn apply_full_stages(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    apply_full_stages_inner(source, stages, skin_masks, strengths, offset, true)
}
pub(super) fn apply_full_stages_inner(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
    strict_upstream: bool,
) -> Result<()> {
    let mut disk_endpoint = Vec::new();
    let mut disk_mask = Vec::new();
    for (i, degree) in strengths.iter().copied().enumerate() {
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid retouch degree"
        );
        if degree == 0.0 {
            continue;
        }
        let stage = stages[i]
            .as_mut()
            .context("missing retouch stage endpoint")?;
        if strict_upstream {
            let expected = stage_upstream(strengths, i);
            anyhow::ensure!(
                stage.upstream.as_slice() == expected,
                "stale downstream retouch endpoint"
            );
        }
        let StageData::Full(ep) = &mut stage.data else {
            continue;
        };
        let ep_slice: &[f32] = match ep {
            Pixels::Memory(v) => {
                anyhow::ensure!(
                    offset <= v.len() && source.len() <= v.len() - offset,
                    "retouch delta read outside extent"
                );
                &v[offset..offset + source.len()]
            }
            Pixels::Disk { .. } => {
                disk_endpoint.resize(source.len(), 0.0);
                ep.read(offset, &mut disk_endpoint)?;
                &disk_endpoint
            }
        };
        let deg = degree / 100.0;
        if let Some(mask) = match i {
            0 | 1 => skin_masks[0].as_mut(),
            2 => skin_masks[1].as_mut(),
            _ => None,
        } {
            let mask_off = offset / 3;
            let mask_len = source.len() / 3;
            let m_slice: &[f32] = match mask {
                Pixels::Memory(v) => {
                    anyhow::ensure!(
                        mask_off <= v.len() && mask_len <= v.len() - mask_off,
                        "retouch mask read outside extent"
                    );
                    &v[mask_off..mask_off + mask_len]
                }
                Pixels::Disk { .. } => {
                    disk_mask.resize(mask_len, 0.0);
                    mask.read(mask_off, &mut disk_mask)?;
                    &disk_mask
                }
            };
            const CHUNK_PX: usize = 8192;
            source
                .par_chunks_mut(CHUNK_PX * 3)
                .zip(ep_slice.par_chunks(CHUNK_PX * 3))
                .zip(m_slice.par_chunks(CHUNK_PX))
                .for_each(|((s_chunk, e_chunk), m_chunk)| {
                    for ((s, e), &m) in s_chunk
                        .chunks_exact_mut(3)
                        .zip(e_chunk.chunks_exact(3))
                        .zip(m_chunk)
                    {
                        if m > 0.0 {
                            let ratio = (deg * m).clamp(0.0, 1.0);
                            s[0] = (s[0] + (e[0] - s[0]) * ratio).clamp(0.0, 1.0);
                            s[1] = (s[1] + (e[1] - s[1]) * ratio).clamp(0.0, 1.0);
                            s[2] = (s[2] + (e[2] - s[2]) * ratio).clamp(0.0, 1.0);
                        }
                    }
                });
        } else if degree == 100.0 {
            source.copy_from_slice(ep_slice);
        } else {
            const CHUNK_F: usize = 16384;
            source
                .par_chunks_mut(CHUNK_F)
                .zip(ep_slice.par_chunks(CHUNK_F))
                .for_each(|(s_chunk, e_chunk)| {
                    for (s, &e) in s_chunk.iter_mut().zip(e_chunk) {
                        *s = (*s + (e - *s) * deg).clamp(0.0, 1.0);
                    }
                });
        }
    }
    Ok(())
}
pub(super) fn apply_sparse_stages(
    rgb: &mut [f32],
    width: usize,
    feature_stages: &[Option<Stage>],
    feature_strengths: &[f32],
    wocan_keep: f32,
    base_upstream: &[f32],
    strict_upstream: bool,
) -> Result<()> {
    let wk = wocan_keep.clamp(0.0, 1.0);
    for (rel_i, degree) in feature_strengths.iter().copied().enumerate() {
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid retouch degree"
        );
        if degree == 0.0 {
            continue;
        }
        let stage = feature_stages[rel_i]
            .as_ref()
            .context("missing retouch stage endpoint")?;
        if strict_upstream {
            anyhow::ensure!(
                stage.upstream.as_slice() == base_upstream,
                "stale downstream retouch endpoint"
            );
        }
        let StageData::Sparse(patches) = &stage.data else {
            continue;
        };
        let deg = degree / 100.0;
        for patch in patches {
            let [l, t, r, b] = patch.rect;
            let pw = (r - l) as usize;
            let ph = (b - t) as usize;
            if pw == 0 || ph == 0 {
                continue;
            }
            let row_stride = width * 3;
            let l_off = l as usize * 3;
            let delta = &patch.delta;
            if let Some(bmask) = &patch.body_mask {
                for ly in 0..ph {
                    let dst = &mut rgb[(t as usize + ly) * row_stride + l_off
                        ..(t as usize + ly) * row_stride + l_off + pw * 3];
                    let src_row = ly * pw * 3;
                    let m_row = ly * pw;
                    for lx in 0..pw {
                        let m = bmask[m_row + lx];
                        let denom = (2.0 * m).clamp(0.0, 1.0);
                        if denom > 0.0 {
                            let ratio = (2.0 * m * deg).clamp(0.0, 1.0) / denom;
                            let d = lx * 3;
                            let s = src_row + d;
                            dst[d] = (dst[d] + delta[s] * ratio).clamp(0.0, 1.0);
                            dst[d + 1] = (dst[d + 1] + delta[s + 1] * ratio).clamp(0.0, 1.0);
                            dst[d + 2] = (dst[d + 2] + delta[s + 2] * ratio).clamp(0.0, 1.0);
                        }
                    }
                }
            } else if let Some(wmask) = patch.wocan_mask.as_deref().filter(|_| wk > 0.0) {
                for ly in 0..ph {
                    let dst = &mut rgb[(t as usize + ly) * row_stride + l_off
                        ..(t as usize + ly) * row_stride + l_off + pw * 3];
                    let src_row = ly * pw * 3;
                    let w_row = ly * pw;
                    for lx in 0..pw {
                        let d = lx * 3;
                        let s = src_row + d;
                        let dr = delta[s];
                        let dg = delta[s + 1];
                        let db = delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            let keep_scale = (1.0 - wk * wmask[w_row + lx]).clamp(0.0, 1.0);
                            let eff = deg * keep_scale;
                            if eff > 0.0 {
                                dst[d] = (dst[d] + dr * eff).clamp(0.0, 1.0);
                                dst[d + 1] = (dst[d + 1] + dg * eff).clamp(0.0, 1.0);
                                dst[d + 2] = (dst[d + 2] + db * eff).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            } else {
                for ly in 0..ph {
                    let dst = &mut rgb[(t as usize + ly) * row_stride + l_off
                        ..(t as usize + ly) * row_stride + l_off + pw * 3];
                    let src_row = ly * pw * 3;
                    for lx in 0..pw {
                        let d = lx * 3;
                        let s = src_row + d;
                        let dr = delta[s];
                        let dg = delta[s + 1];
                        let db = delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            dst[d] = (dst[d] + dr * deg).clamp(0.0, 1.0);
                            dst[d + 1] = (dst[d + 1] + dg * deg).clamp(0.0, 1.0);
                            dst[d + 2] = (dst[d + 2] + db * deg).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
pub(super) fn apply_stages(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    apply_full_stages(source, stages, skin_masks, strengths, offset)
}
pub(super) fn stage_input(
    base: &Frame,
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    rect: [u32; 4],
) -> Result<SourceRgb> {
    let [left, top, right, bottom] = rect;
    let w = (right - left) as usize;
    let mut rgb = Vec::with_capacity(w * (bottom - top) as usize * 3);
    for y in top..bottom {
        let start = (y as usize * base.width as usize + left as usize) * 4;
        let mut row: Vec<f32> = base.rgba[start..start + w * 4]
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect();
        apply_stages(
            &mut row,
            stages,
            skin_masks,
            strengths,
            (y as usize * base.width as usize + left as usize) * 3,
        )?;
        rgb.extend(row);
    }
    SourceRgb::new(w, (bottom - top) as usize, rgb)
}
pub(super) fn block_has_active_mask(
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
pub(super) fn tiled_endpoint(
    model: &mut RetouchEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    need_rect: Option<[u32; 4]>,
    future_halo: u32,
    feature_rects: &[[u32; 4]],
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
    let mask_idx = if stage == 2 { 1 } else { 0 };
    // Single-pass fast path for bounded zoomed regions (<= 2048x2048 padded pixels):
    // runs 1 seamless GPU inference pass instead of 9-16 overlapping 832x832 tiles.
    let [nl, nt, nr, nb] = need_rect.unwrap_or([0, 0, width, height]);
    let pad_l = nl.saturating_sub(HALO);
    let pad_t = nt.saturating_sub(HALO);
    let pad_r = (nr + HALO).min(width);
    let pad_b = (nb + HALO).min(height);
    let pad_area = (pad_r.saturating_sub(pad_l) as u64) * (pad_b.saturating_sub(pad_t) as u64);
    if nr > nl && nb > nt && pad_area <= (PREVIEW_EDGE as u64) * (PREVIEW_EDGE as u64) {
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
            let passthrough = stage_input(
                &cache.base,
                &mut cache.stages[..stage],
                &mut cache.skin_masks,
                &strengths[..stage],
                [nl, nt, nr, nb],
            )?;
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
        let source = stage_input(
            &cache.base,
            &mut cache.stages[..stage],
            &mut cache.skin_masks,
            &strengths[..stage],
            [pad_l, pad_t, pad_r, pad_b],
        )?;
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
        return Ok(pixels);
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
                let passthrough = stage_input(
                    &cache.base,
                    &mut cache.stages[..stage],
                    &mut cache.skin_masks,
                    &strengths[..stage],
                    [x, y, x_end, y_end],
                )?;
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
            let rect @ [left, top, right, _] = tile_bounds(width, height, x, y);
            let source = stage_input(
                &cache.base,
                &mut cache.stages[..stage],
                &mut cache.skin_masks,
                &strengths[..stage],
                rect,
            )?;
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
pub(super) fn tile_bounds(w: u32, h: u32, x: u32, y: u32) -> [u32; 4] {
    [
        x.saturating_sub(HALO),
        y.saturating_sub(HALO),
        (x + CORE + HALO).min(w),
        (y + CORE + HALO).min(h),
    ]
}
pub(super) fn compose_sized<const N: usize>(
    base: &[u8],
    width: usize,
    stages: &mut [Option<Stage>; N],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: [f32; N],
    wocan_keep: f32,
) -> Result<Vec<u8>> {
    anyhow::ensure!(base.len() % 4 == 0, "invalid retouch RGBA frame");
    let mut out = base.to_vec();
    if strengths.iter().all(|&d| d == 0.0) {
        return Ok(out);
    }
    let wk = wocan_keep.clamp(0.0, 1.0);
    let height = (base.len() / 4) / width.max(1);
    let base_n = N.min(3);
    for y in 0..height {
        let row_start = y * width;
        let byte_start = row_start * 4;
        let chunk = &mut out[byte_start..byte_start + width * 4];
        let mut rgb: Vec<f32> = chunk
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
            .collect();
        apply_full_stages(
            &mut rgb,
            &mut stages[..base_n],
            skin_masks,
            &strengths[..base_n],
            row_start * 3,
        )?;
        // Also apply any active sparse feature patches intersecting row `y`
        for (rel_i, degree) in strengths[base_n..].iter().copied().enumerate() {
            anyhow::ensure!(
                degree.is_finite() && (0.0..=100.0).contains(&degree),
                "invalid retouch degree"
            );
            if degree == 0.0 {
                continue;
            }
            let stage = stages[base_n + rel_i]
                .as_ref()
                .context("missing retouch stage endpoint")?;
            anyhow::ensure!(
                stage.upstream.as_slice() == &strengths[..base_n],
                "stale downstream retouch endpoint"
            );
            let StageData::Sparse(patches) = &stage.data else {
                continue;
            };
            let deg = degree / 100.0;
            let yu = y as u32;
            for patch in patches {
                let [l, t, r, b] = patch.rect;
                if yu < t || yu >= b {
                    continue;
                }
                let ly = (yu - t) as usize;
                let pw = (r - l) as usize;
                let src_row = ly * pw * 3;
                if let Some(bmask) = &patch.body_mask {
                    let m_row = ly * pw;
                    for lx in 0..pw {
                        let m = bmask[m_row + lx];
                        let denom = (2.0 * m).clamp(0.0, 1.0);
                        if denom > 0.0 {
                            let ratio = (2.0 * m * deg).clamp(0.0, 1.0) / denom;
                            let d = (l as usize + lx) * 3;
                            let s = src_row + lx * 3;
                            rgb[d] = (rgb[d] + patch.delta[s] * ratio).clamp(0.0, 1.0);
                            rgb[d + 1] = (rgb[d + 1] + patch.delta[s + 1] * ratio).clamp(0.0, 1.0);
                            rgb[d + 2] = (rgb[d + 2] + patch.delta[s + 2] * ratio).clamp(0.0, 1.0);
                        }
                    }
                } else if let Some(wmask) = patch.wocan_mask.as_deref().filter(|_| wk > 0.0) {
                    let w_row = ly * pw;
                    for lx in 0..pw {
                        let s = src_row + lx * 3;
                        let dr = patch.delta[s];
                        let dg = patch.delta[s + 1];
                        let db = patch.delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            let eff = deg * (1.0 - wk * wmask[w_row + lx]).clamp(0.0, 1.0);
                            if eff > 0.0 {
                                let d = (l as usize + lx) * 3;
                                rgb[d] = (rgb[d] + dr * eff).clamp(0.0, 1.0);
                                rgb[d + 1] = (rgb[d + 1] + dg * eff).clamp(0.0, 1.0);
                                rgb[d + 2] = (rgb[d + 2] + db * eff).clamp(0.0, 1.0);
                            }
                        }
                    }
                } else {
                    for lx in 0..pw {
                        let s = src_row + lx * 3;
                        let dr = patch.delta[s];
                        let dg = patch.delta[s + 1];
                        let db = patch.delta[s + 2];
                        if dr != 0.0 || dg != 0.0 || db != 0.0 {
                            let d = (l as usize + lx) * 3;
                            rgb[d] = (rgb[d] + dr * deg).clamp(0.0, 1.0);
                            rgb[d + 1] = (rgb[d + 1] + dg * deg).clamp(0.0, 1.0);
                            rgb[d + 2] = (rgb[d + 2] + db * deg).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        for (i, pixel) in chunk.chunks_exact_mut(4).enumerate() {
            for c in 0..3 {
                pixel[c] = (rgb[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Ok(out)
}
#[cfg(test)]
pub(super) fn compose<const N: usize>(
    base: &[u8],
    stages: &mut [Option<Stage>; N],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: [f32; N],
) -> Result<Vec<u8>> {
    compose_sized(base, (base.len() / 4).max(1), stages, skin_masks, strengths, 0.0)
}
