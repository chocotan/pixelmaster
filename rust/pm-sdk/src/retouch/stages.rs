use super::*;

mod projection;
mod sparse;
mod tiled;

use projection::RgbStrip;
pub(super) use sparse::{apply_sparse_patches, apply_sparse_patches_row, blemish_coverage};
pub(super) use tiled::{stage_input_ordered, tiled_endpoint, TiledBlockCtx};
#[cfg(test)]
pub(super) use tiled::tile_bounds;

pub(super) fn stage_matches(stage: &Option<Stage>, upstream: &[f32]) -> bool {
    stage.as_ref().is_some_and(|s| s.quality == StageQuality::Exact && s.upstream == upstream)
}

/// Native materials must match their inputs even during a drag. Legacy square
/// patches allow approximate interactive reuse. A strip can only reuse the
/// previous endpoint if the upstream signature still matches.
pub(super) fn can_reuse_interactive(
    stage: &Option<Stage>,
    route: request::StageRoute,
    upstream: &[f32],
) -> bool {
    !route.exact_material_only() && stage.as_ref().is_some_and(|s| {
        !matches!(&s.data, StageData::Teeth(_) | StageData::Glasses(_)) || s.upstream == upstream
    })
}

/// Apply a single full-frame tiled stage onto `source` at pixel-channel `offset`,
/// reading its skin mask slot declaratively from [`StageSpec`].
pub(super) fn apply_single_full_stage_slice(
    source: &mut [f32],
    stage_idx: usize,
    stage: &Option<Stage>,
    skin_masks: &[Option<Pixels>; 2],
    degree: f32,
    offset: usize,
) -> Result<()> {
    anyhow::ensure!(
        degree.is_finite() && (0.0..=100.0).contains(&degree),
        "invalid retouch degree"
    );
    if degree == 0.0 {
        return Ok(());
    }
    let st = stage.as_ref().context("missing retouch stage endpoint")?;
    let StageData::Full(ep) = &st.data else {
        return Ok(());
    };
    let mut disk_endpoint = Vec::new();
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
    let mask_slot = StageId::from_index(stage_idx).and_then(|id| match id.spec().exec {
        ExecKind::TiledFullFrame { mask_slot } => Some(mask_slot.index()),
        ExecKind::RoiPatch { .. } => None,
    });
    let mut disk_mask = Vec::new();
    if let Some(mask) = mask_slot.and_then(|slot| skin_masks[slot].as_ref()) {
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
    Ok(())
}

/// Apply ANY single stage (Full Tiled, Native Byte-Domain, OR Sparse ROI) in-place onto a
/// full-frame `rgb` buffer at `[0, 0]`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn apply_single_stage_mem(
    rgb: &mut [f32],
    width: usize,
    stage_idx: usize,
    stage: &mut Option<Stage>,
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    view: View,
    strict_upstream: bool,
) -> Result<()> {
    apply_single_stage_mem_at(
        rgb,
        width,
        [0, 0],
        stage_idx,
        stage,
        None,
        skin_masks,
        strengths,
        sub,
        view,
        strict_upstream,
        &CancellationToken::default(),
    )
}

/// Apply ANY single stage (Full Tiled, Native Byte-Domain, OR Sparse ROI) in-place onto `rgb`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_single_stage_mem_at(
    rgb: &mut [f32],
    width: usize,
    origin: [u32; 2],
    stage_idx: usize,
    stage: &mut Option<Stage>,
    context: Option<&features::Context>,
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    view: View,
    strict_upstream: bool,
    cancel: &CancellationToken,
) -> Result<()> {
    let degree = strengths[stage_idx];
    anyhow::ensure!(
        degree.is_finite() && (0.0..=100.0).contains(&degree),
        "invalid retouch degree"
    );
    if degree == 0.0 {
        return Ok(());
    }
    if strict_upstream {
        let st = stage.as_ref().context("missing retouch stage endpoint")?;
        let expected =
            feature_upstream_for_view_mode_sub(strengths, sub, stage_idx, view, true);
        anyhow::ensure!(
            st.quality == StageQuality::Exact && st.upstream == expected,
            "stale downstream retouch endpoint"
        );
    }
    let data = &mut stage.as_mut().context("missing retouch stage endpoint")?.data;
    match data {
        StageData::Full(_) =>
            apply_single_full_stage_slice(rgb, stage_idx, stage, skin_masks, degree, 0),
        StageData::Teeth(data) => data.project_rgb(context, degree, rgb, width, origin),
        StageData::Glasses(data) => data.project_rgb(context, degree, rgb, width, origin, cancel),
        StageData::Sparse(patches) => {
            apply_sparse_patches(rgb, width, stage_idx, patches, degree, sub);
            Ok(())
        }
        StageData::Gpu512(_) => bail!("unmaterialized Gpu512 retouch stage"),
        native => {
            native.apply_native(context, degree, sub, cancel)?;
            let height = (rgb.len() / 3) / width.max(1);
            let strip = RgbStrip::new(view, origin, width, height, 0, height);
            native.project_native_rgb(rgb, strip, degree)
        }
    }
}

#[cfg(test)]
pub(super) fn apply_full_stages(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    apply_full_stages_inner(source, stages, skin_masks, strengths, offset, true)
}

#[cfg(test)]
pub(super) fn apply_full_stages_inner(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
    strict_upstream: bool,
) -> Result<()> {
    for (i, degree) in strengths.iter().copied().enumerate() {
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid retouch degree"
        );
        if degree == 0.0 {
            continue;
        }
        if strict_upstream {
            let st = stages[i].as_ref().context("missing retouch stage endpoint")?;
            let expected = stage_upstream(strengths, i);
            anyhow::ensure!(
                st.quality == StageQuality::Exact && st.upstream.as_slice() == expected,
                "stale downstream retouch endpoint"
            );
        }
        apply_single_full_stage_slice(source, i, &mut stages[i], skin_masks, degree, offset)?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn apply_sparse_stages(
    rgb: &mut [f32],
    width: usize,
    feature_stages: &[Option<Stage>],
    feature_strengths: &[f32],
    wocan_keep: f32,
    base_upstream: &[f32],
    strict_upstream: bool,
) -> Result<()> {
    let sub = SparseSubParams {
        wocan_keep,
        ..SparseSubParams::default()
    };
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
                stage.quality == StageQuality::Exact && stage.upstream.as_slice() == base_upstream,
                "stale downstream retouch endpoint"
            );
        }
        if let StageData::Sparse(patches) = &stage.data {
            apply_sparse_patches(rgb, width, rel_i + 3, patches, degree, sub);
        }
    }
    Ok(())
}
#[cfg(test)]
pub(super) fn apply_stages(
    source: &mut [f32],
    stages: &mut [Option<Stage>],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    apply_full_stages(source, stages, skin_masks, strengths, offset)
}

#[cfg(test)]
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

#[allow(clippy::too_many_arguments)]
pub(super) fn compose_sized_with_view(
    base: &[u8],
    width: usize,
    origin: [u32; 2],
    stages: &mut [Option<Stage>; COUNT],
    skin_masks: &mut [Option<Pixels>; 2],
    context: Option<&features::Context>,
    strengths: [f32; COUNT],
    sub: SparseSubParams,
    view: View,
    strict_upstream: bool,
) -> Result<Vec<u8>> {
    anyhow::ensure!(base.len() % 4 == 0, "invalid retouch RGBA frame");
    let mut out = base.to_vec();
    if strengths.iter().all(|&d| d == 0.0) {
        return Ok(out);
    }
    let height = (base.len() / 4) / width.max(1);
    let cancel = CancellationToken::default();
    for &stage_idx in &EXEC_ORDER {
        let degree = strengths[stage_idx];
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid retouch degree"
        );
        if degree == 0.0 {
            continue;
        }
        let stage = stages[stage_idx]
            .as_mut()
            .context("missing retouch stage endpoint")?;
        if strict_upstream {
            let expected =
                feature_upstream_for_view_mode_sub(&strengths, sub, stage_idx, view, true);
            anyhow::ensure!(
                stage.quality == StageQuality::Exact && stage.upstream == expected,
                "stale downstream retouch endpoint"
            );
        }
        stage.data.apply_native(context, degree, sub, &cancel)?;
    }
    const STRIP_ROWS: usize = 64;
    let stages_ref: &[Option<Stage>; COUNT] = &*stages;
    let skin_masks_ref: &[Option<Pixels>; 2] = &*skin_masks;
    out.par_chunks_mut(STRIP_ROWS * width * 4)
        .enumerate()
        .try_for_each(|(strip_idx, strip_rgba)| -> Result<()> {
            let y0 = strip_idx * STRIP_ROWS;
            let strip_h = (strip_rgba.len() / 4) / width.max(1);
            let row_start = y0 * width;
            let strip = RgbStrip::new(view, origin, width, height, y0, strip_h);
            let mut rgb: Vec<f32> = strip_rgba
                .chunks_exact(4)
                .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
                .collect();
            let mut restore = makeup_protect::GroupRestore::default();
            for &stage_idx in &EXEC_ORDER {
                let degree = strengths[stage_idx];
                if degree != 0.0 {
                    restore.begin(stage_idx, &strengths, context, &rgb);
                    let stage = &stages_ref[stage_idx];
                    let data = &stage.as_ref().context("missing retouch stage endpoint")?.data;
                    match data {
                        StageData::Full(_) => apply_single_full_stage_slice(
                            &mut rgb, stage_idx, stage, skin_masks_ref, degree, row_start * 3,
                        )?,
                        StageData::Teeth(_) | StageData::Glasses(_) | StageData::Sparse(_) => {
                            for (dy, row) in rgb.chunks_exact_mut(width * 3).enumerate() {
                                let y = (y0 + dy) as u32;
                                let start = [origin[0], origin[1] + y];
                                match data {
                                    StageData::Teeth(teeth) => teeth.project_rgb(context, degree, row, width, start)?,
                                    StageData::Glasses(glasses) => glasses.project_rgb(context, degree, row, width, start, &cancel)?,
                                    StageData::Sparse(patches) => apply_sparse_patches_row(
                                        row, y, 0, width, stage_idx, patches, degree, sub,
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                        }
                        StageData::Gpu512(_) => bail!("unmaterialized Gpu512 retouch stage"),
                        native => native.project_native_rgb(&mut rgb, strip, degree)?,
                    }
                }
                restore.finish(stage_idx, context, &mut rgb, strip_rgba, width, [0, y0]);
            }
            for (i, pixel) in strip_rgba.chunks_exact_mut(4).enumerate() {
                for c in 0..3 {
                    pixel[c] = (rgb[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            Ok(())
        })?;
    Ok(out)
}
#[cfg(test)]
pub(super) fn compose<const N: usize>(
    base: &[u8],
    stages: &mut [Option<Stage>; N],
    skin_masks: &mut [Option<Pixels>; 2],
    strengths: [f32; N],
) -> Result<Vec<u8>> {
    anyhow::ensure!(base.len() % 4 == 0, "invalid retouch RGBA frame");
    let mut out = base.to_vec();
    if strengths.iter().all(|&d| d == 0.0) {
        return Ok(out);
    }
    let width = (base.len() / 4).max(1);
    let base_n = N.min(3);
    let mut rgb: Vec<f32> = out
        .chunks_exact(4)
        .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
        .collect();
    apply_full_stages(&mut rgb, &mut stages[..base_n], skin_masks, &strengths[..base_n], 0)?;
    for (i, pixel) in out.chunks_exact_mut(4).enumerate() {
        for c in 0..3 {
            pixel[c] = (rgb[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    let _ = width;
    Ok(out)
}
