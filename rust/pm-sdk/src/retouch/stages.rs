use super::*;

mod projection;
mod rows;
mod sparse;

use projection::RgbStrip;
pub(super) use sparse::{apply_sparse_patches, apply_sparse_patches_row, blemish_coverage};
pub(super) use rows::{prepare_row_stages, stage_input_ordered};

#[cfg(test)]
pub(super) fn tile_bounds(w: u32, h: u32, x: u32, y: u32) -> [u32; 4] {
    [
        x.saturating_sub(HALO),
        y.saturating_sub(HALO),
        (x + CORE + HALO).min(w),
        (y + CORE + HALO).min(h),
    ]
}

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

/// Apply an unmasked full-frame endpoint used by the composition fixtures.
#[cfg(test)]
pub(super) fn apply_single_full_stage_slice(
    source: &mut [f32],
    stage: &Option<Stage>,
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
    if degree == 100.0 {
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

#[cfg(test)]
pub(super) fn apply_single_stage_mem(
    rgb: &mut [f32],
    width: usize,
    stage_idx: usize,
    stage: &mut Option<Stage>,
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
        strengths,
        sub,
        view,
        strict_upstream,
        &CancellationToken::default(),
    )
}

/// Apply a native or sparse ROI stage in-place at the cache origin.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_single_stage_mem_at(
    rgb: &mut [f32],
    width: usize,
    origin: [u32; 2],
    stage_idx: usize,
    stage: &mut Option<Stage>,
    context: Option<&features::Context>,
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
        #[cfg(test)]
        StageData::Full(_) =>
            apply_single_full_stage_slice(rgb, stage, degree, 0),
        StageData::Teeth(data) => data.project_rgb(context, degree, rgb, width, origin),
        StageData::Glasses(data) => data.project_rgb(context, degree, rgb, width, origin, cancel),
        StageData::Sparse(patches) => {
            apply_sparse_patches(rgb, width, stage_idx, patches, degree, sub);
            Ok(())
        }
        StageData::Gpu512(_) => bail!("unmaterialized Gpu512 retouch stage"),
        native => {
            native.apply_native(context, degree, strengths, sub, cancel)?;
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
    strengths: &[f32],
    offset: usize,
) -> Result<()> {
    for (i, degree) in strengths.iter().copied().enumerate() {
        anyhow::ensure!(
            degree.is_finite() && (0.0..=100.0).contains(&degree),
            "invalid retouch degree"
        );
        if degree == 0.0 {
            continue;
        }
        let st = stages[i].as_ref().context("missing retouch stage endpoint")?;
        let expected = stage_upstream(strengths, i);
        anyhow::ensure!(
            st.quality == StageQuality::Exact && st.upstream.as_slice() == expected,
            "stale downstream retouch endpoint"
        );
        apply_single_full_stage_slice(source, &stages[i], degree, offset)?;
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
pub(super) fn stage_input(
    base: &Frame,
    stages: &mut [Option<Stage>],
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
        apply_full_stages(
            &mut row,
            stages,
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
    prepare_row_stages(stages, &EXEC_ORDER, &strengths, sub, context, view, strict_upstream, &cancel)?;
    const STRIP_ROWS: usize = 64;
    let layers = rows::OrderedRows {
        stages,
        context,
        strengths: &strengths,
        sub,
        cancel: &cancel,
    };
    out.par_chunks_mut(STRIP_ROWS * width * 4)
        .enumerate()
        .try_for_each(|(strip_idx, strip_rgba)| -> Result<()> {
            let y0 = strip_idx * STRIP_ROWS;
            let strip_h = (strip_rgba.len() / 4) / width.max(1);
            let strip = RgbStrip::new(view, origin, width, height, y0, strip_h);
            let mut rgb: Vec<f32> = strip_rgba
                .chunks_exact(4)
                .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
                .collect();
            layers.replay(strip, 0, &EXEC_ORDER, strip_rgba, &mut rgb)?;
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
    strengths: [f32; N],
) -> Result<Vec<u8>> {
    anyhow::ensure!(base.len() % 4 == 0, "invalid retouch RGBA frame");
    let mut out = base.to_vec();
    if strengths.iter().all(|&d| d == 0.0) {
        return Ok(out);
    }
    let base_n = N.min(3);
    let mut rgb: Vec<f32> = out
        .chunks_exact(4)
        .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
        .collect();
    apply_full_stages(&mut rgb, &mut stages[..base_n], &strengths[..base_n], 0)?;
    for (i, pixel) in out.chunks_exact_mut(4).enumerate() {
        for c in 0..3 {
            pixel[c] = (rgb[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(out)
}
