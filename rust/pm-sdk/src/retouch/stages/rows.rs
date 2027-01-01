//! Ordered RGB replay for a clipped model input or a final output strip.
//! Native strength preparation happens once per prefix, outside the row loop.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn prepare_row_stages(
    stages: &mut [Option<Stage>; COUNT],
    order: &[usize],
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    context: Option<&features::Context>,
    view: View,
    strict_upstream: bool,
    cancel: &CancellationToken,
) -> Result<()> {
    for &stage_idx in order {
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
                feature_upstream_for_view_mode_sub(strengths, sub, stage_idx, view, true);
            anyhow::ensure!(
                stage.quality == StageQuality::Exact && stage.upstream == expected,
                "stale downstream retouch endpoint"
            );
        }
        stage
            .data
            .apply_native(context, degree, strengths, sub, cancel)?;
    }
    Ok(())
}

pub(super) struct OrderedRows<'a> {
    pub stages: &'a [Option<Stage>; COUNT],
    pub context: Option<&'a features::Context>,
    pub strengths: &'a [f32; COUNT],
    pub sub: SparseSubParams,
    pub cancel: &'a CancellationToken,
}

impl OrderedRows<'_> {
    /// `left` is local to the cached frame, while `strip.origin` includes the
    /// canvas offset. Sparse patches and native projections use different spaces.
    pub(super) fn replay(
        &self,
        strip: RgbStrip,
        left: u32,
        order: &[usize],
        base: &[u8],
        rgb: &mut [f32],
    ) -> Result<()> {
        let RgbStrip {
            width,
            y: y0,
            origin,
            ..
        } = strip;
        let Self {
            stages,
            context,
            strengths,
            sub,
            cancel,
        } = *self;
        let mut restore = makeup_protect::GroupRestore::default();
        for &i in order {
            let degree = strengths[i];
            if degree != 0.0 {
                restore.begin(i, strengths, context, rgb);
                let stage = &stages[i];
                let data = &stage
                    .as_ref()
                    .context("missing retouch stage endpoint")?
                    .data;
                match data {
                    #[cfg(test)]
                    StageData::Full(_) => {
                        let stride = strip.canvas.map_or(width, |c| c[0] as usize);
                        apply_single_full_stage_slice(
                            rgb,
                            stage,
                            degree,
                            (y0 * stride + left as usize) * 3,
                        )?;
                    }
                    StageData::Teeth(_) | StageData::Glasses(_) | StageData::Sparse(_) => {
                        for (dy, row) in rgb.chunks_exact_mut(width * 3).enumerate() {
                            let y = (y0 + dy) as u32;
                            let start = [origin[0], origin[1] + y];
                            match data {
                                StageData::Teeth(teeth) => {
                                    teeth.project_rgb(context, degree, row, width, start)?
                                }
                                StageData::Glasses(glasses) => glasses
                                    .project_rgb(context, degree, row, width, start, cancel)?,
                                StageData::Sparse(patches) => apply_sparse_patches_row(
                                    row, y, left, width, i, patches, degree, sub,
                                ),
                                _ => unreachable!(),
                            }
                        }
                    }
                    StageData::Gpu512(_) => bail!("unmaterialized Gpu512 retouch stage"),
                    native => native.project_native_rgb(rgb, strip, degree)?,
                }
            }
            restore.finish(i, context, rgb, base, width, [left as usize, y0]);
        }
        Ok(())
    }
}

/// The Full diagnostic path is the only view whose model canvas can exceed
/// the float budget. Read from its existing RGBA base into caller-owned scratch.
pub(in crate::retouch) fn stage_input_ordered(
    cache: &Cache,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    stop_pos: usize,
    [x, y]: [u32; 2],
    row: &mut [f32],
    cancel: &CancellationToken,
) -> Result<()> {
    cancel.check()?;
    let base = &cache.base;
    let width = row.len() / 3;
    anyhow::ensure!(
        !row.is_empty()
            && row.len() % 3 == 0
            && y < base.height
            && x as usize + width <= base.width as usize,
        "ordered retouch row outside base frame"
    );
    let start = (y as usize * base.width as usize + x as usize) * 4;
    let rgba = base
        .rgba
        .get(start..start + width * 4)
        .context("incomplete retouch base row")?;
    for (dst, src) in row.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
        for c in 0..3 {
            dst[c] = f32::from(src[c]) / 255.;
        }
    }
    let layers = OrderedRows {
        stages: &cache.stages,
        context: cache.features.as_ref(),
        strengths,
        sub,
        cancel,
    };
    let strip = RgbStrip {
        width,
        y: y as usize,
        rows: 1,
        canvas: Some([base.width, base.height]),
        origin: [x, 0],
    };
    layers.replay(strip, x, &EXEC_ORDER[..stop_pos], rgba, row)
}
