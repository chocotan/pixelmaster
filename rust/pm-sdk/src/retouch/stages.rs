use super::*;

pub(super) fn stage_matches(stage: &Option<Stage>, upstream: &[f32]) -> bool {
    stage.as_ref().is_some_and(|s| s.quality == StageQuality::Exact && s.upstream == upstream)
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
    let is_full = matches!(stage.as_ref().map(|s| &s.data), Some(StageData::Full(_)));
    if is_full {
        apply_single_full_stage_slice(rgb, stage_idx, stage, skin_masks, degree, 0)
    } else if let Some(Stage { data: StageData::Teeth(data), .. }) = stage.as_ref() {
        data.project_rgb(context, degree, rgb, width, origin)
    } else if let Some(Stage { data: StageData::Glasses(data), .. }) = stage.as_ref() {
        data.project_rgb(context, degree, rgb, width, origin, cancel)
    } else if let Some(Stage {
        data: StageData::Hyq(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::Qyd(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, sub.wocan_keep, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::Textured(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::ClothesWrinkle(data),
        ..
    }) = stage.as_mut()
    {
        let ctx = context.context("missing context for ClothesWrinkle")?;
        data.apply(ctx, sub, cancel)?;
        data.project_rgb_f32_slice(rgb, 0, degree)
    } else if let Some(Stage {
        data: StageData::HairSmooth(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::Jawline(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::QygV21(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::EyelidV2(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, sub, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::SkinDbFlat(data) | StageData::SkinDbStereo(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, sub, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::SxbV2Fold(data) | StageData::SxbV2Shadow(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::JwV6(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::Wrinkles323(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, sub, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::CwV6(data),
        ..
    }) = stage.as_mut()
    {
        data.apply(degree, cancel)?;
        let height = (rgb.len() / 3) / width.max(1);
        let canvas = match view {
            View::Region { .. } => data.full_extent(),
            _ => [width as u32, height as u32],
        };
        data.project_rgb_f32(rgb, width, 0, height, canvas, origin)
    } else if let Some(Stage {
        data: StageData::Sparse(patches),
        ..
    }) = stage.as_ref()
    {
        apply_sparse_patches(rgb, width, stage_idx, patches, degree, sub);
        Ok(())
    } else if matches!(stage.as_ref().map(|s| &s.data), Some(StageData::Gpu512(_))) {
        anyhow::bail!("unmaterialized Gpu512 retouch stage");
    } else {
        anyhow::bail!("missing retouch stage endpoint");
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

/// The deployed sub-heads may exceed the main mask, so retain the full-strength
/// union. Calibrate confidence before applying either slider. With texture
/// retention off, the acne slider owns everything outside the spot component.
/// Keep in sync with MODE_BLEMISH_MULTIHEAD in retouch_composite.wgsl.
#[inline]
pub(super) fn blemish_coverage(masks: &[f32], acne: f32, spot: f32) -> f32 {
    let calibrated = |m: f32| {
        let m = m.clamp(0.0, 1.0);
        let t = ((m - 0.12) / 0.14).clamp(0.0, 1.0);
        m * (t * t * (3.0 - 2.0 * t))
    };
    let total = calibrated(masks[0].max(masks[1]).max(masks[2]));
    let freckles = calibrated(masks[2]);
    (total - freckles) * acne + freckles * spot
}

/// Blend a single row (`ly` within `patch`, spanning `lx_start..lx_end`) of a sparse delta patch
/// into `rgb_row`, where `lx = lx_start` maps to `rgb_row[dst_x0 * 3..]`.
#[inline]
fn apply_sparse_patch_row(
    rgb_row: &mut [f32],
    dst_x0: usize,
    stage_idx: usize,
    patch: &SparseDeltaPatch,
    ly: usize,
    pw: usize,
    lx_start: usize,
    lx_end: usize,
    deg: f32,
    wk: f32,
    sub: SparseSubParams,
) {
    let src_row = ly * pw * 3;
    let m_row = ly * pw;
    if stage_idx == StageId::FaceBlemish.index() {
        if let Some(mm) = patch.multihead_masks.as_deref() {
            let a_val = sub.blemish_acne.clamp(0.0, 1.0);
            let f_val = sub.blemish_spot.clamp(0.0, 1.0);
            let smask = patch.body_mask.as_deref();
            for lx in lx_start..lx_end {
                let mask_val = smask.map_or(1.0, |m| m[m_row + lx]);
                let mask_gate = dsp::smoothstep(0.04, 0.45, mask_val);
                if mask_gate <= 0.0 {
                    continue;
                }
                let s = src_row + lx * 3;
                let eff_p = blemish_coverage(&mm[s..s + 3], a_val, f_val) * mask_gate;
                let alpha = (deg * eff_p).clamp(0.0, 1.0);
                if alpha > 1e-4 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + patch.delta[s] * alpha).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + patch.delta[s + 1] * alpha).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + patch.delta[s + 2] * alpha).clamp(0.0, 1.0);
                }
            }
            return;
        }
    }
    if stage_idx == StageId::DoubleChin.index() {
        // The RGB endpoint includes learned shading. The shadow control adds only the contour pass.
        if deg <= 0.0 {
            return;
        }
        let rem = sub.sxb_master * sub.sxb_cd;
        let yy = sub.sxb_master * sub.sxb_yy;
        let jmask = if yy > 0.0 {
            patch.wocan_mask.as_deref()
        } else {
            None
        };
        let smask = patch.body_mask.as_deref();
        for lx in lx_start..lx_end {
            let gate = smask.map_or(1.0, |sm| sm[m_row + lx].clamp(0.0, 1.0));
            if gate <= 1e-4 {
                continue;
            }
            let d = (dst_x0 + (lx - lx_start)) * 3;
            let s = src_row + lx * 3;
            let mut rr = rgb_row[d];
            let mut gg = rgb_row[d + 1];
            let mut bb = rgb_row[d + 2];
            let mut touched = false;
            if rem > 0.0 {
                let dr = patch.delta[s];
                let dg = patch.delta[s + 1];
                let db = patch.delta[s + 2];
                if dr != 0.0 || dg != 0.0 || db != 0.0 {
                    let rg = rem * gate;
                    rr = (rr + dr * rg).clamp(0.0, 1.0);
                    gg = (gg + dg * rg).clamp(0.0, 1.0);
                    bb = (bb + db * rg).clamp(0.0, 1.0);
                    touched = true;
                }
            }
            if let Some(jm) = jmask {
                let sw = (yy * jm[m_row + lx] * gate).clamp(0.0, 1.0);
                if sw > 1e-4 {
                    let lum = 0.299 * rr + 0.587 * gg + 0.114 * bb;
                    let ht = ((lum - 0.04) / 0.18).clamp(0.0, 1.0);
                    let head = ht * ht * (3.0 - 2.0 * ht);
                    let eff = sw * head;
                    rr = (rr * (1.0 - eff * 0.125)).clamp(0.0, 1.0);
                    gg = (gg * (1.0 - eff * 0.148)).clamp(0.0, 1.0);
                    bb = (bb * (1.0 - eff * 0.162)).clamp(0.0, 1.0);
                    touched = true;
                }
            }
            if touched {
                rgb_row[d] = rr;
                rgb_row[d + 1] = gg;
                rgb_row[d + 2] = bb;
            }
        }
    } else if (stage_idx == StageId::NasolabialFolds.index()
        && patch.body_mask.is_none()
        && (sub.flw_left > 0.0 || sub.flw_right > 0.0))
        || (stage_idx == StageId::EyelidTape.index()
            && patch.body_mask.is_none()
            && (sub.sypt_left > 0.0 || sub.sypt_right > 0.0))
    {
        let (left_deg, right_deg) = if stage_idx == StageId::NasolabialFolds.index() {
            (sub.flw_left, sub.flw_right)
        } else {
            (sub.sypt_left, sub.sypt_right)
        };
        let smask = patch.wocan_mask.as_deref();
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let eff = if let Some(sm) = smask {
                    let sr = sm[m_row + lx].clamp(0.0, 1.0);
                    (left_deg * (1.0 - sr) + right_deg * sr).clamp(0.0, 1.0)
                } else {
                    deg
                };
                if eff > 1e-4 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + dr * eff).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + dg * eff).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + db * eff).clamp(0.0, 1.0);
                }
            }
        }
    } else if stage_idx == StageId::BeardShadow.index() || stage_idx == StageId::BeardStubble.index() {
        let hp = sub.huxu_protect.clamp(0.0, 1.0);
        let bcore = if hp > 0.005 {
            patch.wocan_mask.as_deref()
        } else {
            None
        };
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let eff = if let Some(bc) = bcore {
                    deg * (1.0 - 0.88 * hp * bc[m_row + lx]).clamp(0.0, 1.0)
                } else {
                    deg
                };
                if eff > 1e-4 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + dr * eff).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + dg * eff).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + db * eff).clamp(0.0, 1.0);
                }
            }
        }
    } else if let Some(bmask) = &patch.body_mask {
        for lx in lx_start..lx_end {
            let m = bmask[m_row + lx];
            let ratio = if stage_idx == StageId::BodyNeutralGray.index() {
                super::neutral_gray::degree_ratio(m, deg)
            } else {
                (m / 0.80).clamp(0.0, 1.0) * deg
            };
            if ratio > 1e-4 {
                let d = (dst_x0 + (lx - lx_start)) * 3;
                let s = src_row + lx * 3;
                rgb_row[d] = (rgb_row[d] + patch.delta[s] * ratio).clamp(0.0, 1.0);
                rgb_row[d + 1] = (rgb_row[d + 1] + patch.delta[s + 1] * ratio).clamp(0.0, 1.0);
                rgb_row[d + 2] = (rgb_row[d + 2] + patch.delta[s + 2] * ratio).clamp(0.0, 1.0);
            }
        }
    } else if let Some(wmask) = patch.wocan_mask.as_deref().filter(|_| wk > 0.0) {
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let eff = deg * (1.0 - wk * wmask[m_row + lx]).clamp(0.0, 1.0);
                if eff > 0.0 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + dr * eff).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + dg * eff).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + db * eff).clamp(0.0, 1.0);
                }
            }
        }
    } else {
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let d = (dst_x0 + (lx - lx_start)) * 3;
                rgb_row[d] = (rgb_row[d] + dr * deg).clamp(0.0, 1.0);
                rgb_row[d + 1] = (rgb_row[d + 1] + dg * deg).clamp(0.0, 1.0);
                rgb_row[d + 2] = (rgb_row[d + 2] + db * deg).clamp(0.0, 1.0);
            }
        }
    }
}

pub(super) fn apply_sparse_patches(
    rgb: &mut [f32],
    width: usize,
    stage_idx: usize,
    patches: &[SparseDeltaPatch],
    degree: f32,
    sub: SparseSubParams,
) {
    let deg = registry::square_roi_degree(stage_idx, degree) / 100.0;
    let wk = sub.wocan_keep.clamp(0.0, 1.0);
    let row_stride = width * 3;
    for patch in patches {
        let [l, t, r, b] = patch.rect;
        let pw = (r - l) as usize;
        let ph = (b - t) as usize;
        if pw == 0 || ph == 0 {
            continue;
        }
        let l_off = l as usize;
        if ph >= 32 && pw * ph >= 16_384 {
            let y0 = t as usize * row_stride;
            let y1 = b as usize * row_stride;
            rgb[y0..y1]
                .par_chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(|(ly, dst_row)| {
                    apply_sparse_patch_row(
                        dst_row, l_off, stage_idx, patch, ly, pw, 0, pw, deg, wk, sub,
                    );
                });
        } else {
            for ly in 0..ph {
                let row_start = (t as usize + ly) * row_stride;
                let dst_row = &mut rgb[row_start..row_start + row_stride];
                apply_sparse_patch_row(
                    dst_row, l_off, stage_idx, patch, ly, pw, 0, pw, deg, wk, sub,
                );
            }
        }
    }
}

pub(super) fn apply_sparse_patches_row(
    rgb_row: &mut [f32],
    row_y: u32,
    x_offset: u32,
    row_w: usize,
    stage_idx: usize,
    patches: &[SparseDeltaPatch],
    degree: f32,
    sub: SparseSubParams,
) {
    let deg = registry::square_roi_degree(stage_idx, degree) / 100.0;
    let wk = sub.wocan_keep.clamp(0.0, 1.0);
    let x_end = x_offset + row_w as u32;
    for patch in patches {
        let [l, t, r, b] = patch.rect;
        if row_y < t || row_y >= b || r <= x_offset || l >= x_end {
            continue;
        }
        let ly = (row_y - t) as usize;
        let pw = (r - l) as usize;
        let cx0 = l.max(x_offset);
        let cx1 = r.min(x_end);
        let lx_start = (cx0 - l) as usize;
        let lx_end = (cx1 - l) as usize;
        let dst_x0 = (cx0 - x_offset) as usize;
        apply_sparse_patch_row(
            rgb_row, dst_x0, stage_idx, patch, ly, pw, lx_start, lx_end, deg, wk, sub,
        );
    }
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
pub(super) fn stage_input_ordered(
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
pub(super) struct TiledBlockCtx<'a> {
    pub(super) geom_key: &'a str,
    pub(super) upstream_bits: &'a [u32],
    pub(super) full_w: u32,
    pub(super) full_h: u32,
    pub(super) hits: &'a HashMap<TiledBlockKey, std::sync::Arc<Vec<f32>>>,
    pub(super) new_blocks: Vec<(TiledBlockKey, std::sync::Arc<Vec<f32>>)>,
}

pub(super) fn tiled_endpoint(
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
pub(super) fn tile_bounds(w: u32, h: u32, x: u32, y: u32) -> [u32; 4] {
    [
        x.saturating_sub(HALO),
        y.saturating_sub(HALO),
        (x + CORE + HALO).min(w),
        (y + CORE + HALO).min(h),
    ]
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
        match &mut stage.data {
            StageData::Hyq(data) => data.apply(degree, &cancel)?,
            StageData::Qyd(data) => data.apply(degree, sub.wocan_keep, &cancel)?,
            StageData::QygV21(data) => data.apply(degree, &cancel)?,
            StageData::EyelidV2(data) => data.apply(degree, sub, &cancel)?,
            StageData::SkinDbFlat(data) | StageData::SkinDbStereo(data) => data.apply(degree, sub, &cancel)?,
            StageData::SxbV2Fold(data) | StageData::SxbV2Shadow(data) => data.apply(degree, &cancel)?,
            StageData::JwV6(data) => data.apply(degree, &cancel)?,
            StageData::Wrinkles323(data) => data.apply(degree, sub, &cancel)?,
            StageData::CwV6(data) => data.apply(degree, &cancel)?,
            StageData::Textured(data) => data.apply(degree, &cancel)?,
            StageData::ClothesWrinkle(data) => {
                let ctx = context.context("missing context for ClothesWrinkle")?;
                data.apply(ctx, sub, &cancel)?;
            }
            StageData::HairSmooth(data) => data.apply(degree, &cancel)?,
            StageData::Jawline(data) => data.apply(degree, &cancel)?,
            _ => {}
        }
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
            let mut rgb: Vec<f32> = strip_rgba
                .chunks_exact(4)
                .flat_map(|p| p[..3].iter().map(|&v| v as f32 / 255.0))
                .collect();
            let mut restore = makeup_protect::GroupRestore::default();
            for &stage_idx in &EXEC_ORDER {
                let degree = strengths[stage_idx];
                if degree != 0.0 {
                    restore.begin(stage_idx, &strengths, context, &rgb);
                    let is_full = matches!(
                        stages_ref[stage_idx].as_ref().map(|s| &s.data),
                        Some(StageData::Full(_))
                    );
                    if is_full {
                        apply_single_full_stage_slice(
                            &mut rgb,
                            stage_idx,
                            &stages_ref[stage_idx],
                            skin_masks_ref,
                            degree,
                            row_start * 3,
                        )?;
                    } else if let Some(Stage { data: StageData::Teeth(data), .. }) = stages_ref[stage_idx].as_ref() {
                        for dy in 0..strip_h {
                            let y = y0 + dy;
                            let rslice = &mut rgb[dy * width * 3..(dy + 1) * width * 3];
                            data.project_rgb(context, degree, rslice, width, [origin[0], origin[1] + y as u32])?;
                        }
                    } else if let Some(Stage { data: StageData::Glasses(data), .. }) = stages_ref[stage_idx].as_ref() {
                        for dy in 0..strip_h {
                            let y = y0 + dy;
                            let rslice = &mut rgb[dy * width * 3..(dy + 1) * width * 3];
                            data.project_rgb(context, degree, rslice, width, [origin[0], origin[1] + y as u32], &cancel)?;
                        }
                    } else if let Some(Stage {
                        data: StageData::Hyq(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::Qyd(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::Textured(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::ClothesWrinkle(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        data.project_rgb_f32_slice(&mut rgb, row_start, degree)?;
                    } else if let Some(Stage {
                        data: StageData::HairSmooth(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::Jawline(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::QygV21(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::EyelidV2(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::SkinDbFlat(data) | StageData::SkinDbStereo(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::SxbV2Fold(data) | StageData::SxbV2Shadow(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::JwV6(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::Wrinkles323(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::CwV6(data),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        let canvas = match view {
                            View::Region { .. } => data.full_extent(),
                            _ => [width as u32, height as u32],
                        };
                        data.project_rgb_f32(&mut rgb, width, y0, strip_h, canvas, origin)?;
                    } else if let Some(Stage {
                        data: StageData::Sparse(patches),
                        ..
                    }) = stages_ref[stage_idx].as_ref()
                    {
                        for dy in 0..strip_h {
                            let y = y0 + dy;
                            let rslice = &mut rgb[dy * width * 3..(dy + 1) * width * 3];
                            apply_sparse_patches_row(
                                rslice,
                                y as u32,
                                0,
                                width,
                                stage_idx,
                                patches,
                                degree,
                                sub,
                            );
                        }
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
