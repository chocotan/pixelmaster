use super::{semantic, OutputToSourceMapper, BANK_STRIDE, PERSON_SLOTS, SEMANTICS_PER_SLOT};
use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;

/// Build visual ruby overlay RGBA for inspecting a local mask channel or semantic slot.
pub(crate) fn build_local_overlay_rgba(
    analysis: &PhotoAnalysis,
    mask: u8,
    semantic: u8,
) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    if mask >= 6 || semantic as usize >= SEMANTICS_PER_SLOT || bank.len() % BANK_STRIDE != 0 {
        return None;
    }
    let mut rgba = Vec::with_capacity(bank.len() / SEMANTICS_PER_SLOT);
    for pixel in bank.chunks_exact(BANK_STRIDE) {
        let coverage = match mask {
            0 => (0..PERSON_SLOTS)
                .map(|slot| pixel[slot * SEMANTICS_PER_SLOT + semantic as usize])
                .max()
                .unwrap_or(0),
            1 => pixel[semantic::BACKGROUND],
            _ => pixel[(mask as usize - 2) * SEMANTICS_PER_SLOT + semantic as usize],
        };
        let alpha = ((coverage as u16 * 140) / 255) as u8;
        rgba.extend_from_slice(&[255, 64, 96, alpha]);
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

/// Build visual ruby overlay RGBA projected into the current crop + warp output domain so
/// settled mask inspection aligns pixel-for-pixel with cropped/warped preview frames.
pub(crate) fn build_local_overlay_rgba_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    mask: u8,
    semantic: u8,
) -> Result<Option<(u32, u32, Vec<u8>)>> {
    let Some(bank) = analysis.local_tone_bank.as_deref() else {
        return Ok(None);
    };
    if mask >= 6 || semantic as usize >= SEMANTICS_PER_SLOT || bank.len() % BANK_STRIDE != 0 {
        return Ok(None);
    }
    let mapper = OutputToSourceMapper::new(analysis, params)?;
    if mapper.is_identity() {
        return Ok(build_local_overlay_rgba(analysis, mask, semantic));
    }
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    if pw == 0 || ph == 0 || bank.len() != pw * ph * BANK_STRIDE {
        return Ok(None);
    }
    let max_edge = analysis.proxy_width.max(analysis.proxy_height).max(1);
    let (out_w, out_h) = mapper.output_fit(max_edge, max_edge);
    let ow = out_w as usize;
    let oh = out_h as usize;
    let mut rgba = vec![0u8; ow * oh * 4];
    let read_cov = |x: usize, y: usize| -> f32 {
        let base = (y * pw + x) * BANK_STRIDE;
        let cov = match mask {
            0 => (0..PERSON_SLOTS)
                .map(|slot| bank[base + slot * SEMANTICS_PER_SLOT + semantic as usize])
                .max()
                .unwrap_or(0),
            1 => bank[base + semantic::BACKGROUND],
            _ => bank[base + (mask as usize - 2) * SEMANTICS_PER_SLOT + semantic as usize],
        };
        cov as f32
    };
    {
        use rayon::prelude::*;
        rgba.par_chunks_exact_mut(ow * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (y as f32 + 0.5) / oh as f32;
                for x in 0..ow {
                    let u = (x as f32 + 0.5) / ow as f32;
                    let (su, sv) = mapper.map_output_norm(u, v);
                    let idx = x * 4;
                    if su < 0.0 || su > 1.0 || sv < 0.0 || sv > 1.0 {
                        row[idx..idx + 4].copy_from_slice(&[255, 64, 96, 0]);
                        continue;
                    }
                    let fx = (su * pw as f32 - 0.5).clamp(0.0, (pw - 1) as f32);
                    let fy = (sv * ph as f32 - 0.5).clamp(0.0, (ph - 1) as f32);
                    let x0 = fx.floor() as usize;
                    let y0 = fy.floor() as usize;
                    let x1 = (x0 + 1).min(pw - 1);
                    let y1 = (y0 + 1).min(ph - 1);
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let top = read_cov(x0, y0) * (1.0 - tx) + read_cov(x1, y0) * tx;
                    let bot = read_cov(x0, y1) * (1.0 - tx) + read_cov(x1, y1) * tx;
                    let cov = top * (1.0 - ty) + bot * ty;
                    let alpha = ((cov * 140.0) / 255.0).round().clamp(0.0, 255.0) as u8;
                    row[idx..idx + 4].copy_from_slice(&[255, 64, 96, alpha]);
                }
            });
    }
    Ok(Some((out_w, out_h, rgba)))
}
