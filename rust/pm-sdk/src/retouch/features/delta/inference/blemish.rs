//! The blemish model returns repaired RGB and three independent masks.
//! Restore both to canvas coordinates before computing signed detail.
use super::orientation::UprightRoi;
use super::*;

pub(super) fn predict(
    cache: &Cache,
    model: Option<&mut RetouchEndpointModel>,
    item: &PreparedRoi,
    edge: usize,
) -> Result<Prediction> {
    let model = model.context("retouch model missing for multihead stage")?;
    let ctx = cache
        .features
        .as_ref()
        .context("missing blemish geometry")?;
    let upright = UprightRoi::new(edge, ctx.crop_orientation)?;
    let mut prepared = {
        let input = upright.input(item.masked_input(StageId::FaceBlemish))?;
        let (rgb, skin, preserved) = input.planes();
        model.prepare_multihead_6ch(rgb, skin, preserved)?
    };
    if !upright.is_identity() {
        prepared.repair_rgb = upright.to_canvas(&prepared.repair_rgb);
        prepared.tri_masks = upright.to_canvas(&prepared.tri_masks);
    }
    let source = item.input.pixels();
    for (dst, src) in prepared.repair_rgb.iter_mut().zip(source) {
        *dst -= src;
    }
    let high_freq = compute_high_freq_rgb(source, &prepared.repair_rgb, edge, edge);
    Ok(Prediction::Blemish {
        delta: prepared.repair_rgb,
        masks: prepared.tri_masks,
        high_freq,
    })
}

/// Source-correlated erased micro-pore luminance recovery: restores only fine skin pores
/// actually present in `rgb` and smoothed away by the blemish model (`-hp(delta)` aligned with
/// `hp(rgb)`), while suppressing blemish/acne spikes and strictly capping anti-repair back-fill
/// so shallow acne/spot removals are preserved.
fn compute_high_freq_rgb(rgb: &[f32], delta: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut d_lum = vec![0.0f32; n];
    let mut s_lum = vec![0.0f32; n];
    d_lum
        .par_chunks_exact_mut(w)
        .zip(s_lum.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (d_row, s_row))| {
            let base = y * w * 3;
            for x in 0..w {
                let s = base + x * 3;
                d_row[x] = 0.299 * delta[s] + 0.587 * delta[s + 1] + 0.114 * delta[s + 2];
                s_row[x] = 0.299 * rgb[s] + 0.587 * rgb[s + 1] + 0.114 * rgb[s + 2];
            }
        });
    // Separable Gaussian sigma = 1.6 (radius 4): separates low-freq blemish patch fill
    // from high-freq 1-3px skin pore texture erased by the network.
    const K_COARSE: [f32; 9] = [
        0.0120, 0.0401, 0.1039, 0.2078, 0.2724, 0.2078, 0.1039, 0.0401, 0.0120,
    ];
    let mut tmp_d = vec![0.0f32; n];
    let mut tmp_s = vec![0.0f32; n];
    tmp_d
        .par_chunks_exact_mut(w)
        .zip(tmp_s.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (td_row, ts_row))| {
            let d_src = &d_lum[y * w..(y + 1) * w];
            let s_src = &s_lum[y * w..(y + 1) * w];
            for x in 0..w {
                let mut ad = 0.0f32;
                let mut asrc = 0.0f32;
                for (ki, &kw) in K_COARSE.iter().enumerate() {
                    let sx = (x as isize + ki as isize - 4).clamp(0, w as isize - 1) as usize;
                    ad += d_src[sx] * kw;
                    asrc += s_src[sx] * kw;
                }
                td_row[x] = ad;
                ts_row[x] = asrc;
            }
        });
    let mut hf = vec![0.0f32; n * 3];
    hf.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let dl_row = &d_lum[y * w..(y + 1) * w];
            let sl_row = &s_lum[y * w..(y + 1) * w];
            let mut sy_rows = [0usize; 9];
            for (ki, row) in sy_rows.iter_mut().enumerate() {
                *row = ((y as isize + ki as isize - 4).clamp(0, h as isize - 1) as usize) * w;
            }
            for x in 0..w {
                let mut coarse_d = 0.0f32;
                let mut coarse_s = 0.0f32;
                for ki in 0..9 {
                    let idx = sy_rows[ki] + x;
                    coarse_d += tmp_d[idx] * K_COARSE[ki];
                    coarse_s += tmp_s[idx] * K_COARSE[ki];
                }
                let dl = dl_row[x];
                let src_hp = sl_row[x] - coarse_s;
                // High-frequency detail lost during repair: hp(orig) - hp(orig + delta) = -hp(delta).
                let raw_pore = -(dl - coarse_d);
                // Require sign correlation with real source micro-texture; reject model ringing/artifacts
                // and never restore more amplitude than existed in source high-pass.
                if raw_pore * src_hp <= 0.0 {
                    continue;
                }
                let mut pore = raw_pore.signum() * raw_pore.abs().min(src_hp.abs());
                // Keep genuine dark/bright blemish removals suppressed.
                if dl > 0.025 && pore < 0.0 {
                    pore *= (-(dl - 0.025) * 28.0).exp();
                } else if dl < -0.025 && pore > 0.0 {
                    pore *= ((dl + 0.025) * 20.0).exp();
                }
                // Compensate composite 0.45 weight with smooth soft clamp (~12/255 effective micro-pore).
                let scaled = pore * 2.42;
                let mut clamped = scaled / (1.0 + (scaled.abs() / 0.107));
                // Never cancel an isolated shallow acne/spot lift: when `clamped` opposes `dl`, cap
                // effective post-composite amplitude (`0.45 * |clamped|`) to <= 0.25..0.35 * |dl|.
                if dl * clamped < 0.0 {
                    let dl_abs = dl.abs();
                    let isolated = coarse_d.abs() < dl_abs * 0.45;
                    let max_cancel_frac = if isolated { 0.25 } else { 0.35 };
                    let max_clamped = (max_cancel_frac / 0.45) * dl_abs;
                    if clamped.abs() > max_clamped {
                        clamped = clamped.signum() * max_clamped;
                    }
                }
                let p = x * 3;
                out_row[p] = clamped;
                out_row[p + 1] = clamped;
                out_row[p + 2] = clamped;
            }
        });
    hf
}
