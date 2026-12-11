use super::*;
use super::mask_cache::{resized_source_for_stage, roi_mask_cached_with_gate};
use crate::retouch::refiners::refine_stage_delta;
use crate::retouch::registry::{ExecKind, StageId};
use pm_ai::retouch_endpoint::RetouchPreset;
use crate::execution::{ModelOutputRequest, ModelOutputServices, ModelRgbInput, RequestCancellation};

fn trace_cpu_phase(stage: StageId, phase: &str, started: Instant, ort_ms: f64) {
    if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[retouch_cpu] stage={stage:?} phase={phase} wall_ms={wall_ms:.6} ort_ms={ort_ms:.6} non_ort_ms={:.6}",
            (wall_ms - ort_ms).max(0.0));
    }
}

#[derive(Clone)]
pub(in crate::retouch) struct CachedFeatureDelta512 {
    pub(in crate::retouch) roi_idx: usize,
    pub(in crate::retouch) edge: usize,
    pub(in crate::retouch) delta_512: Arc<[f32]>,
    pub(in crate::retouch) mask_512: Arc<[f32]>,
    pub(in crate::retouch) wocan_512: Option<Arc<[f32]>>,
    pub(in crate::retouch) multihead_masks_512: Option<Arc<[f32]>>,
    pub(in crate::retouch) high_freq_512: Option<Arc<[f32]>>,
}

/// Separable Gaussian high-pass (`orig - blur(orig, sigma=1.6)`) for pore texture preservation.
fn compute_high_freq_rgb(rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    // Normalized 1D Gaussian kernel for sigma = 1.6 (radius = 5)
    const R: usize = 5;
    const K: [f32; 2 * R + 1] = [
        0.002975, 0.013306, 0.043937, 0.107206, 0.193361, 0.278430,
        0.193361, 0.107206, 0.043937, 0.013306, 0.002975,
    ];
    let mut tmp = vec![0.0f32; w * h * 3];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sx = (x as isize + ki as isize - R as isize).clamp(0, w as isize - 1) as usize;
                let s = (row + sx) * 3;
                acc[0] += rgb[s] * kw;
                acc[1] += rgb[s + 1] * kw;
                acc[2] += rgb[s + 2] * kw;
            }
            let d = (row + x) * 3;
            tmp[d] = acc[0];
            tmp[d + 1] = acc[1];
            tmp[d + 2] = acc[2];
        }
    }
    let mut hf = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sy = (y as isize + ki as isize - R as isize).clamp(0, h as isize - 1) as usize;
                let s = (sy * w + x) * 3;
                acc[0] += tmp[s] * kw;
                acc[1] += tmp[s + 1] * kw;
                acc[2] += tmp[s + 2] * kw;
            }
            let d = (y * w + x) * 3;
            hf[d] = rgb[d] - acc[0];
            hf[d + 1] = rgb[d + 1] - acc[1];
            hf[d + 2] = rgb[d + 2] - acc[2];
        }
    }
    hf
}

#[derive(Clone, Copy)]
struct PatchOverlapMeta {
    /// Clipped rect in cache-local coords (matches `patch.rect`).
    rect: [u32; 4],
    /// Offset of `rect` inside the full ROI (`0, 0` on Preview/Full; `(cl-rl, ct-rt)` on Region).
    off_x: usize,
    off_y: usize,
    full_rw: usize,
    full_rh: usize,
}

#[inline]
fn patch_feather_weight(full_lx: usize, full_ly: usize, full_rw: usize, full_rh: usize) -> f32 {
    let bw = (full_rw as f32 * 0.12).max(2.0);
    let bh = (full_rh as f32 * 0.12).max(2.0);
    let dx = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
    let dy = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
    let tx = (dx / bw).clamp(0.0, 1.0);
    let ty = (dy / bh).clamp(0.0, 1.0);
    (tx * tx * (3.0 - 2.0 * tx)) * (ty * ty * (3.0 - 2.0 * ty))
}

/// Seamless `Σ(w * delta) / Σw` partition-of-unity normalization for multi-tile `StageId::Qsf`.
/// Each worker uses one union-width scratch row; ROI summation order stays unchanged.
fn normalize_qsf_patches(patches: &mut [SparseDeltaPatch], weights: &[Vec<f32>]) {
    if patches.is_empty() || patches.len() != weights.len() {
        return;
    }
    let mut ux0 = u32::MAX;
    let mut uy0 = u32::MAX;
    let mut ux1 = 0u32;
    let mut uy1 = 0u32;
    for p in patches.iter() {
        let [l, t, r, b] = p.rect;
        if r > l && b > t {
            ux0 = ux0.min(l);
            uy0 = uy0.min(t);
            ux1 = ux1.max(r);
            uy1 = uy1.max(b);
        }
    }
    let uw = ux1.saturating_sub(ux0) as usize;
    if uw == 0 || uy1 <= uy0 {
        return;
    }
    struct Rows<'a> {
        top: u32,
        bottom: u32,
        left: usize,
        width: usize,
        weights: &'a [f32],
        delta: &'a mut [f32],
    }
    const BAND_ROWS: u32 = 32;
    let mut bands: Vec<Vec<Rows<'_>>> = (0..(uy1 - uy0).div_ceil(BAND_ROWS)).map(|_| Vec::new()).collect();
    for (patch, weights) in patches.iter_mut().zip(weights) {
        let [l, t, r, b] = patch.rect;
        if r <= l || b <= t { continue; }
        let width = (r - l) as usize;
        let mut delta = patch.delta.as_mut_slice();
        let mut weights = weights.as_slice();
        let mut top = t;
        while top < b {
            let band = ((top - uy0) / BAND_ROWS) as usize;
            let bottom = b.min(top.saturating_add(BAND_ROWS - (top - uy0) % BAND_ROWS));
            let len = (bottom - top) as usize * width;
            let (rows, tail) = delta.split_at_mut(len * 3);
            let (w_rows, w_tail) = weights.split_at(len);
            bands[band].push(Rows { top, bottom, left: (l - ux0) as usize, width, weights: w_rows, delta: rows });
            delta = tail;
            weights = w_tail;
            top = bottom;
        }
    }
    bands.into_par_iter().enumerate().for_each(|(band, mut patches)| {
        let mut w_sum = vec![0.0f32; uw];
        let top = uy0 + band as u32 * BAND_ROWS;
        for gy in top..uy1.min(top.saturating_add(BAND_ROWS)) {
            w_sum.fill(0.0);
            for patch in &patches {
                if gy < patch.top || gy >= patch.bottom { continue; }
                let row = (gy - patch.top) as usize * patch.width;
                let sums = &mut w_sum[patch.left..][..patch.width];
                for (sum, weight) in sums.iter_mut().zip(&patch.weights[row..][..patch.width]) {
                    *sum += weight;
                }
            }
            for patch in &mut patches {
                if gy < patch.top || gy >= patch.bottom { continue; }
                let row = (gy - patch.top) as usize * patch.width;
                let weights = &patch.weights[row..][..patch.width];
                let delta = &mut patch.delta[row * 3..][..patch.width * 3];
                let sums = &w_sum[patch.left..][..patch.width];
                for ((rgb, &weight), &total) in delta.chunks_exact_mut(3).zip(weights).zip(sums) {
                    if weight > 0.0 && total > 1e-6 {
                        let inv = 1.0 / total;
                        rgb[0] *= inv;
                        rgb[1] *= inv;
                        rgb[2] *= inv;
                    }
                }
            }
        }
    });
}

/// Prevent double-addition in overlap zones when a single stage splits an anatomical region
/// into multiple overlapping ROIs (e.g. long limbs in `body_blemish_rois`, clasped `hands`,
/// or adjacent `upper_bodies` armpits). Divides overlapping pixels by `total_weight.max(1.0)`
/// so summed patches form a smooth partition of unity (`<= 1.0`).
fn normalize_overlapping_patches(
    patches: &mut [SparseDeltaPatch],
    meta: &[PatchOverlapMeta],
    do_feather: bool,
) {
    let n = patches.len();
    if n <= 1 || meta.len() != n {
        return;
    }
    let mut has_overlap = false;
    let mut ux0 = u32::MAX;
    let mut uy0 = u32::MAX;
    let mut ux1 = 0u32;
    let mut uy1 = 0u32;
    for i in 0..n {
        let a = patches[i].rect;
        for j in (i + 1)..n {
            let b = patches[j].rect;
            let ix0 = a[0].max(b[0]);
            let iy0 = a[1].max(b[1]);
            let ix1 = a[2].min(b[2]);
            let iy1 = a[3].min(b[3]);
            if ix1 > ix0 && iy1 > iy0 {
                has_overlap = true;
                ux0 = ux0.min(ix0);
                uy0 = uy0.min(iy0);
                ux1 = ux1.max(ix1);
                uy1 = uy1.max(iy1);
            }
        }
    }
    if !has_overlap {
        return;
    }
    let uw = (ux1 - ux0) as usize;
    let uh = (uy1 - uy0) as usize;
    if uw == 0 || uh == 0 || uw.saturating_mul(uh) > 16_000_000 {
        return;
    }
    let mut w_sum = vec![0.0f32; uw * uh];
    w_sum.par_chunks_exact_mut(uw).enumerate().for_each(|(row, sums)| {
        let gy = uy0 + row as u32;
        for (patch, m) in patches.iter().zip(meta.iter()) {
            let [l, t, r, b] = m.rect;
            let ix0 = l.max(ux0);
            let ix1 = r.min(ux1);
            if gy < t || gy >= b || ix1 <= ix0 { continue; }
            let pw = (r - l) as usize;
            let ly = (gy - t) as usize;
            let d_row = ly * pw * 3;
            for gx in ix0..ix1 {
                let lx = (gx - l) as usize;
                let s = d_row + lx * 3;
                if patch.delta[s] == 0.0 && patch.delta[s + 1] == 0.0 && patch.delta[s + 2] == 0.0 {
                    continue;
                }
                let w = if do_feather {
                    patch_feather_weight(m.off_x + lx, m.off_y + ly, m.full_rw, m.full_rh)
                } else {
                    1.0
                };
                sums[(gx - ux0) as usize] += w;
            }
        }
    });
    patches.par_iter_mut().zip(meta.par_iter()).for_each(|(patch, m)| {
        let [l, t, r, b] = m.rect;
        let ix0 = l.max(ux0);
        let iy0 = t.max(uy0);
        let ix1 = r.min(ux1);
        let iy1 = b.min(uy1);
        if ix1 <= ix0 || iy1 <= iy0 {
            return;
        }
        let pw = (r - l) as usize;
        patch.delta.par_chunks_exact_mut(pw * 3).enumerate().for_each(|(ly, delta)| {
            let gy = t + ly as u32;
            if gy < iy0 || gy >= iy1 { return; }
            let u_row = (gy - uy0) as usize * uw;
            for gx in ix0..ix1 {
                let total = w_sum[u_row + (gx - ux0) as usize];
                if total > 1.0001 {
                    let inv = 1.0 / total;
                    let s = (gx - l) as usize * 3;
                    delta[s] *= inv;
                    delta[s + 1] *= inv;
                    delta[s + 2] *= inv;
                }
            }
        });
    });
}

// These RGB endpoints already contain mask conditioning; retain zero support, not a second blend.
#[inline]
fn endpoint_alpha(stage: StageId, mask: f32) -> f32 {
    if matches!(stage, StageId::Qhq | StageId::Qhz | StageId::TattooRemove | StageId::Hyq | StageId::Qyd) {
        if mask > 0.0 { 1.0 } else { 0.0 }
    } else {
        (mask / 0.80).clamp(0.0, 1.0)
    }
}

struct UpsampleStdParams<'a> {
    stage_id: StageId,
    edge: usize,
    full_rw: usize,
    full_rh: usize,
    cw: usize,
    ch: usize,
    off_x: usize,
    off_y: usize,
    bw_f: f32,
    bh_f: f32,
    do_feather: bool,
    is_qsf_multi: bool,
    mask_px: &'a [f32],
    delta_512: &'a [f32],
    gate_roi: Option<&'a [u8]>,
    x0s: &'a [usize],
    x1s: &'a [usize],
    xts: &'a [f32],
}

#[inline]
fn upsample_standard_patch_row(
    inp: &UpsampleStdParams<'_>,
    dy: usize,
    d_row: &mut [f32],
    mut qw_row: Option<&mut [f32]>,
) {
    let max_e = inp.edge.saturating_sub(1);
    let edge_f = inp.edge as f64;
    let full_rh_f = inp.full_rh as f64;
    let full_ly = inp.off_y + dy;
    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
    let iy0 = fy.floor() as usize;
    let iy1 = (iy0 + 1).min(max_e);
    let ty = (fy - iy0 as f64) as f32;
    let ity = 1.0 - ty;
    let row0 = iy0 * inp.edge;
    let row1 = iy1 * inp.edge;
    let gate_row = inp.gate_roi.map(|g| &g[dy * inp.cw..][..inp.cw]);
    let wy = if inp.do_feather {
        let d_edge_y = (full_ly as f32 + 0.5).min((inp.full_rh - full_ly) as f32 - 0.5);
        let t_y = (d_edge_y / inp.bh_f).clamp(0.0, 1.0);
        t_y * t_y * (3.0 - 2.0 * t_y)
    } else {
        1.0
    };
    let unattenuated = matches!(inp.stage_id, StageId::Qsf | StageId::HairStrand);
    for dx in 0..inp.cw {
        if let Some(gr) = gate_row {
            if gr[dx] == 0 {
                continue;
            }
        }
        let ix0 = inp.x0s[dx];
        let ix1 = inp.x1s[dx];
        let m00 = inp.mask_px[row0 + ix0];
        let m10 = inp.mask_px[row0 + ix1];
        let m01 = inp.mask_px[row1 + ix0];
        let m11 = inp.mask_px[row1 + ix1];
        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
            continue;
        }
        let tx = inp.xts[dx];
        let itx = 1.0 - tx;
        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
        let alpha = endpoint_alpha(inp.stage_id, mask_val);
        if alpha <= 0.0 {
            continue;
        }
        let feather = if inp.do_feather {
            let full_lx = inp.off_x + dx;
            let d_edge_x = (full_lx as f32 + 0.5).min((inp.full_rw - full_lx) as f32 - 0.5);
            let t_x = (d_edge_x / inp.bw_f).clamp(0.0, 1.0);
            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
        } else {
            1.0
        };
        if let Some(ref mut qw) = qw_row {
            qw[dx] = feather;
        }
        let weight = if unattenuated { feather } else { alpha * feather };
        let i00 = (row0 + ix0) * 3;
        let i10 = (row0 + ix1) * 3;
        let i01 = (row1 + ix0) * 3;
        let i11 = (row1 + ix1) * 3;
        let dst = dx * 3;
        for c in 0..3 {
            let top = inp.delta_512[i00 + c] * itx + inp.delta_512[i10 + c] * tx;
            let bot = inp.delta_512[i01 + c] * itx + inp.delta_512[i11 + c] * tx;
            d_row[dst + c] = (top * ity + bot * ty) * weight;
        }
    }
}

/// Upsample standard 512/256 feature deltas (plus optional per-pixel multi-tile `Qsf` weights).
fn upsample_standard_patch(
    inp: &UpsampleStdParams<'_>,
    delta_dst: &mut [f32],
    qsf_weights: &mut Vec<Vec<f32>>,
) {
    if inp.is_qsf_multi {
        let mut qsf_w = vec![0.0f32; inp.cw * inp.ch];
        delta_dst
            .par_chunks_exact_mut(inp.cw * 3)
            .zip(qsf_w.par_chunks_exact_mut(inp.cw))
            .enumerate()
            .for_each(|(dy, (d_row, qw_row))| {
                upsample_standard_patch_row(inp, dy, d_row, Some(qw_row));
            });
        qsf_weights.push(qsf_w);
    } else {
        delta_dst
            .par_chunks_exact_mut(inp.cw * 3)
            .enumerate()
            .for_each(|(dy, d_row)| upsample_standard_patch_row(inp, dy, d_row, None));
    }
}

#[inline]
pub(in crate::retouch) fn wrinkle_stage_prefix_hash(geom_key: &str, expected_up: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in geom_key.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &v in expected_up {
        let q = (v * 100.0).round() as i32;
        for byte in q.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[inline]
pub(in crate::retouch) fn wrinkle_roi_key(prefix: u64, roi_idx: usize) -> u64 {
    let mut x = prefix ^ ((roi_idx as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// True when a `RoiPatch` stage can skip CPU full-ROI upsampling and composite directly
/// from 512x512 (or 256x256) `CachedFeatureDelta512` on the GPU.
pub(in crate::retouch) fn can_use_gpu512_for_stage(
    stage: usize,
    rois: &[Roi],
    origin: [u32; 2],
    cw: u32,
    ch: u32,
    miss_in_region: bool,
) -> bool {
    if StageId::from_index(stage).is_none() || is_tiled_stage(stage) {
        return false;
    }
    let rx0 = origin[0];
    let ry0 = origin[1];
    let rx1 = rx0.saturating_add(cw);
    let ry1 = ry0.saturating_add(ch);
    let mut clipped: Vec<[u32; 4]> = Vec::with_capacity(rois.len());
    for roi in rois {
        let [rl, rt, rr, rb] = roi.rect;
        if rr <= rl || rb <= rt {
            continue;
        }
        let cl = rl.max(rx0);
        let ct = rt.max(ry0);
        let cr = rr.min(rx1);
        let cb = rb.min(ry1);
        if cr <= cl || cb <= ct {
            continue;
        }
        if miss_in_region && (rl < rx0 || rt < ry0 || rr > rx1 || rb > ry1) {
            return false;
        }
        for prev in &clipped {
            if prev[0].max(cl) < prev[2].min(cr) && prev[1].max(ct) < prev[3].min(cb) {
                return false;
            }
        }
        clipped.push([cl, ct, cr, cb]);
    }
    true
}

const MAX_ROI_INFER_BATCH: usize = 4;

struct ComputedRoi512 {
    entry_idx: usize,
    roi: Roi,
    rect: [u32; 4],
    mask_ref: Arc<CachedRoiMask>,
}

struct PendingBatchRoi {
    roi_idx: usize,
    roi: Roi,
    rect: [u32; 4],
    input: Arc<SourceRgb>,
    mask_ref: Arc<CachedRoiMask>,
}

#[allow(clippy::too_many_arguments)]
fn finalize_roi_entry_512(
    cache: &Cache,
    stage_id: StageId,
    roi_idx: usize,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    input: &SourceRgb,
    cached_mask: Arc<CachedRoiMask>,
    mut delta_512: Vec<f32>,
    multihead_masks_512: Option<Vec<f32>>,
    high_freq_512: Option<Vec<f32>>,
    completed: &mut Vec<CachedFeatureDelta512>,
) -> Result<ComputedRoi512> {
    let started = Instant::now();
    let wocan_512 = if stage_id == StageId::BlemishMultiHead {
        None
    } else {
        let context = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        let refined = refine_stage_delta(
            stage_id,
            context,
            roi,
            rect,
            edge,
            input.pixels(),
            cached_mask.mask_512.pixels(),
            &mut delta_512,
        );
        context.check_projection().with_context(|| format!("局部特征 {} 不适用于当前几何", stage_id.component_id()))?;
        refined
    };
    let entry_idx = completed.len();
    completed.push(CachedFeatureDelta512 {
        roi_idx,
        edge,
        delta_512: delta_512.into(),
        mask_512: cached_mask.mask_512.pixels().into(),
        wocan_512: wocan_512.map(Into::into),
        multihead_masks_512: multihead_masks_512.map(Into::into),
        high_freq_512: high_freq_512.map(Into::into),
    });
    trace_cpu_phase(stage_id, "delta_refine_freeze", started, 0.0);
    Ok(ComputedRoi512 {
        entry_idx,
        roi,
        rect,
        mask_ref: cached_mask,
    })
}

#[allow(clippy::too_many_arguments)]
fn flush_roi_batch_512(
    model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&ModelOutputServices>,
    cache: &Cache,
    stage_id: StageId,
    edge: usize,
    batch: &mut Vec<PendingBatchRoi>,
    completed: &mut Vec<CachedFeatureDelta512>,
    out: &mut Vec<ComputedRoi512>,
    raw_wrinkles: &mut Option<(&mut HashMap<u64, Vec<f32>>, u64)>,
    cancel: &CancellationToken,
) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    cancel.check()?;
    let items = std::mem::take(batch);
    let m = model.context("retouch model missing for endpoint inference")?;
    let refs: Vec<(&SourceRgb, &pm_ai::retouch_endpoint::SourceMask, Option<&pm_ai::retouch_endpoint::SourceMask>)> = items
        .iter()
        .map(|it| {
            (
                it.input.as_ref(),
                &it.mask_ref.mask_512,
                it.mask_ref.preserved_512.as_ref(),
            )
        })
        .collect();
    let prepare_started = Instant::now();
    let ort_before = m.inference_ms();
    let raw_batch = if let Some(services) = outputs.filter(|services| {
        matches!(stage_id, StageId::Qsf | StageId::HairStrand)
            && services.model.preset_key == RetouchPreset::Qsf.key()
            && services.model.actual_model_sha256 != [0; 32]
    }) {
        let actual_sha = m.actual_model_sha256()?;
        if actual_sha == services.model.actual_model_sha256
            && m.execution_provider().is_none_or(|ep| ep.label().eq_ignore_ascii_case(services.model.ep))
        {
            let context = cache.features.as_ref().context("missing feature mask context")?;
            let inputs: Vec<_> = items.iter().map(|item| ModelRgbInput {
                rgb: &item.input, mask: &item.mask_ref.mask_512,
                preserved: item.mask_ref.preserved_512.as_ref(), rect: item.roi.rect,
            }).collect();
            let request = ModelOutputRequest::new(&services.model, context.prepare_geometry, &inputs)?;
            let cancellation = RequestCancellation::new(cancel.clone(), cancel.operation_stamp());
            let result = services.acquire(&request, &cancellation, |check| {
                check()?;
                let started = Instant::now();
                let ort_before = m.inference_ms();
                let deltas = ordinary_batch_deltas(m, &refs);
                if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
                    eprintln!("[retouch_model_producer] stage={stage_id:?} key={:?} wall_ms={:.6} ort_ms={:.6} ui_cancelled={} success={}",
                        request.key(), started.elapsed().as_secs_f64() * 1000.0,
                        (m.inference_ms() - ort_before).max(0.0), cancel.check().is_err(), deltas.is_ok());
                }
                let deltas = deltas.map_err(|error| crate::execution::MaterialError::ProducerFailed(format!("{error:#}")))?;
                let actual_contract_matches = m.execution_provider().is_some_and(|ep| ep.label().eq_ignore_ascii_case(services.model.ep));
                Ok((deltas, actual_contract_matches))
            });
            cancel.check()?;
            let result = result?;
            if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
                eprintln!("[retouch_model_output] stage={stage_id:?} access={:?}", result.access);
            }
            Some(result)
        } else { None }
    } else { None };
    let uncached;
    let deltas = if let Some(batch) = &raw_batch { batch.material.deltas.as_ref() } else {
        uncached = ordinary_batch_deltas(m, &refs)?;
        uncached.as_slice()
    };
    trace_cpu_phase(stage_id, "endpoint_prepare", prepare_started, m.inference_ms() - ort_before);
    for (item, raw) in items.into_iter().zip(deltas) {
        // Each quality phase owns and refines its own working delta; raw material stays immutable.
        let delta = raw.to_vec();
        if let Some((raw_map, prefix)) = raw_wrinkles.as_mut() {
            if raw_map.len() >= 32 {
                raw_map.clear();
            }
            raw_map.insert(wrinkle_roi_key(*prefix, item.roi_idx), delta.clone());
        }
        out.push(finalize_roi_entry_512(
            cache,
            stage_id,
            item.roi_idx,
            item.roi,
            item.rect,
            edge,
            &item.input,
            item.mask_ref,
            delta,
            None,
            None,
            completed,
        )?);
    }
    Ok(())
}

fn ordinary_batch_deltas(
    model: &mut RetouchEndpointModel,
    items: &[(&SourceRgb, &pm_ai::retouch_endpoint::SourceMask, Option<&pm_ai::retouch_endpoint::SourceMask>)],
) -> Result<Vec<Arc<[f32]>>> {
    Ok(model.prepare_masked_batch(items)?.into_iter().zip(items).map(|(prepared, (source, _, _))| {
        prepared.endpoint().pixels().iter().zip(source.pixels())
            .map(|(e, s)| e - s).collect::<Vec<_>>().into()
    }).collect())
}

/// Shared ROI mask prep + cache lookup + chunked batched ORT inference (`<= 4` ROIs per GPU call)
/// for both GPU-512 direct compositing and CPU-resampled sparse stages.
#[allow(clippy::too_many_arguments)]
fn collect_or_compute_rois_512(
    mut model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&ModelOutputServices>,
    cache: &mut Cache,
    stage: usize,
    stage_id: StageId,
    rois: &[Roi],
    origin: [u32; 2],
    w: u32,
    h: u32,
    edge: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    need_gate: bool,
    completed: &mut Vec<CachedFeatureDelta512>,
    mut raw_wrinkles: Option<(&mut HashMap<u64, Vec<f32>>, u64)>,
    cancel: &CancellationToken,
) -> Result<Vec<ComputedRoi512>> {
    let mut out = Vec::with_capacity(rois.len());
    let mut batch: Vec<PendingBatchRoi> = Vec::with_capacity(MAX_ROI_INFER_BATCH);

    for (roi_idx, roi) in rois.iter().copied().enumerate() {
        if completed.iter().any(|entry| entry.roi_idx == roi_idx) {
            continue;
        }
        cancel.check()?;
        let rect = [
            roi.rect[0].saturating_sub(origin[0]),
            roi.rect[1].saturating_sub(origin[1]),
            roi.rect[2].saturating_sub(origin[0]).min(w),
            roi.rect[3].saturating_sub(origin[1]).min(h),
        ];
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            continue;
        }
        let mask_started = Instant::now();
        let cached_mask = roi_mask_cached_with_gate(cache, roi, rect, edge, need_gate)?;
        trace_cpu_phase(stage_id, "roi_mask", mask_started, 0.0);
        if !cached_mask.any_nonzero {
            if let Some((raw_map, prefix)) = raw_wrinkles.as_mut() {
                if raw_map.len() < 32 {
                    raw_map.insert(wrinkle_roi_key(*prefix, roi_idx), Vec::new());
                }
            }
            continue;
        }
        let source_started = Instant::now();
        let input = resized_source_for_stage(cache, stage, strengths, sub, running_rgb, rect, edge)?;
        trace_cpu_phase(stage_id, "source_resize", source_started, 0.0);
        if stage_id == StageId::BlemishMultiHead {
            flush_roi_batch_512(
                model.as_deref_mut(),
                outputs,
                cache,
                stage_id,
                edge,
                &mut batch,
                completed,
                &mut out,
                &mut raw_wrinkles,
                cancel,
            )?;
            let m = model
                .as_deref_mut()
                .context("retouch model missing for multihead stage")?;
            let prepared = m.prepare_multihead_6ch(
                &input,
                &cached_mask.mask_512,
                cached_mask.preserved_512.as_ref(),
            )?;
            let delta: Vec<f32> = prepared
                .repair_rgb
                .iter()
                .zip(input.pixels())
                .map(|(e, s)| e - s)
                .collect();
            let hf = compute_high_freq_rgb(input.pixels(), edge, edge);
            out.push(finalize_roi_entry_512(
                cache,
                stage_id,
                roi_idx,
                roi,
                rect,
                edge,
                &input,
                cached_mask,
                delta,
                Some(prepared.tri_masks),
                Some(hf),
                completed,
            )?);
            continue;
        }
        if let Some(cached_raw) = raw_wrinkles
            .as_ref()
            .and_then(|(raw_map, prefix)| raw_map.get(&wrinkle_roi_key(*prefix, roi_idx)))
        {
            if cached_raw.is_empty() {
                continue;
            }
            let delta = cached_raw.clone();
            out.push(finalize_roi_entry_512(
                cache,
                stage_id,
                roi_idx,
                roi,
                rect,
                edge,
                &input,
                cached_mask,
                delta,
                None,
                None,
                completed,
            )?);
            continue;
        }
        batch.push(PendingBatchRoi {
            roi_idx,
            roi,
            rect,
            input,
            mask_ref: cached_mask,
        });
        if batch.len() >= MAX_ROI_INFER_BATCH {
            flush_roi_batch_512(
                model.as_deref_mut(),
                outputs,
                cache,
                stage_id,
                edge,
                &mut batch,
                completed,
                &mut out,
                &mut raw_wrinkles,
                cancel,
            )?;
        }
    }

    flush_roi_batch_512(
        model,
        outputs,
        cache,
        stage_id,
        edge,
        &mut batch,
        completed,
        &mut out,
        &mut raw_wrinkles,
        cancel,
    )?;

    Ok(out)
}

/// GPU-native miss path: execute ORT at model resolution (512/256) in batches up to 4 and skip
/// both full-ROI `gate_roi` generation and CPU bilinear delta upsampling.
#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn gpu512_deltas(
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
) -> Result<(Vec<[u32; 4]>, Vec<CachedFeatureDelta512>)> {
    let (w, h) = (cache.base.width, cache.base.height);
    let (rois, origin) = {
        let context = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        (context.rois(stage).to_vec(), context.origin)
    };
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let edge = match stage_id.spec().exec {
        ExecKind::RoiPatch { edge, .. } => edge,
        ExecKind::TiledFullFrame { .. } => 512,
    };
    collect_or_compute_rois_512(
        model,
        outputs,
        cache,
        stage,
        stage_id,
        &rois,
        origin,
        w,
        h,
        edge,
        strengths,
        sub,
        running_rgb,
        false,
        completed,
        raw_wrinkles,
        cancel,
    )?;
    let out = std::mem::take(completed);
    let full_rects = out
        .iter()
        .filter_map(|e| rois.get(e.roi_idx).map(|r| r.rect))
        .collect();
    Ok((full_rects, out))
}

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
    let (w, h) = (cache.base.width, cache.base.height);
    let (rois, origin) = {
        let context = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        (context.rois(stage).to_vec(), context.origin)
    };
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let (edge, normalize_multi_roi) = match stage_id.spec().exec {
        ExecKind::RoiPatch {
            edge,
            normalize_multi_roi,
        } => (edge, normalize_multi_roi),
        ExecKind::TiledFullFrame { .. } => (512, false),
    };
    let rois_len = rois.len();
    let is_qsf_multi = stage_id == StageId::Qsf && rois_len > 1;
    let do_feather =
        stage_id == StageId::Furu || ((normalize_multi_roi || stage_id == StageId::Qsf) && rois_len > 1);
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
        stage,
        stage_id,
        &rois,
        origin,
        w,
        h,
        edge,
        strengths,
        sub,
        running_rgb,
        true,
        completed,
        raw_wrinkles,
        cancel,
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
        let multihead_masks_512 = entry.multihead_masks_512.as_deref();
        let high_freq_512 = entry.high_freq_512.as_deref();

        let rw = (r - l) as usize;
        let rh = (b - t) as usize;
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
        let mut multihead_masks_roi = if multihead_masks_512.is_some() {
            Some(vec![0.0f32; rw * rh * 3])
        } else {
            None
        };
        let mut high_freq_roi = if high_freq_512.is_some() {
            Some(vec![0.0f32; rw * rh * 3])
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
        let bw_f = (rw as f32 * 0.12).max(2.0);
        let bh_f = (rh as f32 * 0.12).max(2.0);

        let gate_roi = &cached_mask.gate_roi;
        let delta_512_ref = delta_512.as_ref();
        if let (Some(mm_roi), Some(hf_roi), Some(mm_512), Some(hf_512)) = (
            &mut multihead_masks_roi,
            &mut high_freq_roi,
            multihead_masks_512,
            high_freq_512,
        ) {
            delta_roi
                .par_chunks_exact_mut(rw * 3)
                .zip(mm_roi.par_chunks_exact_mut(rw * 3))
                .zip(hf_roi.par_chunks_exact_mut(rw * 3))
                .enumerate()
                .for_each(|(ly, ((d_row, m_row), h_row))| {
                    let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let gate_row = ly * rw;
                    for lx in 0..rw {
                        if gate_roi[gate_row + lx] == 0 {
                            continue;
                        }
                        let ix0 = x0s[lx];
                        let ix1 = x1s[lx];
                        let tx = xts[lx];
                        let itx = 1.0 - tx;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = lx * 3;
                        for c in 0..3 {
                            let d_top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                            let d_bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                            d_row[dst + c] = d_top * ity + d_bot * ty;

                            let m_top = mm_512[i00 + c] * itx + mm_512[i10 + c] * tx;
                            let m_bot = mm_512[i01 + c] * itx + mm_512[i11 + c] * tx;
                            m_row[dst + c] = (m_top * ity + m_bot * ty).clamp(0.0, 1.0);

                            let h_top = hf_512[i00 + c] * itx + hf_512[i10 + c] * tx;
                            let h_bot = hf_512[i01 + c] * itx + hf_512[i11 + c] * tx;
                            h_row[dst + c] = h_top * ity + h_bot * ty;
                        }
                    }
                });
        } else if let Some(bm) = &mut body_mask_roi {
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
                            let i00 = (row0 + ix0) * 3;
                            let i10 = (row0 + ix1) * 3;
                            let i01 = (row1 + ix0) * 3;
                            let i11 = (row1 + ix1) * 3;
                            let dst = lx * 3;
                            for c in 0..3 {
                                let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                                let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                                d_row[dst + c] = (top * ity + bot * ty) * alpha;
                            }
                            let w00 = w_src[row0 + ix0];
                            let w10 = w_src[row0 + ix1];
                            let w01 = w_src[row1 + ix0];
                            let w11 = w_src[row1 + ix1];
                            w_row[lx] =
                                ((w00 * itx + w10 * tx) * ity + (w01 * itx + w11 * tx) * ty)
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
            }
        }
        if stage_id == StageId::Sxb {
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
        }
        patch_meta.push(PatchOverlapMeta {
            rect,
            off_x: 0,
            off_y: 0,
            full_rw: rw,
            full_rh: rh,
        });
        patches.push(SparseDeltaPatch {
            rect,
            delta: delta_roi,
            body_mask: body_mask_roi,
            wocan_mask: wocan_mask_roi,
            multihead_masks: multihead_masks_roi,
            high_freq_rgb: high_freq_roi,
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

/// Project cached 512x512 (or 256x256) feature deltas onto a clipped full-resolution region tile.
/// Samples using full-ROI UV coordinates so adjacent tiles are sub-pixel seamless without
/// expanding the region cache beyond its requested viewport bounds.
pub(in crate::retouch) fn sparse_deltas_from_cached(
    cache: &Cache,
    stage: usize,
    cached_deltas: &[CachedFeatureDelta512],
    cancel: &CancellationToken,
) -> Result<Vec<SparseDeltaPatch>> {
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let normalize_multi_roi = matches!(
        stage_id.spec().exec,
        ExecKind::RoiPatch {
            normalize_multi_roi: true,
            ..
        }
    );
    let rois = context.rois(stage);
    let is_qsf_multi = stage_id == StageId::Qsf && rois.len() > 1;
    let do_feather =
        stage_id == StageId::Furu || ((normalize_multi_roi || stage_id == StageId::Qsf) && rois.len() > 1);
    let origin = context.origin;
    let (w, h) = (cache.base.width, cache.base.height);
    let reg_x0 = origin[0];
    let reg_y0 = origin[1];
    let reg_x1 = reg_x0 + w;
    let reg_y1 = reg_y0 + h;
    let mut patches = Vec::new();
    let mut patch_meta = Vec::new();
    let mut qsf_weights: Vec<Vec<f32>> = Vec::new();
    let projection_started = Instant::now();
    for entry in cached_deltas {
        cancel.check()?;
        let Some(&roi) = rois.get(entry.roi_idx) else {
            continue;
        };
        let [rl, rt, rr, rb] = roi.rect;
        if rr <= rl || rb <= rt {
            continue;
        }
        let cl = rl.max(reg_x0);
        let ct = rt.max(reg_y0);
        let cr = rr.min(reg_x1);
        let cb = rb.min(reg_y1);
        if cr <= cl || cb <= ct {
            continue;
        }
        let edge = entry.edge;
        let edge_f = edge as f64;
        let max_e = edge.saturating_sub(1);
        let full_rw = (rr - rl) as usize;
        let full_rh = (rb - rt) as usize;
        let full_rw_f = full_rw as f64;
        let full_rh_f = full_rh as f64;
        let cw = (cr - cl) as usize;
        let ch = (cb - ct) as usize;
        let off_x = (cl - rl) as usize;
        let off_y = (ct - rt) as usize;

        let mut x0s = Vec::with_capacity(cw);
        let mut x1s = Vec::with_capacity(cw);
        let mut xts = Vec::with_capacity(cw);
        for dx in 0..cw {
            let full_lx = off_x + dx;
            let fx = ((full_lx as f64 + 0.5) * edge_f / full_rw_f - 0.5).clamp(0.0, max_e as f64);
            let ix0 = fx.floor() as usize;
            x0s.push(ix0);
            x1s.push((ix0 + 1).min(max_e));
            xts.push((fx - ix0 as f64) as f32);
        }
        let bw_f = (full_rw as f32 * 0.12).max(2.0);
        let bh_f = (full_rh as f32 * 0.12).max(2.0);
        let delta_512 = &entry.delta_512;
        let mask_px = &entry.mask_512;

        let mut delta_clip = vec![0.0f32; cw * ch * 3];
        let mut body_mask_clip = if stage_id == StageId::BodyNeutralGray {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut wocan_mask_clip = if entry.wocan_512.is_some() {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut multihead_masks_clip = if entry.multihead_masks_512.is_some() {
            Some(vec![0.0f32; cw * ch * 3])
        } else {
            None
        };
        let mut high_freq_clip = if entry.high_freq_512.is_some() {
            Some(vec![0.0f32; cw * ch * 3])
        } else {
            None
        };
        if let (Some(mm_clip), Some(hf_clip), Some(mm_512), Some(hf_512)) = (
            &mut multihead_masks_clip,
            &mut high_freq_clip,
            entry.multihead_masks_512.as_deref(),
            entry.high_freq_512.as_deref(),
        ) {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(mm_clip.par_chunks_exact_mut(cw * 3))
                .zip(hf_clip.par_chunks_exact_mut(cw * 3))
                .enumerate()
                .for_each(|(dy, ((d_row, m_row), h_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let d_top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let d_bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = d_top * ity + d_bot * ty;

                            let m_top = mm_512[i00 + c] * itx + mm_512[i10 + c] * tx;
                            let m_bot = mm_512[i01 + c] * itx + mm_512[i11 + c] * tx;
                            m_row[dst + c] = (m_top * ity + m_bot * ty).clamp(0.0, 1.0);

                            let h_top = hf_512[i00 + c] * itx + hf_512[i10 + c] * tx;
                            let h_bot = hf_512[i01 + c] * itx + hf_512[i11 + c] * tx;
                            h_row[dst + c] = h_top * ity + h_bot * ty;
                        }
                    }
                });
        } else if let Some(bm) = &mut body_mask_clip {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(bm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, bm_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let wy = if do_feather {
                        let dy_e = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
                        let t_y = (dy_e / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        if mask_val <= 0.0 {
                            continue;
                        }
                        let feather = if do_feather {
                            let full_lx = off_x + dx;
                            let dx_e = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
                            let t_x = (dx_e / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * feather;
                        }
                        bm_row[dx] = mask_val * feather;
                    }
                });
        } else if let Some(wm) = &mut wocan_mask_clip {
            let w_src = entry.wocan_512.as_deref().unwrap();
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(wm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, w_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        let alpha = endpoint_alpha(stage_id, mask_val);
                        if alpha <= 0.0 {
                            continue;
                        }
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * alpha;
                        }
                        let w00 = w_src[row0 + ix0];
                        let w10 = w_src[row0 + ix1];
                        let w01 = w_src[row1 + ix0];
                        let w11 = w_src[row1 + ix1];
                        w_row[dx] =
                            ((w00 * itx + w10 * tx) * ity + (w01 * itx + w11 * tx) * ty)
                                .clamp(0.0, 1.0);
                    }
                });
        } else {
            upsample_standard_patch(
                &UpsampleStdParams {
                    stage_id,
                    edge,
                    full_rw,
                    full_rh,
                    cw,
                    ch,
                    off_x,
                    off_y,
                    bw_f,
                    bh_f,
                    do_feather,
                    is_qsf_multi,
                    mask_px,
                    delta_512,
                    gate_roi: None,
                    x0s: &x0s,
                    x1s: &x1s,
                    xts: &xts,
                },
                &mut delta_clip,
                &mut qsf_weights,
            );
        }
        let clip_rect = [cl - reg_x0, ct - reg_y0, cr - reg_x0, cb - reg_y0];
        if stage_id == StageId::Sxb {
            let mut safety = vec![0.0f32; cw * ch];
            crate::retouch::refiners::face_double_chin::apply_sxb_target_safety_gate(
                context,
                roi,
                clip_rect,
                &mut delta_clip,
                wocan_mask_clip.as_deref_mut(),
                &mut safety,
            );
            body_mask_clip = Some(safety);
        }
        patch_meta.push(PatchOverlapMeta {
            rect: clip_rect,
            off_x,
            off_y,
            full_rw,
            full_rh,
        });
        patches.push(SparseDeltaPatch {
            rect: clip_rect,
            delta: delta_clip,
            body_mask: body_mask_clip,
            wocan_mask: wocan_mask_clip,
            multihead_masks: multihead_masks_clip,
            high_freq_rgb: high_freq_clip,
        });
    }
    trace_cpu_phase(stage_id, "delta_projection_cached", projection_started, 0.0);
    let normalize_started = Instant::now();
    if is_qsf_multi {
        normalize_qsf_patches(&mut patches, &qsf_weights);
    } else {
        normalize_overlapping_patches(&mut patches, &patch_meta, do_feather);
    }
    trace_cpu_phase(stage_id, "overlap_normalize_cached", normalize_started, 0.0);
    Ok(patches)
}

#[cfg(test)]
#[path = "removal_tests.rs"]
mod removal_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn patches() -> Vec<SparseDeltaPatch> {
        [[19, 3, 89, 90], [0, 31, 71, 70], [24, 63, 95, 105], [110, 9, 118, 11], [3, 3, 3, 9]]
            .into_iter().enumerate().map(|(i, rect)| {
                let len = (rect[2] - rect[0]) as usize * (rect[3] - rect[1]) as usize * 3;
                SparseDeltaPatch { rect, delta: (0..len).map(|p|
                    [0.0, -0.0, 0.03125, -0.073, 0.1234567, 1e-20][(p + i) % 6]).collect(),
                    body_mask: None, wocan_mask: None, multihead_masks: None, high_freq_rgb: None }
            }).collect()
    }

    #[test]
    fn parallel_normalization_preserves_every_bit_and_roi_summation_order() -> Result<()> {
        let weights: Vec<Vec<f32>> = patches().iter().enumerate().map(|(i, p)|
            (0..p.delta.len() / 3).map(|x| [0.0, 0.1, 0.3, 1e-7, 0.75, 1.0][(x + i) % 6]).collect()
        ).collect();
        // Scalar pixel oracle visits the original ROI order, including zero/threshold weights.
        for qsf in [true, false] {
            for feather in [true, false] {
                let input = patches();
                let mut expected = patches();
                let meta: Vec<_> = input.iter().map(|p| PatchOverlapMeta { rect: p.rect,
                    off_x: 7, off_y: 9, full_rw: (p.rect[2] - p.rect[0]) as usize + 13,
                    full_rh: (p.rect[3] - p.rect[1]) as usize + 17 }).collect();
                for (i, output) in expected.iter_mut().enumerate() {
                    let [l, t, r, b] = output.rect;
                    let width = (r - l) as usize;
                    for y in t..b {
                        for x in l..r {
                            let pixel = (y - t) as usize * width + (x - l) as usize;
                            if qsf && weights[i][pixel] <= 0.0 { continue; }
                            let mut sum = 0.0f32;
                            for (j, source) in input.iter().enumerate() {
                                let [sl, st, sr, sb] = source.rect;
                                if x < sl || x >= sr || y < st || y >= sb { continue; }
                                let sp = (y - st) as usize * (sr - sl) as usize + (x - sl) as usize;
                                let w = if qsf { weights[j][sp] } else {
                                    if source.delta[sp * 3..sp * 3 + 3].iter().all(|&v| v == 0.0) { continue; }
                                    if feather { patch_feather_weight(meta[j].off_x + (x - sl) as usize,
                                        meta[j].off_y + (y - st) as usize, meta[j].full_rw, meta[j].full_rh) }
                                    else { 1.0 }
                                };
                                sum += w;
                            }
                            if sum > if qsf { 1e-6 } else { 1.0001 } {
                                let inv = 1.0 / sum;
                                for c in 0..3 { output.delta[pixel * 3 + c] *= inv; }
                            }
                        }
                    }
                }
                for threads in [1, 4] {
                    let mut actual = patches();
                    rayon::ThreadPoolBuilder::new().num_threads(threads).build()?.install(|| {
                        if qsf { normalize_qsf_patches(&mut actual, &weights); }
                        else { normalize_overlapping_patches(&mut actual, &meta, feather); }
                    });
                    for (a, e) in actual.iter().zip(&expected) {
                        assert_eq!(a.delta.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            e.delta.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "qsf={qsf} feather={feather} threads={threads} rect={:?}", a.rect);
                    }
                }
            }
        }
        Ok(())
    }
}

