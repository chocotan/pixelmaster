use super::*;
use crate::execution::ModelOutputServices;
use crate::retouch::registry::{DetailCorrection, SparseAlpha, StageId};
use pm_render_contract::gpu_abi::retouch_constants as blend;

mod blemish;
mod cached;
mod inference;
mod live;
mod overlap;
pub(in crate::retouch) mod qyg_hd_glint;

pub(in crate::retouch) use cached::sparse_deltas_from_cached;
use inference::{collect_or_compute_rois_512, RoiRequest};
pub(in crate::retouch) use live::sparse_deltas;
use overlap::{normalize_overlapping_patches, normalize_qsf_patches};
pub(in crate::retouch) use qyg_hd_glint::{
    QYG_GLINT_ACT_HI, QYG_GLINT_ACT_LO, QYG_GLINT_ATTENUATION,
};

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

impl CachedFeatureDelta512 {
    /// Empty ROIs may have been omitted from the batch. The stored ROI index,
    /// not the batch position, identifies the owner on both GPU and HD paths.
    pub(in crate::retouch) fn role_scale(&self, ctx: Option<&Context>, stage: StageId) -> f32 {
        let Some(ctx) = ctx else { return 1.0 };
        ctx.rois(stage.index())
            .get(self.roi_idx)
            .map_or(1.0, |roi| ctx.slot_stage_scale(roi.slot, stage))
    }
}

struct ComputedRoi512 {
    entry_idx: usize,
    roi: Roi,
    rect: [u32; 4],
    mask_ref: Arc<CachedRoiMask>,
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

// Resolve the stage policy once before entering the pixel loop.
#[inline]
fn endpoint_alpha(policy: SparseAlpha, mask: f32) -> f32 {
    if policy == SparseAlpha::SupportOnly {
        if mask > 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (mask / blend::MASK_ALPHA_NORM).clamp(0.0, 1.0)
    }
}

/// Tile clips must use the full ROI for the same transition width as the GPU.
#[inline]
fn feather_width_px(full_extent: usize) -> f32 {
    (full_extent as f32 * blend::ROI_FEATHER_FRACTION).max(blend::ROI_FEATHER_MIN_PX)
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

impl UpsampleStdParams<'_> {
    fn correct_detail(
        &self,
        correction: DetailCorrection,
        delta: &mut [f32],
        source: qyg_hd_glint::HdSourceCanvas<'_>,
        rect: [u32; 4],
    ) {
        let correct = match correction {
            DetailCorrection::Glint => qyg_hd_glint::apply_qyg_hd_glint_to_patch,
            DetailCorrection::DarkCore => qyg_hd_glint::apply_quzhi_hd_dark_core_to_patch,
        };
        correct(
            delta, source, rect, self.off_x, self.off_y, self.full_rw, self.full_rh,
            self.edge, self.x0s, self.x1s, self.xts,
        );
    }
}

// Only the live path may have an ordered predecessor buffer. A restored
// endpoint uses the same base as its original cache entry.
fn detail_source<'a>(cache: &'a Cache, running_rgb: Option<&'a [f32]>) -> qyg_hd_glint::HdSourceCanvas<'a> {
    let canvas_w = cache.base.width as usize;
    if let Some(rgb) = running_rgb {
        qyg_hd_glint::HdSourceCanvas::RgbF32 { rgb, canvas_w }
    } else if let Some(rgb) = cache.base_rgb_f32.as_deref() {
        qyg_hd_glint::HdSourceCanvas::RgbF32 { rgb, canvas_w }
    } else {
        qyg_hd_glint::HdSourceCanvas::RgbaU8 { rgba: &cache.base.rgba, canvas_w }
    }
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
    let alpha_policy = inp.stage_id.spec().sparse_alpha();
    let unattenuated = alpha_policy == SparseAlpha::Strand;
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
        let alpha = endpoint_alpha(alpha_policy, mask_val);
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
        let weight = if unattenuated {
            feather
        } else {
            alpha * feather
        };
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
    pm_render_contract::math::splitmix64(
        prefix
            ^ ((roi_idx as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    )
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
    let stage_id = StageId::from_index(stage);
    if !stage_id.is_some_and(StageId::gpu512_eligible) {
        return false;
    }
    let qyg_edge = stage_id.filter(|id| id.spec().detail_correction() == Some(DetailCorrection::Glint))
        .and_then(|id| id.spec().square_edge()).map(|edge| edge as u32);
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
        // Native ROI exceeding 512px needs per-pixel HD `+HF` micro-glint attenuation on the
        // pre-upsampled sparse patch (still GPU-composited via `plan_sparse_stage`).
        if let Some(edge) = qyg_edge {
            if (rr - rl).max(rb - rt) > edge {
                return false;
            }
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
    let rois = cache
        .features
        .as_ref()
        .context("missing feature mask context")?
        .rois(stage)
        .to_vec();
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let edge = stage_id.spec().square_edge().context("GPU512 requires a square ROI")?;
    collect_or_compute_rois_512(
        model,
        outputs,
        cache,
        &rois,
        RoiRequest {
            stage: stage_id,
            edge,
            strengths,
            sub,
            running_rgb,
            need_gate: false,
            cancel,
        },
        completed,
        raw_wrinkles,
    )?;
    let out = std::mem::take(completed);
    let full_rects = out
        .iter()
        .filter_map(|e| rois.get(e.roi_idx).map(|r| r.rect))
        .collect();
    Ok((full_rects, out))
}

#[cfg(test)]
use overlap::patch_feather_weight;

#[cfg(test)]
#[path = "removal_tests.rs"]
mod removal_tests;
