//! One preparation and publication path for direct model-grid composition
//! and source-resolution CPU patches. Per-ROI models flush the ordered batch
//! before making their own prediction.
use super::*;

mod blemish;
mod eye;
mod input;
mod model;
mod orientation;
mod output;

const MAX_ROI_INFER_BATCH: usize = 4;
const RAW_WRINKLE_LIMIT: usize = 32;

type RawWrinkles<'a> = (&'a mut HashMap<u64, Vec<f32>>, u64);
type MaskedInput<'a> = (&'a SourceRgb, &'a SourceMask, Option<&'a SourceMask>);

/// Parameters common to every ROI of one stage. Only source-resolution
/// composition requests the additional full-size protection gate.
pub(super) struct RoiRequest<'a> {
    pub stage: StageId,
    pub edge: usize,
    pub strengths: &'a [f32; COUNT],
    pub sub: SparseSubParams,
    pub running_rgb: Option<&'a [f32]>,
    pub need_gate: bool,
    pub cancel: &'a CancellationToken,
}

struct PreparedRoi {
    roi_idx: usize,
    roi: Roi,
    /// Clipped, cache-local coordinates. The original ROI stays in canvas space.
    rect: [u32; 4],
    input: Arc<SourceRgb>,
    /// A repaired neck mask affects model input only. Retain the unmodified
    /// cached mask for all protection, refinement and composition.
    input_mask: Option<SourceMask>,
    mask_ref: Arc<CachedRoiMask>,
}

enum Prediction {
    Rgb(Vec<f32>),
    Blemish {
        delta: Vec<f32>,
        masks: Vec<f32>,
        high_freq: Vec<f32>,
    },
}

struct RoiBatch<'a> {
    request: RoiRequest<'a>,
    model: Option<&'a mut RetouchEndpointModel>,
    outputs: Option<&'a ModelOutputServices>,
    raw_wrinkles: Option<RawWrinkles<'a>>,
    pending: Vec<PreparedRoi>,
    completed: &'a mut Vec<CachedFeatureDelta512>,
    computed: Vec<ComputedRoi512>,
}

pub(super) fn collect_or_compute_rois_512(
    model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&ModelOutputServices>,
    cache: &mut Cache,
    rois: &[Roi],
    request: RoiRequest<'_>,
    completed: &mut Vec<CachedFeatureDelta512>,
    raw_wrinkles: Option<RawWrinkles<'_>>,
) -> Result<Vec<ComputedRoi512>> {
    // The GPU coordinator reserves one ROI's transfer and workspace at a time.
    let limit = if model
        .as_deref()
        .is_some_and(RetouchEndpointModel::prefers_cuda)
    {
        1
    } else {
        MAX_ROI_INFER_BATCH
    };
    let mut batch = RoiBatch {
        request,
        model,
        outputs,
        raw_wrinkles,
        pending: Vec::with_capacity(limit),
        completed,
        computed: Vec::with_capacity(rois.len()),
    };
    for (roi_idx, &roi) in rois.iter().enumerate() {
        if batch.completed.iter().any(|entry| entry.roi_idx == roi_idx) {
            continue;
        }
        batch.request.cancel.check()?;
        let Some(item) = batch
            .request
            .prepare(cache, roi_idx, roi, &mut batch.raw_wrinkles)?
        else {
            continue;
        };
        batch.enqueue(cache, item)?;
        if batch.pending.len() >= limit {
            batch.flush_with_prefetch(cache, &rois[roi_idx + 1..])?;
        }
    }
    batch.flush(cache)?;
    Ok(batch.computed)
}

impl RoiBatch<'_> {
    fn enqueue(&mut self, cache: &mut Cache, mut item: PreparedRoi) -> Result<()> {
        let stage = self.request.stage;
        let edge = self.request.edge;
        let prediction = match stage {
            StageId::HairGray if self.request.gray_bypass(cache, &item)? => {
                // Keep an explicit identity entry for warm previews and exports.
                Prediction::Rgb(vec![0.; edge * edge * 3])
            }
            StageId::BodySkinUnify => {
                self.flush(cache)?;
                let Some(prediction) =
                    self.request
                        .body_unify(cache, self.model.as_deref_mut(), &item)?
                else {
                    return Ok(());
                };
                prediction
            }
            StageId::FaceBlemish => {
                self.flush(cache)?;
                blemish::predict(cache, self.model.as_deref_mut(), &item, edge)?
            }
            _ => {
                if let Some(raw) = self
                    .raw_wrinkles
                    .as_ref()
                    .and_then(|(map, prefix)| map.get(&wrinkle_roi_key(*prefix, item.roi_idx)))
                {
                    if raw.is_empty() {
                        return Ok(());
                    }
                    Prediction::Rgb(raw.clone())
                } else if let Some(eye) = (stage == StageId::EyelidEnhance)
                    .then(|| eye::EyeAlignment::for_roi(cache, item.roi))
                    .flatten()
                {
                    self.flush(cache)?;
                    eye.predict(self.model.as_deref_mut(), &item, edge)?
                } else {
                    if stage == StageId::NeckWrinkles {
                        item.recover_neck_input(cache)?;
                    }
                    self.pending.push(item);
                    return Ok(());
                }
            }
        };
        self.computed
            .push(item.freeze(cache, &self.request, prediction, self.completed)?);
        Ok(())
    }

    fn flush(&mut self, cache: &Cache) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let request = &self.request;
        request.cancel.check()?;
        let model = self
            .model
            .as_deref_mut()
            .context("retouch model missing for endpoint inference")?;
        let inputs: Vec<_> = self
            .pending
            .iter()
            .map(|item| item.masked_input(request.stage))
            .collect();
        let started = Instant::now();
        let ort_before = model.inference_ms();
        let shared =
            model::shared_hair(model, self.outputs, cache, request, &self.pending, &inputs)?;
        let local = if shared.is_none() {
            model::predict(model, cache, request, &inputs)?
        } else {
            Vec::new()
        };
        trace_cpu_phase(
            request.stage,
            "endpoint_prepare",
            started,
            model.inference_ms() - ort_before,
        );
        // Exactly one source is populated. Move private predictions into
        // refinement, and copy only the shared material pinned by the lease.
        let shared_deltas = shared
            .iter()
            .flat_map(|batch| batch.material.deltas.iter())
            .map(|raw| raw.to_vec());
        let deltas = local.into_iter().chain(shared_deltas);
        for (item, mut delta) in self.pending.drain(..).zip(deltas) {
            item.protect_raw(cache, request, &mut delta)?;
            if let Some((map, prefix)) = self.raw_wrinkles.as_mut() {
                if map.len() >= RAW_WRINKLE_LIMIT {
                    map.clear();
                }
                map.insert(wrinkle_roi_key(*prefix, item.roi_idx), delta.clone());
            }
            self.computed.push(item.freeze(
                cache,
                request,
                Prediction::Rgb(delta),
                self.completed,
            )?);
        }
        Ok(())
    }

    fn flush_with_prefetch(&mut self, cache: &Cache, next: &[Roi]) -> Result<()> {
        // Inference must remain on its owning thread. Only the canonical
        // preview binds the parallel mask preparation service.
        let Some((context, access)) = cache
            .features
            .as_ref()
            .and_then(|ctx| ctx.prepare_access.as_ref().map(|access| (ctx, access)))
            .filter(|_| {
                self.request.stage == StageId::HairStrand
                    && !next.is_empty()
                    && self
                        .outputs
                        .is_some_and(|s| s.model.ep.eq_ignore_ascii_case("cuda"))
            })
        else {
            return self.flush(cache);
        };
        let edge = self.request.edge;
        let need_gate = self.request.need_gate;
        std::thread::scope(|scope| -> Result<()> {
            let masks = std::thread::Builder::new().spawn_scoped(scope, || -> Result<()> {
                for &roi in next.iter().take(MAX_ROI_INFER_BATCH) {
                    if access
                        .get_or_prepare(context, roi, roi.rect, edge, need_gate)?
                        .is_none()
                    {
                        break; // Budget denied. The foreground path builds each mask.
                    }
                }
                Ok(())
            });
            let inferred = self.flush(cache);
            if let Ok(worker) = masks {
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("hair mask preparation panicked"))??;
            }
            inferred
        })
    }
}
