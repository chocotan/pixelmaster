//! Masked RGB batches in source or canvas orientation. Only the hair
//! endpoints share raw output material across requests.
use super::orientation::UprightRoi;
use super::*;
use crate::execution::{ModelOutputBatch, ModelOutputRequest, ModelRgbInput, RequestCancellation};

pub(super) fn predict(
    model: &mut RetouchEndpointModel,
    cache: &Cache,
    request: &RoiRequest<'_>,
    inputs: &[MaskedInput<'_>],
) -> Result<Vec<Vec<f32>>> {
    if request.stage.spec().upright_batch_input {
        let ctx = cache
            .features
            .as_ref()
            .context("missing upright ROI geometry")?;
        upright_batch_deltas(model, inputs, request.edge, ctx.crop_orientation)
    } else {
        ordinary_batch_deltas(model, inputs)
    }
}

/// Check both the ONNX file and its external weights before consulting
/// the shared cache, even when a previous call populated an identical key.
fn verify_pinned_model(m: &RetouchEndpointModel, services: &ModelOutputServices) -> Result<()> {
    let current_stamp = pm_cache::FileStamp::from_path(m.model_path()).with_context(|| {
        format!(
            "pinned retouch model unavailable before inference: {}",
            m.model_path().display()
        )
    })?;
    let current_ext = crate::cache_hub::external_weights_candidate(m.model_path())
        .as_deref()
        .map(pm_cache::FileStamp::from_path)
        .transpose()
        .with_context(|| {
            format!(
                "pinned retouch external weights unavailable before inference: {}",
                m.model_path().display()
            )
        })?
        .map(|s| s.digest());
    anyhow::ensure!(
        current_stamp.digest() == services.model.actual_model_sha256
            && current_ext == services.model.external_weights_sha256,
        "pinned retouch model changed before inference"
    );
    Ok(())
}

/// Keep the returned lease alive through all per-quality refinement.
pub(super) fn shared_hair(
    m: &mut RetouchEndpointModel,
    outputs: Option<&ModelOutputServices>,
    cache: &Cache,
    params: &RoiRequest<'_>,
    items: &[PreparedRoi],
    refs: &[MaskedInput<'_>],
) -> Result<Option<ModelOutputBatch>> {
    let stage_id = params.stage;
    let cancel = params.cancel;
    let Some(services) = outputs.filter(|services| {
        matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand)
            && services.model.preset_key == stage_id.spec().preset.key()
            && services.model.actual_model_sha256 != [0; 32]
    }) else {
        return Ok(None);
    };
    verify_pinned_model(m, services)?;
    if m.execution_provider()
        .is_some_and(|ep| !ep.label().eq_ignore_ascii_case(services.model.ep))
    {
        return Ok(None);
    }
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let inputs: Vec<_> = items
        .iter()
        .map(|item| ModelRgbInput {
            rgb: &item.input,
            mask: &item.mask_ref.mask_512,
            preserved: item.mask_ref.preserved_512.as_ref(),
            rect: item.roi.rect,
        })
        .collect();
    let request = ModelOutputRequest::new(&services.model, context.prepare_geometry, &inputs)?;
    let cancellation = RequestCancellation::new(cancel.clone(), cancel.operation_stamp());
    let result = services.acquire(&request, &cancellation, |check| {
        check()?;
        let started = Instant::now();
        let ort_before = m.inference_ms();
        let deltas = predict(m, cache, params, refs);
        if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
            eprintln!("[retouch_model_producer] stage={stage_id:?} key={:?} wall_ms={:.6} ort_ms={:.6} ui_cancelled={} success={}",
                request.key(), started.elapsed().as_secs_f64() * 1000.0,
                (m.inference_ms() - ort_before).max(0.0), cancel.check().is_err(), deltas.is_ok());
        }
        let deltas = deltas.map_err(|error| crate::execution::MaterialError::ProducerFailed(format!("{error:#}")))?;
        let actual_contract_matches = m.execution_provider().is_some_and(|ep| ep.label().eq_ignore_ascii_case(services.model.ep));
        // Only published outputs need a shared allocation. Local predictions
        // can be refined in their original Vec without an intermediate Arc.
        Ok((deltas.into_iter().map(Arc::from).collect(), actual_contract_matches))
    });
    cancel.check()?;
    let result = result?;
    if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
        eprintln!(
            "[retouch_model_output] stage={stage_id:?} access={:?}",
            result.access
        );
    }
    Ok(Some(result))
}

/// Keep portrait crops in source orientation during inference. Return each
/// delta to the same canvas as its protection mask.
fn upright_batch_deltas(
    model: &mut RetouchEndpointModel,
    items: &[MaskedInput<'_>],
    edge: usize,
    orientation: (u8, bool, bool),
) -> Result<Vec<Vec<f32>>> {
    let upright = UprightRoi::new(edge, orientation)?;
    if upright.is_identity() {
        return ordinary_batch_deltas(model, items);
    }
    let inputs = items
        .iter()
        .map(|&item| upright.input(item))
        .collect::<Result<Vec<_>>>()?;
    let refs: Vec<_> = inputs.iter().map(|item| item.planes()).collect();
    let mut deltas = ordinary_batch_deltas(model, &refs)?;
    for raw in &mut deltas {
        *raw = upright.to_canvas(raw);
    }
    Ok(deltas)
}

pub(super) fn ordinary_batch_deltas(
    model: &mut RetouchEndpointModel,
    items: &[MaskedInput<'_>],
) -> Result<Vec<Vec<f32>>> {
    Ok(model
        .prepare_masked_batch(items)?
        .into_iter()
        .zip(items)
        .map(|(prepared, (source, _, _))| {
            prepared
                .endpoint()
                .pixels()
                .iter()
                .zip(source.pixels())
                .map(|(e, s)| e - s)
                .collect()
        })
        .collect())
}
