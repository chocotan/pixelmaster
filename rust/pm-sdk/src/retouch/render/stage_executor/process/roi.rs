//! Sparse and atlas ROI execution, including resumable work on cancellation.
use super::*;

/// Preserve unrelated HD cache entries on both success and adapter failure.
pub(super) fn with_hd_inputs<T>(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    process: impl FnOnce(&mut Session) -> Result<T>,
) -> Result<T> {
    let view = frame.request.view;
    if !matches!(view, View::Preview | View::Comparison) {
        return process(session);
    }
    // Flyaway and strand share their HD hair crops. An isolated flyaway
    // borrows the slot temporarily, whereas the last strand pass trims it.
    let saved_hd = match stage.spec.id {
        StageId::HairFlyaway if frame.request.strengths[StageId::HairStrand.index()] == 0.0 => {
            session
                .retouch
                .cache_mut(view)
                .map(|cache| std::mem::take(&mut cache.native_hd_roi_inputs))
        }
        StageId::HairStrand => None,
        _ => return process(session),
    };
    let result = process(session);
    let Some(cache) = session.retouch.cache_mut(view) else {
        return result;
    };
    if let Some(previous) = saved_hd {
        cache.native_hd_roi_inputs = previous;
    } else if cache.native_hd_roi_inputs.len() > 16 {
        if let Some(features) = &cache.features {
            let hair_rects: std::collections::HashSet<_> = features
                .rois(StageId::HairStrand.index())
                .iter()
                .map(|r| r.rect)
                .collect();
            cache
                .native_hd_roi_inputs
                .retain(|(rect, _), _| !hair_rects.contains(rect));
        }
    }
    result
}

/// ROI adapter already returns protected/refined/normalized deltas. Resume entries are kept
/// separately from complete feature caches on every inference/cancellation failure.
pub(super) fn process_roi(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    input: &StageInput<'_>,
    mut model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&crate::execution::ModelOutputServices>,
    raw_prefix: Option<u64>,
    runtime: &ModelRuntime,
    target: &ExecutionTarget,
) -> Result<(StageData, Vec<features::CachedFeatureDelta512>)> {
    hd_inputs::populate_native_hd_roi_inputs(session, frame, stage)?;
    let (partial_key, mut completed) = StageCache::new(session).take_partial(frame, stage, input);
    let resumed = !completed.is_empty();
    let gpu = StageCache::new(session).use_gpu512(
        frame,
        stage,
        matches!(frame.request.view, View::Region { .. }),
    );
    let mut attempt = 0;
    let result = loop {
        let rt = &mut session.retouch;
        let cache = match frame.request.view {
            View::Region { .. } => rt.region_caches.last_mut().unwrap(),
            view => rt.caches[view.slot()].as_mut().unwrap(),
        };
        let raw = raw_prefix.map(|prefix| (&mut rt.raw_wrinkles_512, prefix));
        // Resumed hair patches need one joint projection below, including the already completed tiles.
        let defer_projection = resumed && stage.spec.id == StageId::HairStrand;
        let result = if gpu || defer_projection {
            features::gpu512_deltas(
                model.as_deref_mut(),
                outputs,
                cache,
                stage.index(),
                frame.request.strengths,
                frame.sub,
                input.rgb,
                &mut completed,
                raw,
                &session.cancel,
            )
            .map(|(rects, deltas)| {
                // Cached deltas contain Arc arrays; this duplicates handles, not their pixels.
                let data = StageData::Gpu512(Gpu512Batch {
                    full_roi_rects: rects,
                    deltas: deltas.clone(),
                });
                (data, deltas)
            })
        } else {
            features::sparse_deltas(
                model.as_deref_mut(),
                outputs,
                cache,
                stage.index(),
                frame.request.strengths,
                frame.sub,
                input.rgb,
                &mut completed,
                raw,
                &session.cancel,
            )
            .map(|(patches, deltas)| (StageData::Sparse(patches), deltas))
        };
        match result {
            Err(ref error) if attempt == 0 && runtime.reclaim_for_oom(target, session, error) => {
                attempt += 1;
            }
            result => break result,
        }
    };
    let (data, deltas) = match result {
        Ok(output) => output,
        Err(error) => {
            StageCache::new(session).retain_partial(partial_key, completed);
            return Err(error);
        }
    };
    if resumed && !gpu {
        let cache = session.retouch.cache_mut(frame.request.view).unwrap();
        let patches =
            features::sparse_deltas_from_cached(cache, stage.index(), &deltas, &session.cancel)?;
        Ok((StageData::Sparse(patches), deltas))
    } else {
        Ok((data, deltas))
    }
}
