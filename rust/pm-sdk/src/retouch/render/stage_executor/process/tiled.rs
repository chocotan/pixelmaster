//! Full-frame block processing with halo coverage and bounded allocation retries.
use super::*;

pub(super) fn process_tiled(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    input: &StageInput<'_>,
    model: &mut RetouchEndpointModel,
    runtime: &ModelRuntime,
    target: &ExecutionTarget,
) -> Result<StageData> {
    let request = &frame.request;
    let (need_rect, halo, feature_rects) = {
        let cache = session.retouch.cache_mut(request.view).unwrap();
        let (need_rect, halo) = compute_tiled_need_rect(
            request.view,
            stage.exec_pos,
            stage.index(),
            frame.rect.x,
            frame.rect.y,
            request.strengths,
            cache,
            request.any_features,
        );
        let rects: Vec<[u32; 4]> = Vec::new();
        (need_rect, halo, rects)
    };
    let upstream_bits = (!request.interactive && matches!(request.view, View::Region { .. }))
        .then(|| dependency_bits(&stage.upstream));
    let mut attempt = 0;
    let (pixels, blocks) = loop {
        let (result, blocks) = {
            let rt = &mut session.retouch;
            let cache = match request.view {
                View::Region { .. } => rt.region_caches.last_mut().unwrap(),
                view => rt.caches[view.slot()].as_mut().unwrap(),
            };
            let mut blocks = upstream_bits.as_deref().map(|upstream_bits| TiledBlockCtx {
                geom_key: frame.geom_key,
                upstream_bits,
                full_w: request.full.0,
                full_h: request.full.1,
                hits: &rt.tiled_block_cache,
                new_blocks: Vec::new(),
            });
            let result = tiled_endpoint(
                model,
                cache,
                stage.index(),
                request.strengths,
                frame.sub,
                input.rgb,
                need_rect,
                halo,
                &feature_rects,
                blocks.as_mut(),
                &session.cancel,
            );
            (result, blocks.map(|b| b.new_blocks).unwrap_or_default())
        };
        match result {
            Ok(pixels) => break (pixels, blocks),
            Err(ref error) if attempt == 0 && runtime.reclaim_for_oom(target, session, error) => {
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    };
    let fallback = !runtime.cpu
        && (target.is_cpu()
            || model.execution_provider()
                == Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu));
    if !fallback {
        StageCache::new(session).commit_tiled(frame, stage, need_rect, &pixels, blocks)?;
    }
    Ok(StageData::Full(pixels))
}
