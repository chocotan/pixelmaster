//! Validate the current request and atomically publish prepared RAW evidence.
use super::*;

pub(crate) fn ensure(session: &mut Session, params: &AdjustParams) -> Result<()> {
    let _lease = session.cancel.enter(None)?;
    ensure!(
        params.ai_denoise_amount.is_finite() && (0.0..=100.0).contains(&params.ai_denoise_amount),
        "AI denoise amount must be finite and in 0..100"
    );
    let amount = if params.ai_denoise_amount == 0. { 0. } else { params.ai_denoise_amount / 100. };
    if let Some(source_path_early) = session
        .doc
        .path
        .clone()
        .filter(|p| pm_engine::raw::is_xtrans_raw(p))
    {
        if amount == 0. {
            if !session.sync.raw_owned.xtrans_active {
                return Ok(());
            }
            if let Some(orig) = session.doc.decoded.as_ref().cloned() {
                if let Some(engine) = session.engine.as_ref() {
                    engine.load_source(&orig)?;
                }
            }
            session.sync.raw_owned.xtrans_active = false;
            return Ok(());
        }
        session.raw_denoise_readiness()?;
        session.configure_ai_runtime()?;
        let catalog = crate::ModelCatalogSnapshot::capture_runtime()?;
        let _catalog = catalog.enter();
        let weights = catalog
            .verified_runtime_path(session.config.models()?, "xtrans_fast")
            .or_else(|_| catalog.verified_runtime_path(session.config.models()?, "xtrans_best"))?;
        let mosaic = pm_engine::raw::acquire_raw_mosaic(&source_path_early)?;
        let mut runner = if session.config.backend == Backend::Cpu {
            pm_ai::denoise::GreycardXTransDenoise::new_cpu(
                weights.to_str().context("X-Trans model path UTF-8")?,
            )?
        } else {
            pm_ai::denoise::GreycardXTransDenoise::new(
                weights.to_str().context("X-Trans model path UTF-8")?,
            )?
        };
        let denoised = Arc::new(runner.denoise_mosaic(&mosaic, amount)?);
        if let Some(engine) = session.engine.as_ref() {
            engine.load_source(&denoised)?;
        }
        session.sync.raw_owned.xtrans_active = true;
        return Ok(());
    }
    // Zero must replay a previously accepted source before the legacy early return.
    if amount == 0. && session.sync.raw_owned.accepted.is_none() {
        return Ok(());
    }
    session.cancel.check()?;
    let decoded = session
        .doc
        .decoded
        .as_ref()
        .context("no photograph loaded for AI denoise")?;
    ensure!(
        decoded.as_shot_wb.is_some(),
        "AI 原生降噪仅支持相机 RAW 原片，非 RAW 图片不支持"
    );
    let source_path = session
        .doc
        .path
        .as_deref()
        .context("AI denoise source path unavailable")?;
    let source = FilePin::capture(source_path)?;
    ensure!(
        Some(source.stamp()) == session.doc.source_stamp,
        "RAW source changed since open; reopen before denoise"
    );
    // Zero replays the accepted original. Its pins still have to pass Guard::check.
    let catalog = (amount > 0.).then(crate::ModelCatalogSnapshot::capture_runtime).transpose()?;
    let _catalog = catalog.as_ref().map(crate::ModelCatalogSnapshot::enter);
    let weights = if let Some(catalog) = &catalog {
        let path = catalog.verified_runtime_path(session.config.models()?, "rawnind_bayer")?;
        FilePin::capture(&path)?
    } else {
        session.sync.raw_owned.accepted.as_ref().context("missing RAW replay")?.input.pins.weights.clone()
    };
    let engine = session
        .engine
        .as_deref()
        .context("owned RAW renderer missing")?;
    let stamp = engine.raw_source_stamp()?;
    let dcp = session
        .sync
        .active_dcp_key
        .as_ref()
        .map(|(path, amount)| -> Result<_> { Ok((FilePin::capture(Path::new(path))?, *amount)) })
        .transpose()?;
    let decoded_key = Arc::as_ptr(decoded) as usize;
    let raw_meta = guard::raw_meta_key(session.doc.raw_color_meta.as_ref());
    let compatible = |input: &Input| {
        input.pins.source == source
            && input.pins.weights == weights
            && input.pins.dcp == dcp
            && input.pins.decoded == decoded_key
            && session.sync.raw_owned.original.as_ref().map(|d| Arc::as_ptr(d) as usize)
                == Some(input.pins.original)
            && input.pins.raw_meta == raw_meta
    };
    let accepted = session
        .sync
        .raw_owned
        .accepted
        .as_ref()
        .filter(|a| compatible(&a.input))
        .cloned();
    ensure!(amount > 0. || accepted.is_some(), "RAW original development changed; reopen before replay");
    let input = if let Some(accepted) = &accepted {
        ensure!(
            stamp.content == accepted.lineage.accepted_stamp().content,
            "owned RAW accepted source was replaced; reopen before reusing cleaned pixels"
        );
        accepted.input.clone()
    } else if let Some(input) = session
        .sync
        .raw_owned
        .input
        .as_ref()
        .filter(|input| {
            compatible(input)
                && input.stamp.content == stamp.content
                && input.owners.model.lock().unwrap_or_else(|p| p.into_inner()).is_some()
        })
    {
        input.clone()
    } else {
        let input = build_input(session, source, weights, dcp, stamp)?;
        session.sync.raw_owned.input = Some(input.clone());
        input
    };
    let budget = session.sync.raw_owned.budget.clone();
    let path = session.sync.raw_owned.path()?;
    let revision = session.sync.raw_owned.next()?;
    let analysis = session
        .doc
        .analysis
        .as_ref()
        .map(|a| Arc::as_ptr(a) as usize);
    let mut epoch = accepted
        .as_ref()
        .map(|a| a.lineage.epoch().clone())
        .unwrap_or_else(|| input.epoch.clone());
    if accepted.is_none() {
        epoch.transaction.ai_revision = revision;
        epoch.transaction.tensor_revision = revision;
        let requests = (epoch
            .metadata
            .tiles(epoch.raw.width, epoch.raw.height)
            .len() as u64)
            .checked_mul(
                plan(
                    epoch.clone(),
                    input.runtime,
                    &input.producer,
                    input.profile.clone(),
                )?
                .windows()
                .count() as u64,
            )
            .context("owned RAW request range overflow")?;
        epoch.transaction.request_id = session.sync.raw_owned.requests(requests)?;
    }
    let engine = session
        .engine
        .as_deref()
        .context("owned RAW renderer missing")?;
    // Source analysis denotes original development. Sidecar/analysis edits advance aux/tensor.
    epoch.transaction.auxiliary_revision = stamp.auxiliary;
    if accepted
        .as_ref()
        .is_some_and(|a| a.lineage.accepted_stamp().auxiliary != stamp.auxiliary)
    {
        epoch.transaction.tensor_revision = revision;
        epoch.transaction.request_id = revision;
    }
    let guard = Guard {
        operation: session.cancel.operation_stamp(),
        session,
        inputs: &input.pins,
        epoch: &epoch,
        model_identity: &input.model_identity,
        analysis,
    };
    let mut check = |candidate: &ImageEpoch| guard.check(candidate);
    check(&epoch)?;
    let mut lineage = accepted.as_ref().map(|a| a.lineage.clone());
    if amount > 0. && accepted.as_ref().is_some_and(|a| a.amount != amount) {
        if let (Some(current), Some(replay)) = (lineage.as_ref(), session.sync.raw_owned.replay.iter()
            .find(|replay| replay.amount == amount && Arc::ptr_eq(&input, &replay.input))) {
            lineage = Some(current.with_reusable_source(&replay.lineage)?);
        }
    }
    if let Some(previous) = lineage
        .as_ref()
        .filter(|l| l.accepted_stamp().auxiliary != stamp.auxiliary)
    {
        lineage = Some(engine.reauthorize_raw_source(RawReauthorizationRequest {
            lineage: previous,
            bridge: &input.bridge,
            epoch: epoch.clone(),
            guard: &mut check,
        })?);
    }
    if accepted.as_ref().is_some_and(|a| a.amount == amount) {
        // Reauthorization is meaningful even when amount is unchanged.
        check(&epoch)?;
    } else {
        let prepared = if let Some(previous) = lineage.as_ref() {
            engine.prepare_raw_amount(RawAmountRequest {
                lineage: previous,
                bridge: &input.bridge,
                amount,
                path: &path,
                budget: &budget,
                guard: &mut check,
            })?
        } else {
            let plan = plan(
                epoch.clone(),
                input.runtime,
                &input.producer,
                input.profile.clone(),
            )?;
            let paths = RawPublicationPaths {
                cleaned: path.with_extension("cleaned.f32"),
                replay: path.clone(),
            };
            let mut model_guard = input
                .owners
                .model
                .lock()
                .map_err(|_| anyhow!("RawNIND session poisoned"))?;
            let model = model_guard
                .as_mut()
                .context("RawNIND session was unloaded; rebuild input before publication")?;
            ensure!(
                serde_json::to_value(model.identity())? == input.model_identity,
                "owned RAW model/runtime/session identity changed"
            );
            #[cfg(test)]
            let mut capture = tests::Capture::new(
                &mut *model,
                engine,
                session.cancel.clone(),
                session
                    .sync
                    .raw_owned
                    .accepted
                    .as_ref()
                    .map(|a| a.amount)
                    .unwrap_or(0.),
            )?;
            #[cfg(test)]
            let executor = &mut capture;
            #[cfg(not(test))]
            let executor = &mut *model;
            let pristine = session.sync.raw_owned.accepted.as_ref().map(|old| -> Result<_> {
                ensure!(old.input.pins.same_development(&input.pins),
                    "owned RAW pristine development changed; reopen or redevelop the source");
                Ok(&old.lineage)
            }).transpose()?;
            // The engine releases both renderer locks before invoking OwnedModelExecutor.
            engine.prepare_raw_publication(RawPublicationRequest {
                plan,
                bridge: &input.bridge,
                executor,
                raw: &input.owners.raw.samples,
                original: input.original.clone(),
                paths: &paths,
                amount,
                budget: &budget,
                residents: input.residents.clone(),
                pristine,
                guard: &mut check,
            })?
        };
        check(&epoch)?;
        // Callback only reads SDK keys/files; it never reenters engine/bridge/model locks.
        lineage = Some(pm_render_contract::raw_timing::measure(
            pm_render_contract::raw_timing::RawPhase::Publication,
            || engine.publish_raw_source(prepared, &input.bridge, &mut check))?);
    }
    let lineage = lineage.context("owned RAW publication produced no lineage")?;
    if let Some(cache) = lineage.take_proxy_cache() {
        session.sync.raw_owned.proxy_cache = Some(cache);
    }
    retain_replay(&mut session.sync.raw_owned.replay, accepted, amount,
        |a| Arc::ptr_eq(&input, &a.input), |a| a.amount);
    session.sync.raw_owned.accepted = Some(Accepted {
        input,
        lineage,
        amount,
    });
    Ok(())
}

fn retain_replay<T>(history: &mut Vec<T>, previous: Option<T>, requested: f32,
    same_input: impl Fn(&T) -> bool, amount: impl Fn(&T) -> f32) {
    if let Some(previous) = previous {
        history.retain(|a| same_input(a) && amount(a) != requested);
        if amount(&previous) > 0. && amount(&previous) != requested {
            history.push(previous);
        }
        // Keep two nonzero native sources in total, including the active amount.
        let limit = if requested == 0. { 2 } else { 1 };
        if history.len() > limit { history.remove(0); }
    } else {
        history.clear();
    }
}

#[cfg(test)]
#[path = "replay_history_tests.rs"]
mod replay_history_tests;
