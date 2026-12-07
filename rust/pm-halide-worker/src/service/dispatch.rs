use super::*;
use super::ai::*;

pub fn serve(socket: ProtocolSocket) -> ProtocolResult<()> {
    serve_with_test_configuration(socket, None, 0, Duration::ZERO)
}

#[doc(hidden)]
pub fn serve_with_mapping_capacity(
    socket: ProtocolSocket,
    mapping_capacity: usize,
) -> ProtocolResult<()> {
    serve_with_test_configuration(socket, Some(mapping_capacity), 0, Duration::ZERO)
}

#[doc(hidden)]
pub fn serve_with_test_configuration(
    socket: ProtocolSocket,
    mapping_capacity: Option<usize>,
    render_failures: usize,
    request_delay: Duration,
) -> ProtocolResult<()> {
    let mapping_capacity = mapping_capacity.unwrap_or(MAX_USED_MAPPINGS);
    if (render_failures != 0 || !request_delay.is_zero()) && !cfg!(debug_assertions) {
        return Err(ProtocolError::InvalidPacket(
            "test render failures and delays are unavailable in release workers".into(),
        ));
    }
    if mapping_capacity == 0 || mapping_capacity > MAX_USED_MAPPINGS {
        return Err(ProtocolError::InvalidPacket(
            "worker mapping-history capacity is outside its bounded contract".into(),
        ));
    }
    let mut state =
        ServiceState::with_test_configuration(mapping_capacity, render_failures, request_delay);
    loop {
        let Packet {
            request_id,
            message,
            mut fds,
        } = recv_when_idle(&socket, || {
            #[cfg(feature = "halide-aot")]
            state.cache.trim_device_cache().map_err(|error| {
                ProtocolError::State(format!("idle GPU-cache reclamation failed: {error:#}"))
            })?;
            eprintln!("[pm-halide-worker] idle GPU-cache reclaimed after idle timeout");
            Ok(())
        })?;
        if !state.test_request_delay.is_zero() {
            std::thread::sleep(state.test_request_delay);
        }
        let scoring = matches!(&message, Message::RemoveScores { .. });
        match message {
            Message::HealthCheck => {
                socket.send(
                    request_id,
                    &Message::Health {
                        state: state.wire_state(),
                        source_id: state.source_id(),
                    },
                    &[],
                )?;
            }
            Message::GetCacheStats => {
                let counters = state.cache.counters();
                socket.send(
                    request_id,
                    &Message::CacheStats {
                        source_builds: counters.source_builds,
                        source_analysis_builds: counters.source_analysis_builds,
                        geometry_builds: counters.geometry_builds,
                        mask_builds: counters.mask_builds,
                        curve_builds: counters.curve_builds,
                        renders: counters.renders,
                    },
                    &[],
                )?;
            }
            Message::LoadSource {
                descriptor,
                encoding,
                metadata,
                source_analysis_revision,
            } => {
                let fd = take_one_fd(&mut fds)?;
                if state.cache.descriptor().is_some_and(|active| {
                    active.source_id == descriptor.source_id
                        && descriptor.revision <= active.revision
                }) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "source revision is not newer than the active source",
                    )?;
                    continue;
                }
                let mapping = match receive_unique_mapping(&mut state, fd, descriptor) {
                    Ok(mapping) => mapping,
                    Err(error) => {
                        send_error(&socket, request_id, error.code, &error.detail)?;
                        continue;
                    }
                };
                if let Err(error) = state.cache.replace_source(
                    mapping,
                    encoding,
                    metadata,
                    source_analysis_revision,
                ) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::RendererUnavailable,
                        &error.to_string(),
                    )?;
                    continue;
                }
                state.sidecars.clear();
                state.in_flight_ai.clear();
                state.finished_ai.clear();
                state.ai_artifacts.clear();
                state.newest_accepted_ai_revision = None;
                state.latest_snapshot = None;
                state.accepted_parameters = None;
                send_ack(&socket, request_id)?;
            }
            Message::LoadBayer {descriptor,metadata,expected_source_revision}=>{
                let fd=take_one_fd(&mut fds)?;
                if !state.cache.descriptor().is_some_and(|d|d.source_id==descriptor.source_id && d.revision==expected_source_revision) {
                    send_error(&socket,request_id,ErrorCode::StaleRevision,"Bayer load belongs to another source revision")?;continue;
                }
                let mapping=match receive_unique_mapping(&mut state,fd,descriptor) {
                    Ok(mapping)=>mapping,Err(e)=>{send_error(&socket,request_id,e.code,&e.detail)?;continue;}
                };
                if let Err(error)=state.cache.load_bayer(mapping,metadata,expected_source_revision) {
                    send_error(&socket,request_id,ErrorCode::Unsupported,&error.to_string())?;continue;
                }
                state.in_flight_ai.retain(|_,t|t.model!=TensorModel::RawNindBayer);
                send_ack(&socket,request_id)?;
            }
            Message::RebuildSourceAnalysis {
                source_id,
                source_revision,
                source_analysis_revision,
            } => {
                match state.cache.rebuild_source_analysis(
                    source_id,
                    source_revision,
                    source_analysis_revision,
                ) {
                    Ok(()) => {
                        state.in_flight_ai.clear();
                        state.ai_artifacts.clear();
                        state.newest_accepted_ai_revision = None;
                        send_ack(&socket, request_id)?
                    }
                    Err(error) => send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        &error.to_string(),
                    )?,
                }
            }
            Message::RasterizeCustomMask {request}=>{
                let valid_source=state.cache.descriptor().is_some_and(|d|(d.source_id,d.revision,d.width,d.height)==
                    (request.source_id,request.source_revision,request.source_width,request.source_height));
                let current=state.sidecars.get(&SidecarKind::CustomMask).map_or(0,|m|m.descriptor().revision);
                if !valid_source || request.mask_revision<=current {
                    send_error(&socket,request_id,ErrorCode::StaleRevision,"custom mask source/bank revision is stale")?;continue;
                }
                match state.cache.custom_mask(&request) {
                    Ok((bank,overlay))=>{
                        let response=Message::CustomMaskReady {request,bank:bank.descriptor(),overlay:overlay.as_ref().map(|o|o.descriptor())};
                        let mut fds=vec![bank.as_fd()];if let Some(ref overlay)=overlay {fds.push(overlay.as_fd());}
                        socket.send(request_id,&response,&fds)?;
                    }
                    Err(e)=>send_error(&socket,request_id,ErrorCode::RendererUnavailable,&e.to_string())?,
                }
            }
            Message::RemoveDiagnostics { operation, input } => {
                let current=state.sidecars.get(&SidecarKind::Inpaint).map_or(0,|m| m.descriptor().revision);
                if current!=operation.inpaint_revision || !state.cache.descriptor().is_some_and(|d|
                    (d.source_id,d.revision)==(operation.source_id,operation.source_revision)) {
                    send_error(&socket,request_id,ErrorCode::StaleRevision,"Remove diagnostic source/cache is stale")?;
                    continue;
                }
                let mapping=match input {
                    Some(descriptor) => {
                        let Some(fd)=fds.pop() else { send_error(&socket,request_id,ErrorCode::BadDescriptor,"Remove diagnostic input missing")?; continue; };
                        match ReadOnlyMapping::from_received(fd,descriptor) {
                            Ok(mapping) => Some(mapping),
                            Err(e) => { send_error(&socket,request_id,ErrorCode::BadDescriptor,&e.to_string())?; continue; }
                        }
                    }
                    None => None,
                };
                match state.cache.remove_diagnostics(&operation,mapping.as_ref().map(|m| m.as_slice())) {
                    Ok(bytes) => {
                        let descriptor=MappingDescriptor::tight(MappingRole::Frame,ElementType::U8,operation.width,operation.height,4,operation.source_id,request_id)?;
                        let frame=SealedMemfd::create("pm-remove-diagnostic",descriptor,&bytes)?;
                        socket.send(request_id,&Message::RemoveDiagnosticsReady { operation,descriptor },&[frame.as_fd()])?;
                    }
                    Err(e) => send_error(&socket,request_id,ErrorCode::RendererUnavailable,&e.to_string())?,
                }
            }
            Message::RemovePatch { operation } | Message::RemoveScores { operation } => {
                let current = state.sidecars.get(&SidecarKind::Inpaint).map_or(0, |m| m.descriptor().revision);
                if current != operation.inpaint_revision || !state.cache.descriptor().is_some_and(|d| d.source_id == operation.source_id && d.revision == operation.source_revision) {
                    send_error(&socket, request_id, ErrorCode::StaleRevision, "Remove source/cache revision is stale")?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                match state.cache.remove(&operation,scoring) {
                    Ok(bytes) if scoring => {
                        let scores = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0],b[1],b[2],b[3]])).collect();
                        socket.send(request_id,&Message::RemoveScoresReady { operation, scores },&[])?;
                    }
                    Ok(bytes) => {
                        let descriptor = MappingDescriptor::tight(MappingRole::Frame,ElementType::U8,operation.rect[2],operation.rect[3],4,operation.source_id,request_id)?;
                        let frame = SealedMemfd::create("pm-remove-patch",descriptor,&bytes)?;
                        socket.send(request_id,&Message::RemovePatchReady { operation,descriptor },&[frame.as_fd()])?;
                    }
                    Err(e) => send_error(&socket,request_id,ErrorCode::RendererUnavailable,&e.to_string())?,
                }
                #[cfg(not(feature = "halide-aot"))]
                { let _ = scoring; send_error(&socket,request_id,ErrorCode::Unsupported,"Remove requires halide-aot")?; }
            }
            Message::GetSourceRgbStatistics {
                source_id,
                source_revision,
                source_analysis_revision,
                region,
            } => {
                let identity_matches = state
                    .cache
                    .descriptor()
                    .map(|descriptor| {
                        descriptor.source_id == source_id && descriptor.revision == source_revision
                    })
                    .unwrap_or(false)
                    && state.cache.source_analysis_revision() == Some(source_analysis_revision);
                if !identity_matches {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "source RGB statistics request belongs to another source revision",
                    )?;
                    continue;
                }
                match state.cache.source_rgb_statistics(
                    source_id,
                    source_revision,
                    source_analysis_revision,
                    region,
                ) {
                    Ok(statistics) => socket.send(
                        request_id,
                        &Message::SourceRgbStatistics {
                            source_id,
                            source_revision,
                            source_analysis_revision,
                            statistics,
                        },
                        &[],
                    )?,
                    Err(error) => send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        &error.to_string(),
                    )?,
                }
            }
            Message::PrepareAiInput { transaction } => {
                if request_id != transaction.request_id {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        "AI transaction request ID does not match its protocol correlation ID",
                    )?;
                    continue;
                }
                if !state.accepts_ai_transaction(&transaction) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI transaction does not match the active source and analysis revisions",
                    )?;
                    continue;
                }
                if state.in_flight_ai.contains_key(&request_id)
                    || state.finished_ai.contains(&request_id)
                {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::DuplicateRequest,
                        "AI transaction request ID was already used",
                    )?;
                    continue;
                }
                if state.in_flight_ai.len() >= MAX_IN_FLIGHT_AI {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Capacity,
                        "AI transaction in-flight table is full",
                    )?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                {
                    if transaction.model==TensorModel::RawNindBayer {
                        if state.in_flight_ai.values().any(|t|t.model==TensorModel::RawNindBayer) {
                            send_error(&socket,request_id,ErrorCode::Capacity,"one Bayer tile may be in flight per job")?;continue;
                        }
                        let values=match state.cache.prepare_bayer(&transaction) {
                            Ok(values)=>values,Err(error)=>{state.cache.discard_bayer();send_error(&socket,request_id,ErrorCode::Unsupported,&error.to_string())?;continue;}
                        };
                        let bundle=seal_prepared_input(&transaction,&values)?;
                        let descriptor=bundle.descriptor().clone();
                        state.accept_ai_revision(transaction.ai_revision);
                        state.in_flight_ai.insert(request_id,transaction.clone());
                        socket.send(request_id,&Message::AiInputPrepared {transaction,descriptor},&[bundle.as_fd()])?;
                        continue;
                    }
                    let mask = match auxiliary_mask(&state, &transaction) {
                        Ok(mask) => mask,
                        Err(error) => {
                            send_error(&socket, request_id, error.code, &error.detail)?;
                            continue;
                        }
                    };
                    let maximum_edge = transaction
                        .model
                        .input_extent()
                        .0
                        .max(transaction.model.input_extent().1);
                    let source_result = match transaction.model {
                        TensorModel::Landmark | TensorModel::FaceParser => {
                            let (width, height) = transaction.model.input_extent();
                            state
                                .cache
                                .render_ai_region(width, height, &transaction.transform)
                                .map(|rgba| (rgba, width, height))
                        }
                        TensorModel::Lama => {
                            let width = transaction.transform.output_width;
                            let height = transaction.transform.output_height;
                            state
                                .cache
                                .render_repaired_ai_region(width, height, &transaction.transform)
                                .map(|rgba| (rgba, width, height))
                        }
                        _ => state.cache.ai_source_proxy(maximum_edge),
                    };
                    let (rgba, width, height) = match source_result {
                        Ok(source) => source,
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    let values = match runtime::prepare_ai_input(
                        &rgba,
                        width,
                        height,
                        transaction.model,
                        &transaction.transform,
                        mask.as_deref(),
                    ) {
                        Ok(values) => values,
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    let bundle = match seal_prepared_input(&transaction, &values) {
                        Ok(bundle) => bundle,
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::BadDescriptor,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    let descriptor = bundle.descriptor().clone();
                    state.accept_ai_revision(transaction.ai_revision);
                    state.in_flight_ai.insert(request_id, transaction.clone());
                    socket.send(
                        request_id,
                        &Message::AiInputPrepared {
                            transaction,
                            descriptor,
                        },
                        &[bundle.as_fd()],
                    )?;
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "AI preparation requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::PostprocessAiOutput {
                transaction,
                descriptor,
            } => {
                let fd = take_one_fd(&mut fds)?;
                if request_id != transaction.request_id {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        "AI output correlation ID does not match its transaction",
                    )?;
                    continue;
                }
                let Some(active) = state.in_flight_ai.get(&request_id) else {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI output has no live worker transaction (it may have been restarted, superseded, or discarded)",
                    )?;
                    continue;
                };
                if active != &transaction {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI output identity does not exactly match the live transaction",
                    )?;
                    continue;
                }
                if !state.accepts_ai_transaction(&transaction) {
                    state.finish_ai(request_id);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI output transaction was superseded by newer state",
                    )?;
                    continue;
                }
                let output = match receive_unique_tensor(&mut state, fd, descriptor) {
                    Ok(output) => output,
                    Err(error) => {
                        state.finish_ai(request_id);
                        send_error(&socket, request_id, error.code, &error.detail)?;
                        continue;
                    }
                };
                #[cfg(feature = "halide-aot")]
                {
                    let auxiliary = match auxiliary_mask(&state, &transaction) {
                        Ok(mask) => mask,
                        Err(error) => {
                            state.finish_ai(request_id);
                            if transaction.model==TensorModel::RawNindBayer {state.cache.discard_bayer();}
                            send_error(&socket, request_id, error.code, &error.detail)?;
                            continue;
                        }
                    };
                    let artifact = match postprocess_ai_artifact(
                        &mut state,
                        &transaction,
                        &output,
                        auxiliary.as_deref(),
                    ) {
                        Ok(result) => result,
                        Err(error) => {
                            state.finish_ai(request_id);
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::BadDescriptor,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    let artifact_descriptor = artifact.descriptor().clone();
                    if transaction.model==TensorModel::RawNindBayer {
                        if let Err(error)=state.cache.publish_bayer() {
                            state.cache.discard_bayer();state.finish_ai(request_id);
                            send_error(&socket,request_id,ErrorCode::RendererUnavailable,&error.to_string())?;continue;
                        }
                    }
                    socket.send(
                        request_id,
                        &Message::AiArtifact {
                            descriptor: artifact_descriptor.clone(),
                        },
                        &[artifact.as_fd()],
                    )?;
                    state
                        .ai_artifacts
                        .insert(artifact_descriptor.kind, artifact_descriptor);
                    state.finish_ai(request_id);
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    let _ = output;
                    state.finish_ai(request_id);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "AI postprocessing requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::CancelAiTransaction {
                transaction,
                reason,
            } => {
                if request_id != transaction.request_id {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        "AI cancellation correlation ID does not match its transaction",
                    )?;
                    continue;
                }
                if state.in_flight_ai.get(&request_id) != Some(&transaction) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI cancellation does not match a live transaction",
                    )?;
                    continue;
                }
                if transaction.model==TensorModel::RawNindBayer {state.cache.discard_bayer();}
                state.finish_ai(request_id);
                socket.send(
                    request_id,
                    &Message::AiTransactionDiscarded {
                        transaction,
                        reason,
                    },
                    &[],
                )?;
            }
            Message::LoadTensorBundle { .. } => {
                let _fd = take_one_fd(&mut fds)?;
                send_error(
                    &socket,
                    request_id,
                    ErrorCode::Unsupported,
                    "generic tensor retention is disabled; use an ephemeral AI transaction",
                )?;
            }
            Message::LoadSidecar {
                kind,
                source_revision,
                descriptor,
            } => {
                let fd = take_one_fd(&mut fds)?;
                if let Err(error) = kind.validate_capacity(descriptor) {
                    send_error(&socket, request_id, error.code(), &error.to_string())?;
                    continue;
                }
                if !state.cache.descriptor().is_some_and(|source| {
                    source.source_id == descriptor.source_id && source.revision == source_revision
                }) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "sidecar source identity does not match the active source revision",
                    )?;
                    continue;
                }
                if state
                    .sidecars
                    .get(&kind)
                    .is_some_and(|current| descriptor.revision <= current.descriptor().revision)
                {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "sidecar revision is not newer than the active sidecar",
                    )?;
                    continue;
                }
                let mapping = match receive_unique_mapping(&mut state, fd, descriptor) {
                    Ok(mapping) => mapping,
                    Err(error) => {
                        send_error(&socket, request_id, error.code, &error.detail)?;
                        continue;
                    }
                };
                if let Err(error) = state.cache.load_sidecar(kind, &mapping) {
                    let code = if kind.is_render_sidecar() && !cfg!(feature = "halide-aot") {
                        ErrorCode::Unsupported
                    } else {
                        ErrorCode::RendererUnavailable
                    };
                    send_error(&socket, request_id, code, &error.to_string())?;
                    continue;
                }
                state.sidecars.insert(kind, mapping);
                send_ack(&socket, request_id)?;
            }
            Message::Render {
                snapshot,
                region,
                purpose,
            } => {
                if !state.accepts_snapshot(snapshot, None) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "render snapshot does not match active source/cache revisions or generation",
                    )?;
                    continue;
                }
                if state.take_test_render_failure() {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::RendererUnavailable,
                        "intentional test render failure",
                    )?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                {
                    match state.cache.render(snapshot, region, purpose) {
                        Ok(frame) => {
                            let descriptor = frame.descriptor();
                            socket.send(
                                request_id,
                                &Message::Frame {
                                    snapshot,
                                    descriptor,
                                },
                                &[frame.as_fd()],
                            )?;
                            state.latest_snapshot = Some(snapshot);
                        }
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                        }
                    }
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    let _ = (region, purpose);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "U3 source rendering requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::RenderAdjusted {
                snapshot,
                region,
                purpose,
                parameters,
            } => {
                if !state.accepts_snapshot(snapshot, Some(parameters.as_ref())) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "render snapshot does not match active source/cache revisions, generation, or parameter identity",
                    )?;
                    continue;
                }
                if state.take_test_render_failure() {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::RendererUnavailable,
                        "intentional test render failure",
                    )?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                {
                    match state
                        .cache
                        .render_adjusted(snapshot, region, purpose, &parameters)
                    {
                        Ok(frame) => {
                            let descriptor = frame.descriptor();
                            socket.send(
                                request_id,
                                &Message::Frame {
                                    snapshot,
                                    descriptor,
                                },
                                &[frame.as_fd()],
                            )?;
                            state.latest_snapshot = Some(snapshot);
                            state.accepted_parameters = Some(AcceptedParameters {
                                revision: snapshot.params_revision,
                                block: *parameters,
                            });
                        }
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                        }
                    }
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    let _ = (region, purpose, parameters);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "U5 tone/color rendering requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::Shutdown => {
                send_ack(&socket, request_id)?;
                return Ok(());
            }
            Message::Health { .. }
            | Message::RemovePatchReady { .. }
            | Message::RemoveScoresReady { .. }
            | Message::RemoveDiagnosticsReady { .. }
            | Message::CustomMaskReady { .. }
            | Message::CacheStats { .. }
            | Message::SourceRgbStatistics { .. }
            | Message::Frame { .. }
            | Message::AiInputPrepared { .. }
            | Message::AiArtifact { .. }
            | Message::AiTransactionDiscarded { .. }
            | Message::Ack { .. }
            | Message::Error { .. } => {
                send_error(
                    &socket,
                    request_id,
                    ErrorCode::BadMessage,
                    "message direction is invalid for the worker",
                )?;
            }
        }
    }
}

