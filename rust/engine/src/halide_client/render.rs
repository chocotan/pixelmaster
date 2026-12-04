use super::*;

impl HalideClient {
    /// Starts one development-only, non-replayable AI tensor transaction.
    pub fn load_bayer(&mut self, source_id:u64,source_revision:u64,width:u32,height:u32,bytes:&[u8],metadata:pm_render_contract::BayerMetadata)->Result<()> {
        let active=self.lifecycle.active_snapshot().context("Bayer requires an active developed original")?;
        anyhow::ensure!(active.source_id==source_id && active.source_revision==source_revision,"Bayer acquisition belongs to a stale source");
        let descriptor=MappingDescriptor::tight(pm_render_contract::MappingRole::Sidecar,pm_render_contract::ElementType::U16,width,height,1,source_id,source_revision)?;
        metadata.validate(descriptor)?;
        let sealed=SealedMemfd::create("pm-bayer-u16",descriptor,bytes)?;
        self.expect_ack_once(&Message::LoadBayer {descriptor,metadata,expected_source_revision:source_revision},&[sealed.as_fd()],Instant::now()+CACHE_DEADLINE,"Bayer load").map_err(AttemptError::into_error)
    }

    pub fn prepare_ai_input(
        &mut self,
        model: TensorModel,
        source_analysis_revision: u64,
        tensor_revision: u64,
        ai_revision: u64,
        auxiliary_revision: u64,
        transform: AiTransform,
    ) -> Result<PreparedAiInput> {
        self.last_recovery_code = None;
        let active = self
            .lifecycle
            .active_snapshot()
            .context("cannot prepare AI input without an active source")?;
        let request_id = next_request_id(&mut self.next_request_id)?;
        let transaction = AiTransaction {
            model,
            request_id,
            source_id: active.source_id,
            source_revision: active.source_revision,
            source_analysis_revision,
            tensor_revision,
            ai_revision,
            auxiliary_revision,
            transform,
        };
        transaction.validate()?;
        let deadline = Instant::now() + CACHE_DEADLINE;
        self.send_before(
            request_id,
            &Message::PrepareAiInput {
                transaction: transaction.clone(),
            },
            &[],
            deadline,
            "AI input prepare",
        )
        .map_err(|error| self.ai_attempt_error("AI input prepare", deadline, error))?;
        let mut packet = self
            .recv_before(deadline, "AI input prepare")
            .map_err(|error| self.ai_attempt_error("AI input prepare", deadline, error))?;
        if packet.request_id != request_id {
            bail!("worker AI prepare response correlation mismatch");
        }
        match packet.message {
            Message::AiInputPrepared {
                transaction: returned,
                descriptor,
            } if returned == transaction => {
                let fd = packet
                    .fds
                    .pop()
                    .context("worker AI prepare omitted its tensor memfd")?;
                anyhow::ensure!(
                    packet.fds.is_empty(),
                    "worker AI prepare included extra memfds"
                );
                let bundle = ReadOnlyTensorBundle::from_received(fd, descriptor)?;
                Ok(PreparedAiInput {
                    transaction,
                    bundle,
                })
            }
            Message::Error { code, detail, .. } => bail!("worker error {code:?}: {detail}"),
            other => bail!("worker returned the wrong AI prepare response: {other:?}"),
        }
    }

    /// Completes one development-only AI transaction. The output bundle is ephemeral and is
    /// deliberately absent from restart replay state.
    pub fn postprocess_ai_output(
        &mut self,
        transaction: AiTransaction,
        output: SealedTensorBundle,
    ) -> Result<HalideAiArtifact> {
        self.last_recovery_code = None;
        transaction.validate_bundle(
            output.descriptor(),
            pm_render_contract::TensorDirection::Output,
        )?;
        let request_id = transaction.request_id;
        let descriptor = output.descriptor().clone();
        let deadline = Instant::now() + CACHE_DEADLINE;
        self.send_before(
            request_id,
            &Message::PostprocessAiOutput {
                transaction: transaction.clone(),
                descriptor,
            },
            &[output.as_fd()],
            deadline,
            "AI output postprocess",
        )
        .map_err(|error| self.ai_attempt_error("AI output postprocess", deadline, error))?;
        let mut packet = self
            .recv_before(deadline, "AI output postprocess")
            .map_err(|error| self.ai_attempt_error("AI output postprocess", deadline, error))?;
        if packet.request_id != request_id {
            bail!("worker AI artifact response correlation mismatch");
        }
        match packet.message {
            Message::AiArtifact { descriptor } if descriptor.transaction == transaction => {
                let fd = packet
                    .fds
                    .pop()
                    .context("worker AI artifact omitted its memfd")?;
                anyhow::ensure!(
                    packet.fds.is_empty(),
                    "worker AI artifact included extra memfds"
                );
                let payload = match &descriptor.payload {
                    AiArtifactPayloadDescriptor::Mapping { mapping } => {
                        HalideAiArtifactPayload::Mapping(ReadOnlyMapping::from_received(
                            fd, *mapping,
                        )?)
                    }
                    AiArtifactPayloadDescriptor::Tensor { bundle } => {
                        HalideAiArtifactPayload::Tensor(ReadOnlyTensorBundle::from_received(
                            fd,
                            bundle.clone(),
                        )?)
                    }
                };
                Ok(HalideAiArtifact {
                    descriptor,
                    payload,
                })
            }
            Message::Error {
                code: ErrorCode::MappingCapacity,
                detail,
                ..
            } => {
                self.maintenance_restart_and_replay_before(deadline)?;
                Err(HalideAiRetryRequired {
                    code: ErrorCode::MappingCapacity,
                    detail: format!(
                        "worker mapping history was exhausted ({detail}); durable state was replayed"
                    ),
                }
                .into())
            }
            Message::Error { code, detail, .. } => bail!("worker error {code:?}: {detail}"),
            other => bail!("worker returned the wrong AI artifact response: {other:?}"),
        }
    }

    pub fn cancel_ai_transaction(
        &mut self,
        transaction: AiTransaction,
        reason: pm_render_contract::AiDiscardReason,
    ) -> Result<()> {
        let request_id = transaction.request_id;
        let deadline = Instant::now() + CACHE_DEADLINE;
        self.send_before(
            request_id,
            &Message::CancelAiTransaction {
                transaction: transaction.clone(),
                reason,
            },
            &[],
            deadline,
            "AI transaction cancel",
        )
        .map_err(|error| self.ai_attempt_error("AI transaction cancel", deadline, error))?;
        let packet = self
            .recv_before(deadline, "AI transaction cancel")
            .map_err(|error| self.ai_attempt_error("AI transaction cancel", deadline, error))?;
        if packet.request_id != request_id {
            bail!("worker AI cancellation response correlation mismatch");
        }
        match packet.message {
            Message::AiTransactionDiscarded {
                transaction: returned,
                reason: returned_reason,
            } if returned == transaction && returned_reason == reason => Ok(()),
            Message::Error { code, detail, .. } => bail!("worker error {code:?}: {detail}"),
            other => bail!("worker returned the wrong AI cancellation response: {other:?}"),
        }
    }

    fn ai_attempt_error(
        &mut self,
        operation: &str,
        deadline: Instant,
        error: AttemptError,
    ) -> anyhow::Error {
        match error {
            AttemptError::Worker(error) => error.into_error(),
            AttemptError::Transport(error) => {
                self.last_recovery_code = Some(transport_error_code(&error));
                self.recover_after_ambiguous_update_before(operation, deadline, error)
            }
        }
    }

    pub fn request_frame(
        &mut self,
        snapshot: RevisionSnapshot,
        extent: RenderExtent,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            RenderRegion::preview(extent),
            RenderPurpose::Preview,
            PREVIEW_DEADLINE,
            "warmed preview",
            None,
        )
    }

    pub fn request_adjusted_frame(
        &mut self,
        snapshot: RevisionSnapshot,
        extent: RenderExtent,
        parameters: RenderParameterBlock,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            RenderRegion::preview(extent),
            RenderPurpose::Preview,
            ADJUSTED_PREVIEW_DEADLINE,
            "warmed adjusted preview",
            Some(parameters),
        )
    }

    pub fn request_export_tile(
        &mut self,
        snapshot: RevisionSnapshot,
        extent: RenderExtent,
    ) -> Result<ReadOnlyMapping> {
        let region = RenderRegion::export_tile(extent, 0, 0, extent.width, extent.height, 0)?;
        self.request_export_region(snapshot, region)
    }

    pub fn request_export_region(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            region,
            RenderPurpose::ExportTile,
            EXPORT_TILE_DEADLINE,
            "export tile",
            None,
        )
    }

    pub fn request_adjusted_export_region(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        parameters: RenderParameterBlock,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            region,
            RenderPurpose::ExportTile,
            adjusted_export_deadline(region, &parameters),
            "adjusted export tile",
            Some(parameters),
        )
    }

    fn request_frame_with_policy(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
        timeout: Duration,
        operation: &str,
        parameters: Option<RenderParameterBlock>,
    ) -> Result<ReadOnlyMapping> {
        self.last_recovery_code = None;
        snapshot.validate()?;
        region.validate()?;
        if purpose == RenderPurpose::Preview
            && (region != RenderRegion::preview(region.extent) || region.halo != 0)
        {
            bail!("preview renders must use one zero-origin, zero-halo canvas");
        }
        if let Some(parameters) = parameters.as_ref() {
            parameters.validate()?;
            self.validate_parameter_identity(snapshot, parameters)?;
        }
        let timeout = parameters.as_ref().map_or(timeout, |parameters| {
            adjusted_render_deadline(self.backend, region, parameters, timeout)
        });
        self.lifecycle.begin_render(snapshot)?;
        let deadline = Instant::now() + timeout;
        let first_attempt =
            self.request_frame_once(snapshot, region, purpose, deadline, operation, parameters);
        match first_attempt {
            Ok(mapping) => {
                self.record_accepted_parameters(snapshot, parameters.as_ref());
                Ok(mapping)
            }
            Err(AttemptError::Worker(error)) if !error.requires_fault_restart() => {
                self.lifecycle.render_rejected(snapshot)?;
                Err(error.into_error())
            }
            Err(first_failure) => {
                let first_error = match first_failure {
                    AttemptError::Worker(error) => {
                        self.last_recovery_code = Some(error.code);
                        error.into_error()
                    }
                    AttemptError::Transport(error) => {
                        self.last_recovery_code = Some(transport_error_code(&error));
                        error
                    }
                };
                let action = match self.record_failure_and_restart_before(deadline) {
                    Ok(action) => action,
                    Err(recovery_error) => {
                        return Err(first_error).context(format!(
                            "{operation} failed and recovery failed: {recovery_error:#}"
                        ));
                    }
                };
                if action != FailureAction::RestartAndReplay {
                    return Err(first_error).context(format!("{operation} failed terminally"));
                }
                self.lifecycle.resume_render(snapshot)?;
                let retry_operation = format!("{operation} after restart");
                match self.request_frame_once(
                    snapshot,
                    region,
                    purpose,
                    deadline,
                    &retry_operation,
                    parameters,
                ) {
                    Ok(mapping) => {
                        self.record_accepted_parameters(snapshot, parameters.as_ref());
                        Ok(mapping)
                    }
                    Err(AttemptError::Worker(error)) if !error.requires_fault_restart() => {
                        self.lifecycle.render_rejected(snapshot)?;
                        Err(error.into_error())
                    }
                    Err(second_failure) => {
                        let second_error = match second_failure {
                            AttemptError::Worker(error) => {
                                self.last_recovery_code = Some(error.code);
                                error.into_error()
                            }
                            AttemptError::Transport(error) => {
                                self.last_recovery_code = Some(transport_error_code(&error));
                                error
                            }
                        };
                        match self.record_failure_and_restart_before(deadline) {
                            Ok(action) => {
                                debug_assert_eq!(action, FailureAction::BecomeUnavailable);
                                Err(second_error).context(format!(
                                    "{operation} failed again after automatic restart"
                                ))
                            }
                            Err(recovery_error) => Err(second_error).context(format!(
                                "{operation} failed again and terminal recovery failed: {recovery_error:#}"
                            )),
                        }
                    }
                }
            }
        }
    }

    fn validate_parameter_identity(
        &self,
        snapshot: RevisionSnapshot,
        parameters: &RenderParameterBlock,
    ) -> Result<()> {
        if let Some(accepted) = self.accepted_parameters {
            if snapshot.params_revision < accepted.revision {
                bail!("parameter revision is older than the accepted parameter identity");
            }
            if snapshot.params_revision == accepted.revision
                && !parameters.bitwise_eq(&accepted.block)
            {
                bail!("parameter revision is not bound to the previously accepted parameter block");
            }
        }
        Ok(())
    }

    fn record_accepted_parameters(
        &mut self,
        snapshot: RevisionSnapshot,
        parameters: Option<&RenderParameterBlock>,
    ) {
        if let Some(parameters) = parameters {
            self.accepted_parameters = Some(AcceptedParameters {
                revision: snapshot.params_revision,
                block: *parameters,
            });
        }
    }

    pub fn record_failure_and_restart(&mut self) -> Result<FailureAction> {
        self.record_failure_and_restart_before(Instant::now() + CACHE_DEADLINE)
    }

    pub(super) fn record_failure_and_restart_before(&mut self, deadline: Instant) -> Result<FailureAction> {
        if std::env::var_os("PM_HALIDE_WORKER_LOG").is_some() {
            eprintln!("[pm-engine] worker failed pid={} exit={:?}",self.child.id(),self.child.try_wait());
        }
        let action = self.lifecycle.record_failure();
        if action == FailureAction::RestartAndReplay {
            if let Err(error) = self.restart_and_replay_before(deadline) {
                self.last_recovery_code = Some(transport_error_code(&error));
                let terminal = self.lifecycle.record_failure();
                debug_assert_eq!(terminal, FailureAction::BecomeUnavailable);
                force_terminate_child_before(&mut self.child, deadline);
                return Err(error).context("Halide worker restart/replay failed");
            }
        } else {
            force_terminate_child_before(&mut self.child, deadline);
        }
        Ok(action)
    }

    pub fn explicit_retry(&mut self) -> Result<()> {
        self.lifecycle.explicit_retry()?;
        let deadline = Instant::now() + CACHE_DEADLINE;
        if let Err(error) = self.restart_and_replay_before(deadline) {
            self.last_recovery_code = Some(transport_error_code(&error));
            let terminal = self.lifecycle.record_failure();
            debug_assert_eq!(terminal, FailureAction::BecomeUnavailable);
            force_terminate_child_before(&mut self.child, deadline);
            return Err(error).context("explicit Halide worker retry failed");
        }
        Ok(())
    }

    pub(super) fn retry_initial_source(
        &mut self,
        mapping: &SealedMemfd,
        descriptor: pm_render_contract::MappingDescriptor,
        encoding: SourceEncoding,
        metadata: SourceMetadata,
        source_analysis_revision: u64,
        deadline: Instant,
    ) -> AttemptResult<()> {
        force_terminate_child_before(&mut self.child, deadline);
        self.verify_pinned_worker()
            .map_err(AttemptError::Transport)?;
        let (socket, child) =
            spawn_transport(&self.worker_path).map_err(AttemptError::Transport)?;
        self.socket = socket;
        self.child = child;
        self.expect_ack_once(
            &Message::LoadSource {
                descriptor,
                encoding,
                metadata,
                source_analysis_revision,
            },
            &[mapping.as_fd()],
            deadline,
            "initial source load after restart",
        )
    }

    pub(super) fn recover_after_ambiguous_update_before(
        &mut self,
        operation: &str,
        deadline: Instant,
        error: anyhow::Error,
    ) -> anyhow::Error {
        if self.lifecycle.active_snapshot().is_none() {
            return error.context(format!("initial Halide {operation} failed"));
        }
        match self.record_failure_and_restart_before(deadline) {
            Ok(FailureAction::RestartAndReplay) => error.context(format!(
                "Halide {operation} failed; prior state was replayed"
            )),
            Ok(FailureAction::BecomeUnavailable) => error.context(format!(
                "Halide {operation} failed; renderer is unavailable"
            )),
            Err(restart_error) => error.context(format!(
                "Halide {operation} failed and recovery failed: {restart_error:#}"
            )),
        }
    }

    pub(super) fn maintenance_restart_and_replay_before(&mut self, deadline: Instant) -> Result<()> {
        self.last_recovery_code = Some(ErrorCode::MappingCapacity);
        self.lifecycle.maintenance_restart()?;
        if let Err(first_error) = self.restart_and_replay_before(deadline) {
            return match self.record_failure_and_restart_before(deadline)? {
                FailureAction::RestartAndReplay => Ok(()),
                FailureAction::BecomeUnavailable => Err(first_error)
                    .context("mapping-history maintenance restart failed terminally"),
            };
        }
        Ok(())
    }

    pub(super) fn restart_and_replay_before(&mut self, deadline: Instant) -> Result<()> {
        let source_contract = self.source_contract;
        let replay = self
            .replay
            .iter()
            .map(|(key, entry)| {
                let descriptor = entry.mapping.descriptor();
                let message = match key {
                    ReplayKey::Source => {
                        let (encoding, metadata, source_analysis_revision) = source_contract
                            .context("source replay is missing its encoding/metadata contract")?;
                        Message::LoadSource {
                            descriptor,
                            encoding,
                            metadata,
                            source_analysis_revision,
                        }
                    }
                    ReplayKey::Sidecar(kind) => Message::LoadSidecar {
                        kind: *kind,
                        source_revision: entry.source_revision,
                        descriptor,
                    },
                };
                Ok((message, entry.mapping.duplicate_fd()?))
            })
            .collect::<Result<Vec<(Message, SharedHandle)>>>()?;

        force_terminate_child_before(&mut self.child, deadline);
        self.verify_pinned_worker()?;
        let (socket, child) = spawn_transport(&self.worker_path)?;
        self.socket = socket;
        self.child = child;
        for (message, fd) in replay {
            self.expect_ack_once(&message, &[as_shared_handle(&fd)], deadline, "restart replay")
                .map_err(AttemptError::into_error)?;
        }
        self.lifecycle.worker_ready()?;
        Ok(())
    }

    fn request_frame_once(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
        deadline: Instant,
        operation: &str,
        parameters: Option<RenderParameterBlock>,
    ) -> AttemptResult<ReadOnlyMapping> {
        let request_id =
            next_request_id(&mut self.next_request_id).map_err(AttemptError::Transport)?;
        let message = parameters.map_or(
            Message::Render {
                snapshot,
                region,
                purpose,
            },
            |parameters| Message::RenderAdjusted {
                snapshot,
                region,
                purpose,
                parameters: Box::new(parameters),
            },
        );
        self.send_before(request_id, &message, &[], deadline, operation)?;
        let packet = self.recv_before(deadline, operation)?;
        validate_frame_response(
            &mut self.lifecycle,
            request_id,
            snapshot,
            region.extent,
            if parameters.is_some_and(|p|p.get(pm_render_contract::render_parameter_index::EXPORT_HDR)==1.0) {ElementType::F32} else {ElementType::U8},
            packet,
        )
    }

    pub(super) fn expect_ack_once(
        &mut self,
        message: &Message,
        fds: &[SharedHandleRef<'_>],
        deadline: Instant,
        operation: &str,
    ) -> AttemptResult<()> {
        let request_id =
            next_request_id(&mut self.next_request_id).map_err(AttemptError::Transport)?;
        self.send_before(request_id, message, fds, deadline, operation)?;
        let packet = self.recv_before(deadline, operation)?;
        if packet.request_id != request_id {
            return Err(AttemptError::Transport(anyhow!(
                "worker ACK request mismatch: expected {request_id}, received {}",
                packet.request_id
            )));
        }
        match packet.message {
            Message::Ack { acked_request_id } if acked_request_id == request_id => Ok(()),
            Message::Error {
                code,
                retryable,
                detail,
            } => Err(AttemptError::worker(code, retryable, detail)),
            other => Err(AttemptError::Transport(anyhow!(
                "worker returned the wrong ACK response: {other:?}"
            ))),
        }
    }

    pub(super) fn round_trip_once(
        &mut self,
        message: &Message,
        fds: &[SharedHandleRef<'_>],
        deadline: Instant,
        operation: &str,
    ) -> AttemptResult<Message> {
        let request_id =
            next_request_id(&mut self.next_request_id).map_err(AttemptError::Transport)?;
        self.send_before(request_id, message, fds, deadline, operation)?;
        let packet = self.recv_before(deadline, operation)?;
        if packet.request_id != request_id {
            return Err(AttemptError::Transport(anyhow!(
                "worker response request mismatch: expected {request_id}, received {}",
                packet.request_id
            )));
        }
        match packet.message {
            Message::Error {
                code,
                retryable,
                detail,
            } => Err(AttemptError::worker(code, retryable, detail)),
            message => Ok(message),
        }
    }

    pub(super) fn send_before(
        &self,
        request_id: u64,
        message: &Message,
        fds: &[SharedHandleRef<'_>],
        deadline: Instant,
        operation: &str,
    ) -> AttemptResult<()> {
        self.prepare_socket(deadline, operation)?;
        self.socket
            .send(request_id, message, fds)
            .map_err(|error| AttemptError::Transport(protocol_transport_error(operation, error)))
    }

    pub(super) fn recv_before(&self, deadline: Instant, operation: &str) -> AttemptResult<Packet> {
        self.prepare_socket(deadline, operation)?;
        self.socket
            .recv()
            .map_err(|error| AttemptError::Transport(protocol_transport_error(operation, error)))
    }

    pub(super) fn prepare_socket(&self, deadline: Instant, operation: &str) -> AttemptResult<()> {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| {
                AttemptError::Transport(
                    ProtocolError::Deadline {
                        operation: operation.into(),
                    }
                    .into(),
                )
            })?;
        // Floor to microseconds so the Linux timeval never rounds up to tv_usec=1_000_000.
        let timeout_micros = u64::try_from(remaining.as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let socket_timeout = Duration::from_micros(timeout_micros);
        self.socket.set_timeout(socket_timeout).map_err(|error| {
            AttemptError::Transport(anyhow!(
                "failed to configure {operation} socket deadline ({remaining:?} remaining): {error}"
            ))
        })
    }

    pub(super) fn shutdown_gracefully(&mut self) -> ShutdownOutcome {
        let deadline = Instant::now() + SHUTDOWN_DEADLINE;
        let result = self.expect_ack_once(&Message::Shutdown, &[], deadline, "graceful shutdown");
        if result.is_ok() && wait_for_child_until(&mut self.child, deadline) {
            return ShutdownOutcome::Graceful;
        }
        force_terminate_child_before(&mut self.child, deadline);
        ShutdownOutcome::Forced
    }
}


impl Drop for HalideClient {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.shutdown_gracefully();
        }
    }
}

