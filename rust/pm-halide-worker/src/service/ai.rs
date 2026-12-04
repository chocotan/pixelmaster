use super::*;

#[cfg(feature = "halide-aot")]
pub(super) fn auxiliary_mask(
    state: &ServiceState,
    transaction: &AiTransaction,
) -> Result<Option<Vec<u8>>, MappingReceiveError> {
    if transaction.model != TensorModel::Lama {
        return Ok(None);
    }
    let mapping = state.sidecars.get(&SidecarKind::AiMask).ok_or_else(|| {
        MappingReceiveError::stale_revision("LaMa transaction requires a loaded AI mask auxiliary")
    })?;
    let descriptor = mapping.descriptor();
    if descriptor.source_id != transaction.source_id
        || descriptor.revision != transaction.auxiliary_revision
    {
        return Err(MappingReceiveError::stale_revision(
            "LaMa auxiliary mask source or revision does not match its transaction",
        ));
    }
    if descriptor.element_type != ElementType::U8
        || descriptor.channels != 1
        || descriptor.width != transaction.transform.output_width
        || descriptor.height != transaction.transform.output_height
    {
        return Err(MappingReceiveError::bad_descriptor(
            "LaMa auxiliary mask type or extent does not match its transaction",
        ));
    }
    Ok(Some(mapping.as_slice().to_vec()))
}

#[cfg(feature = "halide-aot")]
pub(super) fn seal_prepared_input(
    transaction: &AiTransaction,
    values: &[f32],
) -> ProtocolResult<SealedTensorBundle> {
    let (width, height) = transaction.model.input_extent();
    let channels=if transaction.model==TensorModel::RawNindBayer {4} else {3};
    let image_values = usize::try_from(u64::from(width) * u64::from(height) * channels)
        .map_err(|_| ProtocolError::InvalidMapping("AI input extent does not fit usize".into()))?;
    let expected = image_values
        + if transaction.model == TensorModel::Lama {
            usize::try_from(u64::from(width) * u64::from(height)).map_err(|_| {
                ProtocolError::InvalidMapping("LaMa mask extent does not fit usize".into())
            })?
        } else {
            0
        };
    if values.len() != expected {
        return Err(ProtocolError::InvalidMapping(
            "prepared AI input does not match the model shape".into(),
        ));
    }
    let mut slots = vec![TensorSlotDescriptor {
        model: transaction.model,
        direction: TensorDirection::Input,
        request_id: transaction.request_id,
        slot: 0,
        element_type: ElementType::F32,
        rank: 4,
        shape: vec![1, channels as u32, height, width],
        offset: 0,
        length: u64::try_from(image_values * 4)
            .map_err(|_| ProtocolError::InvalidMapping("AI input byte length overflow".into()))?,
        source_id: transaction.source_id,
        source_revision: transaction.source_revision,
        revision: transaction.tensor_revision,
    }];
    if transaction.model == TensorModel::Lama {
        let offset = align_up(slots[0].length, TENSOR_ALIGNMENT)?;
        slots.push(TensorSlotDescriptor {
            model: transaction.model,
            direction: TensorDirection::Input,
            request_id: transaction.request_id,
            slot: 1,
            element_type: ElementType::F32,
            rank: 4,
            shape: vec![1, 1, height, width],
            offset,
            length: u64::try_from((values.len() - image_values) * 4).map_err(|_| {
                ProtocolError::InvalidMapping("LaMa mask byte length overflow".into())
            })?,
            source_id: transaction.source_id,
            source_revision: transaction.source_revision,
            revision: transaction.tensor_revision,
        });
    }
    let payload = f32_bytes(values).to_vec();
    let descriptor = TensorBundleDescriptor {
        byte_len: u64::try_from(payload.len())
            .map_err(|_| ProtocolError::InvalidMapping("AI bundle length overflow".into()))?,
        source_id: transaction.source_id,
        source_revision: transaction.source_revision,
        revision: transaction.tensor_revision,
        slots,
    };
    transaction.validate_bundle(&descriptor, TensorDirection::Input)?;
    SealedTensorBundle::create("pm-u3-ai-input", descriptor, &payload)
}

pub(super) fn receive_unique_tensor(
    state: &mut ServiceState,
    fd: SharedHandle,
    descriptor: TensorBundleDescriptor,
) -> Result<ReadOnlyTensorBundle, MappingReceiveError> {
    let identity =
        mapping_identity(as_shared_handle(&fd)).map_err(MappingReceiveError::protocol)?;
    let mapping = ReadOnlyTensorBundle::from_received(fd, descriptor)
        .map_err(MappingReceiveError::protocol)?;
    state.remember_mapping(identity)?;
    Ok(mapping)
}

#[cfg(feature = "halide-aot")]
pub(super) enum BuiltAiArtifact {
    Mapping {
        sealed: SealedMemfd,
        descriptor: AiArtifactDescriptor,
    },
    Tensor {
        sealed: SealedTensorBundle,
        descriptor: AiArtifactDescriptor,
    },
}

#[cfg(feature = "halide-aot")]
impl BuiltAiArtifact {
    pub(super) fn descriptor(&self) -> &AiArtifactDescriptor {
        match self {
            Self::Mapping { descriptor, .. } | Self::Tensor { descriptor, .. } => descriptor,
        }
    }

    pub(super) fn as_fd(&self) -> SharedHandleRef<'_> {
        match self {
            Self::Mapping { sealed, .. } => sealed.as_fd(),
            Self::Tensor { sealed, .. } => sealed.as_fd(),
        }
    }
}

#[cfg(feature = "halide-aot")]
pub(super) fn postprocess_ai_artifact(
    state: &mut ServiceState,
    transaction: &AiTransaction,
    output: &ReadOnlyTensorBundle,
    auxiliary: Option<&[u8]>,
) -> AnyResult<BuiltAiArtifact> {
    transaction.validate_bundle(output.descriptor(), TensorDirection::Output)?;
    let slots = &output.descriptor().slots;
    match transaction.model {
        TensorModel::FaceParser | TensorModel::BodyParser => {
            anyhow::ensure!(
                slots.len() == 1,
                "parser output must contain exactly one logits tensor"
            );
            let slot = &slots[0];
            anyhow::ensure!(
                slot.rank == 4 && slot.shape.len() == 4 && slot.shape[0] == 1,
                "parser output must be rank-4 NCHW"
            );
            let classes = slot.shape[1];
            let height = slot.shape[2];
            let width = slot.shape[3];
            anyhow::ensure!(
                (2..=256).contains(&classes),
                "parser class count is outside bounds"
            );
            let logits = tensor_slot_f32(output, slot)?;
            let rgba = state.cache.render_ai_source(width, height)?;
            let output_width = if transaction.model == TensorModel::BodyParser {
                transaction.transform.output_width
            } else {
                width
            };
            let output_height = if transaction.model == TensorModel::BodyParser {
                transaction.transform.output_height
            } else {
                height
            };
            let payload = runtime::postprocess_parser(
                logits,
                width,
                height,
                classes,
                transaction.model,
                &rgba,
                output_width,
                output_height,
            )?;
            let channels = if transaction.model == TensorModel::FaceParser {
                4
            } else {
                1
            };
            let mapping = MappingDescriptor::tight(
                MappingRole::Sidecar,
                ElementType::U8,
                output_width,
                output_height,
                channels,
                transaction.source_id,
                transaction.ai_revision,
            )?;
            let descriptor = AiArtifactDescriptor {
                kind: AiArtifactKind::for_model(transaction.model),
                transaction: transaction.clone(),
                payload: AiArtifactPayloadDescriptor::Mapping { mapping },
            };
            descriptor.validate()?;
            let sealed = SealedMemfd::create("pm-u3-ai-artifact", mapping, &payload)?;
            Ok(BuiltAiArtifact::Mapping { sealed, descriptor })
        }
        TensorModel::Lama => {
            anyhow::ensure!(
                slots.len() == 1,
                "LaMa output must contain one prediction tensor"
            );
            let slot = &slots[0];
            anyhow::ensure!(
                slot.rank == 4 && slot.shape == vec![1, 3, 512, 512],
                "LaMa output must be [1,3,512,512]"
            );
            let prediction = tensor_slot_f32(output, slot)?;
            let width = transaction.transform.output_width;
            let height = transaction.transform.output_height;
            let original = state
                .cache
                .render_repaired_ai_region(width, height, &transaction.transform)?;
            let mask = auxiliary.context("validated LaMa mask is missing")?;
            let payload =
                runtime::postprocess_lama(prediction, 512, 512, &original, width, height, mask)?;
            let mapping = MappingDescriptor::tight(
                MappingRole::Sidecar,
                ElementType::U8,
                width,
                height,
                4,
                transaction.source_id,
                transaction.ai_revision,
            )?;
            let descriptor = AiArtifactDescriptor {
                kind: AiArtifactKind::for_model(transaction.model),
                transaction: transaction.clone(),
                payload: AiArtifactPayloadDescriptor::Mapping { mapping },
            };
            descriptor.validate()?;
            let sealed = SealedMemfd::create("pm-u3-ai-artifact", mapping, &payload)?;
            Ok(BuiltAiArtifact::Mapping { sealed, descriptor })
        }
        TensorModel::RawNindBayer => {
            anyhow::ensure!(slots.len()==1 && slots[0].shape==[1,3,1024,1024],"RawNIND output must be camera RGB [1,3,1024,1024]");
            let prediction=tensor_slot_f32(output,&slots[0])?;
            let values=state.cache.finish_bayer(transaction,prediction)?;
            let bundle=output.descriptor().clone();
            let descriptor=AiArtifactDescriptor {kind:AiArtifactKind::DenoiseCameraRgb,transaction:transaction.clone(),payload:AiArtifactPayloadDescriptor::Tensor {bundle:bundle.clone()}};
            descriptor.validate()?;
            let sealed=SealedTensorBundle::create("pm-denoise-camera-rgb",bundle,f32_bytes(&values))?;
            Ok(BuiltAiArtifact::Tensor {sealed,descriptor})
        }
        TensorModel::Scrfd | TensorModel::Landmark | TensorModel::Pose => {
            let byte_len = output.descriptor().byte_len_usize()?;
            anyhow::ensure!(
                byte_len <= 100_000_000,
                "raw AI artifact exceeds its mapping envelope"
            );
            let mut payload = vec![0u8; byte_len];
            for slot in slots {
                let input = tensor_slot_f32(output, slot)?;
                let finite = runtime::finite_ai_output(input)?;
                let start = usize::try_from(slot.offset)?;
                let end = start + usize::try_from(slot.length)?;
                payload[start..end].copy_from_slice(f32_bytes(&finite));
            }
            let bundle = output.descriptor().clone();
            let descriptor = AiArtifactDescriptor {
                kind: AiArtifactKind::for_model(transaction.model),
                transaction: transaction.clone(),
                payload: AiArtifactPayloadDescriptor::Tensor {
                    bundle: bundle.clone(),
                },
            };
            descriptor.validate()?;
            let sealed = SealedTensorBundle::create("pm-u3-ai-tensor-artifact", bundle, &payload)?;
            Ok(BuiltAiArtifact::Tensor { sealed, descriptor })
        }
    }
}

#[cfg(feature = "halide-aot")]
pub(super) fn tensor_slot_f32<'a>(
    bundle: &'a ReadOnlyTensorBundle,
    slot: &TensorSlotDescriptor,
) -> AnyResult<&'a [f32]> {
    anyhow::ensure!(
        slot.element_type == ElementType::F32,
        "AI output slot is not f32"
    );
    let start = usize::try_from(slot.offset)?;
    let end = start
        .checked_add(usize::try_from(slot.length)?)
        .context("tensor slot overflow")?;
    let bytes = bundle
        .as_slice()
        .get(start..end)
        .context("tensor slot exceeds bundle")?;
    anyhow::ensure!(
        (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()),
        "AI output slot is not naturally aligned"
    );
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) })
}

#[cfg(feature = "halide-aot")]
pub(super) fn f32_bytes(values: &[f32]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

#[cfg(feature = "halide-aot")]
pub(super) fn align_up(value: u64, alignment: u64) -> ProtocolResult<u64> {
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
        .ok_or_else(|| ProtocolError::InvalidMapping("tensor alignment overflow".into()))
}

pub(super) fn send_ack(socket: &ProtocolSocket, request_id: u64) -> ProtocolResult<()> {
    socket.send(
        request_id,
        &Message::Ack {
            acked_request_id: request_id,
        },
        &[],
    )
}

pub(super) fn send_error(
    socket: &ProtocolSocket,
    request_id: u64,
    code: ErrorCode,
    detail: &str,
) -> ProtocolResult<()> {
    let detail = detail.chars().take(4096).collect();
    socket.send(
        request_id,
        &Message::Error {
            code,
            retryable: matches!(
                code,
                ErrorCode::Deadline | ErrorCode::RendererUnavailable | ErrorCode::MappingCapacity
            ),
            detail,
        },
        &[],
    )
}

pub(super) fn receive_unique_mapping(
    state: &mut ServiceState,
    fd: SharedHandle,
    descriptor: MappingDescriptor,
) -> Result<ReadOnlyMapping, MappingReceiveError> {
    let identity =
        mapping_identity(as_shared_handle(&fd)).map_err(MappingReceiveError::protocol)?;
    let mapping =
        ReadOnlyMapping::from_received(fd, descriptor).map_err(MappingReceiveError::protocol)?;
    state.remember_mapping(identity)?;
    Ok(mapping)
}

pub(super) fn take_one_fd(fds: &mut Vec<SharedHandle>) -> ProtocolResult<SharedHandle> {
    fds.pop().ok_or(ProtocolError::DescriptorCount {
        expected: 1,
        actual: 0,
    })
}

