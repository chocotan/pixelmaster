use pm_halide_worker::service;
#[cfg(feature = "halide-aot")]
use pm_render_contract::{
    build_inpaint_bundle, AiArtifactKind, AiArtifactPayloadDescriptor, AiTransaction, AiTransform,
    InpaintBundlePatch, ReadOnlyTensorBundle, RenderParameterBlock, SealedTensorBundle,
    SourceRgbStatistics, SourceRgbStatisticsRegion, TensorBundleDescriptor, TensorDirection,
    TensorModel, TensorSlotDescriptor, TENSOR_ALIGNMENT,
};
use pm_render_contract::{
    ElementType, ErrorCode, MappingDescriptor, MappingRole, Message, ProtocolSocket,
    ReadOnlyMapping, RenderExtent, RenderPurpose, RenderRegion, RevisionSnapshot, SealedMemfd,
    SidecarKind, SidecarRevisions, SourceEncoding, SourceMetadata, WireWorkerState,
    AOT_PIPELINE_REVISION, RENDER_SCHEMA_REVISION,
};
use std::thread;
use std::time::Duration;

#[cfg(feature = "halide-aot")]
use std::time::Instant;

#[cfg(feature = "halide-aot")]
fn test_temp_root() -> std::path::PathBuf {
    let root = std::env::var_os("PM_BUILD_TMP")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&root).expect("create worker-test temp root");
    root
}

#[cfg(feature = "halide-aot")]
fn publish_test_wrapper(path: &std::path::Path, body: &str) {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    let temporary = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::File::create(&temporary).unwrap();
    file.write_all(body.as_bytes()).unwrap();
    file.sync_all().unwrap();
    drop(file);
    let mut permissions = std::fs::metadata(&temporary).unwrap().permissions();
    permissions.set_mode(0o700);
    std::fs::set_permissions(&temporary, permissions).unwrap();
    std::fs::rename(&temporary, path).unwrap();
    std::thread::sleep(Duration::from_millis(5));
}


fn load_source(descriptor: MappingDescriptor) -> Message {
    Message::LoadSource {
        descriptor,
        encoding: SourceEncoding::LinearSrgb,
        metadata: SourceMetadata::default(),
        source_analysis_revision: 1,
    }
}

fn snapshot(source_id: u64, source_revision: u64) -> RevisionSnapshot {
    RevisionSnapshot {
        source_id,
        source_revision,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 1,
        generation: 1,
    }
}


#[cfg(feature = "halide-aot")]
fn f16_source(
    name: &str,
    source_id: u64,
    source_revision: u64,
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
) -> SealedMemfd {
    assert_eq!(pixels.len(), (width * height) as usize);
    let descriptor = MappingDescriptor::tight(
        MappingRole::Source,
        ElementType::F16,
        width,
        height,
        4,
        source_id,
        source_revision,
    )
    .unwrap();
    let mut bytes = Vec::with_capacity(descriptor.byte_len_usize().unwrap());
    for pixel in pixels {
        for value in pixel {
            bytes.extend_from_slice(&half::f16::from_f32(*value).to_bits().to_le_bytes());
        }
    }
    SealedMemfd::create(name, descriptor, &bytes).unwrap()
}

#[cfg(feature = "halide-aot")]
fn assert_rgb_close(actual: SourceRgbStatistics, expected: [f32; 3], samples: u32) {
    assert_eq!(actual.samples, samples);
    for (actual, expected) in actual.rgb.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-4,
            "RGB statistic differs: actual={actual} expected={expected}"
        );
    }
}


#[cfg(feature = "halide-aot")]
fn ai_transaction(
    model: TensorModel,
    request_id: u64,
    tensor_revision: u64,
    ai_revision: u64,
) -> AiTransaction {
    AiTransaction {
        model,
        request_id,
        source_id: 500,
        source_revision: 2,
        source_analysis_revision: 1,
        tensor_revision,
        ai_revision,
        auxiliary_revision: 77,
        transform: AiTransform {
            identity: request_id + 100,
            output_width: 2,
            output_height: 1,
            source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
    }
}

#[cfg(feature = "halide-aot")]
fn load_ai_source(client: &ProtocolSocket, request_id: u64) {
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 500, 2).unwrap();
    let mut bytes = Vec::new();
    for bits in [0x3c00u16, 0, 0, 0x3c00, 0, 0, 0x3c00, 0x3c00] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let source = SealedMemfd::create("pm-ai-source", descriptor, &bytes).unwrap();
    client
        .send(request_id, &load_source(descriptor), &[source.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let mask_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 1, 500, 77).unwrap();
    let mask = SealedMemfd::create("pm-ai-mask", mask_descriptor, &[255, 0]).unwrap();
    client
        .send(
            request_id + 1,
            &Message::LoadSidecar {
                kind: SidecarKind::AiMask,
                source_revision: 2,
                descriptor: mask_descriptor,
            },
            &[mask.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));
}

#[cfg(feature = "halide-aot")]
fn output_bundle(
    transaction: &AiTransaction,
    shape: Vec<u32>,
    values: &[f32],
) -> SealedTensorBundle {
    output_bundle_slots(transaction, &[(shape, values)])
}

#[cfg(feature = "halide-aot")]
fn output_bundle_slots(
    transaction: &AiTransaction,
    outputs: &[(Vec<u32>, &[f32])],
) -> SealedTensorBundle {
    let mut payload = Vec::new();
    let mut slots = Vec::new();
    for (slot, (shape, values)) in outputs.iter().enumerate() {
        let offset = (payload.len() as u64).div_ceil(TENSOR_ALIGNMENT) * TENSOR_ALIGNMENT;
        payload.resize(offset as usize, 0);
        for value in *values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        slots.push(TensorSlotDescriptor {
            model: transaction.model,
            direction: TensorDirection::Output,
            request_id: transaction.request_id,
            slot: slot as u16,
            element_type: ElementType::F32,
            rank: shape.len() as u8,
            shape: shape.clone(),
            offset,
            length: (values.len() * 4) as u64,
            source_id: transaction.source_id,
            source_revision: transaction.source_revision,
            revision: transaction.tensor_revision,
        });
    }
    let descriptor = TensorBundleDescriptor {
        byte_len: payload.len() as u64,
        source_id: transaction.source_id,
        source_revision: transaction.source_revision,
        revision: transaction.tensor_revision,
        slots,
    };
    SealedTensorBundle::create("pm-ai-output", descriptor, &payload).unwrap()
}

#[cfg(feature = "halide-aot")]
fn prepare(client: &ProtocolSocket, transaction: &AiTransaction) -> ReadOnlyTensorBundle {
    client
        .send(
            transaction.request_id,
            &Message::PrepareAiInput {
                transaction: transaction.clone(),
            },
            &[],
        )
        .unwrap();
    let mut packet = client.recv().unwrap();
    let descriptor = match packet.message {
        Message::AiInputPrepared {
            transaction: ref returned,
            ref descriptor,
        } if returned == transaction => descriptor.clone(),
        ref other => panic!("expected prepared AI input, got {other:?}"),
    };
    ReadOnlyTensorBundle::from_received(packet.fds.remove(0), descriptor).unwrap()
}

#[cfg(feature = "halide-aot")]
fn as_f32(bytes: &[u8]) -> &[f32] {
    assert!((bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()));
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) }
}


#[cfg(feature = "halide-aot")]
struct FakeParserExecutor;

#[cfg(feature = "halide-aot")]
impl pm_ai::tensor_boundary::PreparedModelExecutor for FakeParserExecutor {
    fn model(&self) -> TensorModel {
        TensorModel::FaceParser
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> anyhow::Result<SealedTensorBundle> {
        let transaction = prepared.transaction;
        let bundle = pm_ai::tensor_boundary::ModelTensorBundle::from_mapping(prepared.bundle);
        let input = bundle.nchw_f32(
            TensorModel::FaceParser,
            TensorDirection::Input,
            transaction.request_id,
            0,
        )?;
        anyhow::ensure!(input.shape() == [1, 3, 512, 512]);
        let pixels = 512usize * 512;
        let mut logits = vec![0.0f32; pixels * 2];
        logits[pixels..].fill(1.0);
        pm_ai::tensor_boundary::seal_f32_outputs(
            "pm-ai-end-to-end-fake",
            transaction.source_id,
            transaction.source_revision,
            transaction.tensor_revision,
            &[pm_ai::tensor_boundary::F32TensorOutput {
                model: TensorModel::FaceParser,
                request_id: transaction.request_id,
                slot: 0,
                shape: &[1, 2, 512, 512],
                values: &logits,
            }],
        )
    }
}

#[cfg(feature = "halide-aot")]
struct FailingParserExecutor;

#[cfg(feature = "halide-aot")]
impl pm_ai::tensor_boundary::PreparedModelExecutor for FailingParserExecutor {
    fn model(&self) -> TensorModel {
        TensorModel::FaceParser
    }

    fn execute_prepared(
        &mut self,
        _prepared: pm_engine::PreparedAiInput,
    ) -> anyhow::Result<SealedTensorBundle> {
        anyhow::bail!("intentional prepared executor failure")
    }
}


mod ai_transactions;
mod recovery;
mod rgb_and_tiles;
mod sidecar_and_adjusted;
mod source_and_cache;
