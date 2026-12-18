use super::*;
use pm_ai::owned_executor::{OwnedModelExecutor, OwnedPreparedAiInput, OwnedTensorBundle};
use std::sync::atomic::{AtomicBool, Ordering};

#[path = "memory_tests.rs"]
mod memory;
#[path = "cancel_reset_tests.rs"]
mod cancel_reset;
#[path = "actual_tests.rs"]
mod actual;
#[path = "fault_tests.rs"]
mod faults;
#[path = "identity_tests.rs"]
mod identities;
#[path = "profile_tests.rs"]
mod profiles;
#[path = "reference_tests.rs"]
mod reference;
#[path = "pristine_tests.rs"]
mod pristine;

static CANCEL_AFTER_NN: AtomicBool = AtomicBool::new(false);
static RESET_AFTER_NN: AtomicBool = AtomicBool::new(false);

fn tempdir() -> Result<tempfile::TempDir> {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/sdk-raw-owned/unit");
    fs::create_dir_all(&root)?;
    Ok(tempfile::tempdir_in(root)?)
}

pub(super) struct Capture<'a> {
    actual: &'a mut RawNindDenoise,
    engine: &'a dyn pm_engine::RenderBackend,
    directory: Option<PathBuf>,
    cancel: crate::CancellationToken,
    accepted_amount: f32,
}
impl<'a> Capture<'a> {
    pub(super) fn new(
        actual: &'a mut RawNindDenoise,
        engine: &'a dyn pm_engine::RenderBackend,
        cancel: crate::CancellationToken,
        accepted_amount: f32,
    ) -> Result<Self> {
        let directory = std::env::var_os("PM_SDK_RAW_QA").map(|p| {
            PathBuf::from(p).join(format!("session-{}", actual.identity().load_session_id()))
        });
        if let Some(path) = &directory {
            fs::create_dir_all(path)?;
        }
        Ok(Self {
            actual,
            engine,
            directory,
            cancel,
            accepted_amount,
        })
    }
}
impl OwnedModelExecutor for Capture<'_> {
    fn model(&self) -> TensorModel {
        self.actual.model()
    }
    fn execute_owned(&mut self, input: OwnedPreparedAiInput) -> Result<OwnedTensorBundle> {
        let tile = input.transaction.transform.identity - 1;
        if let Some(path) = &self.directory {
            let p = AdjustParams {
                ai_denoise_amount: self.accepted_amount * 100.,
                ..Default::default()
            };
            self.engine.render_preview_rgba(64, 64, &p)?;
            fs::write(
                path.join(format!("tile-{tile}.gpu-input")),
                floats(input.bundle.values()),
            )?;
        }
        let output = self.actual.execute_owned(input)?;
        if let Some(path) = &self.directory {
            fs::write(
                path.join(format!("tile-{tile}.prediction")),
                floats(output.values()),
            )?;
        }
        if CANCEL_AFTER_NN.swap(false, Ordering::AcqRel) {
            self.cancel.cancel();
            if RESET_AFTER_NN.swap(false, Ordering::AcqRel) { self.cancel.reset(); }
        }
        Ok(output)
    }
}
pub(super) fn identity_observation(identity: &pm_ai::denoise::RawNindIdentity) -> Result<()> {
    if let Some(root) = std::env::var_os("PM_SDK_RAW_QA") {
        let root = PathBuf::from(root);
        fs::create_dir_all(&root)?;
        fs::write(
            root.join(format!("session-{}-maps.txt", identity.load_session_id())),
            fs::read("/proc/self/maps")?,
        )?;
        fs::write(
            root.join(format!(
                "session-{}-identity.json",
                identity.load_session_id()
            )),
            serde_json::to_vec_pretty(identity)?,
        )?;
    }
    Ok(())
}
pub(super) fn runtime_observation(model: &RawNindDenoise) -> Result<()> {
    if let Some(root) = std::env::var_os("PM_SDK_RAW_QA") {
        let root = PathBuf::from(root);
        fs::write(
            root.join(format!(
                "session-{}-runtime.json",
                model.identity().load_session_id()
            )),
            serde_json::to_vec_pretty(&serde_json::json!({"estimate":model.runtime_estimate(),
                "runtime_library_sha256":model.identity().runtime_library_sha256()?,
                "execution_stats":model.execution_stats(),"hard_cap_error":model.owned_runtime_memory().err().map(|e|e.to_string())}))?,
        )?;
    }
    Ok(())
}
fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn loaded_digest_rejects_invalid_or_truncated_identity() {
    assert_eq!(guard::parse_digest(&"aF".repeat(32)).unwrap(), [0xaf; 32]);
    for invalid in ["0".repeat(63), "g0".repeat(32), "界".repeat(64)] {
        assert!(guard::parse_digest(&invalid).is_err());
    }
}

#[test]
fn file_pin_rejects_replacement_even_with_the_same_size_and_original_name() -> Result<()> {
    let root = tempdir()?;
    let path = root.path().join("source.raw");
    fs::write(&path, b"original")?;
    let pin = FilePin::capture(&path)?;
    let old = root.path().join("old.raw");
    fs::rename(&path, &old)?;
    fs::write(&path, b"replaced")?;
    assert!(pin.check().is_err());
    fs::remove_file(&path)?;
    fs::rename(&old, &path)?;
    // Rename changes ctime; a temporary replacement must not revive this guard.
    assert!(pin.check().is_err());
    Ok(())
}

#[test]
fn photo_reset_and_close_keep_the_same_host_and_disk_accounts() -> Result<()> {
    let mut state = State::default();
    let host = state.budget.host.reserve(17)?;
    let directory = tempdir()?;
    let disk = state
        .budget
        .disk
        .reserve_spool(&directory.path().join("reserved"), 31)?;
    state.reset_for_photo();
    assert_eq!(state.budget.host.used_bytes(), 17);
    assert_eq!(state.budget.disk.used_bytes(), 31);
    state.close();
    assert_eq!(state.budget.host.used_bytes(), 17);
    assert_eq!(state.budget.disk.used_bytes(), 31);
    drop(host);
    drop(disk);
    assert_eq!(state.budget.host.used_bytes(), 0);
    assert_eq!(state.budget.disk.used_bytes(), 0);
    let source = Arc::new(DecodedImage {
        width: 2,
        height: 1,
        pixels_f16: vec![0; 16],
        encoding: pm_render_contract::SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "shared-original".into(),
        exif: Default::default(),
        optical: None,
    });
    let first = state.original_reader(source.clone(), (71, 1))?;
    let second = state.original_reader(source.clone(), (71, 2))?;
    assert_eq!(
        state.budget.host.used_bytes(),
        16,
        "same Arc was charged twice"
    );
    assert_eq!(second.lock().unwrap().descriptor().identity, (71, 2));
    let mut output = [0; 16];
    second.lock().unwrap().read_window(
        SourceWindow {
            origin: [1, 0],
            extent: pm_render_contract::RenderExtent {
                width: 1,
                height: 1,
            },
        },
        &mut output,
    )?;
    assert_eq!(output, [0; 16]);
    assert!(state.original_reader(source, (0, 0)).is_err());
    state.close();
    drop(first);
    assert_eq!(
        state.budget.host.used_bytes(),
        16,
        "last retained view lost its lease"
    );
    drop(second);
    assert_eq!(state.budget.host.used_bytes(), 0);
    Ok(())
}

#[test]
fn complete_parent_guard_rejects_each_transaction_and_raw_model_field() -> Result<()> {
    let root = tempdir()?;
    let path = root.path().join("source.dng");
    fs::write(&path, b"source")?;
    let source = FilePin::capture(&path)?;
    let path = fs::canonicalize(path)?;
    let mut session = Session::new(Default::default())?;
    let decoded = Arc::new(DecodedImage {
        width: 4,
        height: 4,
        pixels_f16: vec![0; 128],
        encoding: pm_render_contract::SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "guard".into(),
        exif: Default::default(),
        optical: None,
    });
    session.doc.path = Some(path);
    session.doc.source_stamp = Some(source.stamp());
    session.doc.decoded = Some(decoded.clone());
    session.sync.raw_owned.source_loaded(decoded.clone());
    let raw = MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U16, 4, 4, 1, 1, 2)?;
    let epoch = ImageEpoch {
        raw,
        metadata: BayerMetadata {
            cfa_channels: [[0, 1], [3, 2]],
            red_offset: [0, 0],
            black: 0,
            channel_black: [0; 4],
            black_pattern_width: 0,
            black_pattern_height: 0,
            black_pattern: vec![],
            white_level: 4095,
            daylight_wb: [1.; 4],
            rgb_cam: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            orientation: 0,
            crop: [0, 0, 4, 4],
        },
        model: ModelIdentity {
            session: 7,
            weights_sha256: [0x11; 32],
        },
        transaction: AiTransaction {
            model: TensorModel::RawNindBayer,
            request_id: 1,
            source_id: 1,
            source_revision: 2,
            source_analysis_revision: 3,
            tensor_revision: 4,
            ai_revision: 5,
            auxiliary_revision: 6,
            transform: AiTransform {
                identity: 1,
                output_width: 4,
                output_height: 4,
                source_from_output: [1., 0., 0., 0., 1., 0.],
            },
        },
    };
    let pins = Inputs {
        source: source.clone(),
        weights: source.clone(),
        runtime: source,
        dcp: None,
        decoded: Arc::as_ptr(&decoded) as usize,
        original: Arc::as_ptr(&decoded) as usize,
        raw_meta: guard::raw_meta_key(None),
    };
    let identity = serde_json::json!({"load_session_id":7,"weights_sha256":"11".repeat(32)});
    let check = Guard {
        operation: session.cancel.operation_stamp(),
        session: &session,
        inputs: &pins,
        epoch: &epoch,
        model_identity: &identity,
        analysis: None,
    };
    check.check(&epoch)?;
    for field in 0..13 {
        let mut stale = epoch.clone();
        match field {
            0 => stale.transaction.request_id += 1,
            1 => stale.transaction.source_id += 1,
            2 => stale.transaction.source_revision += 1,
            3 => stale.transaction.source_analysis_revision += 1,
            4 => stale.transaction.tensor_revision += 1,
            5 => stale.transaction.ai_revision += 1,
            6 => stale.transaction.auxiliary_revision += 1,
            7 => stale.transaction.transform.identity += 1,
            8 => stale.raw.revision += 1,
            9 => stale.metadata.crop[0] += 1,
            10 => stale.metadata.rgb_cam[0][0] = 0.5,
            11 => stale.model.session += 1,
            12 => stale.model.weights_sha256[0] ^= 1,
            _ => unreachable!(),
        }
        assert!(
            check.check(&stale).is_err(),
            "stale field {field} was accepted"
        );
    }
    session.cancel.cancel();
    session.cancel.reset();
    assert!(check.check(&epoch).unwrap_err().is::<crate::SdkCancellation>());
    Ok(())
}

#[test]
fn zero_without_accepted_raw_needs_no_document_model_or_storage() -> Result<()> {
    let mut session = Session::new(Default::default())?;
    ensure(&mut session, &Default::default())?;
    assert!(session.sync.raw_owned.input.is_none());
    assert!(session.sync.raw_owned.loaded_model.is_none());
    for amount in [-1., 101., f32::NAN, f32::INFINITY] {
        let p = AdjustParams {
            ai_denoise_amount: amount,
            ..Default::default()
        };
        assert!(ensure(&mut session, &p).is_err());
    }
    Ok(())
}
