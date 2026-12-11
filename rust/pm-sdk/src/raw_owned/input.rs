//! Capture exact RAW, developed original, verified session and resident leases.
use super::*;

pub(super) fn build_input(
    session: &mut Session,
    source: FilePin,
    weights: FilePin,
    dcp: Option<(FilePin, i32)>,
    stamp: RawSourceStamp,
) -> Result<Arc<Input>> {
    session.raw_denoise_readiness()?;
    session.configure_ai_runtime()?;
    if session.sync.raw_owned.directory.is_none() {
        let root = session
            .config
            .cache_dir
            .as_deref()
            .context("owned RAW requires an explicit cacheDir for quota-owned F32 spools")?;
        fs::create_dir_all(root)?;
        session.sync.raw_owned.directory = Some(Arc::new(
            tempfile::Builder::new()
                .prefix("sdk-raw-owned-")
                .tempdir_in(root)?,
        ));
    }
    let model_path =
        pm_ai::model_paths::resolve_model_file(session.config.models()?, "rawnind_bayer.onnx");
    let cached = session
        .sync
        .raw_owned
        .loaded_model
        .as_ref()
        .filter(|loaded| loaded.weights == weights && loaded.executor.lock().unwrap_or_else(|p| p.into_inner()).is_some())
        .cloned();
    let gpu_owner_before = if std::env::var_os("PM_RAW_GPU_OWNER_QA").is_some() {
        let engine = session.engine.as_deref().context("owned RAW renderer missing")?;
        Some(serde_json::json!({"source":format!("{:?}", engine.raw_source_stamp()?),
            "renderer":engine.backend_identity(),"cached_session":cached.is_some()}))
    } else { None };
    let loaded_model = if let Some(loaded) = &cached {
        loaded.runtime_file.check()?;
        loaded.executor.clone()
    } else {
        let model_path = model_path.to_str().context("RawNIND path must be UTF-8")?;
        let model = if session.config.backend == Backend::Cpu {
            RawNindDenoise::new_cpu(model_path)?
        } else {
            RawNindDenoise::new(model_path)?
        };
        Arc::new(Mutex::new(Some(model)))
    };
    let (model_identity, runtime, model_key, runtime_file, producer) = {
        let mut guard_model = loaded_model
            .lock()
            .map_err(|_| anyhow!("RawNIND session poisoned"))?;
        let model = guard_model
            .as_mut()
            .context("RawNIND session was unloaded")?;
        let id = model.identity();
        #[cfg(test)]
        tests::identity_observation(id)?;
        eprintln!(
            "[pm-sdk owned RAW] loaded session identity: {}",
            serde_json::to_string(id)?
        );
        ensure!(
            id.accelerator_failures().is_empty(),
            "owned RAW provider fallback is not authorized: {:?}",
            id.accelerator_failures()
        );
        if session.config.backend == Backend::Cpu {
            ensure!(
                !id.acceleration_requested()
                    && id.registered_accelerator().is_none()
                    && id
                        .graph_assignments()
                        .iter()
                        .all(|g| g.provider() == "CPUExecutionProvider"),
                "owned RAW backend=cpu requires the existing session to select CPU explicitly"
            );
        }
        let model_key = ModelIdentity {
            session: id.load_session_id(),
            weights_sha256: guard::parse_digest(id.weights_sha256())?,
        };
        let runtime_file = FilePin::capture(id.runtime_library())?;
        let mut producer = RawRuntimeProducer {
            provider: id
                .registered_accelerator()
                .unwrap_or("CPUExecutionProvider")
                .to_owned(),
            runtime_sha256: id.runtime_library_sha256()?,
            artifact_dependency_sha256: guard::parse_digest(id.artifact_dependency_digest())?,
            gpu_uuid: None,
        };
        runtime_file.check()?;
        let identity = serde_json::to_value(id)?;
        // Explicitly empirical: calibration runs NN three times on this exact session, once.
        let estimate = model.calibrate_runtime_estimate()?;
        ensure!(
            estimate.load_session_id() == model_key.session,
            "owned RAW empirical memory belongs to another session"
        );
        eprintln!(
            "[pm-sdk owned RAW] empirical runtime host={} gpu={} bytes; host baseline/load_peak/combined_peak/arena_floor/growth={:?}; GPU whole-process calibration_baseline/peak/selected_device_arena_floor/growth={:?}; {}",
            estimate.memory().host_bytes,
            estimate.memory().gpu_bytes,
            estimate.host_accounting(),
            estimate.gpu_accounting(),
            estimate.assurance()
        );
        if let Some(before) = &gpu_owner_before {
            eprintln!("[pm-sdk owned RAW GPU owner] {}", serde_json::to_string(&serde_json::json!({
                "pid":std::process::id(),"before_load":before,
                "estimate":estimate,
                "scope":"diagnostic observations only; pool reservations are not NVML allocations; no owner subtraction"
            }))?);
        }
        producer.gpu_uuid = estimate.gpu_uuid().map(str::to_owned);
        let runtime = estimate.memory();
        eprintln!("[pm-sdk owned RAW] actual selected-device allocator observations: {}",
            serde_json::to_string(&model.allocator_observations())?);
        (
            identity,
            runtime,
            model_key,
            runtime_file,
            producer,
        )
    };
    #[cfg(test)]
    if let Some(model) = loaded_model
        .lock()
        .map_err(|_| anyhow!("RawNIND session poisoned"))?
        .as_ref()
    {
        tests::runtime_observation(model)?;
    }
    session.cancel.check()?;
    let decoded = session
        .doc
        .decoded
        .as_ref()
        .context("owned RAW source missing")?;
    let path = session
        .doc
        .path
        .as_deref()
        .context("owned RAW source path missing")?;
    let (raw, crop) =
        pm_engine::decode::acquire_bayer_for_source(path, decoded.width, decoded.height)?;
    let descriptor = MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::U16,
        raw.width,
        raw.height,
        1,
        stamp.content.0,
        stamp.content.1,
    )?;
    let metadata = BayerMetadata {
        cfa_channels: raw.cfa_channels,
        red_offset: raw.rggb_offsets[0],
        black: raw.black,
        channel_black: raw.channel_black,
        black_pattern_width: raw.black_pattern_width,
        black_pattern_height: raw.black_pattern_height,
        black_pattern: raw.black_pattern.clone(),
        white_level: raw.white_level,
        daylight_wb: raw.daylight_wb,
        rgb_cam: raw.rgb_cam,
        orientation: u8::try_from(raw.orientation)?,
        crop,
    };
    metadata.validate(descriptor)?;
    let pins = Inputs {
        source,
        weights: weights.clone(),
        runtime: runtime_file.clone(),
        dcp,
        decoded: Arc::as_ptr(decoded) as usize,
        original: Arc::as_ptr(session.sync.raw_owned.original.as_ref()
            .context("owned RAW pristine source was not captured at source load")?) as usize,
        raw_meta: guard::raw_meta_key(session.doc.raw_color_meta.as_ref()),
    };
    pins.check()?;
    let revision = session.sync.raw_owned.next()?;
    let source_epoch = SourceEpoch {
        source_id: descriptor.source_id,
        source_revision: descriptor.revision,
        source_analysis_revision: revision,
    };
    let epoch = ImageEpoch {
        raw: descriptor,
        metadata,
        model: model_key,
        transaction: AiTransaction {
            model: TensorModel::RawNindBayer,
            request_id: revision,
            source_id: descriptor.source_id,
            source_revision: descriptor.revision,
            source_analysis_revision: source_epoch.source_analysis_revision,
            tensor_revision: revision,
            ai_revision: revision,
            auxiliary_revision: stamp.auxiliary,
            transform: AiTransform {
                identity: revision,
                output_width: raw.width,
                output_height: raw.height,
                source_from_output: [1., 0., 0., 0., 1., 0.],
            },
        },
    };
    let profile = pins
        .dcp
        .as_ref()
        .map(|(pin, amount)| -> Result<_> {
            pin.check()?;
            let profile = prepare_raw_dcp(
                &fs::read(pin.path())?,
                decoded,
                session.doc.raw_color_meta.as_ref(),
                (descriptor.source_id, descriptor.revision),
                crop,
                *amount as f32,
                revision,
            )?;
            pin.check()?;
            Ok(profile)
        })
        .transpose()?;
    let engine = session
        .engine
        .as_deref()
        .context("owned RAW renderer missing")?;
    ensure!(
        engine.raw_source_stamp()? == stamp,
        "owned RAW source changed during acquisition/calibration"
    );
    let plan = plan(epoch.clone(), runtime, &producer, profile.clone())?;
    let loaded = if let Some(loaded) = cached {
        ensure!(
            loaded.identity == model_identity
                && loaded.producer == producer
                && loaded.runtime.host_bytes == runtime.host_bytes
                && loaded.runtime.gpu_bytes == runtime.gpu_bytes,
            "owned RAW cached model/runtime/session identity changed"
        );
        loaded
    } else {
        // The actual single engine pool owns this one reservation across all sources/readers.
        let reservation = engine.reserve_raw_runtime(&plan, &session.sync.raw_owned.budget.host)
            .with_context(|| format!(
                "owned RAW runtime reservation session={} requested_host_bytes={} host_used_bytes={} host_limit_bytes={}",
                model_key.session, runtime.host_bytes,
                session.sync.raw_owned.budget.host.used_bytes(), HOST_LIMIT_BYTES))?;
        Arc::new(LoadedModel {
            executor: loaded_model.clone(),
            weights,
            runtime_file,
            identity: model_identity.clone(),
            runtime,
            producer: producer.clone(),
            reservation,
        })
    };
    let residents = engine.reserve_raw_for_runtime(
        &plan,
        &session.sync.raw_owned.budget.host,
        loaded.reservation.clone(),
    )?;
    let original = session.sync.raw_owned.original.as_ref()
        .context("owned RAW pristine source was not captured at source load")?.clone();
    let reader = session
        .sync
        .raw_owned
        .original_reader(original, (descriptor.source_id, descriptor.revision))?;
    let owners = Arc::new(Owners {
        raw,
        model: loaded_model,
        _session: loaded.clone(),
    });
    let original: SharedSourceReader = Arc::new(Mutex::new(Box::new(RetainedOriginal {
        reader,
        _owners: owners.clone(),
        _residents: residents.clone(),
        _directory: session.sync.raw_owned.directory.as_ref().unwrap().clone(),
    })));
    session.sync.raw_owned.loaded_model = Some(loaded);
    Ok(Arc::new(Input {
        pins,
        epoch,
        original,
        owners,
        residents,
        bridge: HostTensorBridge::new(source_epoch)?,
        model_identity,
        runtime,
        producer,
        profile,
        stamp,
    }))
}
