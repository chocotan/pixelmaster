//! Public WGPU file export; preparation and SDK SDR composition keep their existing owners.
use super::*;
use crate::runtime::work_admission::{self, Permit, Priority};
use pm_engine::backend::export_file::{self as native, ExportFileGuard, ExportFileRequest, ExportSdrTiles};
use std::cell::RefCell;
#[path = "bounded_export/manual.rs"]
pub(crate) mod manual;
#[path = "bounded_export/sampling.rs"]
pub(crate) mod sampling;

fn retry_backend(error: &anyhow::Error) -> Option<&pm_engine::backend::snapshot::BackendRevisionSnapshot> {
    if error.is::<SdkCancellation>() { return None; }
    error.downcast_ref::<native::ExportRetryWitness>().map(|work| &work.backend)
}

fn is_vram_or_resource_error(error: &anyhow::Error) -> bool {
    if error.is::<SdkCancellation>() {
        return false;
    }
    if error.downcast_ref::<pm_render_contract::gpu_budget::LowVramExhaustion>().is_some() {
        return true;
    }
    error.chain().any(|cause| {
        let text = cause.to_string();
        pm_render_contract::gpu_budget::is_vram_budget_error_message(&text)
            || pm_ai::session::is_cuda_oom_message(&text)
    })
}

fn low_vram_exhaustion_error(
    gpu: &runtime::GlobalGpuBudgetCoordinator,
    tile_edge: u32,
    eviction_attempted: bool,
    err: anyhow::Error,
) -> anyhow::Error {
    use pm_render_contract::gpu_budget::{
        GpuBudgetCoordinator, LowVramExhaustion, EXPORT_MIN_PHYSICAL_FREE_FLOOR_BYTES,
    };
    let snap = gpu.snapshot();
    let device_name = gpu.device_key().adapter_name.clone();
    let exhaustion = LowVramExhaustion {
        device_name: if device_name.is_empty() {
            "GPU".into()
        } else {
            device_name
        },
        tier_name: snap.tier_name,
        physical_free_bytes: snap.physical_free_bytes,
        pending_bytes: snap.pending_physical_bytes,
        requested_bytes: 0,
        min_floor_bytes: EXPORT_MIN_PHYSICAL_FREE_FLOOR_BYTES,
        tile_edge,
        eviction_attempted,
        underlying: format!("{err:#}"),
    };
    anyhow::Error::new(exhaustion)
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
struct FilePin {
    path: PathBuf,
    stamp: (u64, std::time::SystemTime),
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}
impl FilePin {
    fn capture(path: &Path) -> Result<Self> {
        let path = path.canonicalize()?;
        let meta = fs::metadata(&path)?;
        anyhow::ensure!(meta.is_file(), "export input is not a regular file: {}", path.display());
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self { path, stamp: (meta.len(), meta.modified()?),
            #[cfg(unix)] identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()) })
    }
    fn check(&self) -> Result<()> {
        anyhow::ensure!(Self::capture(&self.path)? == *self, "export input changed: {}", self.path.display());
        Ok(())
    }
}
struct Current<'a, 's> {
    session: &'a RefCell<&'s mut Session>,
    witness: RevisionWitness,
    operation: OperationStamp,
    files: Vec<FilePin>,
    unlocked: bool,
    last_checked: std::cell::Cell<Option<Instant>>,
}
impl Current<'_, '_> {
    fn inputs(&self, sdk: &Session) -> Result<()> {
        if self.last_checked.get().is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(200)) {
            return sdk.sync.raw_owned.check_export_inputs();
        }
        self.inputs_unconditional(sdk)
    }
    fn inputs_unconditional(&self, sdk: &Session) -> Result<()> {
        for file in &self.files { file.check()?; }
        sdk.sync.raw_owned.check_export_inputs()?;
        self.last_checked.set(Some(Instant::now()));
        Ok(())
    }
}
impl ExportFileGuard for Current<'_, '_> {
    fn check(&self) -> Result<()> {
        let sdk = self.session.borrow();
        sdk.cancel.check_stamp(&self.operation)?;
        self.inputs(&sdk)?;
        if self.unlocked { sdk.verify_revision_witness(&self.witness) }
        else { sdk.verify_sdk_revision_witness(&self.witness) }
    }
    fn commit(&self, publish: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        self.inputs_unconditional(&self.session.borrow())?;
        self.check()?;
        let sdk = self.session.borrow();
        sdk.verify_export_inputs(self.witness.export_uses_analysis)?;
        sdk.cancel.with_current_operation_commit(&self.operation, || {
            // Only SDK owners and immutable file stamps here; no cancellation/backend reentry.
            self.inputs_unconditional(&sdk)?;
            sdk.verify_sdk_revision_witness(&self.witness)?;
            publish()
        })
    }
}
// The native guard doesn't expose ExportPoint or coordinates. Charge the attempt's tile
// bound, coalescing dense gather/submit/encode checks into short dispatch slices.
struct NativeSlices<'a, 's> {
    current: &'a Current<'a, 's>,
    gpu: &'a runtime::GlobalGpuBudgetCoordinator,
    block: [u32; 4],
    slice: RefCell<Option<(Instant, Permit)>>,
}
impl ExportFileGuard for NativeSlices<'_, '_> {
    fn check(&self) -> Result<()> {
        if self.slice.borrow().as_ref().is_some_and(|(start, _)| start.elapsed() < std::time::Duration::from_millis(4)) {
            return self.current.check();
        }
        drop(self.slice.take());
        // BackendState and Inner can already be locked. Never query the engine here.
        let sdk = self.current.session.borrow();
        let work = work_admission::raster(self.gpu, "native_export_slice", self.block, Priority::Export,
            || sdk.cancel.check_stamp(&self.current.operation))?;
        self.current.check()?;
        self.slice.replace(work.map(|permit| (Instant::now(), permit)));
        Ok(())
    }
    fn commit(&self, publish: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        drop(self.slice.take());
        self.current.commit(publish)
    }
}

struct SdrTiles<'a, 's> {
    current: &'a Current<'a, 's>,
    recipe: &'a Recipe,
    private_cache: bool,
}
impl SdrTiles<'_, '_> {
    fn end_private_file_cache(&mut self) -> Result<()> {
        if !std::mem::replace(&mut self.private_cache, false) { return Ok(()); }
        let mut sdk = self.current.session.borrow_mut();
        let restored = sdk.engine.as_ref().context("renderer unavailable")
            .and_then(|engine| engine.end_private_file_cache());
        sdk.retouch.end_private_file_cache();
        restored
    }
}
impl ExportSdrTiles for SdrTiles<'_, '_> {
    fn render(&mut self, origin: [u32; 2], extent: pm_render_contract::RenderExtent) -> Result<pm_engine::Frame> {
        self.current.check()?;
        let mut sdk = self.current.session.borrow_mut();
        let full = sdk.engine.as_ref().context("renderer unavailable")?.output_size(&backend_params(&sdk, &self.recipe.params))?;
        let completed = u64::from(origin[1]) * u64::from(full.0) + u64::from(origin[0]);
        sdk.notify("export", "render", 0.3 + 0.45 * completed as f32 / (u64::from(full.0) * u64::from(full.1)) as f32);
        // This preserves retouch's existing aligned halo, F/C/O transfer, shared model
        // cache, overlays and cross-boundary repair/liquify padding in one caller.
        let frame = sdk.render_region_with_mode_inner(self.recipe, origin[0], origin[1], extent.width, extent.height, false, false, false)?;
        sdk.cancel.check_stamp(&self.current.operation)?;
        self.current.inputs(&sdk)?;
        sdk.verify_revision_witness(&self.current.witness)?;
        Ok(pm_engine::Frame { width: frame.width, height: frame.height, rgba: frame.rgba,
            gpu_ms: frame.gpu_ms, mip: 0 })
    }
    fn finish(&mut self, raster: &mut dyn native::ExportRgbaRaster) -> Result<()> {
        self.end_private_file_cache()?;
        manual::finish(self.current, raster)
    }
}
impl Session {
    pub(crate) fn export_bounded(&mut self, recipe: &Recipe, params: &AdjustParams,
        options: ExportOptions, started: Instant) -> Result<ExportResult> {
        let format = match options.format.to_ascii_lowercase().as_str() {
            "jpg" | "jpeg" => native::ExportFileFormat::Jpeg { quality: options.quality.clamp(1, 100) as u8 },
            "png" => native::ExportFileFormat::Png,
            "tif" | "tiff" => native::ExportFileFormat::Tiff,
            "exr" => native::ExportFileFormat::OpenExr,
            other => bail!("unsupported export format: {other}"),
        };
        // All SDR exports share the single-pass GPU tile producer (`export_sdr_file`),
        // avoiding multi-stage F32 disk spooling reserved for native Float OpenEXR HDR output.
        let compose = format != native::ExportFileFormat::OpenExr;
        // Tier 1: Hold an active export VRAM scope and proactively evict idle GPU/ORT caches
        // whenever physical free VRAM is below `tier_floor + 512 MiB`.
        let _export_vram_scope = self.enter_export_vram_scope();
        // Unload any idle RawNIND ORT session before bounded export so its real CUDA VRAM and
        // external reservation on the ONE 384 MiB pool are freed (export only reads sealed spools).
        self.sync.raw_owned.unload_idle_model_for_export();
        let mut eviction_attempted = false;
        let mut vram_plan = self.export_vram_plan();
        if vram_plan.proactive_evict {
            eviction_attempted = true;
            vram_plan = self.evict_caches_for_low_vram_export(false);
            eprintln!(
                "[pm-sdk] low-vram pre-export eviction: free_mib={} effective_floor_mib={} initial_tile_edge={}",
                vram_plan
                    .physical_free_bytes
                    .map(|b| format!("{:.1}", b as f64 / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| "unknown".into()),
                vram_plan.effective_floor_bytes / (1024 * 1024),
                vram_plan.sdr_tile_edge,
            );
        }
        let mut standalone_cpu_guard = vram_plan
            .proactive_evict
            .then(pm_ai::session::enter_low_vram_standalone_cpu_guard);
        let tile_edges = vram_plan.sdr_retry_edges();
        let mut witness = self.capture_revision_witness()?.context("missing prepared export witness")?;
        witness.export_uses_analysis = self.export_uses_analysis(recipe);
        self.verify_export_inputs(witness.export_uses_analysis)?;
        let mut backend = witness.snapshot.backend.clone().context("missing native export witness")?;
        let budget = self.sync.raw_owned.export_budget();
        let mut sources = self.cache_hub.decoded_cache.lock().unwrap_or_else(|e| e.into_inner()).export_sources();
        sources.extend(self.doc.decoded.iter().cloned());
        let _decoded = self.sync.raw_owned.reserve_export_decoded(&sources)?;
        let mut files = vec![FilePin::capture(self.doc.path.as_deref().context("no photo loaded")?)?];
        anyhow::ensure!(Some(files[0].stamp) == self.doc.source_stamp, "source changed since open; reopen before export");
        if let Some((path, _)) = &self.sync.active_dcp_key {
            let pin = FilePin::capture(Path::new(path))?;
            anyhow::ensure!(Some(pin.stamp) == self.sync.active_dcp_stamp, "DCP changed since preparation");
            files.push(pin);
        }
        if self.retouch_enabled(params) {
            self.configure_ai_runtime()?;
            files.push(FilePin::capture(&pm_ai::session::ensure_ort_library_file()?)?);
        }
        if let Some(dir) = self.config.retouch_models_dir.as_deref() {
            let strengths = self.retouch_degrees(params);
            for (i, degree) in strengths.iter().enumerate() {
                if *degree == 0.0 { continue; }
                if retouch::STAGE_SPECS[i].preset == pm_ai::retouch_endpoint::RetouchPreset::HairSmooth {
                    for path in pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.hair_smooth_paths(dir)? {
                        files.push(FilePin::capture(&path)?);
                    }
                    continue;
                }
                if retouch::STAGE_SPECS[i].id == retouch::registry::StageId::ClothesWrinkle {
                    for path in pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.clothes_pair_paths(dir)? {
                        files.push(FilePin::capture(&path)?);
                    }
                    continue;
                }
                if retouch::STAGE_SPECS[i].id == retouch::registry::StageId::JawlineEnhance {
                    for path in pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.jawline_paths(dir)? {
                        files.push(FilePin::capture(&path)?);
                    }
                    files.push(FilePin::capture(&dir.join("retouch/jawline_enhance.template.bin"))?);
                    continue;
                }
                if matches!(
                    retouch::STAGE_SPECS[i].id,
                    retouch::registry::StageId::FaceNeutralGrayFlat | retouch::registry::StageId::FaceNeutralGrayStereo
                ) {
                    let role = if retouch::STAGE_SPECS[i].id == retouch::registry::StageId::FaceNeutralGrayFlat {
                        pm_ai::skin_db::Role::Flat768
                    } else {
                        pm_ai::skin_db::Role::Stereo768
                    };
                    if let Some(model) = pm_ai::skin_db::model_path(dir, role) {
                        files.push(FilePin::capture(&model)?);
                    }
                    if let Some(tpl) = pm_ai::skin_db::template_path(dir) {
                        files.push(FilePin::capture(&tpl)?);
                    }
                    continue;
                }
                if retouch::STAGE_SPECS[i].id == retouch::registry::StageId::FaceDeoil
                    && pm_ai::qyg_v21::is_installed(dir)
                {
                    if let Some(model) = pm_ai::qyg_v21::model_path(dir) {
                        files.push(FilePin::capture(&model)?);
                    }
                    if let Some(tpl) = pm_ai::qyg_v21::template_path(dir) {
                        files.push(FilePin::capture(&tpl)?);
                    }
                    continue;
                }
                if retouch::STAGE_SPECS[i].id == retouch::registry::StageId::EyelidEnhance
                    && pm_ai::eyelid_v2::is_installed(dir)
                {
                    if let Some(rem) = pm_ai::eyelid_v2::model_path(dir, pm_ai::eyelid_v2::Role::Remover) {
                        files.push(FilePin::capture(&rem)?);
                    }
                    if let Some(gen_m) = pm_ai::eyelid_v2::model_path(dir, pm_ai::eyelid_v2::Role::Generator) {
                        files.push(FilePin::capture(&gen_m)?);
                    }
                    if let Some(tpl) = pm_ai::eyelid_v2::template_path(dir) {
                        files.push(FilePin::capture(&tpl)?);
                    }
                    continue;
                }
                if matches!(
                    retouch::STAGE_SPECS[i].id,
                    retouch::registry::StageId::DoubleChin | retouch::registry::StageId::DoubleChinShadow
                ) && pm_ai::sxb_v2::is_installed(dir)
                {
                    let role = if retouch::STAGE_SPECS[i].id == retouch::registry::StageId::DoubleChin {
                        pm_ai::sxb_v2::Role::Fold
                    } else {
                        pm_ai::sxb_v2::Role::Shadow
                    };
                    if let Some(model) = pm_ai::sxb_v2::model_path(dir, role) {
                        files.push(FilePin::capture(&model)?);
                    }
                    if let Some(tpl) = pm_ai::sxb_v2::template_path(dir) {
                        files.push(FilePin::capture(&tpl)?);
                    }
                    continue;
                }
                if retouch::STAGE_SPECS[i].id == retouch::registry::StageId::LipWrinkles
                    && pm_ai::cw_v6::is_installed(dir)
                {
                    if let Some(model) = pm_ai::cw_v6::model_path(dir) {
                        files.push(FilePin::capture(&model)?);
                    }
                    if let Some(tpl) = pm_ai::cw_v6::template_path(dir) {
                        files.push(FilePin::capture(&tpl)?);
                    }
                    continue;
                }
                let paths = pm_ai::model_paths::resolve_retouch_paths(dir, retouch::STAGE_SPECS[i].preset.key());
                files.push(FilePin::capture(&paths.model)?);
                if let Some(ext) = crate::cache_hub::external_weights_candidate(&paths.model) {
                    files.push(FilePin::capture(&ext)?);
                }
                if paths.report.is_file() {
                    files.push(FilePin::capture(&paths.report)?);
                }
                if let Some(manifest) = paths.reference_manifest.filter(|p| p.is_file()) {
                    files.push(FilePin::capture(&manifest)?);
                }
            }
        }
        let material = serde_json::to_vec(&(&witness.snapshot.sdk, recipe, &self.sync.active_dcp_key,
            &self.sync.active_dcp_stamp, self.doc.raw_color_meta.as_ref().map(|m| format!("{m:?}")),
            &files, self.sync.raw_owned.export_input_identity()))?;
        let device = self.engine.as_ref().context("renderer unavailable")?.backend_identity().clone();
        let native_params = backend_params(self, params);
        let extent = self.engine.as_ref().context("renderer unavailable")?.output_size(&native_params)?;
        let operation = self.cancel.operation_stamp();
        self.notify("export", "render", 0.3);
        let gpu = self.cache_hub.gpu_coordinator();
        let session = RefCell::new(self);
        let current = Current {
            session: &session,
            witness,
            operation,
            files,
            unlocked: compose,
            last_checked: std::cell::Cell::new(None),
        };
        let mut tiles = SdrTiles { current: &current, recipe, private_cache: false };
        let source_exif = if options.include_metadata {
            let exif_opts = pm_engine::ExifExportOptions {
                strip_gps: options.strip_gps,
            };
            let sdk = session.borrow();
            sdk.doc
                .path
                .as_deref()
                .and_then(|p| pm_engine::read_source_exif_tiff_bytes_with_options(p, exif_opts))
                .or_else(|| {
                    sdk.doc
                        .decoded
                        .as_ref()
                        .and_then(|d| pm_engine::build_exif_tiff_from_info(&d.exif))
                })
        } else {
            None
        };
        let staging_path = if !options.overwrite {
            let parent = options
                .path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent)?;
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            static NOCLOBBER_SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = NOCLOBBER_SEQ.fetch_add(1, Ordering::Relaxed);
            Some(parent.join(format!(
                ".pm-export-noclobber-{}-{}-{}.tmp",
                std::process::id(),
                nanos,
                seq
            )))
        } else {
            None
        };
        let encode_target = staging_path.as_deref().unwrap_or(&options.path);
        let result = (|| {
            if compose {
                let mut last_err: Option<anyhow::Error> = None;
                let mut out = None;
                for (attempt_idx, &tile_edge) in tile_edges.iter().enumerate() {
                    current.check()?;
                    {
                        let mut sdk = session.borrow_mut();
                        sdk.engine.as_ref().context("renderer unavailable")?.begin_private_file_cache()?;
                        tiles.private_cache = true;
                        sdk.retouch.begin_private_file_cache()?;
                    }
                    let attempt_res = {
                        let request = ExportFileRequest {
                            params: &native_params, backend: &backend, sdk_material: &material,
                            cancellation_generation: current.operation.cancellation_generation(),
                            current: &current, budget: &budget, target: encode_target, format,
                            tile_edge, sdr_tiles: Some(&mut tiles),
                        };
                        native::export_sdr_file_with_exif(
                            request,
                            &device,
                            extent.0,
                            extent.1,
                            source_exif.clone(),
                        )
                    };
                    let restore_res = tiles.end_private_file_cache();
                    match (attempt_res, restore_res) {
                        (Ok(res), Ok(())) => {
                            out = Some(res);
                            break;
                        }
                        (Ok(_), Err(restore_err)) => return Err(restore_err),
                        (Err(err), restore_res) => {
                            if let Err(restore_err) = restore_res {
                                return Err(err.context(format!(
                                    "restore private export cache: {restore_err:#}"
                                )));
                            }
                            if is_vram_or_resource_error(&err) {
                                let has_next = attempt_idx + 1 < tile_edges.len();
                                eviction_attempted = true;
                                if has_next {
                                    let next_edge = tile_edges[attempt_idx + 1];
                                    eprintln!(
                                        "[pm-sdk] low-vram SDR export retry tile_edge={tile_edge} -> {next_edge}: {err:#}"
                                    );
                                    standalone_cpu_guard.get_or_insert_with(
                                        pm_ai::session::enter_low_vram_standalone_cpu_guard,
                                    );
                                    let _ = session
                                        .borrow_mut()
                                        .evict_caches_for_low_vram_export(true);
                                    last_err = Some(if let Some(previous) = last_err.take() {
                                        err.context(format!(
                                            "previous bounded export attempt: {previous:#}"
                                        ))
                                    } else {
                                        err
                                    });
                                    continue;
                                }
                                let combined = if let Some(previous) = last_err.take() {
                                    err.context(format!(
                                        "previous bounded export attempt: {previous:#}"
                                    ))
                                } else {
                                    err
                                };
                                return Err(low_vram_exhaustion_error(
                                    &gpu,
                                    tile_edge,
                                    eviction_attempted,
                                    combined,
                                ));
                            }
                            let error = if let Some(previous) = last_err.take() {
                                err.context(format!("previous bounded export attempt: {previous:#}"))
                            } else {
                                err
                            };
                            return Err(error);
                        }
                    }
                }
                match out {
                    Some(res) => Ok(res),
                    None => Err(last_err.unwrap()),
                }
            } else {
                let mut last_err = None;
                let mut out = None;
                for (attempt_idx, &tile_edge) in tile_edges.iter().enumerate() {
                    current.check()?;
                    let slices = NativeSlices {
                        current: &current, gpu: &gpu, slice: RefCell::new(None),
                        block: [0, 0, extent.0.min(tile_edge), extent.1.min(tile_edge)],
                    };
                    let request = ExportFileRequest {
                        params: &native_params, backend: &backend, sdk_material: &material,
                        cancellation_generation: current.operation.cancellation_generation(),
                        current: &slices, budget: &budget, target: encode_target, format,
                        tile_edge, sdr_tiles: None,
                    };
                    match session.borrow().engine.as_ref().context("renderer unavailable")?.export_file(request) {
                        Ok(res) => {
                            out = Some(res);
                            break;
                        }
                        Err(err) => {
                            let vram_err = is_vram_or_resource_error(&err);
                            let retry_work = retry_backend(&err).cloned();
                            if retry_work.is_some() || vram_err {
                                let has_next = attempt_idx + 1 < tile_edges.len();
                                if vram_err {
                                    eviction_attempted = true;
                                }
                                if let Some(work) = retry_work {
                                    // The next admission still compares every field against this locked publication.
                                    backend = work;
                                }
                                if has_next {
                                    eprintln!("[pm-sdk] bounded export retry tile_edge={tile_edge}: {err:#}");
                                    if vram_err {
                                        standalone_cpu_guard.get_or_insert_with(
                                            pm_ai::session::enter_low_vram_standalone_cpu_guard,
                                        );
                                        let _ = session
                                            .borrow_mut()
                                            .evict_caches_for_low_vram_export(true);
                                        if let Ok(Some(fresh)) = session
                                            .borrow()
                                            .engine
                                            .as_ref()
                                            .context("renderer unavailable")?
                                            .revision_snapshot()
                                        {
                                            backend = fresh;
                                        }
                                    }
                                    last_err = Some(if let Some(previous) = last_err.take() {
                                        err.context(format!("previous bounded export attempt: {previous:#}"))
                                    } else { err });
                                    continue;
                                }
                                let combined = if let Some(previous) = last_err.take() {
                                    err.context(format!("previous bounded export attempt: {previous:#}"))
                                } else { err };
                                if vram_err {
                                    return Err(low_vram_exhaustion_error(
                                        &gpu,
                                        tile_edge,
                                        eviction_attempted,
                                        combined,
                                    ));
                                }
                                return Err(combined);
                            }
                            let error = if let Some(previous) = last_err.take() {
                                err.context(format!("previous bounded export attempt: {previous:#}"))
                            } else { err };
                            return Err(error);
                        }
                    }
                }
                match out {
                    Some(res) => Ok(res),
                    None => Err(last_err.unwrap()),
                }
            }
        })();
        drop(standalone_cpu_guard);
        let result = match (result, tiles.end_private_file_cache()) {
            (Ok(result), Ok(())) => result,
            (Err(error), Err(restore)) => {
                if let Some(staged) = &staging_path { let _ = fs::remove_file(staged); }
                return Err(error.context(format!("restore private export cache: {restore:#}")));
            }
            (Err(error), _) | (_, Err(error)) => {
                if let Some(staged) = &staging_path { let _ = fs::remove_file(staged); }
                return Err(error);
            }
        };
        let published_path = if let Some(staged) = staging_path {
            let source_path = session.borrow().doc.path.clone();
            export_file::publish_staged_file_noclobber(&staged, &options.path, source_path.as_deref())?
        } else {
            options.path.clone()
        };
        // A late cancellation cannot turn an already renamed file into an error.
        session.borrow().notify("export", "ready", 1.0);
        Ok(ExportResult { out_path: published_path.display().to_string(), width: result.width,
            height: result.height, ms: started.elapsed().as_secs_f64() * 1000.0,
            bytes_written: result.bytes, hdr_color_metadata: result.hdr_color.map(Into::into) })
    }
}

#[cfg(test)]
#[path = "bounded_export/witness_tests.rs"]
mod witness_tests;

#[cfg(test)]
#[path = "bounded_export/transaction_tests.rs"]
mod transaction_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "real public WGPU Session four row codecs and cancellation transaction"]
    fn public_session_four_codecs_and_commit_boundary() -> Result<()> {
        let root = std::env::var_os("PM_SDK_BOUNDED_QA_ROOT").map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/sdk-bounded-export/selfcheck"));
        fs::create_dir_all(&root)?;
        let dir = tempfile::tempdir_in(&root)?;
        let source = dir.path().join("source.png");
        image::RgbaImage::from_fn(65, 54, |x, y| image::Rgba([
            (x * 3 + 37) as u8, (y * 4 + 19) as u8, ((x + y) * 2 + 11) as u8,
            if x == 0 { 0 } else { ((x + y) % 128 + 127) as u8 },
        ])).save(&source)?;
        let mut sdk = Session::new(SdkConfig { backend: Backend::Cpu,
            render_backend: Some(RenderBackendKind::Wgpu), ..Default::default() })?;
        assert!(sdk.capture_revision_witness()?.is_none());
        sdk.open(&source)?;
        let mut recipe = Recipe::default();
        recipe.params.exposure = 0.25;
        recipe.params.contrast = 17.;
        recipe.params.highlights = 9.;
        recipe.params.shadows = 31.;
        let params = sdk.prepare_recipe(&recipe, false)?;
        let reference = sdk.engine.as_ref().unwrap().export_rgba(&params)?;
        let witness = sdk.capture_revision_witness()?.unwrap();
        for format in ["png", "jpg", "tiff"] {
            let path = root.join(format!("public-session.{format}"));
            fs::write(&path, b"old-target-sentinel")?;
            let result = sdk.export(&recipe, ExportOptions { path: path.clone(), format: format.into(), quality: 95, ..Default::default() })?;
            assert_eq!((result.width, result.height), (65, 54));
            assert_eq!(result.bytes_written, fs::metadata(&path)?.len());
            assert!(result.hdr_color_metadata.is_none());
            let actual = image::open(&path)?.into_rgba8();
            assert_eq!(actual.dimensions(), (65, 54));
            if format != "jpg" { assert_eq!(actual.as_raw(), &reference.rgba); }
            sdk.verify_revision_witness(&witness)?;
        }
        recipe.params.hdr_enabled = true;
        for ev in [0.0, 0.5, 3.0] {
            recipe.params.hdr_max_ev = ev;
            let params = sdk.prepare_recipe(&recipe, false)?;
            let reference = sdk.engine.as_ref().unwrap().export_hdr_f32(&params)?;
            let path = root.join(format!("public-session-ev{ev}.exr"));
            let result = sdk.export(&recipe, ExportOptions { path: path.clone(), format: "exr".into(), quality: 95, ..Default::default() })?;
            assert_eq!(result.hdr_color_metadata.as_ref().unwrap().peak_linear, reference.color.peak_linear);
            assert_eq!(&fs::read(&path)?[..4], &[0x76, 0x2f, 0x31, 0x01]);
            assert_eq!(result.bytes_written, fs::metadata(&path)?.len());
        }
        recipe.params.hdr_enabled = false;
        let target = root.join("cancel-sentinel.png");
        fs::write(&target, b"old-target-sentinel")?;
        let old = sdk.capture_revision_witness()?.unwrap();
        let cancel = sdk.cancellation_token();
        let token = cancel.clone();
        sdk.set_progress_handler(Some(Arc::new(move |progress| {
            if progress.operation == "export" && progress.stage == "render" { token.cancel(); token.reset(); }
        })));
        let options = || ExportOptions { path: target.clone(), format: "png".into(), quality: 90, ..Default::default() };
        let error = sdk.export(&recipe, options()).unwrap_err();
        assert!(error.is::<SdkCancellation>(), "{error:#}");
        assert_eq!(fs::read(&target)?, b"old-target-sentinel");
        sdk.verify_revision_witness(&old)?;
        let token = cancel.clone();
        sdk.set_progress_handler(Some(Arc::new(move |progress| {
            if progress.operation == "export" && progress.stage == "ready" { token.cancel(); }
        })));
        let result = sdk.export(&recipe, options())?;
        assert_eq!(result.bytes_written, fs::metadata(&target)?.len());
        assert!(cancel.is_cancelled());
        cancel.reset();
        sdk.set_progress_handler(None);
        let source = root.join("effects-original.png");
        image::RgbaImage::from_fn(601, 533, |x, y| image::Rgba([
            ((x * 3 + y + 37) % 256) as u8, ((y * 4 + x + 19) % 256) as u8,
            (((x + y) * 2 + 11) % 256) as u8, 255,
        ])).save(&source)?;
        sdk.open(&source)?;
        let mut bank = vec![0; 68];
        bank[pm_ai::body_parser::LocalToneSemantic::Hair as usize] = 255;
        install_analysis(&mut sdk, Arc::new(PhotoAnalysis {
            context: Default::default(), source_width: 601, source_height: 533, proxy_width: 1, proxy_height: 1,
            person_count: 1, face_mask_rgba: None, local_tone_bank: Some(bank), hat_mask: None, fine_masks: Default::default(), retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1], person_previews: std::array::from_fn(|_| None),
            face_smooth_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        }))?;
        sdk.tools.repair.push_stroke(repair::RepairStroke {
            mode: repair::RepairMode::Stamp, blend_mode: repair::CloneBlendMode::Normal,
            points: vec![[0.84, 0.5]], radius: 0.08, feather: 0.3, opacity: 1., source_offset: Some([-0.15, 0.]),
        }, None);
        sdk.tools.liquify.begin_session(601, 533);
        sdk.tools.liquify.begin_stroke(601, 533);
        sdk.tools.liquify.apply_dab(601, 533, &liquify::LiquifyDab {
            mode: liquify::LiquifyBrushMode::Push, x: 0.83, y: 0.49, dx: 0.02, dy: -0.01,
            radius: 0.13, pressure: 0.85, rate: 0.8, density: 0.25, direction: 1., pin_edges: true,
        });
        recipe = Recipe::default();
        recipe.params.hair_color_preset = 3.;
        recipe.params.hair_color_amount = 38.;
        let params = sdk.prepare_recipe(&recipe, false)?;
        let mut reference = sdk.engine.as_ref().unwrap().export_rgba(&backend_params(&sdk, &params))?;
        overlays::apply_frame_overlays(&mut reference.rgba, 601, 533, 0, 0, 601, 533, 601, 533, sdk.doc.analysis.as_deref(), &params)?;
        sdk.tools.apply_full(&mut reference.rgba, 601, 533, true);
        image::RgbaImage::from_raw(601, 533, reference.rgba.clone()).unwrap().save(root.join("effects-whole-reference.png"))?;
        let path = root.join("effects-public-bounded.png");
        let exported = sdk.export(&recipe, ExportOptions { path: path.clone(), format: "png".into(), quality: 95, ..Default::default() })?;
        assert_eq!((exported.width, exported.height), (601, 533));
        let actual = image::open(&path)?.into_rgba8();
        let mut max = [0u8; 4];
        for (i, (a, b)) in actual.as_raw().iter().zip(&reference.rgba).enumerate() { max[i % 4] = max[i % 4].max(a.abs_diff(*b)); }
        assert!(max[..3].iter().all(|v| *v <= 1) && max[3] == 0, "SDR overlay/repair/liquify whole/tile delta: {max:?}");
        let budget = sdk.sync.raw_owned.export_budget();
        let held = budget.host.reserve(3 * 1024 * 1024 * 1024 - budget.host.used_bytes())?;
        let target = root.join("budget-sentinel.png");
        fs::write(&target, b"old-target-sentinel")?;
        let witness = sdk.capture_revision_witness()?.unwrap();
        assert!(sdk.export(&recipe, ExportOptions { path: target.clone(), format: "png".into(), quality: 95, ..Default::default() }).is_err());
        assert_eq!(fs::read(&target)?, b"old-target-sentinel");
        sdk.verify_revision_witness(&witness)?;
        drop(held);
        assert_eq!(budget.disk.used_bytes(), 0);
        sdk.config.retouch_models_dir = Some(PathBuf::from(std::env::var_os("PM_SDK_BOUNDED_MODELS").context("qualified retouch model directory required")?));
        sdk.config.ort_library = None;
        recipe.params.retouch_blemish = 23.;
        let params = sdk.prepare_recipe(&recipe, false)?;
        let mut reference = sdk.render_retouch_models(&recipe, &params, retouch::View::Full)?;
        overlays::apply_frame_overlays(&mut reference.rgba, 601, 533, 0, 0, 601, 533, 601, 533, sdk.doc.analysis.as_deref(), &params)?;
        sdk.tools.apply_full(&mut reference.rgba, 601, 533, true);
        image::RgbaImage::from_raw(601, 533, reference.rgba.clone()).unwrap().save(root.join("retouch-effects-whole-reference.png"))?;
        let path = root.join("retouch-effects-public-bounded.png");
        sdk.export(&recipe, ExportOptions { path: path.clone(), format: "png".into(), quality: 95, ..Default::default() })?;
        let actual = image::open(&path)?.into_rgba8();
        let mut max = [0u8; 4];
        for (i, (a, b)) in actual.as_raw().iter().zip(&reference.rgba).enumerate() { max[i % 4] = max[i % 4].max(a.abs_diff(*b)); }
        assert!(max[..3].iter().all(|v| *v <= 1) && max[3] == 0, "real retouch/overlay/repair/liquify whole/tile delta: {max:?}");
        fs::write(root.join("accepted-sdk-witness.json"), serde_json::to_vec_pretty(&sdk.revision_snapshot()?)?)?;
        sdk.close();
        assert!(sdk.capture_revision_witness()?.is_none());
        Ok(())
    }

    #[test]
    fn source_pin_rejects_same_size_replacement() -> Result<()> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/sdk-bounded-export");
        fs::create_dir_all(&root)?;
        let dir = tempfile::tempdir_in(root)?;
        let source = dir.path().join("source");
        fs::write(&source, b"before")?;
        let pin = FilePin::capture(&source)?;
        let replacement = dir.path().join("replacement");
        fs::write(&replacement, b"after!")?;
        fs::rename(replacement, source)?;
        assert!(pin.check().is_err());
        Ok(())
    }
}
