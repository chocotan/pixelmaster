//! Object-safe SDK boundary. Native GPU types and row codecs stay in the engine.
use super::{snapshot::BackendRevisionSnapshot, raw_owned::RawPublicationBudget, RenderBackend, WgpuBackend};
use anyhow::{ensure, Result};
use pm_gpu_engine::export::product_renderer::{JobSnapshot, ProducerPins, RawExportLedger};
use sha2::{Digest, Sha256};
use std::{cell::Cell, path::Path};

pub use super::wgpu_adapter::bounded_export::BoundedFileFormat as ExportFileFormat;
#[path = "export_file/postprocess.rs"]
mod postprocess;
pub use postprocess::{ExportRgbaRead, ExportRgbaRaster};

/// Checks SDK owners only; called with native BackendState -> Inner already held.
pub trait ExportFileGuard {
    fn check(&self) -> Result<()>;
    /// Runs the rename under the existing operation lock. Must not reenter token checks.
    fn commit(&self, publish: &mut dyn FnMut() -> Result<()>) -> Result<()>;
}
pub trait ExportSdrTiles {
    fn render(&mut self, origin: [u32; 2], extent: pm_render_contract::RenderExtent) -> Result<crate::Frame>;
    fn finish(&mut self, _raster: &mut dyn ExportRgbaRaster) -> Result<()> { Ok(()) }
}
pub struct ExportFileRequest<'a> {
    pub params: &'a crate::AdjustParams,
    pub backend: &'a BackendRevisionSnapshot,
    /// Immutable SDK material identity, not an accepted revision/epoch.
    pub sdk_material: &'a [u8],
    pub cancellation_generation: u64,
    pub current: &'a dyn ExportFileGuard,
    pub budget: &'a RawPublicationBudget,
    pub target: &'a Path,
    pub format: ExportFileFormat,
    pub tile_edge: u32,
    /// Existing SDK region/halo composition, executed without native render locks.
    pub sdr_tiles: Option<&'a mut dyn ExportSdrTiles>,
}
pub struct ExportFileResult {
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub hdr_color: Option<crate::hdr::HdrColorMetadata>,
}
fn digest(value: impl AsRef<[u8]>) -> [u8; 32] { Sha256::digest(value).into() }
fn identity(value: impl AsRef<[u8]>) -> Result<u64> {
    let key = u64::from_le_bytes(digest(value)[..8].try_into().unwrap());
    ensure!(key != 0, "zero internal render content key");
    Ok(key)
}
/// These are private content keys required by the older tile protocol, NOT accepted
/// SDK/AI revisions. The real scoped witness remains `request.backend` throughout.
fn render_keys(request: &ExportFileRequest<'_>, device: &pm_render_contract::GpuIdentity) -> Result<JobSnapshot> {
    let BackendRevisionSnapshot::Wgpu { source_content, sidecars, curves, local_curves, .. } = request.backend else {
        anyhow::bail!("bounded file export requires an actual WGPU backend witness")
    };
    let backend = serde_json::to_vec(request.backend)?;
    let params = serde_json::to_vec(request.params)?;
    let source = serde_json::to_vec(source_content)?;
    let device = digest(serde_json::to_vec(device)?);
    let executable = {
        static EXE_DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
        if let Some(&cached) = EXE_DIGEST.get() {
            cached
        } else {
            use std::io::Read;
            let mut file = std::fs::File::open(std::env::current_exe()?)?;
            let mut hash = Sha256::new();
            let mut bytes = [0; 65536];
            loop {
                let n = file.read(&mut bytes)?;
                if n == 0 {
                    break;
                }
                hash.update(&bytes[..n]);
            }
            let digest = <[u8; 32]>::from(hash.finalize());
            let _ = EXE_DIGEST.set(digest);
            digest
        }
    };
    let material = |domain: &str| digest([domain.as_bytes(), &backend, &params, request.sdk_material, &executable, &device].concat());
    let mut revisions = pm_render_contract::RevisionSnapshot {
        source_id: source_content.0,
        source_revision: source_content.1,
        // Native source_content.2 can legitimately be zero. This slot is a private
        // source material identity; it never represents a missing AI analysis as 1.
        source_analysis_revision: identity(&source)?,
        params_revision: identity(&params)?,
        // Tile protocol cursor, independent of the real cancellation generation (including 0).
        generation: source_content.1,
        schema_revision: pm_render_contract::RENDER_SCHEMA_REVISION,
        aot_revision: pm_render_contract::AOT_PIPELINE_REVISION,
        ..Default::default()
    };
    revisions.sidecars.ai_mask = sidecars.ai_mask;
    revisions.sidecars.face_mask = sidecars.portrait_mask;
    revisions.sidecars.geometry = sidecars.geometry;
    revisions.sidecars.inpaint = sidecars.repair;
    revisions.sidecars.local_tone = sidecars.mask_bank;
    revisions.sidecars.curve = identity(serde_json::to_vec(&(curves, local_curves))?)?;
    revisions.curve_revision = revisions.sidecars.curve;
    revisions.geometry_revision = revisions.sidecars.geometry;
    let snapshot = JobSnapshot {
        revisions,
        cancellation_generation: request.cancellation_generation,
        // Scoped material identities, not separate shader/asset/model file-body hashes.
        // SDK material carries real FilePins and loaded weight identities; executable is
        // this host's actual file body. Frozen QA separately pins native addon/shader bodies.
        pins: ProducerPins {
            source: material("source-owner-and-file-identity"), analysis: material("scoped-source-analysis"),
            prepared: material("prepared"), guide_mips: material("native-guide-mips"),
            local_masks: material("local-masks"), repair: material("repair"),
            warp: material("warp"), curves: material("curves"), dcp: material("sdk-dcp"),
            ai_aux: material("scoped-ai-or-absence"), tensor: material("sdk-tensor-or-absence"),
            provider: material("sdk-provider-or-absence"), model: material("sdk-model-or-absence"),
            executable, shaders: material("compiled-native-shader-scope"),
            assets: material("compiled-native-asset-scope"), device,
        },
    };
    snapshot.validate()?;
    Ok(snapshot)
}
#[derive(Debug)]
pub struct ExportRetryWitness {
    /// Exact post-work publication, issued only after full admission under native locks.
    pub backend: BackendRevisionSnapshot,
}
impl std::fmt::Display for ExportRetryWitness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("bounded export admitted work witness") }
}
pub(super) fn bind_retry_witness(error: anyhow::Error, admitted: bool,
    snapshot: impl FnOnce(&pm_gpu_engine::revision_snapshot::GpuRevisionWitness) -> BackendRevisionSnapshot) -> anyhow::Error {
    if admitted && pm_gpu_engine::export::product_renderer::ExportWorkError::is_resource_failure(&error) {
        if let Some(work) = error.downcast_ref::<pm_gpu_engine::export::product_renderer::ExportWorkError>() {
            let backend = snapshot(&work.witness);
            return error.context(ExportRetryWitness { backend });
        }
    }
    error
}
fn changed_fields(expected: &BackendRevisionSnapshot, actual: &BackendRevisionSnapshot) -> Result<Vec<String>> {
    fn walk(path: &str, a: &serde_json::Value, b: &serde_json::Value, fields: &mut Vec<String>) {
        if a == b { return; }
        if let (Some(a), Some(b)) = (a.as_object(), b.as_object()) {
            for key in a.keys().chain(b.keys()).collect::<std::collections::BTreeSet<_>>() {
                let path = if path.is_empty() { key.clone() } else { format!("{path}.{key}") };
                walk(&path, &a.get(key).unwrap_or(&serde_json::Value::Null), &b.get(key).unwrap_or(&serde_json::Value::Null), fields);
            }
        } else { fields.push(path.into()); }
    }
    let mut fields = Vec::new();
    walk("", &serde_json::to_value(expected)?, &serde_json::to_value(actual)?, &mut fields);
    Ok(fields)
}
struct Guard<'a> {
    backend: &'a BackendRevisionSnapshot,
    current: &'a dyn ExportFileGuard,
    snapshot: &'a JobSnapshot,
    committing: Cell<bool>,
}
impl super::wgpu_adapter::bounded_export::BoundedExportGuard for Guard<'_> {
    fn validate_backend(&self, actual: &BackendRevisionSnapshot) -> Result<()> {
        ensure!(actual == self.backend, "stale native bounded export witness; changed fields: {}",
            changed_fields(self.backend, actual)?.join(", "));
        self.current.check()
    }
    fn check(&self, expected: &JobSnapshot, _: pm_gpu_engine::export::product_renderer::ExportPoint) -> Result<()> {
        expected.require(self.snapshot)?;
        // PrivateOutput checks again inside its publication callback. The outer commit
        // already checked SDK owners before taking the operation mutex.
        if !self.committing.get() { self.current.check()?; }
        Ok(())
    }
    fn commit(&self, expected: &JobSnapshot, publish: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        expected.require(self.snapshot)?;
        self.current.check()?;
        self.current.commit(&mut || {
            self.committing.set(true);
            let result = publish();
            self.committing.set(false);
            result
        })
    }
}
impl WgpuBackend {
    pub fn export_sdk_file(&self, request: ExportFileRequest<'_>) -> Result<ExportFileResult> {
        use super::wgpu_adapter::bounded_export::BoundedExportRequest;
        request.current.check()?;
        let snapshot = render_keys(&request, self.backend_identity())?;
        let directory = request.target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let ledger = RawExportLedger::new(request.budget, directory)?;
        let guard = Guard { backend: request.backend, current: request.current, snapshot: &snapshot, committing: Cell::new(false) };
        if request.sdr_tiles.is_some() {
            let (width, height) = self.output_size(request.params)?;
            return export_sdr_file(request, self.backend_identity(), width, height);
        }
        let result = self.export_file_with_snapshot(BoundedExportRequest {
            params: request.params, snapshot: &snapshot, current: &guard, ledger,
            // SDK RAW ReplayReader/AmountReader retains its real accepted allocation.
            // A RasterReader SourceBuild owner belongs only to the separate disk-F32 loader.
            source_owner: None, target: request.target, spool_directory: directory,
            format: request.format, tile_edge: request.tile_edge,
            host_limit: 3 * 1024 * 1024 * 1024,
        })?;
        // Nothing fallible may follow a successful rename.
        Ok(ExportFileResult {
            width: result.width, height: result.height, bytes: result.bytes,
            hdr_color: result.output.hdr().map(|c| crate::hdr::HdrColorMetadata {
                primaries: c.primaries, white_xy: c.white_xy,
                reference_white_nits: c.reference_white_nits, peak_linear: c.peak_linear,
                transfer: "linear",
            }),
        })
    }
}
#[cfg(test)]
#[path = "export_file/witness_tests.rs"]
mod witness_tests;

pub fn export_sdr_file(request: ExportFileRequest<'_>, device: &pm_render_contract::GpuIdentity,
    width: u32, height: u32) -> Result<ExportFileResult> {
    export_sdr_file_with_exif(request, device, width, height, None)
}

pub fn export_sdr_file_with_exif(mut request: ExportFileRequest<'_>, device: &pm_render_contract::GpuIdentity,
    width: u32, height: u32, exif_tiff: Option<Vec<u8>>) -> Result<ExportFileResult> {
    ensure!(request.format != ExportFileFormat::OpenExr, "SDR composition cannot produce Float HDR");
    let tiles = request.sdr_tiles.take().ok_or_else(|| anyhow::anyhow!("missing SDK SDR tile producer"))?;
    let snapshot = render_keys(&request, device)?;
    let guard = Guard { backend: request.backend, current: request.current, snapshot: &snapshot, committing: Cell::new(false) };
    let directory = request.target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let ledger = RawExportLedger::new(request.budget, directory)?;
    export_sdr_tiles(&request, &snapshot, &guard, ledger, tiles, width, height, exif_tiff)
}
struct Current<'a>(&'a Guard<'a>);
impl pm_gpu_engine::export::product_renderer::JobSnapshotCurrent for Current<'_> {
    fn check(&self, s: &JobSnapshot, p: pm_gpu_engine::export::product_renderer::ExportPoint) -> Result<()> {
        super::wgpu_adapter::bounded_export::BoundedExportGuard::check(self.0, s, p)
    }
    fn commit<T>(&self, s: &JobSnapshot, publish: impl FnOnce() -> Result<T>) -> Result<T> {
        let mut publish = Some(publish);
        let mut result = None;
        super::wgpu_adapter::bounded_export::BoundedExportGuard::commit(self.0, s, &mut || {
            result = Some(publish.take().expect("single native publication")()?); Ok(())
        })?;
        result.ok_or_else(|| anyhow::anyhow!("native publication callback was not invoked"))
    }
}
fn export_sdr_tiles(request: &ExportFileRequest<'_>, snapshot: &JobSnapshot, guard: &Guard<'_>,
    ledger: std::sync::Arc<RawExportLedger>, tiles: &mut dyn ExportSdrTiles, width: u32, height: u32,
    exif_tiff: Option<Vec<u8>>) -> Result<ExportFileResult> {
    use pm_gpu_engine::export::{Halo, TilePlan, SourceDescriptor, OutputContract, ExportReport,
        product_renderer::{TypedRaster, Reservation, JobSnapshotCurrent, ExportPoint}, portrait_checkpoint::CheckpointMemory};
    use pm_render_contract::{RenderExtent, ElementType, SourceEncoding};
    ensure!((1..=512).contains(&request.tile_edge), "bounded SDR tile edge must be 1..512");
    let current = Current(guard);
    let plan = TilePlan::new(RenderExtent::source(width, height)?, request.tile_edge, Halo::new(0)?)?;
    let descriptor = SourceDescriptor { extent: plan.output_extent(), identity: (snapshot.revisions.source_id,
        identity([b"sdk-sdr-tiles".as_slice(), request.sdk_material].concat())?), encoding: SourceEncoding::GammaSrgb, element_type: ElementType::U8 };
    let directory = request.target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut raster = TypedRaster::create(directory, descriptor, plan, ledger.clone())?;
    let mut report = ExportReport::default();
    for i in 0..plan.tile_count() {
        current.check(snapshot, ExportPoint::BeforeTile)?;
        let tile = plan.tile(i)?;
        let _frame = Reservation::new(ledger.clone(), CheckpointMemory { host_bytes: tile.region.extent.pixels() * 4, ..Default::default() })?;
        let frame = tiles.render([tile.region.origin_x, tile.region.origin_y], tile.region.extent)?;
        ensure!((frame.width, frame.height) == (tile.region.extent.width, tile.region.extent.height), "SDR region returned a different extent");
        current.check(snapshot, ExportPoint::BeforeSink)?;
        raster.write_next(pm_gpu_engine::export::SourceWindow { origin: [tile.region.origin_x, tile.region.origin_y], extent: tile.region.extent }, &frame.rgba)?;
        report.tiles_written += 1;
        report.pixels_written += tile.region.extent.pixels();
    }
    let pixels = raster.seal()?;
    drop(raster);
    let mut pixels = postprocess::finish(pixels, plan, &current, snapshot, tiles, directory)?;
    let parameters = crate::HalideParameterSnapshot::new(snapshot.revisions.params_revision, *request.params, [])?.render_parameters();
    let output = OutputContract::from_parameters(&parameters)?;
    let result = super::wgpu_adapter::bounded_export::encode_bounded_export_with_exif(&mut pixels, output, report, snapshot, &current, request.target, request.format, exif_tiff)?;
    Ok(ExportFileResult { width: result.width, height: result.height, bytes: result.bytes, hdr_color: None })
}
