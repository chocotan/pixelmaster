use super::{raster::{create_private, owns_path, private_path, release_owned_file}, ExportPoint, JobSnapshot,
    JobSnapshotCurrent, RasterReader, Reservation, TypedRaster};
use crate::export::{portrait_checkpoint::{CheckpointLedger, CheckpointMemory}, ExportJob,
    ExportReport, MemoryAudit, OutputContract, RenderedTile, ResourceRequirements,
    SourceDescriptor, SourceReader, SourceWindow, SourceWindowData, SourceWindowPlanner,
    TilePixels, TileRenderer, TileRequest, TileSink};
use anyhow::{ensure, Context, Result};
use std::{cell::RefCell, fs::File, io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf}, sync::Arc};

/// The encoder streams from this exact raster using bounded scratch, under the SAME ledger.
pub trait TransactionalEncoder {
    fn output_limit(&self, pixels: SourceDescriptor, contract: OutputContract) -> Result<u64>;
    fn encode(&mut self, pixels: &mut RasterReader, contract: OutputContract,
        destination: &mut PrivateOutput, guard: &mut dyn FnMut() -> Result<()>) -> Result<()>;
}
/// Same-directory private output. Every write is bounded by a real disk reservation.
/// This object never exposes a clonable FD.
pub struct PrivateOutput {
    file: Option<File>,
    path: PathBuf,
    target: PathBuf,
    prior: TargetIdentity,
    reservation: Option<Reservation>,
    limit: u64,
    failed: bool,
}
#[cfg(unix)]
#[derive(Clone, Debug, Eq, PartialEq)]
struct TargetIdentity(Option<(u64, u64, u64, i64, i64)>);
#[cfg(target_os = "windows")]
#[derive(Clone, Debug, Eq, PartialEq)]
struct TargetIdentity(Option<([u64; 3], u64, std::time::SystemTime)>);
#[cfg(not(any(unix, target_os = "windows")))]
#[derive(Clone, Debug, Eq, PartialEq)]
struct TargetIdentity(Option<()>);
impl TargetIdentity {
    fn read(path: &Path) -> Result<Self> {
        #[cfg(unix)] {
            use std::os::unix::fs::MetadataExt;
            match std::fs::symlink_metadata(path) {
                Ok(m) => { ensure!(m.is_file(), "export target must be a regular file");
                    Ok(Self(Some((m.dev(), m.ino(), m.len(), m.mtime(), m.mtime_nsec())))) },
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self(None)),
                Err(e) => Err(e.into()),
            }
        }
        #[cfg(target_os = "windows")] {
            match std::fs::symlink_metadata(path) {
                Ok(m) => {
                    ensure!(m.is_file(), "export target must be a regular file");
                    let id = crate::private_spool::windows_file_id_for_path(path)?;
                    Ok(Self(Some((id, m.len(), m.modified()?))))
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self(None)),
                Err(e) => Err(e.into()),
            }
        }
        #[cfg(not(any(unix, target_os = "windows")))] { let _ = path; anyhow::bail!("atomic export requires verified file identities") }
    }
}
impl PrivateOutput {
    pub fn create(target: &Path, limit: u64, ledger: Arc<dyn CheckpointLedger>) -> Result<Self> {
        ensure!(limit > 0 && target.file_name().is_some(), "invalid output target/limit");
        let directory = target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let directory = directory.canonicalize()?;
        let target = directory.join(target.file_name().unwrap());
        let prior = TargetIdentity::read(&target)?;
        let reservation = Reservation::new(ledger, CheckpointMemory { spool_bytes: limit, ..Default::default() })?;
        let path = private_path(&directory, "encoded");
        let file = create_private(&path)?;
        Ok(Self { file: Some(file), path, target, prior, reservation: Some(reservation), limit, failed: false })
    }
    pub fn ledger(&self) -> &Arc<dyn CheckpointLedger> { self.reservation.as_ref().unwrap().ledger() }
    fn check(&self) -> Result<()> {
        ensure!(!self.failed && self.file.as_ref().is_some_and(|f| owns_path(f, &self.path)),
            "private encoded output failed/identity changed");
        ensure!(self.file.as_ref().unwrap().metadata()?.len() <= self.limit, "encoded output exceeded disk reservation");
        Ok(())
    }
    pub fn commit(mut self, snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent,
        report: ExportReport, descriptor: SourceDescriptor, contract: OutputContract) -> Result<ExportResult> {
        self.check()?;
        let bytes = self.file.as_ref().unwrap().metadata()?.len();
        ensure!(bytes > 0, "encoder produced an empty output");
        self.file.as_ref().unwrap().sync_all()?;
        let mut published=false;
        let publication=current.commit(snapshot, || {
            current.check(snapshot, ExportPoint::BeforeCommit)?;
            self.check()?;
            ensure!(TargetIdentity::read(&self.target)? == self.prior, "export target changed during transaction");
            #[cfg(target_os = "windows")]
            super::raster::rename_private(self.file.as_ref().unwrap(), &self.target, self.prior.0.is_some())
                .context("atomic export rename")?;
            #[cfg(not(target_os = "windows"))]
            std::fs::rename(&self.path, &self.target).context("atomic export rename")?;
            // Disarm rollback before returning control to the publication guard.
            drop(self.file.take());
            published=true;
            Ok(())
        });
        if !published {publication?;anyhow::bail!("publication guard returned without atomic publication");}
        Ok(ExportResult { path: self.target.clone(), width: descriptor.extent.width,
            height: descriptor.extent.height, bytes, output: contract, report,
            snapshot: snapshot.clone(), _retained_disk: self.reservation.take() })
    }
}
impl Write for PrivateOutput {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let result = (|| {
            self.check().map_err(std::io::Error::other)?;
            let file = self.file.as_mut().unwrap();
            let end = file.stream_position()?.checked_add(bytes.len() as u64)
                .ok_or_else(|| std::io::Error::other("encoded offset overflow"))?;
            if end > self.limit { return Err(std::io::Error::other("encoded output exceeds reserved disk quota")); }
            file.write(bytes)
        })();
        if result.is_err() { self.failed = true; }
        result
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.check().map_err(std::io::Error::other)?;
        let result = self.file.as_mut().unwrap().flush();
        if result.is_err() { self.failed = true; } result
    }
}
impl Seek for PrivateOutput {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.check().map_err(std::io::Error::other)?;
        let result = self.file.as_mut().unwrap().seek(position);
        match result {
            Ok(offset) if offset <= self.limit => Ok(offset),
            Ok(_) => { self.failed = true; Err(std::io::Error::other("encoded seek exceeds disk reservation")) },
            Err(e) => { self.failed = true; Err(e) },
        }
    }
}
impl Drop for PrivateOutput {
    fn drop(&mut self) {
        if let Some(mut reservation) = self.reservation.take() {
            if !self.file.take().is_some_and(|f| release_owned_file(f, &self.path)) {
                reservation.cleanup_failed();
            }
        }
    }
}
pub struct ExportResult {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub output: OutputContract,
    pub report: ExportReport,
    pub snapshot: JobSnapshot,
    // Output retention stays charged until ownership is handed out of this job's ledger.
    _retained_disk: Option<Reservation>,
}
struct GuardedSource<'a, S: ?Sized, C> { source: &'a mut S, snapshot: &'a JobSnapshot, current: &'a C }
impl<S: SourceReader + ?Sized, C: JobSnapshotCurrent> SourceReader for GuardedSource<'_, S, C> {
    fn descriptor(&self) -> SourceDescriptor { self.source.descriptor() }
    fn read_window(&mut self, window: SourceWindow, bytes: &mut [u8]) -> Result<()> {
        self.current.check(self.snapshot, ExportPoint::BeforeGather)?;
        self.source.read_window(window, bytes)?;
        self.current.check(self.snapshot, ExportPoint::AfterGather)
    }
}
struct GuardedRenderer<'a, R, C> {
    renderer: &'a mut R, snapshot: &'a JobSnapshot, current: &'a C,
    ledger: Arc<dyn CheckpointLedger>, active_host: RefCell<Option<Reservation>>,
}
impl<R: TileRenderer, C: JobSnapshotCurrent> TileRenderer for GuardedRenderer<'_, R, C> {
    fn resources(&self, request: &TileRequest<'_>) -> Result<ResourceRequirements> {
        self.active_host.borrow_mut().take();
        self.current.check(self.snapshot, ExportPoint::BeforeTile)?;
        ensure!(request.snapshot.generation == self.snapshot.revisions.generation + request.tile.index,
            "export job generation differs from immutable product snapshot");
        let mut expected = self.snapshot.revisions; expected.generation = request.snapshot.generation;
        ensure!(request.snapshot == expected, "export job revisions differ from immutable product snapshot");
        let resources = self.renderer.resources(request)?;
        let audit = MemoryAudit::for_tile(request.tile, request.source, request.window,
            request.output.format().bytes_per_pixel(), resources,
            crate::texture_pool::DEFAULT_TEXTURE_BUDGET, u64::MAX)?;
        // Residents are already charged by their owners, not replaced by this per-tile lease.
        *self.active_host.borrow_mut() = Some(Reservation::new(self.ledger.clone(), CheckpointMemory {
            host_bytes: audit.host_peak_bytes.checked_sub(resources.resident_host_bytes).context("host ledger underflow")?,
            ..Default::default()
        })?);
        Ok(resources)
    }
    fn render(&mut self, request: &TileRequest<'_>, source: SourceWindowData<'_>) -> Result<RenderedTile> {
        self.current.check(self.snapshot, ExportPoint::BeforeUpload)?;
        let output = self.renderer.render(request, source)?;
        self.current.check(self.snapshot, ExportPoint::AfterGpu)?;
        Ok(output)
    }
}
struct RasterSink<'a, C> { raster: &'a mut TypedRaster, snapshot: &'a JobSnapshot, current: &'a C }
impl<C: JobSnapshotCurrent> TileSink for RasterSink<'_, C> {
    fn write_tile(&mut self, request: &TileRequest<'_>, tile: &RenderedTile) -> Result<()> {
        self.current.check(self.snapshot, ExportPoint::BeforeSink)?;
        ensure!(tile.snapshot == request.snapshot, "stale tile reached raster sink");
        request.output.validate_pixels(&tile.pixels, request.tile.region.extent.pixels())?;
        let roi = self.raster.plan().roi_origin();
        let window = SourceWindow { origin: [request.tile.region.origin_x - roi[0], request.tile.region.origin_y - roi[1]],
            extent: request.tile.region.extent };
        let bytes = match &tile.pixels { TilePixels::Rgba8(v) => v.as_slice(), TilePixels::Rgba32Float(v) => bytemuck::cast_slice(v) };
        self.raster.write_next(window, bytes)
    }
}
/// ExportJob remains the only tile/coverage/output-contract runner. This adds real host
/// reservations and complete-material guards without retaining a full output Vec.
#[allow(clippy::too_many_arguments)]
pub fn execute_to_raster<S: SourceReader + ?Sized>(job: &ExportJob, snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent,
    source: &mut S, windows: &impl SourceWindowPlanner, renderer: &mut impl TileRenderer,
    raster: &mut TypedRaster) -> Result<(ExportReport, RasterReader)> {
    snapshot.validate()?;
    let ledger = raster.ledger().clone();
    ensure!(job.plan() == raster.plan(), "transaction raster uses another tile plan");
    let mut source = GuardedSource { source, snapshot, current };
    let mut renderer = GuardedRenderer { renderer, snapshot, current, ledger, active_host: RefCell::new(None) };
    let mut sink = RasterSink { raster, snapshot, current };
    let report = job.execute(&mut source, windows, &mut renderer, &mut sink)?;
    current.check(snapshot, ExportPoint::BeforeEncode)?;
    Ok((report, raster.seal()?))
}
