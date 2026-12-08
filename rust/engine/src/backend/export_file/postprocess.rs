//! Sealed SDR windows and transactional stage replacement on the original export ledger.
use super::*;
use pm_gpu_engine::export::{SourceReader, SourceWindow, TilePlan,
    product_renderer::{RasterReader, TypedRaster, JobSnapshotCurrent, ExportPoint, Reservation},
    portrait_checkpoint::CheckpointMemory};
use pm_render_contract::RenderExtent;

pub trait ExportRgbaRead {
    fn extent(&self) -> RenderExtent;
    fn read(&mut self, origin: [u32; 2], extent: RenderExtent, pixels: &mut [u8]) -> Result<()>;
}
pub trait ExportRgbaRaster: ExportRgbaRead {
    fn transform(&mut self, render: &mut dyn FnMut(&mut dyn ExportRgbaRead, [u32; 2], RenderExtent) -> Result<crate::Frame>) -> Result<()>;
}
struct Raster<'a, 'c> {
    pixels: RasterReader, plan: TilePlan, current: &'a Current<'c>, snapshot: &'a JobSnapshot,
    directory: &'a Path, stage: u64,
}
impl ExportRgbaRead for Raster<'_, '_> {
    fn extent(&self) -> RenderExtent { self.pixels.descriptor().extent }
    fn read(&mut self, origin: [u32; 2], extent: RenderExtent, pixels: &mut [u8]) -> Result<()> {
        self.current.check(self.snapshot, ExportPoint::BeforeGather)?;
        self.pixels.read_window(SourceWindow { origin, extent }, pixels)?;
        self.current.check(self.snapshot, ExportPoint::AfterGather)
    }
}
impl ExportRgbaRaster for Raster<'_, '_> {
    fn transform(&mut self, render: &mut dyn FnMut(&mut dyn ExportRgbaRead, [u32; 2], RenderExtent) -> Result<crate::Frame>) -> Result<()> {
        let ledger = self.pixels.ledger().clone();
        let mut descriptor = self.pixels.descriptor();
        // Local output-stage identity, never an accepted owner revision or cancellation epoch.
        self.stage += 1;
        descriptor.identity.1 = identity(format!("{}:SDR-stage:{}", descriptor.identity.1, self.stage))?;
        let mut next = TypedRaster::create(self.directory, descriptor, self.plan, ledger.clone())?;
        for i in 0..self.plan.tile_count() {
            self.current.check(self.snapshot, ExportPoint::BeforeTile)?;
            let tile = self.plan.tile(i)?;
            let origin = [tile.region.origin_x, tile.region.origin_y];
            let extent = tile.region.extent;
            let _host = Reservation::new(ledger.clone(), CheckpointMemory { host_bytes: extent.pixels() * 4, ..Default::default() })?;
            let frame = render(self, origin, extent)?;
            ensure!((frame.width, frame.height) == (extent.width, extent.height), "SDR postcomposition extent changed");
            self.current.check(self.snapshot, ExportPoint::BeforeSink)?;
            next.write_next(SourceWindow { origin, extent }, &frame.rgba)?;
        }
        self.pixels = next.seal()?;
        Ok(())
    }
}
pub(super) fn finish(pixels: RasterReader, plan: TilePlan, current: &Current<'_>, snapshot: &JobSnapshot,
    tiles: &mut dyn ExportSdrTiles, directory: &Path) -> Result<RasterReader> {
    let mut raster = Raster { pixels, plan, current, snapshot, directory, stage: 0 };
    tiles.finish(&mut raster)?;
    current.check(snapshot, ExportPoint::BeforeEncode)?;
    Ok(raster.pixels)
}
