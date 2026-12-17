use super::{
    MemoryAudit, OutputContract, ResourceRequirements, SourceDescriptor, SourceReader,
    SourceWindow, SourceWindowData, SourceWindowPlanner, Tile, TilePixels, TilePlan,
};
use anyhow::{ensure, Context, Result};
use pm_render_contract::{RenderParameterBlock, RevisionSnapshot};

pub struct TileRequest<'a> {
    pub tile: Tile,
    pub source: SourceDescriptor,
    pub window: SourceWindow,
    pub snapshot: RevisionSnapshot,
    pub parameters: &'a RenderParameterBlock,
    pub output: OutputContract,
}

/// Implement with the real GPU pipeline. A CPU implementation is a test renderer only.
pub trait TileRenderer {
    /// Must include every retained allocation; checked before gather, GPU upload, or dispatch.
    fn resources(&self, request: &TileRequest<'_>) -> Result<ResourceRequirements>;
    fn render(
        &mut self,
        request: &TileRequest<'_>,
        source: SourceWindowData<'_>,
    ) -> Result<RenderedTile>;
}

pub trait TileSink {
    /// Core pixels only, in row-major tile order. Sink retention belongs in the host ledger.
    fn write_tile(&mut self, request: &TileRequest<'_>, tile: &RenderedTile) -> Result<()>;
}

pub struct RenderedTile {
    pub snapshot: RevisionSnapshot,
    pub pixels: TilePixels,
}

impl RenderedTile {
    /// Crop the real halo, with no quantization, gamma conversion, or alpha replacement.
    pub fn crop(request: &TileRequest<'_>, padded: TilePixels) -> Result<Self> {
        request.tile.validate()?;
        request
            .output
            .validate_pixels(&padded, request.tile.render_extent.pixels())?;
        let t = request.tile;
        let rows = t.region.extent.height as usize;
        let width = t.region.extent.width as usize * 4;
        let stride = t.render_extent.width as usize * 4;
        let offset = t.core_offset[1] as usize * stride + t.core_offset[0] as usize * 4;
        let crop_u8 = |values: Vec<u8>| -> Result<Vec<u8>> {
            let mut core = Vec::new();
            core.try_reserve_exact(rows * width)?;
            for row in 0..rows {
                core.extend_from_slice(
                    &values[offset + row * stride..offset + row * stride + width],
                );
            }
            Ok(core)
        };
        let pixels = match padded {
            TilePixels::Rgba8(v) => TilePixels::Rgba8(crop_u8(v)?),
            TilePixels::Rgba32Float(values) => {
                let mut core = Vec::new();
                core.try_reserve_exact(rows * width)?;
                for row in 0..rows {
                    core.extend_from_slice(
                        &values[offset + row * stride..offset + row * stride + width],
                    );
                }
                TilePixels::Rgba32Float(core)
            }
        };
        Ok(Self {
            snapshot: request.snapshot,
            pixels,
        })
    }
}

/// Immutable transaction: native parameter/sidecar/source revisions never change between tiles.
pub struct ExportJob {
    plan: TilePlan,
    source: SourceDescriptor,
    snapshot: RevisionSnapshot,
    parameters: RenderParameterBlock,
    output: OutputContract,
    gpu_limit: u64,
    host_limit: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExportReport {
    pub tiles_written: u64,
    pub pixels_written: u64,
    pub peak_tracked_gpu_bytes: u64,
    pub peak_host_bytes: u64,
    pub peak_gpu_tile: Option<(Tile, SourceWindow, MemoryAudit)>,
}

impl ExportJob {
    pub fn new(
        plan: TilePlan,
        source: SourceDescriptor,
        snapshot: RevisionSnapshot,
        parameters: RenderParameterBlock,
        gpu_limit: u64,
        host_limit: u64,
    ) -> Result<Self> {
        source.validate()?;
        snapshot.validate()?;
        ensure!(
            source.identity == (snapshot.source_id, snapshot.source_revision),
            "export snapshot has stale source identity"
        );
        snapshot
            .generation
            .checked_add(plan.tile_count() - 1)
            .context("export generation overflow")?;
        ensure!(
            gpu_limit > 0
                && gpu_limit <= crate::texture_pool::DEFAULT_TEXTURE_BUDGET
                && host_limit > 0,
            "invalid export budget"
        );
        let output = OutputContract::from_parameters(&parameters)?;
        Ok(Self {
            plan,
            source,
            snapshot,
            parameters,
            output,
            gpu_limit,
            host_limit,
        })
    }

    pub const fn plan(&self) -> TilePlan {
        self.plan
    }
    pub const fn output(&self) -> OutputContract {
        self.output
    }

    /// No full-frame GPU image, full-frame host output, tile list, or hidden CPU render is created.
    /// A sink error leaves a partial sink; the product must commit/rename only after success.
    pub fn execute(
        &self,
        source: &mut impl SourceReader,
        windows: &impl SourceWindowPlanner,
        renderer: &mut impl TileRenderer,
        sink: &mut impl TileSink,
    ) -> Result<ExportReport> {
        let mut report = ExportReport::default();
        for tile in self.plan.tiles() {
            ensure!(
                source.descriptor() == self.source,
                "export source changed during transaction"
            );
            let window = windows.window(&tile, self.source)?;
            window.validate(self.source.extent)?;
            let mut snapshot = self.snapshot;
            snapshot.generation += tile.index;
            let request = TileRequest {
                tile,
                source: self.source,
                window,
                snapshot,
                parameters: &self.parameters,
                output: self.output,
            };
            let resources = renderer.resources(&request)?;
            let audit = MemoryAudit::for_tile(
                tile,
                self.source,
                window,
                self.output.format().bytes_per_pixel(),
                resources,
                self.gpu_limit,
                self.host_limit,
            )?;
            let mut gathered = Vec::new();
            gathered.try_reserve_exact(window.byte_len(self.source)?)?;
            gathered.resize(window.byte_len(self.source)?, 0);
            source.read_window(window, &mut gathered)?;
            ensure!(
                source.descriptor() == self.source,
                "export source changed while gathering"
            );
            let output = renderer.render(
                &request,
                SourceWindowData {
                    descriptor: self.source,
                    window,
                    bytes: &gathered,
                },
            )?;
            ensure!(
                source.descriptor() == self.source,
                "export source changed while rendering"
            );
            ensure!(
                output.snapshot == snapshot,
                "renderer returned stale export revisions"
            );
            self.output
                .validate_pixels(&output.pixels, tile.region.extent.pixels())?;
            sink.write_tile(&request, &output)?;
            report.tiles_written += 1;
            report.pixels_written += tile.region.extent.pixels();
            if audit.tracked_gpu_bytes >= report.peak_tracked_gpu_bytes {
                report.peak_tracked_gpu_bytes = audit.tracked_gpu_bytes;
                report.peak_gpu_tile = Some((tile, window, audit));
            }
            report.peak_host_bytes = report.peak_host_bytes.max(audit.host_peak_bytes);
        }
        ensure!(
            report.pixels_written == self.plan.output_extent().pixels(),
            "export coverage mismatch"
        );
        Ok(report)
    }
}
