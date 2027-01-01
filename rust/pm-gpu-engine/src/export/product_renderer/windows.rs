use super::{ExportPoint, JobSnapshot, JobSnapshotCurrent, Reservation};
use crate::{
    export::{
        portrait_checkpoint::{CheckpointLedger, CheckpointMemory},
        SourceDescriptor, SourceReader, SourceWindow, SourceWindowData, SourceWindowPlanner, Tile,
    },
    passes::{
        beauty_makeup::{
            MakeupBoundary, MakeupParams, MakeupTileDomain, MakeupTilePlan, MakeupTileProducerKey,
        },
        s1_geometry::{
            window::{
                GeometryWindowDomain, GeometryWindowTexture, SourceWindowBinding,
                SourceWindowBudget, WholeSourceMip,
            },
            OpticalLutBinding, SourceWindowFactory,
        },
    },
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::{atomic::AtomicBool, Arc},
};

/// S6 derives the REAL upstream S4/S5 source W before any gather. Pixel math is unchanged.
#[derive(Clone)]
pub struct ProductWindows {
    pub full_source: [u32; 2],
    pub full_canvas: [u32; 2],
    pub mip: WholeSourceMip,
    pub boundary: MakeupBoundary,
    pub makeup: MakeupParams,
    pub has_coverage: bool,
    pub producer: MakeupTileProducerKey,
}
impl ProductWindows {
    pub fn plan(&self, tile: Tile) -> Result<MakeupTilePlan> {
        tile.validate()?;
        ensure!(
            tile.region.halo == 0
                && [tile.region.canvas_width, tile.region.canvas_height] == self.full_canvas,
            "product tiles must use core-only global output coordinates"
        );
        let mut domain = MakeupTileDomain {
            full_source: self.full_source,
            full_canvas: self.full_canvas,
            mip_extent: self.mip.extent,
            mip_level: self.mip.level,
            output_origin: [tile.region.origin_x, tile.region.origin_y],
            output_extent: [tile.region.extent.width, tile.region.extent.height],
            render_origin: [0, 0],
            render_extent: self.full_canvas,
            tile_id: tile.index,
        };
        let plan = MakeupTilePlan::new(
            domain,
            self.boundary,
            &self.makeup,
            self.has_coverage,
            self.producer,
        )?;
        domain.render_origin = plan.source_window.origin.map(|n| n as i32);
        domain.render_extent = plan.source_window.extent;
        MakeupTilePlan::new(
            domain,
            self.boundary,
            &self.makeup,
            self.has_coverage,
            self.producer,
        )
    }
}

/// Original-source tap proof and prepared S6 W remain distinct coordinate domains.
pub struct ProductSourceWindows<'a, 'ctx, C> {
    pub(super) ctx: &'ctx GpuContext,
    pub(super) pool: Rc<RefCell<&'a mut TexturePool>>,
    pub(super) factory: Arc<SourceWindowFactory<'ctx>>,
    pub(super) binding: Rc<RefCell<Option<SourceWindowBinding<'ctx>>>>,
    pub(super) windows: ProductWindows,
    pub(super) original: SourceDescriptor,
    pub(super) geometry: crate::uniforms::geometry::GeometryParams,
    pub(super) warp: Option<GeometryWindowTexture<'a>>,
    pub(super) person: Option<GeometryWindowTexture<'a>>,
    pub(super) optical_lut: Option<OpticalLutBinding<'a>>,
    pub(super) ledger: Arc<dyn CheckpointLedger>,
    pub(super) snapshot: &'a JobSnapshot,
    pub(super) current: &'a C,
}
impl<C: JobSnapshotCurrent> SourceWindowPlanner for ProductSourceWindows<'_, '_, C> {
    fn window(&self, tile: &Tile, source: SourceDescriptor) -> Result<SourceWindow> {
        self.current.check(self.snapshot, ExportPoint::BeforeTile)?;
        ensure!(
            source == self.original,
            "product job original source descriptor differs"
        );
        let plan = self.windows.plan(*tile)?;
        let w = plan.source_window;
        let domain = GeometryWindowDomain {
            geometry: self.geometry,
            render_origin: [w.origin[0] as i32 - 4, w.origin[1] as i32 - 4],
            render_extent: [w.extent[0] + 8, w.extent[1] + 8],
            mip: self.windows.mip,
        };
        let _host = Reservation::new(
            self.ledger.clone(),
            CheckpointMemory {
                host_bytes: 272,
                ..Default::default()
            },
        )?;
        let binding = self.factory.preflight_with_optical(
            self.ctx,
            &mut self.pool.borrow_mut(),
            domain,
            source,
            self.warp,
            self.person,
            self.optical_lut,
            SourceWindowBudget {
                resident_host_bytes: 0,
                host_limit: u64::MAX,
            },
            &AtomicBool::new(false),
        )?;
        self.current.check(self.snapshot, ExportPoint::AfterGpu)?;
        let window = binding.window();
        *self.binding.borrow_mut() = Some(binding);
        Ok(window)
    }
}

/// Bounded original bytes already gathered by ExportJob. No relabelled reference/prepared image.
pub(super) struct GatheredOriginal<'a> {
    pub data: SourceWindowData<'a>,
}
impl SourceReader for GatheredOriginal<'_> {
    fn descriptor(&self) -> SourceDescriptor {
        self.data.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, out: &mut [u8]) -> Result<()> {
        let d = self.data.descriptor;
        let stored = self.data.window;
        ensure!(
            out.len() == w.byte_len(d)?
                && self.data.bytes.len() == stored.byte_len(d)?
                && (0..2).all(|i| w.origin[i] >= stored.origin[i]),
            "original gather layout/origin differs"
        );
        let extent = [w.extent.width, w.extent.height];
        let full = [stored.extent.width, stored.extent.height];
        ensure!(
            (0..2).all(|i| u64::from(w.origin[i]) + u64::from(extent[i])
                <= u64::from(stored.origin[i]) + u64::from(full[i])),
            "original tap window escapes gathered bytes"
        );
        let bpp = d.bytes_per_pixel()? as usize;
        let stride = stored.extent.width as usize * bpp;
        let row = w.extent.width as usize * bpp;
        for (dy, dest) in out.chunks_exact_mut(row).enumerate() {
            let at = (w.origin[1] as usize - stored.origin[1] as usize + dy) * stride
                + (w.origin[0] as usize - stored.origin[0] as usize) * bpp;
            dest.copy_from_slice(&self.data.bytes[at..at + row]);
        }
        Ok(())
    }
}
