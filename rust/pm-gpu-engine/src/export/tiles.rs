use super::Halo;
use anyhow::{ensure, Context, Result};
use pm_render_contract::{RenderExtent, RenderRegion};

pub const DEFAULT_CORE_EDGE: u32 = 2048;

/// Select the initial bounded export tile core edge (`2048 -> 1024 -> 512 -> 256`) based on
/// the GPU tier and current physical free VRAM.
pub fn adaptive_core_edge(
    physical_free_bytes: Option<u64>,
    tier: &pm_render_contract::gpu_budget::GpuBudgetTierConfig,
) -> u32 {
    tier.export_vram_plan(physical_free_bytes)
        .tile_edge
        .clamp(1, DEFAULT_CORE_EDGE)
}

/// Step down a bounded export tile core edge along the power-of-two ladder
/// (`2048 -> 1024 -> 512 -> 256 -> 128 -> 64`) under VRAM pressure.
pub const fn step_down_core_edge(edge: u32) -> Option<u32> {
    if edge > 1024 {
        Some(1024)
    } else if edge > 512 {
        Some(512)
    } else if edge > 256 {
        Some(256)
    } else if edge > 128 {
        Some(128)
    } else if edge > 64 {
        Some(64)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Tile {
    pub index: u64,
    pub region: RenderRegion,
    /// Signed global canvas pixel indices; halos extend past the outer canvas edges.
    pub render_origin: [i64; 2],
    pub render_extent: RenderExtent,
    pub core_offset: [u32; 2],
}

impl Tile {
    pub fn validate(self) -> Result<()> {
        self.region.validate()?;
        let h = self.region.halo;
        ensure!(
            self.core_offset == [h, h]
                && self.render_origin
                    == [
                        i64::from(self.region.origin_x) - i64::from(h),
                        i64::from(self.region.origin_y) - i64::from(h)
                    ]
                && self.render_extent
                    == RenderExtent::preview(
                        self.region.extent.width + 2 * h,
                        self.region.extent.height + 2 * h
                    )?,
            "inconsistent tile halo geometry"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TilePlan {
    canvas: RenderExtent,
    roi_origin: [u32; 2],
    roi_extent: RenderExtent,
    core_edge: u32,
    halo: Halo,
    grid: [u32; 2],
}

impl TilePlan {
    pub fn new(canvas: RenderExtent, core_edge: u32, halo: Halo) -> Result<Self> {
        Self::roi(canvas, [0, 0], canvas, core_edge, halo)
    }

    pub fn roi(
        canvas: RenderExtent,
        origin: [u32; 2],
        extent: RenderExtent,
        core_edge: u32,
        halo: Halo,
    ) -> Result<Self> {
        RenderExtent::source(canvas.width, canvas.height)?;
        RenderExtent::source(extent.width, extent.height)?;
        ensure!(
            origin[0]
                .checked_add(extent.width)
                .is_some_and(|end| end <= canvas.width)
                && origin[1]
                    .checked_add(extent.height)
                    .is_some_and(|end| end <= canvas.height),
            "ROI exceeds export canvas"
        );
        ensure!(
            (1..=DEFAULT_CORE_EDGE).contains(&core_edge),
            "export core edge must be 1..={DEFAULT_CORE_EDGE}"
        );
        let padded = core_edge
            .checked_add(halo.radius().checked_mul(2).context("halo overflow")?)
            .context("tile extent overflow")?;
        RenderExtent::preview(padded, padded)?;
        Ok(Self {
            canvas,
            roi_origin: origin,
            roi_extent: extent,
            core_edge,
            halo,
            grid: [
                extent.width.div_ceil(core_edge),
                extent.height.div_ceil(core_edge),
            ],
        })
    }

    pub const fn canvas(self) -> RenderExtent {
        self.canvas
    }
    pub const fn roi_origin(self) -> [u32; 2] {
        self.roi_origin
    }
    pub const fn output_extent(self) -> RenderExtent {
        self.roi_extent
    }
    pub const fn core_edge(self) -> u32 {
        self.core_edge
    }
    pub const fn halo(self) -> Halo {
        self.halo
    }
    pub const fn grid(self) -> [u32; 2] {
        self.grid
    }
    pub const fn tile_count(self) -> u64 {
        self.grid[0] as u64 * self.grid[1] as u64
    }

    pub fn tile(self, index: u64) -> Result<Tile> {
        ensure!(index < self.tile_count(), "tile index outside plan");
        let x = u32::try_from(index % u64::from(self.grid[0]))?
            .checked_mul(self.core_edge)
            .context("tile x overflow")?;
        let y = u32::try_from(index / u64::from(self.grid[0]))?
            .checked_mul(self.core_edge)
            .context("tile y overflow")?;
        let extent = RenderExtent::preview(
            self.core_edge.min(self.roi_extent.width - x),
            self.core_edge.min(self.roi_extent.height - y),
        )?;
        let x = x
            .checked_add(self.roi_origin[0])
            .context("ROI tile x overflow")?;
        let y = y
            .checked_add(self.roi_origin[1])
            .context("ROI tile y overflow")?;
        let h = self.halo.radius();
        let region =
            RenderRegion::export_tile(extent, x, y, self.canvas.width, self.canvas.height, h)?;
        Ok(Tile {
            index,
            region,
            render_origin: [i64::from(x) - i64::from(h), i64::from(y) - i64::from(h)],
            render_extent: RenderExtent::preview(extent.width + 2 * h, extent.height + 2 * h)?,
            core_offset: [h, h],
        })
    }

    /// Lazy grid: even 100MP with one-pixel cores allocates no tile list.
    pub fn tiles(self) -> impl Iterator<Item = Tile> {
        (0..self.tile_count()).map(move |index| self.tile(index).expect("validated tile plan"))
    }
}
