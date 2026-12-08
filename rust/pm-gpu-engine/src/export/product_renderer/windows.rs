use crate::{export::{Tile},
    passes::{beauty_makeup::{MakeupBoundary, MakeupParams, MakeupTileDomain, MakeupTilePlan, MakeupTileProducerKey},
    s1_geometry::window::WholeSourceMip}};
use anyhow::{ensure, Result};

/// S6 derives the REAL upstream S4/S5 source W before any gather. Pixel math is unchanged.
#[derive(Clone)]
pub struct ProductWindows {
    pub full_source: [u32;2], pub full_canvas: [u32;2], pub mip: WholeSourceMip,
    pub boundary: MakeupBoundary, pub makeup: MakeupParams, pub has_coverage: bool,
    pub producer: MakeupTileProducerKey,
}
impl ProductWindows {
    pub fn plan(&self, tile: Tile) -> Result<MakeupTilePlan> {
        tile.validate()?;
        ensure!(tile.region.halo == 0 && [tile.region.canvas_width,tile.region.canvas_height] == self.full_canvas,
            "product tiles must use core-only global output coordinates");
        let mut domain = MakeupTileDomain { full_source:self.full_source,full_canvas:self.full_canvas,mip_extent:self.mip.extent,
            mip_level:self.mip.level,output_origin:[tile.region.origin_x,tile.region.origin_y],
            output_extent:[tile.region.extent.width,tile.region.extent.height],render_origin:[0,0],
            render_extent:self.full_canvas,tile_id:tile.index };
        let plan = MakeupTilePlan::new(domain,self.boundary,&self.makeup,self.has_coverage,self.producer)?;
        domain.render_origin = plan.source_window.origin.map(|n|n as i32);
        domain.render_extent = plan.source_window.extent;
        MakeupTilePlan::new(domain,self.boundary,&self.makeup,self.has_coverage,self.producer)
    }
}
