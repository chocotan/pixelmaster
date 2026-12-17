//! Warp construction has no AdjustParams: SDK targets/flows already contain adjustments.
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WarpBuildParams {
    pub source_size: [u32; 2],
    /// Output texture size; a region of grid_size starting at grid_origin.
    pub field_size: [u32; 2],
    pub grid_size: [u32; 2],
    pub grid_origin: [u32; 2],
}

impl WarpBuildParams {
    pub fn new(source_size: [u32; 2], field_size: [u32; 2]) -> Self {
        Self { source_size, field_size, grid_size: field_size, grid_origin: [0; 2] }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.source_size.iter().all(|&n| n > 0 && n <= i32::MAX as u32), "invalid warp source extent");
        ensure!(self.grid_size.iter().all(|&n| n > 0 && n <= 4096), "invalid warp grid extent");
        for i in 0..2 {
            ensure!(self.field_size[i] > 0 && self.grid_origin[i].checked_add(self.field_size[i]).is_some_and(|n| n <= self.grid_size[i]), "warp region exceeds grid");
        }
        Ok(())
    }

    pub fn words(&self, anchor_count: u32, row_pairs: u32) -> [u32; 12] {
        [self.source_size[0], self.source_size[1], self.field_size[0], self.field_size[1],
         self.grid_size[0], self.grid_size[1], self.grid_origin[0], self.grid_origin[1],
         anchor_count, row_pairs, 0, 0]
    }
}
