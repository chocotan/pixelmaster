//! Output-to-source geometry mapping, displacement-block acceleration, and relative preview grids.

mod disp_stats;
mod mapper;
mod relative_grid;

#[cfg(test)]
use anyhow::Result;
#[cfg(test)]
use pm_engine::AdjustParams;

pub(crate) use mapper::OutputToSourceMapper;
pub(crate) use relative_grid::{
    compute_relative_warp_grid, compute_relative_warp_grid_cached_768,
    compute_relative_warp_grid_with_support, warp_rgba8_by_relative_grid,
};

#[cfg(test)]
mod tests;
