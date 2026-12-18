//! Output-to-source geometry mapping, displacement-block acceleration, and relative preview grids.

mod disp_stats;
mod mapper;
mod relative_grid;

#[cfg(test)]
use anyhow::Result;
#[cfg(test)]
use pm_engine::AdjustParams;

pub(crate) use mapper::OutputToSourceMapper;
#[cfg(test)]
pub(crate) use relative_grid::compute_relative_warp_grid;
pub(crate) use relative_grid::{
    compute_relative_warp_grid_cached_768_with_optical, compute_relative_warp_grid_with_support,
    compute_relative_warp_grid_with_support_and_optical, warp_rgba8_by_relative_grid,
};

#[cfg(test)]
mod tests;
