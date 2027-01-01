//! GPU retouch delta sequence builder & single-submission compositor bridge.

mod blend_policy;
mod display_residual;
mod execute;
mod hd_roi;
mod protection;
#[cfg(feature = "wgpu-backend")]
mod trace;
#[cfg(feature = "wgpu-backend")]
pub(super) mod zoom;
#[cfg(test)]
mod tests;

// Explicit imports retained for `trace.rs` (`use super::*;`).
#[cfg(feature = "wgpu-backend")]
use anyhow::Result;
#[cfg(feature = "wgpu-backend")]
use pm_engine::backend::{RetouchAtlasHostSlices, RetouchPatchDesc};
#[cfg(feature = "wgpu-backend")]
use std::fs;
#[cfg(feature = "wgpu-backend")]
use std::path::{Path, PathBuf};

#[cfg(feature = "wgpu-backend")]
use crate::retouch::Cache;
#[cfg(feature = "wgpu-backend")]
use crate::Frame;

pub(super) use blend_policy::can_use_gpu_composite;
#[cfg(test)]
pub(super) use display_residual::{project_display_residual, project_region_residual};
pub(super) use display_residual::{
    project_display_residual_with_hd_rois, project_region_residual_with_prepared_hd_rois,
};
pub(in crate::retouch) use hd_roi::{prepare_hd_rois, PreparedHdRoi};
pub(super) use execute::{
    apply_stage_to_cpu_input, execute_gpu_composite, materialize_gpu512_stages,
};
pub(super) use protection::{prepare_protection, ProtectionCache};
#[cfg(all(test, feature = "wgpu-backend"))]
pub(super) use protection::prepare_makeup_protect_assets;
pub(super) use hd_roi::{
    add_hd_roi_hf_into_patch, flyaway_guide, high_res_roi_details, high_res_stage_detail,
};
