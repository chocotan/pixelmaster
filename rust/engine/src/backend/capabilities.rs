//! Consumer-specific operations on a borrowed renderer. Keep the existing
//! RenderBackend implementation contract, including custom backend fallbacks.
use super::RenderBackend;
use crate::{AdjustParams, Frame};
use anyhow::{ensure, Result};
use pm_render_contract::{
    geometry::{FaceSurgeryPlan, SubjectRegions, WarpFieldView, WarpSampling},
    GpuIdentity, RenderExtent, ViewportRect,
};
use std::sync::Arc;

/// One tightly packed RGBA8 read. A scaled region keeps its origin in the
/// supplied display canvas even when the caller splits it into smaller reads.
pub trait RegionReader {
    fn read_region(
        &self,
        rect: ViewportRect,
        canvas: Option<[u32; 2]>,
        params: &AdjustParams,
    ) -> Result<Frame>;
}

impl<T: RenderBackend + ?Sized> RegionReader for T {
    fn read_region(
        &self,
        rect: ViewportRect,
        canvas: Option<[u32; 2]>,
        params: &AdjustParams,
    ) -> Result<Frame> {
        let ViewportRect {
            x,
            y,
            width,
            height,
        } = rect;
        let frame = match canvas {
            Some([w, h]) => self.render_scaled_region_rgba(w, h, x, y, width, height, params),
            None => self.render_region_rgba(x, y, width, height, params),
        }?;
        let expected = RenderExtent::unchecked(width, height).rgba8_bytes()?;
        ensure!(
            (frame.width, frame.height) == (width, height) && frame.rgba.len() == expected,
            "backend RGBA8 region does not match the requested {width}x{height} extent"
        );
        Ok(frame)
    }
}

/// Publish a complete S1 geometry result. The device identity accompanies
/// a native readback so it cannot be mistaken for another device's field.
pub trait WarpPublisher {
    fn clear_warp(&self) -> Result<()>;
    fn publish_dense_field(
        &self,
        size: [u32; 2],
        xy: &[f32],
        regions: &SubjectRegions,
    ) -> Result<()>;
    fn publish_surgery_field(
        &self,
        plan: Arc<FaceSurgeryPlan>,
        regions: &SubjectRegions,
    ) -> Result<(Arc<[f32]>, &GpuIdentity)>;
}

impl<T: RenderBackend + ?Sized> WarpPublisher for T {
    fn clear_warp(&self) -> Result<()> {
        self.set_warp_field(1, 1, &[0., 0.])
    }

    fn publish_dense_field(
        &self,
        size: [u32; 2],
        xy: &[f32],
        regions: &SubjectRegions,
    ) -> Result<()> {
        let sampling = if regions.is_empty() {
            WarpSampling::WholeImage
        } else {
            WarpSampling::Subject
        };
        self.set_dense_warp_with_regions(WarpFieldView { size, xy, sampling }, regions)
    }

    fn publish_surgery_field(
        &self,
        plan: Arc<FaceSurgeryPlan>,
        regions: &SubjectRegions,
    ) -> Result<(Arc<[f32]>, &GpuIdentity)> {
        let [width, height] = plan.field_size();
        let xy = self.set_face_surgery_plan_with_regions(plan, regions)?;
        ensure!(
            (width as usize)
                .checked_mul(height as usize)
                .and_then(|pixels| pixels.checked_mul(2))
                == Some(xy.len()),
            "HeadNarrow: invalid GPU readback size"
        );
        Ok((xy, self.backend_identity()))
    }
}
