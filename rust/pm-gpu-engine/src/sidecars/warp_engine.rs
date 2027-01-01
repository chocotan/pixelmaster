use crate::{Inner, WgpuRenderEngine};
use anyhow::{anyhow, Context, Result};
use pm_render_contract::gpu_abi::warp_mode_b::AnchorTable;
use pm_render_contract::geometry::{SubjectRegions, WarpFieldView};
impl WgpuRenderEngine {
    pub fn set_warp_field(&self, width: u32, height: u32, xy: &[f32]) -> Result<()> {
        self.set_dense_warp(WarpFieldView {
            size: [width, height], xy, sampling: Default::default(),
        })
    }
    pub fn set_dense_warp(&self, field: WarpFieldView<'_>) -> Result<()> {
        self.set_dense_warp_with_regions(field, &SubjectRegions::default())
    }
    pub fn set_dense_warp_with_regions(
        &self,
        field: WarpFieldView<'_>,
        regions: &SubjectRegions,
    ) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        inner
            .source
            .as_ref()
            .context("warp requires a loaded source")?;
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_warp(&self.context, pool, field, regions)
    }
    pub fn set_geometry_anchors(&self, faces: &[AnchorTable]) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let source = inner
            .source
            .as_ref()
            .context("geometry requires a loaded source")?;
        let size = [source.width, source.height];
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_anchors(&self.context, pool, size, faces)
    }
    pub fn has_geometry_sidecar(&self) -> Result<bool> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        Ok(inner.sidecars.has_warp())
    }
}
