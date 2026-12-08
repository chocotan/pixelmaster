use crate::{Inner, WgpuRenderEngine};
use anyhow::{anyhow, Context, Result};
impl WgpuRenderEngine {
    pub fn set_warp_field(&self, width: u32, height: u32, xy: &[f32]) -> Result<()> {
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
        sidecars.replace_warp(&self.context, pool, width, height, xy)
    }
    pub fn set_geometry_anchors(&self, faces: &[[[f32; 4]; 64]]) -> Result<()> {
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
