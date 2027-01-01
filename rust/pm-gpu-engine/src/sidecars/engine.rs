use crate::{aux::local_controls::MaskMetadata, Inner, WgpuRenderEngine};
use anyhow::{anyhow, Result};
impl WgpuRenderEngine {
    /// Publish (or clear) active advanced local grading records (Point Color / 3D LUT / Detail).
    pub fn set_local_pro_grading(
        &self,
        records: Vec<crate::passes::local_pro_grading::ProGradingRecordGpu>,
        lut_data: Vec<[f32; 4]>,
    ) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        inner.sidecars.replace_local_pro_grading(records, lut_data);
        Ok(())
    }
    /// Publish 110 record-major 256xRGBA LUTs prepared by the shared host CurveBank.
    pub fn set_local_curve_lut(&self, lut: &[[f32; 4]]) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        if let Some(scope) = &inner.private_file_cache {
            scope.check_owner()?;
            scope.sidecars().check_curve_lut(lut)?;
        }
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_local_curves(&self.context, pool, lut)
    }
    /// Atomically replaces a source-owned AI/person semantic bank after peak-budget reservation.
    pub fn set_local_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u32,
        bank: &[u8],
    ) -> Result<()> {
        self.set_mask_bank(
            MaskMetadata {
                width,
                height,
                channels,
            },
            bank,
            false,
        )
    }
    /// Interleaved custom mask channels 1..8. Missing channels retain zero coverage.
    pub fn set_custom_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u32,
        bank: &[u8],
    ) -> Result<()> {
        self.set_mask_bank(
            MaskMetadata {
                width,
                height,
                channels,
            },
            bank,
            true,
        )
    }
    /// Upload packed custom raster mask planes (`pack_raster_planes(...)`) for
    /// `CustomMaskGeometry::Raster` components (Subject / Background / Sky / SmartObject).
    pub fn set_custom_mask_raster_planes(&self, packed_planes: &[u8]) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_custom_rasters(&self.context, pool, packed_planes)
    }
    /// Publish new raster inputs and a matching document without exposing an intermediate bank.
    pub fn publish_custom_masks(
        &self,
        expected_source: (u64, u64),
        document: pm_render_contract::CustomMaskDocument,
        packed_planes: Option<&[u8]>,
        verify: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        self.context.check()?;
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, source, .. } = &mut *inner;
        let source = source.as_ref().ok_or_else(|| anyhow!("custom mask requires a source"))?;
        anyhow::ensure!(source.identity == expected_source, "custom mask source changed");
        sidecars.publish_custom_masks(&self.context, pool, source, document, packed_planes, verify)
    }
    /// Rasterize a persistent source-owned document to a compact 4..=32 channel GPU bank.
    /// Only an explicitly requested diagnostic overlay crosses the GPU boundary.
    pub fn set_custom_mask_document(
        &self,
        document: pm_render_contract::CustomMaskDocument,
        diagnostic_slot: Option<u8>,
        diagnostic_transform: Option<pm_render_contract::AiTransform>,
    ) -> Result<Option<Vec<u8>>> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner {
            sidecars,
            pool,
            source,
            ..
        } = &mut *inner;
        let source = source
            .as_ref()
            .ok_or_else(|| anyhow!("custom document requires a loaded source"))?;
        sidecars.replace_document(
            &self.context,
            pool,
            source,
            document,
            diagnostic_slot,
            diagnostic_transform,
        )
    }
    fn set_mask_bank(&self, metadata: MaskMetadata, bank: &[u8], custom: bool) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, graph, .. } = &mut *inner;
        sidecars.replace_cached(&self.context, pool, metadata, bank, custom, Some(&mut graph.cache))
    }
}
