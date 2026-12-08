//! Sequential full-image manual semantics over bounded sealed SDR windows.
use super::*;
use native::{ExportRgbaRaster, ExportRgbaRead};
use pm_engine::backend::raw_owned::RawHostBudget;
use sampling::Samples;

pub(super) fn finish(current: &Current<'_, '_>, raster: &mut dyn ExportRgbaRaster) -> Result<()> {
    current.check()?;
    let sdk = current.session.borrow();
    let budget = sdk.sync.raw_owned.export_budget();
    apply(&sdk.tools, &budget.host, raster)?;
    current.check()
}
pub(crate) fn apply(tools: &ManualToolsState, host: &RawHostBudget, raster: &mut dyn ExportRgbaRaster) -> Result<()> {
    for index in 0..tools.repair.export_operations() {
        // Resolve a legal auto-source once against this exact globally repaired input;
        // job-local preparation leaves accepted tool/source/cache owners unchanged on failure.
        let prepared = {
            let mut source = Samples::new(raster, host)?;
            repair::bounded::Prepared::new(tools.repair.export_stroke(index), &mut source, host)?
        };
        raster.transform(&mut |reader, origin, extent| {
            let mut source = Samples::new(reader, host)?;
            let mut frame = source.frame(origin, extent)?;
            tools.repair.apply_export(index, &prepared, &mut source, origin, &mut frame)?;
            Ok(frame)
        })?;
    }
    if tools.liquify.is_active() {
        raster.transform(&mut |reader, origin, extent| {
            let mut source = Samples::new(reader, host)?;
            let full = source.extent();
            let rgba = tools.liquify.warp_rgba_sampled(origin, [extent.width, extent.height],
                [full.width, full.height], |x, y| source.pixel(x, y))?;
            Ok(pm_engine::Frame { width: extent.width, height: extent.height, rgba, mip: 0, gpu_ms: 0. })
        })?;
    }
    Ok(())
}

/// CPU-only fixture implementation of the same engine window/transform boundary.
#[cfg(test)]
pub(crate) struct MemoryRaster { pub(crate) width: u32, pub(crate) height: u32, pub(crate) pixels: Vec<u8> }
#[cfg(test)]
impl ExportRgbaRead for MemoryRaster {
    fn extent(&self) -> pm_render_contract::RenderExtent { pm_render_contract::RenderExtent { width: self.width, height: self.height } }
    fn read(&mut self, [x, y]: [u32; 2], extent: pm_render_contract::RenderExtent, out: &mut [u8]) -> Result<()> {
        anyhow::ensure!(x + extent.width <= self.width && y + extent.height <= self.height
            && out.len() == extent.pixels() as usize * 4, "CPU fixture source window differs");
        for (dy, row) in out.chunks_exact_mut(extent.width as usize * 4).enumerate() {
            let start = (((y + dy as u32) * self.width + x) * 4) as usize;
            row.copy_from_slice(&self.pixels[start..start + row.len()]);
        }
        Ok(())
    }
}
#[cfg(test)]
impl ExportRgbaRaster for MemoryRaster {
    fn transform(&mut self, render: &mut dyn FnMut(&mut dyn ExportRgbaRead, [u32; 2], pm_render_contract::RenderExtent) -> Result<pm_engine::Frame>) -> Result<()> {
        let mut next = vec![0; self.pixels.len()];
        for y in (0..self.height).step_by(512) { for x in (0..self.width).step_by(512) {
            let extent = pm_render_contract::RenderExtent { width: 512.min(self.width - x), height: 512.min(self.height - y) };
            let frame = render(self, [x, y], extent)?;
            for (dy, row) in frame.rgba.chunks_exact(extent.width as usize * 4).enumerate() {
                let start = (((y + dy as u32) * self.width + x) * 4) as usize;
                next[start..start + row.len()].copy_from_slice(row);
            }
        }}
        self.pixels = next;
        Ok(())
    }
}
