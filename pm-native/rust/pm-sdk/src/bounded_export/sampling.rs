//! Small read-through SDR blocks; every allocation uses the existing RAW host budget.
use super::*;
use native::ExportRgbaRead;
use pm_engine::backend::raw_owned::{RawHostBudget, RawHostReservation};
use pm_render_contract::RenderExtent;
use std::collections::VecDeque;
pub(crate) const EDGE: u32 = 64;
const BLOCKS: usize = 16;
pub(crate) struct Samples<'a> {
    reader: &'a mut dyn ExportRgbaRead,
    cache: VecDeque<([u32; 2], RenderExtent, Vec<u8>)>,
    _host: RawHostReservation,
}
impl<'a> Samples<'a> {
    pub(crate) fn new(reader: &'a mut dyn ExportRgbaRead, host: &RawHostBudget) -> Result<Self> {
        Ok(Self { reader, cache: VecDeque::with_capacity(BLOCKS),
            _host: host.reserve((BLOCKS * (EDGE * EDGE * 4) as usize + 65536) as u64)? })
    }
    pub(crate) fn extent(&self) -> RenderExtent { self.reader.extent() }
    pub(crate) fn frame(&mut self, origin: [u32; 2], extent: RenderExtent) -> Result<pm_engine::Frame> {
        let mut rgba = vec![0; extent.pixels() as usize * 4];
        self.reader.read(origin, extent, &mut rgba)?;
        Ok(pm_engine::Frame { width: extent.width, height: extent.height, rgba, mip: 0, gpu_ms: 0. })
    }
    pub(crate) fn pixel(&mut self, x: u32, y: u32) -> Result<[u8; 4]> {
        let full = self.extent();
        anyhow::ensure!(x < full.width && y < full.height, "manual source sample outside actual source");
        let origin = [x / EDGE * EDGE, y / EDGE * EDGE];
        let index = match self.cache.iter().position(|block| block.0 == origin) {
            Some(index) => index,
            None => {
                if self.cache.len() == BLOCKS { self.cache.pop_front(); }
                let extent = RenderExtent { width: EDGE.min(full.width - origin[0]), height: EDGE.min(full.height - origin[1]) };
                let mut bytes = vec![0; extent.pixels() as usize * 4];
                self.reader.read(origin, extent, &mut bytes)?;
                self.cache.push_back((origin, extent, bytes));
                self.cache.len() - 1
            }
        };
        let (_, extent, bytes) = &self.cache[index];
        let at = (((y - origin[1]) * extent.width + x - origin[0]) * 4) as usize;
        Ok(bytes[at..at + 4].try_into().unwrap())
    }
    /// Same coordinates, edge clamp and interpolation order as repair::sample_rgb_f32.
    pub(crate) fn rgb(&mut self, x: f32, y: f32) -> Result<[f32; 3]> {
        let full = self.extent();
        let sx = (x - 0.5).clamp(0., (full.width - 1) as f32);
        let sy = (y - 0.5).clamp(0., (full.height - 1) as f32);
        let x0 = sx.floor() as u32; let y0 = sy.floor() as u32;
        let x1 = (x0 + 1).min(full.width - 1); let y1 = (y0 + 1).min(full.height - 1);
        let tx = sx - x0 as f32; let ty = sy - y0 as f32;
        let p = [self.pixel(x0, y0)?, self.pixel(x1, y0)?, self.pixel(x0, y1)?, self.pixel(x1, y1)?];
        let mut out = [0.; 3];
        for c in 0..3 {
            let top = p[0][c] as f32 + (p[1][c] as f32 - p[0][c] as f32) * tx;
            let bot = p[2][c] as f32 + (p[3][c] as f32 - p[2][c] as f32) * tx;
            out[c] = (top + (bot - top) * ty) * (1. / 255.);
        }
        Ok(out)
    }
}
