//! Tile IO for the same source-oriented pyramid as the resident byte pass.
//! Keep each RGBA tuple intact, including the original-source UV in SourceFields.
use super::{SourceDescriptor, SourceReader, SourceWindow, VerifiedReader};
use anyhow::{ensure, Result};
use pm_render_contract::ElementType;

pub(super) struct MoistureAxes<'a> {
    inner: &'a mut dyn VerifiedReader,
    axes: u32,
}

impl<'a> MoistureAxes<'a> {
    pub(super) fn source(inner: &'a mut dyn VerifiedReader, axes: u32) -> Self {
        Self { inner, axes }
    }

    pub(super) fn display(inner: &'a mut dyn VerifiedReader, axes: u32) -> Self {
        // Inverting a transposition exchanges the two reversal flags.
        let axes = if axes & 4 == 0 {
            axes
        } else {
            4 | ((axes & 1) << 1) | ((axes & 2) >> 1)
        };
        Self { inner, axes }
    }
}

impl VerifiedReader for MoistureAxes<'_> {
    fn verify(&self) -> Result<()> {
        self.inner.verify()
    }
}

impl SourceReader for MoistureAxes<'_> {
    fn descriptor(&self) -> SourceDescriptor {
        let mut d = self.inner.descriptor();
        if self.axes & 4 != 0 {
            std::mem::swap(&mut d.extent.width, &mut d.extent.height);
        }
        d
    }

    fn read_window(&mut self, window: SourceWindow, dst: &mut [u8]) -> Result<()> {
        if self.axes == 0 {
            return self.inner.read_window(window, dst);
        }
        let d = self.inner.descriptor();
        window.validate(self.descriptor().extent)?;
        let stride = match d.element_type {
            ElementType::U8 => 4,
            ElementType::F32 => 16,
            _ => anyhow::bail!("unexpected S3 moisture tile format"),
        };
        ensure!(
            dst.len() == window.extent.pixels() as usize * stride,
            "moisture tile length"
        );
        let transpose = self.axes & 4 != 0;
        let mirror_x = self.axes & 1 != 0;
        let mirror_y = self.axes & 2 != 0;
        let mut tile = window;
        if transpose {
            tile.origin.swap(0, 1);
            std::mem::swap(&mut tile.extent.width, &mut tile.extent.height);
        }
        if mirror_x {
            tile.origin[0] = d.extent.width - tile.origin[0] - tile.extent.width;
        }
        if mirror_y {
            tile.origin[1] = d.extent.height - tile.origin[1] - tile.extent.height;
        }
        let mut src = vec![0u8; dst.len()];
        self.inner.read_window(tile, &mut src)?;
        let w = tile.extent.width as usize;
        let h = tile.extent.height as usize;
        for (y, row) in dst
            .chunks_exact_mut(window.extent.width as usize * stride)
            .enumerate()
        {
            for (x, pixel) in row.chunks_exact_mut(stride).enumerate() {
                let (u, v) = if transpose { (y, x) } else { (x, y) };
                let col = if mirror_x { w - 1 - u } else { u };
                let line = if mirror_y { h - 1 - v } else { v };
                let i = (line * w + col) * stride;
                pixel.copy_from_slice(&src[i..i + stride]);
            }
        }
        Ok(())
    }
}
