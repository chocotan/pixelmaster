use super::Tile;
use anyhow::{ensure, Context, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sampling {
    Bilinear,
    CatmullRom,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceDescriptor {
    pub extent: RenderExtent,
    pub identity: (u64, u64),
    pub encoding: SourceEncoding,
    pub element_type: ElementType,
}

impl SourceDescriptor {
    pub fn validate(self) -> Result<()> {
        RenderExtent::source(self.extent.width, self.extent.height)?;
        ensure!(
            self.identity.0 != 0 && self.identity.1 != 0,
            "source identity must be nonzero"
        );
        self.bytes_per_pixel()?;
        Ok(())
    }
    pub fn bytes_per_pixel(self) -> Result<u64> {
        Ok(match self.element_type {
            ElementType::F16 => 8,
            ElementType::F32 => 16,
            _ => anyhow::bail!("export source must be straight RGBA f16 or f32"),
        })
    }
}

/// Clipped source-space texels. Sampling clamps in FULL-source space before subtracting origin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceWindow {
    pub origin: [u32; 2],
    pub extent: RenderExtent,
}

impl SourceWindow {
    /// Bounds are continuous full-source pixel indices after ALL geometry/displacement/effect taps.
    /// Nonlinear adapters must supply conservative extrema, not merely four transformed corners.
    pub fn from_sample_bounds(
        source: RenderExtent,
        min: [f64; 2],
        max: [f64; 2],
        sampling: Sampling,
    ) -> Result<Self> {
        RenderExtent::source(source.width, source.height)?;
        ensure!(
            min.into_iter().chain(max).all(f64::is_finite) && (0..2).all(|i| min[i] <= max[i]),
            "invalid source sample bounds"
        );
        let low = if sampling == Sampling::CatmullRom {
            1.0
        } else {
            0.0
        };
        let high = if sampling == Sampling::CatmullRom {
            2.0
        } else {
            1.0
        };
        let full = [source.width, source.height];
        let origin = std::array::from_fn(|i| {
            (min[i].floor() - low).clamp(0.0, f64::from(full[i] - 1)) as u32
        });
        let end: [u32; 2] = std::array::from_fn(|i| {
            (max[i].floor() + high).clamp(0.0, f64::from(full[i] - 1)) as u32 + 1
        });
        Ok(Self {
            origin,
            extent: RenderExtent::source(end[0] - origin[0], end[1] - origin[1])?,
        })
    }

    pub fn validate(self, source: RenderExtent) -> Result<()> {
        RenderExtent::source(source.width, source.height)?;
        RenderExtent::source(self.extent.width, self.extent.height)?;
        self.validate_bounds(source)
    }
    /// Packed intermediate planes can exceed the source pixel cap after native padding.
    pub(crate) fn validate_bounds(self, plane: RenderExtent) -> Result<()> {
        ensure!(
            plane.width > 0 && plane.height > 0 && self.extent.width > 0 && self.extent.height > 0,
            "empty plane/window extent"
        );
        ensure!(
            self.origin[0]
                .checked_add(self.extent.width)
                .is_some_and(|v| v <= plane.width)
                && self.origin[1]
                    .checked_add(self.extent.height)
                    .is_some_and(|v| v <= plane.height),
            "source window exceeds source"
        );
        Ok(())
    }
    pub fn byte_len(self, source: SourceDescriptor) -> Result<usize> {
        self.validate(source.extent)?;
        usize::try_from(
            self.extent
                .pixels()
                .checked_mul(source.bytes_per_pixel()?)
                .context("source window byte overflow")?,
        )
        .context("source window exceeds address space")
    }
}

pub trait SourceWindowPlanner {
    fn window(&self, tile: &Tile, source: SourceDescriptor) -> Result<SourceWindow>;
}

/// The same normalized canvas UV -> full-source boundary affine used by GeometryParams.
/// This planner covers affine geometry only; use an explicit planner for lens/warp/bokeh taps.
#[derive(Clone, Copy, Debug)]
pub struct AffineSource {
    affine: [f32; 6],
    sampling: Sampling,
}

impl AffineSource {
    pub fn new(affine: [f32; 6], sampling: Sampling) -> Result<Self> {
        ensure!(
            affine.into_iter().all(f32::is_finite),
            "non-finite source affine"
        );
        let a = affine.map(f64::from);
        ensure!(a[0] * a[4] - a[1] * a[3] != 0.0, "singular source affine");
        Ok(Self { affine, sampling })
    }
    pub const fn affine(self) -> [f32; 6] {
        self.affine
    }
}

impl SourceWindowPlanner for AffineSource {
    fn window(&self, tile: &Tile, source: SourceDescriptor) -> Result<SourceWindow> {
        source.validate()?;
        tile.validate()?;
        let a = self.affine.map(f64::from);
        let first = tile.render_origin.map(|v| v as f64 + 0.5);
        let last = [
            first[0] + f64::from(tile.render_extent.width - 1),
            first[1] + f64::from(tile.render_extent.height - 1),
        ];
        let u = [
            first[0] / f64::from(tile.region.canvas_width),
            last[0] / f64::from(tile.region.canvas_width),
        ];
        let v = [
            first[1] / f64::from(tile.region.canvas_height),
            last[1] / f64::from(tile.region.canvas_height),
        ];
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        for x in u {
            for y in v {
                for axis in 0..2 {
                    let i = axis * 3;
                    let p = a[i] * x + a[i + 1] * y + a[i + 2] - 0.5;
                    // Includes shader f32 UV/multiply/add rounding, even for large cancelling affines.
                    let error = 8.0
                        * f64::from(f32::EPSILON)
                        * (a[i].abs() * x.abs() + a[i + 1].abs() * y.abs() + a[i + 2].abs() + 1.0);
                    min[axis] = min[axis].min(p - error);
                    max[axis] = max[axis].max(p + error);
                }
            }
        }
        SourceWindow::from_sample_bounds(source.extent, min, max, self.sampling)
    }
}

pub struct SourceWindowData<'a> {
    pub descriptor: SourceDescriptor,
    pub window: SourceWindow,
    /// Tight rows; native scalar bytes copied without a conversion or gamma transform.
    pub bytes: &'a [u8],
}

pub trait SourceReader {
    fn descriptor(&self) -> SourceDescriptor;
    fn read_window(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()>;
}

/// Borrow the existing host source; never upload or clone the full source.
pub struct SliceSource<'a> {
    descriptor: SourceDescriptor,
    bytes: &'a [u8],
    row_bytes: usize,
}

impl<'a> SliceSource<'a> {
    pub fn new(descriptor: SourceDescriptor, bytes: &'a [u8], row_bytes: usize) -> Result<Self> {
        descriptor.validate()?;
        let tight =
            usize::try_from(u64::from(descriptor.extent.width) * descriptor.bytes_per_pixel()?)?;
        let required = row_bytes
            .checked_mul(descriptor.extent.height as usize - 1)
            .and_then(|n| n.checked_add(tight))
            .context("source stride overflow")?;
        let full_stride_len = row_bytes
            .checked_mul(descriptor.extent.height as usize)
            .context("source stride overflow")?;
        ensure!(
            row_bytes >= tight && (required..=full_stride_len).contains(&bytes.len()),
            "source length/stride mismatch"
        );
        Ok(Self {
            descriptor,
            bytes,
            row_bytes,
        })
    }
}

#[cfg(test)]
#[path = "../../tests/moisture_pyramid/plane_bounds.rs"]
mod plane_bounds_tests;

impl SourceReader for SliceSource<'_> {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()> {
        ensure!(
            destination.len() == window.byte_len(self.descriptor)?,
            "gather destination length mismatch"
        );
        let bpp = usize::try_from(self.descriptor.bytes_per_pixel()?)?;
        let row = window.extent.width as usize * bpp;
        for (y, out) in destination.chunks_exact_mut(row).enumerate() {
            let offset =
                (window.origin[1] as usize + y) * self.row_bytes + window.origin[0] as usize * bpp;
            out.copy_from_slice(&self.bytes[offset..offset + row]);
        }
        Ok(())
    }
}
