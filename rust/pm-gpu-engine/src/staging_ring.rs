use anyhow::{anyhow, ensure, Context, Result};

struct Slot {
    buffer: wgpu::Buffer,
    device: wgpu::Device,
    capacity: u64,
}

#[derive(Default)]
pub struct StagingRing {
    slots: [Option<Slot>; 2],
    next: usize,
    readback_ms_total: f64,
}

/// Four-byte compatibility wrapper; this does not infer an export format.
pub fn padded_bytes_per_row(width: u32) -> Result<u32> {
    padded_bytes_per_row_for_format(width, wgpu::TextureFormat::Rgba8Unorm)
}

fn pixel_bytes(format: wgpu::TextureFormat) -> Result<u32> {
    use wgpu::TextureFormat::*;
    ensure!(
        matches!(format, Rgba8Unorm | Rgba8UnormSrgb | Rgba8Uint | Bgra8Unorm
            | Bgra8UnormSrgb | R32Float | Rg32Float | Rgba16Float | Rgba32Float),
        "unsupported readback texture format: {format:?}"
    );
    format.block_copy_size(Some(wgpu::TextureAspect::All))
        .context("texture format has no color copy footprint")
}

/// Native bytes only: RGBA/BGRA8, R32Float, RG32Float, RGBA16Float and RGBA32Float.
/// No normalization, channel swizzle, fp16 conversion or export interpretation.
pub fn padded_bytes_per_row_for_format(width: u32, format: wgpu::TextureFormat) -> Result<u32> {
    ensure!(width > 0, "zero readback width");
    let bytes = width.checked_mul(pixel_bytes(format)?).context("readback row size overflow")?;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    bytes.checked_add(alignment - 1)
        .map(|bytes| bytes & !(alignment - 1))
        .context("aligned row size overflow")
}

struct Layout {
    row: usize,
    padded: u32,
    size: u64,
    output: usize,
}

impl Layout {
    fn new(width: u32, height: u32, format: wgpu::TextureFormat) -> Result<Self> {
        ensure!(height > 0, "zero readback height");
        let padded = padded_bytes_per_row_for_format(width, format)?;
        let row = u64::from(width) * u64::from(pixel_bytes(format)?);
        let size = u64::from(padded).checked_mul(u64::from(height))
            .context("readback buffer size overflow")?;
        let output = row.checked_mul(u64::from(height))
            .and_then(|bytes| usize::try_from(bytes).ok())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .context("readback output size overflow")?;
        Ok(Self { row: usize::try_from(row)?, padded, size, output })
    }
}

/// Full padded allocation, including the last row, for a four-byte texture.
pub fn bytes_for_extent(width: u32, height: u32) -> Result<u64> {
    bytes_for_extent_for_format(width, height, wgpu::TextureFormat::Rgba8Unorm)
}

pub fn bytes_for_extent_for_format(width: u32, height: u32, format: wgpu::TextureFormat) -> Result<u64> {
    Ok(Layout::new(width, height, format)?.size)
}

impl StagingRing {
    pub fn projected_bytes(&self, width: u32, height: u32) -> Result<u64> {
        self.projected_bytes_for_format(width, height, wgpu::TextureFormat::Rgba8Unorm)
    }

    /// Reserve this TOTAL on the owning TexturePool before calling read_texture.
    pub fn projected_bytes_for_format(&self, width: u32, height: u32, format: wgpu::TextureFormat) -> Result<u64> {
        let required = bytes_for_extent_for_format(width, height, format)?;
        let existing = self.slots[self.next]
            .as_ref()
            .map_or(0, |slot| slot.capacity);
        self.allocated_bytes().checked_sub(existing)
            .and_then(|other| other.checked_add(existing.max(required)))
            .context("staging ring capacity overflow")
    }

    pub(crate) fn read_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        ensure!(pixel_bytes(texture.format())? == 4, "read_rgba requires a four-byte texture");
        self.read_texture(device, queue, encoder, texture, width, height)
    }

    /// Synchronous, bit-preserving read of mip 0 / layer 0, with row padding removed.
    /// Layout comes from texture.format(); the caller pre-reserves projected_bytes_for_format.
    pub fn read_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let layout = Layout::new(width, height, texture.format())?;
        ensure!(texture.dimension() == wgpu::TextureDimension::D2
            && texture.sample_count() == 1
            && texture.usage().contains(wgpu::TextureUsages::COPY_SRC),
            "readback requires a single-sampled COPY_SRC 2D texture");
        ensure!(width <= texture.width() && height <= texture.height(), "readback extent exceeds texture");
        let size = layout.size;
        ensure!(
            size <= device.limits().max_buffer_size,
            "readback exceeds adapter buffer limit"
        );
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(layout.output).context("readback output allocation failed")?;
        let slot_index = self.next;
        self.next = (self.next + 1) % 2;
        if self.slots[slot_index]
            .as_ref()
            .is_none_or(|slot| slot.device != *device || slot.capacity < size)
        {
            self.slots[slot_index] = None;
            self.slots[slot_index] = Some(Slot {
                device: device.clone(),
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("PixelMaster staging ring"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                capacity: size,
            });
        }
        let slot = self.slots[slot_index].as_ref().unwrap();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &slot.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(layout.padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let readback_started=std::time::Instant::now();
        queue.submit(Some(encoder.finish()));
        let slice = slot.buffer.slice(..size);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::Maintain::Wait);
        receiver
            .recv()
            .map_err(|_| anyhow!("readback callback disconnected"))??;
        let mapped = slice.get_mapped_range();
        for row in mapped.chunks_exact(layout.padded as usize) {
            bytes.extend_from_slice(&row[..layout.row]);
        }
        drop(mapped);
        slot.buffer.unmap();
        self.readback_ms_total += readback_started.elapsed().as_secs_f64()*1000.0;
        ensure!(bytes.len() == layout.output, "incomplete GPU readback");
        Ok(bytes)
    }

    /// Includes waiting for submitted GPU execution, mapping and the bit-preserving host copy.
    pub fn readback_ms_total(&self)->f64 {self.readback_ms_total}
    pub fn trim(&mut self) {
        self.slots = [None, None];
    }

    pub(crate) fn trim_oversized(&mut self, max_slot_bytes: u64) {
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|s| s.capacity > max_slot_bytes) {
                *slot = None;
            }
        }
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.slots.iter().flatten().map(|slot| slot.capacity).sum()
    }
}

#[cfg(test)]
#[path = "../tests/hdr_readback/staging.rs"]
mod readback_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_alignment_handles_non_aligned_widths() {
        for (width, expected) in [(1, 256), (63, 256), (64, 256), (65, 512), (257, 1280)] {
            assert_eq!(padded_bytes_per_row(width).unwrap(), expected);
        }
        assert!(padded_bytes_per_row(0).is_err());
        assert!(padded_bytes_per_row(u32::MAX).is_err());
    }
}
