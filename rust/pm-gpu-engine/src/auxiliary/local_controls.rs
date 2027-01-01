//! GPU replacement for runtime/local_controls.h. Outputs remain in source space.
pub use crate::uniforms::local::{LocalControlRecord, LOCAL_CONTROL_LAYERS};
use crate::uniforms::local::{validate_records, LocalControlParams};
use anyhow::{ensure, Result};
use pm_render_contract::{RenderPurpose, CUSTOM_MASK_SLOTS};
use wgpu::util::DeviceExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskMetadata {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
}
impl MaskMetadata {
    pub fn is_semantic(self) -> bool { matches!(self.channels, 68 | 69) }
    pub fn validate_bytes(self, bytes: &[u8]) -> Result<()> {
        if self.is_semantic() {
            let bank = pm_render_contract::semantics::Bank::new(bytes, self.width as usize, self.height as usize);
            ensure!(bank.is_some_and(|b| b.channels() == self.channels), "invalid semantic bank layout");
        } else {
            ensure!(self.byte_len()? == bytes.len() as u64, "mask payload length mismatch");
        }
        Ok(())
    }
    pub fn valid_length(self, len:u64) -> bool {
        if self.channels == 69 { len % 2 == 1 && len <= 512 << 20 && len >= u64::from(self.width)*u64::from(self.height) + 116 }
        else { self.byte_len().ok() == Some(len) }
    }
    pub fn byte_len(self) -> Result<u64> {
        ensure!(
            self.width > 0 && self.height > 0 && (1..=68).contains(&self.channels),
            "mask dimensions must be nonzero and channels must be 1..68"
        );
        ensure!(
            self.width <= i32::MAX as u32 && self.height <= i32::MAX as u32,
            "mask dimensions exceed the native signed extent domain"
        );
        let bytes = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|pixels| pixels.checked_mul(u64::from(self.channels)))
            .ok_or_else(|| anyhow::anyhow!("mask byte count overflow"))?;
        ensure!(bytes <= u64::from(u32::MAX), "mask exceeds shader u32 indexing");
        Ok(bytes)
    }
    pub fn packed_byte_len(self) -> Result<u64> {
        Ok(self.byte_len()?.div_ceil(4) * 4)
    }
}

#[derive(Clone, Copy)]
pub struct PackedMask<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub metadata: MaskMetadata,
    /// Unpadded u8 payload length, not the buffer's rounded capacity.
    pub byte_len: u64,
}
impl<'a> PackedMask<'a> {
    /// Bind whole u32 words covering the payload, excluding any spare buffer capacity.
    pub(crate) fn binding(self) -> wgpu::BindingResource<'a> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: self.buffer,
            offset: 0,
            size: wgpu::BufferSize::new(self.byte_len.div_ceil(4) * 4),
        })
    }
}

pub struct UploadedMask {
    pub buffer: wgpu::Buffer,
    pub metadata: MaskMetadata,
    byte_len: u64,
}
impl UploadedMask {
    pub fn as_mask(&self) -> PackedMask<'_> {
        PackedMask {
            buffer: &self.buffer,
            metadata: self.metadata,
            byte_len: self.byte_len,
        }
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.buffer.size()
    }
}

/// Upload interleaved U8 bytes; four consecutive bytes form each LE storage u32.
/// The caller reserves `metadata.packed_byte_len()` in its sidecar budget first
/// and passes that granted allocation allowance. Account for the returned buffer;
/// `available_bytes` is not the free pool balance after reserving this allocation.
pub fn upload_mask(
    device: &wgpu::Device,
    metadata: MaskMetadata,
    bytes: &[u8],
    available_bytes: u64,
) -> Result<UploadedMask> {
    metadata.validate_bytes(bytes)?;
    let byte_len = bytes.len() as u64;
    let packed = byte_len.div_ceil(4)*4;
    ensure!(
        bytes.len() as u64 == byte_len,
        "mask byte length does not match metadata"
    );
    ensure!(
        packed <= available_bytes
            && packed <= device.limits().max_buffer_size
            && packed <= u64::from(device.limits().max_storage_buffer_binding_size),
        "mask upload exceeds sidecar budget or storage buffer limit"
    );
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("packed local U8 mask bank"),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    Ok(UploadedMask {
        buffer,
        metadata,
        byte_len,
    })
}

/// Matches target clamp, separate AI/custom extents and C++ positive lround.
/// No records is a separate native shortcut: allocate a 1x1 zero field instead.
pub fn control_extent(
    target: (u32, u32),
    ai: MaskMetadata,
    custom: Option<MaskMetadata>,
    purpose: RenderPurpose,
) -> Result<(u32, u32)> {
    if ai.channels != 69 { ai.byte_len()?; }
    if let Some(custom) = custom {
        custom.byte_len()?;
        ensure!(
            custom.channels <= CUSTOM_MASK_SLOTS as u32,
            "custom mask supports at most {CUSTOM_MASK_SLOTS} channels"
        );
    }
    let custom = custom.unwrap_or(MaskMetadata {
        width: 1,
        height: 1,
        channels: 1,
    });
    let width = target.0.clamp(1, ai.width.max(custom.width));
    let height = target.1.clamp(1, ai.height.max(custom.height));
    let limit = match purpose {
        RenderPurpose::Preview => 512.0,
        RenderPurpose::ExportTile => 2048.0,
    };
    let scale = (limit / width.max(height) as f32).min(1.0);
    Ok((
        ((width as f32 * scale).round() as u32).max(1),
        ((height as f32 * scale).round() as u32).max(1),
    ))
}

pub struct LocalControlsPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}
impl LocalControlsPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }

    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let buffer = |binding, uniform, size| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if uniform {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: true }
                },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let image = |binding, array| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: if array {
                    wgpu::TextureViewDimension::D2Array
                } else {
                    wgpu::TextureViewDimension::D2
                },
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("source-space local control bindings"),
            entries: &[
                buffer(0, false, 4),
                buffer(1, false, 4),
                buffer(2, false, std::mem::size_of::<LocalControlRecord>() as u64),
                buffer(3, true, 48),
                image(4, true),
                image(5, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("exact local mask coverage and controls"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/aux_local_controls.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("local control layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("source-space local control preparation"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });
        Self { layout, pipeline }
    }

    /// All mask buffers and images are owned and budgeted by the caller. Only
    /// <=6160 bytes of records plus a 48-byte uniform are allocated here.
    /// Outputs: RGBA32Float D2Array exactly 3 layers in canonical control order;
    /// weight: RGBA32Float 2D with R=min(sum(coverage),1), GBA=0.
    /// Both use `control_extent`, except empty records require 1x1 outputs.
    /// Source grid is NOT warped: S2/Tone sample it using S1 source coordinates.
    /// Mask 2/custom records with nonzero semantics remain native no-ops.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        ai: PackedMask<'_>,
        custom: Option<PackedMask<'_>>,
        records: &[LocalControlRecord],
        target: (u32, u32),
        purpose: RenderPurpose,
        controls: &wgpu::Texture,
        weight: &wgpu::Texture,
    ) -> Result<()> {
        validate_records(records)?;
        validate_mask(device, ai)?;
        if let Some(custom) = custom {
            validate_mask(device, custom)?;
            ensure!(
                custom.metadata.channels <= CUSTOM_MASK_SLOTS as u32,
                "custom mask supports at most {CUSTOM_MASK_SLOTS} channels"
            );
        }
        let extent = if records.is_empty() {
            (1, 1)
        } else {
            control_extent(target, ai.metadata, custom.map(|m| m.metadata), purpose)?
        };
        validate_output(controls, extent, LOCAL_CONTROL_LAYERS)?;
        validate_output(weight, extent, 1)?;
        ensure!(controls != weight, "local control and weight outputs must be distinct");
        let custom_meta = custom.map(|m| m.metadata).unwrap_or(MaskMetadata {
            width: 1,
            height: 1,
            channels: 0,
        });
        let parameters = LocalControlParams {
            ai: [
                ai.metadata.width,
                ai.metadata.height,
                ai.metadata.channels,
                (ai.metadata.channels / 4).max(1),
            ],
            custom: [
                custom_meta.width,
                custom_meta.height,
                custom_meta.channels,
                u32::from(custom.is_some()),
            ],
            output: [extent.0, extent.1, records.len() as u32, 0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("local control metadata"),
            contents: bytemuck::bytes_of(&parameters),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let zero = [0u8; std::mem::size_of::<LocalControlRecord>()];
        let record_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("local control records"),
            contents: if records.is_empty() {
                &zero
            } else {
                bytemuck::cast_slice(records)
            },
            usage: wgpu::BufferUsages::STORAGE,
        });
        let controls_view = controls.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let weight_view = weight.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("local controls"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ai.binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: custom.unwrap_or(ai).binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: record_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&controls_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&weight_view),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("source local controls"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(extent.0.div_ceil(8), extent.1.div_ceil(8), 1);
        Ok(())
    }
}
fn validate_mask(device: &wgpu::Device, mask: PackedMask<'_>) -> Result<()> {
    let packed = mask.byte_len.div_ceil(4)*4;
    ensure!(
        mask.metadata.valid_length(mask.byte_len)
            && mask.buffer.size() >= packed
            && mask.buffer.usage().contains(wgpu::BufferUsages::STORAGE)
            && packed <= u64::from(device.limits().max_storage_buffer_binding_size),
        "mask payload length, storage buffer capacity or usage is invalid"
    );
    Ok(())
}
fn validate_output(texture: &wgpu::Texture, extent: (u32, u32), layers: u32) -> Result<()> {
    ensure!(
        texture.width() == extent.0
            && texture.height() == extent.1
            && texture.depth_or_array_layers() == layers
            && texture.dimension() == wgpu::TextureDimension::D2
            && texture.format() == wgpu::TextureFormat::Rgba32Float
            && texture.sample_count() == 1
            && texture.mip_level_count() == 1
            && texture.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
        "local output requires {extent:?} RGBA32Float with {layers} layers and STORAGE_BINDING"
    );
    Ok(())
}
