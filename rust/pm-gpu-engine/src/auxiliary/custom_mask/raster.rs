use super::uniforms::RasterParams;
use super::{
    pipeline::{buffer, entry, pipeline},
    PreparedMask, SourceView,
};
use crate::aux::local_controls::PackedMask;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

pub struct CustomMaskPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    pub(super) overlay: super::overlay::OverlayPass,
}
impl CustomMaskPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let image = wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let (layout, pipeline) = pipeline(
            device,
            cache,
            &[
                buffer(0, false, true, 64),
                buffer(
                    1,
                    false,
                    true,
                    (pm_render_contract::CUSTOM_MASK_SLOTS * std::mem::size_of::<super::uniforms::Slot>()) as u64,
                ),
                buffer(2, false, true, 4),
                buffer(3, false, false, 4),
                image,
                buffer(5, true, true, 32),
                buffer(6, false, true, 8),
            ],
            super::shader_sources()[0],
            "custom mask ordered raster",
        );
        Self {
            layout,
            pipeline,
            overlay: super::overlay::OverlayPass::new_cached(device, cache),
        }
    }
    /// Render only the diagnostic overlay from an already-resident packed custom bank.
    pub fn encode_overlay(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &PreparedMask,
        bank: PackedMask<'_>,
        output: &wgpu::Texture,
    ) -> Result<()> {
        validate_mask(device, bank)?;
        let expected = prepared.metadata();
        ensure!(
            bank.metadata.width == expected.width
                && bank.metadata.height == expected.height
                && bank.metadata.channels % 4 == 0
                && bank.metadata.channels >= expected.channels
                && bank.metadata.channels <= pm_render_contract::CUSTOM_MASK_SLOTS as u32,
            "custom bank must match proxy extent and cover active channels"
        );
        super::overlay::validate(prepared, Some(output))?;
        self.overlay.encode(device, encoder, prepared, bank, output);
        Ok(())
    }
    /// All large resources are caller-owned. Validate *all* outputs/inputs and the
    /// granted total allowance before recording commands. Does not publish state.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &PreparedMask,
        source: &SourceView<'_>,
        semantics: Option<PackedMask<'_>>,
        output: PackedMask<'_>,
        overlay: Option<&wgpu::Texture>,
        allowance: u64,
    ) -> Result<()> {
        self.encode_with_rasters(
            device,
            encoder,
            prepared,
            source,
            semantics,
            None,
            output,
            overlay,
            allowance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_rasters(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &PreparedMask,
        source: &SourceView<'_>,
        semantics: Option<PackedMask<'_>>,
        raster_planes: Option<&wgpu::Buffer>,
        output: PackedMask<'_>,
        overlay: Option<&wgpu::Texture>,
        allowance: u64,
    ) -> Result<()> {
        let plan = prepared.resource_plan_with_length(semantics.map(|m| m.metadata), semantics.map(|m|m.byte_len))?;
        ensure!(
            plan.total_bytes <= allowance,
            "custom mask live resources exceed reserved allowance"
        );
        let r = prepared.request();
        ensure!(
            source.source_identity == (r.source_id, r.source_revision),
            "gather source identity/revision mismatch"
        );
        let extent = prepared.source_extent();
        ensure!(
            (source.texture.width(), source.texture.height()) == extent,
            "gather source extent does not match current range controls"
        );
        validate_mask(device, output)?;
        ensure!(
            output.metadata == prepared.metadata() && output.metadata.channels % 4 == 0,
            "custom bank must match proxy extent and compact 4-aligned active channels"
        );
        if let Some(ai) = semantics {
            validate_mask(device, ai)?;
            ensure!(
                ai.buffer != output.buffer,
                "custom output cannot alias semantic input"
            );
        }
        super::overlay::validate(prepared, overlay)?;
        let limits = device.limits();
        ensure!(
            prepared.records.len() as u64 * 64 <= u64::from(limits.max_storage_buffer_binding_size),
            "mask records exceed storage binding limit"
        );
        let words_per_pixel = (output.metadata.channels / 4).max(1);
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("custom mask dimensions"),
            usage: wgpu::BufferUsages::UNIFORM,
            contents: bytemuck::bytes_of(&RasterParams {
                source_proxy: [
                    r.source_width,
                    r.source_height,
                    output.metadata.width,
                    output.metadata.height,
                ],
                semantics: semantics.map_or([1, 1, 0, words_per_pixel], |m| {
                    [m.metadata.width, m.metadata.height, m.metadata.channels, words_per_pixel]
                }),
            }),
        });
        let records = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("custom mask primitives"),
            contents: bytemuck::cast_slice(&prepared.records),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let slots = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("custom mask slots"),
            contents: bytemuck::cast_slice(&prepared.slots),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy = semantics.is_none().then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("absent custom semantic bank"),
                contents: &[0; 4],
                usage: wgpu::BufferUsages::STORAGE,
            })
        });
        let dummy_rasters = raster_planes.is_none().then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("absent custom raster planes"),
                contents: &[0; 8],
                usage: wgpu::BufferUsages::STORAGE,
            })
        });
        let ai = semantics
            .map(|m| m.buffer)
            .or(dummy.as_ref())
            .expect("validated AI or dummy");
        let rasters = raster_planes
            .or(dummy_rasters.as_ref())
            .expect("validated raster buffer or dummy");
        let source_view = source.texture.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("custom mask raster inputs"),
            layout: &self.layout,
            entries: &[
                entry(0, &records),
                entry(1, &slots),
                mask_entry(2, ai, plan.semantic_bytes),
                mask_entry(3, output.buffer, plan.bank_bytes),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                entry(5, &uniform),
                entry(6, rasters),
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("custom mask compact raster"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                output.metadata.width.div_ceil(8),
                output.metadata.height.div_ceil(8),
                1,
            );
        }
        if let Some(texture) = overlay {
            self.overlay
                .encode(device, encoder, prepared, output, texture);
        }
        Ok(())
    }
}
pub(super) fn mask_entry(
    binding: u32,
    buffer: &wgpu::Buffer,
    size: u64,
) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: wgpu::BufferSize::new(size),
        }),
    }
}
fn validate_mask(device: &wgpu::Device, mask: PackedMask<'_>) -> Result<()> {
    let packed = mask.byte_len.div_ceil(4)*4;
    ensure!(
        mask.metadata.valid_length(mask.byte_len)
            && mask.buffer.size() >= packed
            && mask.buffer.usage().contains(wgpu::BufferUsages::STORAGE)
            && packed <= u64::from(device.limits().max_storage_buffer_binding_size),
        "invalid packed mask payload/usage/capacity or storage limit"
    );
    Ok(())
}
