//! Produces S5 ToneAux from pre-S2 S1 samples, never from the S4 beauty output.
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

pub struct ToneFieldsPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    empty_support: wgpu::Texture,
}

impl ToneFieldsPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }

    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let sampled = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("S5 auxiliary field bindings"),
            entries: &[
                sampled(0),
                sampled(1),
                sampled(2),
                sampled(3),
                storage(4),
                storage(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S5 exact sampled and source-guide fields"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/tone_fields.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("S5 auxiliary field layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("S5 auxiliary fields"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });
        let empty_support = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("unused tone support binding"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING, view_formats: &[],
        });
        Self { pipeline, layout, empty_support }
    }

    /// All images are externally owned/pool-budgeted. Only a 16-byte uniform is
    /// allocated here. Inputs and outputs must all be distinct from each output.
    ///
    /// `sampled_halo`: linear RGBA16/32Float S1 samples after geometry/inpaint,
    /// including the same >=4px reevaluated halo used by S2; `input_origin` is the
    /// core's offset. It must not be the denoised, dehazed or beautified image.
    ///
    /// `geometry_core`: core-sized RGBA32Float, RG = normalized full-source pixel
    /// centers (full_xy+.5)/full_size from S1. BA are ignored: B is reserved for
    /// the separately produced local dehaze, A contains S1's lens bounds.
    ///
    /// `source_guide`: original <=512 source-mip RGBA32Float DetailGuide. G is
    /// unclipped scene-linear luma. +/-3 and +/-6 taps are in GUIDE pixel units.
    /// `repair_coverage`: optional core-sized RGBA16/32Float, R = Halide's
    /// full-coordinate inpaint alpha * repair strength. None explicitly means
    /// no repairs; callers with active repairs must provide that prepared field.
    ///
    /// Both core-sized outputs are RGBA32Float. `detail` stores sampled luma,
    /// radius-1 cross-blur, guide luma, weighted guide base; `support` stores the
    /// cardinal luma gradient, repair coverage, 0, 0. Pass them to S5 ToneAux.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        sampled_halo: &wgpu::Texture,
        geometry_core: &wgpu::Texture,
        source_guide: &wgpu::Texture,
        detail: &wgpu::Texture,
        support: &wgpu::Texture,
        input_origin: [u32; 2],
        repair_coverage: Option<&wgpu::Texture>,
    ) -> Result<()> {
        self.encode_with_optional_support(device, encoder, sampled_halo, geometry_core,
            source_guide, detail, Some(support), input_origin, repair_coverage)
    }

    /// The 16-byte inactive binding is never written. Omit support only when
    /// the consuming tone node needs neither sharpen masking nor repair coverage.
    pub fn encode_with_optional_support(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        sampled_halo: &wgpu::Texture,
        geometry_core: &wgpu::Texture,
        source_guide: &wgpu::Texture,
        detail: &wgpu::Texture,
        support: Option<&wgpu::Texture>,
        input_origin: [u32; 2],
        repair_coverage: Option<&wgpu::Texture>,
    ) -> Result<()> {
        let core = [detail.width(), detail.height()];
        ensure!(repair_coverage.is_none() || support.is_some(),
            "repair coverage requires a support output");
        validate(detail, core, true, true)?;
        if let Some(support) = support { validate(support, core, true, true)?; }
        validate(geometry_core, core, false, true)?;
        validate(
            sampled_halo,
            [sampled_halo.width(), sampled_halo.height()],
            false,
            false,
        )?;
        validate(
            source_guide,
            [source_guide.width(), source_guide.height()],
            false,
            true,
        )?;
        ensure!(
            source_guide.width().max(source_guide.height()) <= 512,
            "tone fields require the <=512 source guide mip"
        );
        if let Some(repair) = repair_coverage {
            validate(repair, core, false, false)?;
        }
        for axis in 0..2 {
            let input_size = [sampled_halo.width(), sampled_halo.height()][axis];
            ensure!(
                input_origin[axis] >= 4
                    && u64::from(input_origin[axis]) + u64::from(core[axis]) + 4
                        <= u64::from(input_size),
                "tone fields require the S1-evaluated 4px halo on every side"
            );
        }
        ensure!(support.is_none_or(|support| detail != support),
            "tone detail and support outputs must be distinct");
        let emit_support = support.is_some();
        let support = support.unwrap_or(&self.empty_support);
        let repair = repair_coverage.unwrap_or(geometry_core);
        for input in [sampled_halo, geometry_core, source_guide, repair] {
            ensure!(
                input != detail && input != support,
                "tone field output must not alias an input"
            );
        }
        let words = [
            input_origin[0],
            input_origin[1],
            u32::from(repair_coverage.is_some()),
            u32::from(emit_support),
        ];
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S5 auxiliary origin and repair presence"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views = [
            sampled_halo,
            geometry_core,
            source_guide,
            repair,
            detail,
            support,
        ]
        .map(|texture| texture.create_view(&Default::default()));
        let mut entries: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(binding, view)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: uniform.as_entire_binding(),
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S5 auxiliary fields"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("S5 sampled luma and source guide"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(core[0].div_ceil(8), core[1].div_ceil(8), 1);
        Ok(())
    }
}

fn validate(texture: &wgpu::Texture, size: [u32; 2], storage: bool, f32_only: bool) -> Result<()> {
    let format_ok = texture.format() == wgpu::TextureFormat::Rgba32Float
        || (!f32_only && texture.format() == wgpu::TextureFormat::Rgba16Float);
    let usage = if storage {
        wgpu::TextureUsages::STORAGE_BINDING
    } else {
        wgpu::TextureUsages::TEXTURE_BINDING
    };
    ensure!(
        size[0] > 0
            && size[1] > 0
            && [texture.width(), texture.height()] == size
            && texture.dimension() == wgpu::TextureDimension::D2
            && texture.depth_or_array_layers() == 1
            && texture.sample_count() == 1
            && texture.mip_level_count() == 1
            && format_ok
            && texture.usage().contains(usage),
        "tone fields require single-mip {size:?} 2D float textures and {usage:?} usage (f32_only={f32_only})"
    );
    Ok(())
}
