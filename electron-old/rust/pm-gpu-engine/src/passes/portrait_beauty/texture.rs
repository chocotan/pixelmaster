//! Signed post-deoil skin texture. Caller owns three byte images; no full-frame allocation.
use super::{resource_plan::MaskCoverage, BeautyInputs};
use crate::{
    graph::node::{fingerprint, NodeId, RenderPassNode},
    texture_pool::TextureKey,
};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct TextureParams {
    pub amount: f32,
    pub reserved: [f32; 3],
}
unsafe impl bytemuck::Zeroable for TextureParams {}
unsafe impl bytemuck::Pod for TextureParams {}
impl TextureParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.amount.is_finite()
                && (-100. ..=100.).contains(&self.amount)
                && self.reserved == [0.; 3],
            "S3 texture invalid parameters"
        );
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct TexturePlan {
    pub keys: Vec<TextureKey>,
    pub halo: u32,
    pub step: f32,
}
impl TexturePlan {
    pub fn new(width: u32, height: u32, p: &TextureParams, coverage: MaskCoverage) -> Result<Self> {
        p.validate()?;
        ensure!(width > 0 && height > 0, "S3 texture empty canvas");
        if p.amount == 0. || coverage == MaskCoverage::Empty {
            return Ok(Self {
                keys: vec![],
                halo: 0,
                step: 0.,
            });
        }
        ensure!(
            width.max(height) <= 16384 && u64::from(width) * u64::from(height) <= 100_000_000,
            "S3 texture source envelope exceeded"
        );
        let length = (width as f32 * height as f32).sqrt();
        let step = if p.amount < 0. {
            (length * (1.23f32 / 1024.)).clamp(0.95, 1.95)
        } else {
            (length * (1.0f32 / 1200.)).clamp(0.80, 1.45)
        };
        Ok(Self {
            keys: vec![
                TextureKey {
                    width,
                    height,
                    format: wgpu::TextureFormat::Rgba8Uint
                };
                3
            ],
            halo: (step * if p.amount < 0. { 4. } else { 6. }).ceil() as u32 + 1,
            step,
        })
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.keys
            .iter()
            .map(|k| u64::from(k.width) * u64::from(k.height) * 4)
            .sum()
    }
}
pub struct TextureResources<'a> {
    pub source: &'a wgpu::Texture,
    pub masks: &'a wgpu::Texture,
    pub horizontal: &'a wgpu::Texture,
}
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Uniform {
    size: [u32; 4],
    controls: [f32; 4],
    reserved: [[u32; 4]; 2],
}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
pub struct TexturePass {
    pipelines: [wgpu::ComputePipeline; 3],
}
impl TexturePass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::new_cached(device, None)
    }
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let prepare = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S3 texture byte input"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/s3_surface.wgsl").into()),
        });
        let source = crate::passes::precision::nearest_even_fp16(
            include_str!("../../shaders/s3_texture.wgsl"),
            "linear_out",
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S3 signed skin texture"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let entries = ["prepare", "horizontal", "finish"];
        let pipelines = std::array::from_fn(|i| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entries[i]),
                layout: None,
                module: if i == 0 { &prepare } else { &module },
                entry_point: Some(entries[i]),
                compilation_options: Default::default(),
                cache,
            })
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("S3 texture pipeline validation failed: {error}");
        }
        Ok(Self { pipelines })
    }
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        p: &TextureParams,
        inputs: &BeautyInputs<'_>,
        resources: Option<&TextureResources<'_>>,
    ) -> Result<()> {
        let plan = TexturePlan::new(input.width(), input.height(), p, inputs.coverage)?;
        if plan.keys.is_empty() {
            return Ok(());
        }
        inputs.validate(input.width(), input.height())?;
        ensure!(
            input != output
                && (input.width(), input.height(), input.format())
                    == (output.width(), output.height(), output.format())
                && input.format() == wgpu::TextureFormat::Rgba16Float,
            "S3 texture graph boundary mismatch"
        );
        ensure!(
            input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && output
                    .usage()
                    .contains(wgpu::TextureUsages::STORAGE_BINDING),
            "S3 texture boundary usage mismatch"
        );
        let r = resources
            .ok_or_else(|| anyhow::anyhow!("S3 texture missing caller-allocated images"))?;
        let scratch = [r.source, r.masks, r.horizontal];
        for (image, key) in scratch.into_iter().zip(&plan.keys) {
            ensure!(
                (image.width(), image.height(), image.format())
                    == (key.width, key.height, key.format)
                    && image != input
                    && image != output
                    && image.usage().contains(
                        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
                    ),
                "S3 texture scratch mismatch"
            );
        }
        ensure!(
            r.source != r.masks && r.source != r.horizontal && r.masks != r.horizontal,
            "S3 texture overlapping scratch cannot alias"
        );
        let u = Uniform {
            size: [input.width(), input.height(), 0, 0],
            controls: [p.amount / 100., plan.step, 0., 0.],
            reserved: [[0; 4]; 2],
        };
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S3 texture parameters"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        for stage in 0..3 {
            let textures = match stage {
                0 => vec![
                    (0, input),
                    (1, inputs.face_mask.unwrap()),
                    (2, inputs.source_fields.unwrap()),
                    (10, r.source),
                    (11, r.masks),
                ],
                1 => vec![
                    (3, r.source),
                    (4, r.source),
                    (5, r.masks),
                    (10, r.horizontal),
                ],
                _ => vec![
                    (0, input),
                    (3, r.horizontal),
                    (4, r.source),
                    (5, r.masks),
                    (12, output),
                ],
            };
            let views: Vec<_> = textures
                .iter()
                .map(|(i, t)| (*i, t.create_view(&Default::default())))
                .collect();
            let mut bindings: Vec<_> = views
                .iter()
                .map(|(i, v)| wgpu::BindGroupEntry {
                    binding: *i,
                    resource: wgpu::BindingResource::TextureView(v),
                })
                .collect();
            bindings.push(wgpu::BindGroupEntry {
                binding: 13,
                resource: buffer.as_entire_binding(),
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("S3 texture"),
                layout: &self.pipelines[stage].get_bind_group_layout(0),
                entries: &bindings,
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("S3 texture"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines[stage]);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(input.width().div_ceil(8), input.height().div_ceil(8), 1);
        }
        Ok(())
    }
}
pub struct TextureNode<'a> {
    pass: &'a TexturePass,
    params: TextureParams,
    inputs: BeautyInputs<'a>,
    resources: Option<TextureResources<'a>>,
    identity: bool,
}
impl<'a> TextureNode<'a> {
    pub fn new(
        pass: &'a TexturePass,
        params: TextureParams,
        inputs: BeautyInputs<'a>,
        resources: Option<TextureResources<'a>>,
    ) -> Result<Self> {
        let plan = TexturePlan::new(inputs.canvas[0], inputs.canvas[1], &params, inputs.coverage)?;
        let identity = plan.keys.is_empty();
        if !identity {
            inputs.validate(inputs.canvas[0], inputs.canvas[1])?;
            ensure!(
                resources.is_some(),
                "S3 texture node missing planned resources"
            );
        }
        Ok(Self {
            pass,
            params,
            inputs,
            resources,
            identity,
        })
    }
}
impl RenderPassNode for TextureNode<'_> {
    fn id(&self) -> NodeId {
        NodeId::PortraitBeauty
    }
    fn parameters(&self) -> &[u8] {
        bytemuck::bytes_of(&self.params)
    }
    fn sidecar_hash(&self) -> u64 {
        fingerprint(&(
            self.inputs.mask_revision,
            self.inputs.geometry_revision,
            self.inputs.canvas,
            self.inputs.tile_origin,
            self.inputs.coverage as u8,
        ))
    }
    fn is_identity(&self) -> bool {
        self.identity
    }
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> Result<()> {
        self.pass.encode(
            device,
            encoder,
            input,
            output,
            &self.params,
            &self.inputs,
            self.resources.as_ref(),
        )
    }
}
