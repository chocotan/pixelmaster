//! Late S3 clarity, after moisturizing/HLFreq and before S4 skin color.
use super::resource_plan::MaskCoverage;
use super::BeautyInputs;
use crate::texture_pool::TextureKey;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct ClarityParams {
    pub amount: f32,
    pub reserved: [f32; 3],
}
unsafe impl bytemuck::Zeroable for ClarityParams {}
unsafe impl bytemuck::Pod for ClarityParams {}
impl ClarityParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.amount.is_finite()
                && (-100. ..=100.).contains(&self.amount)
                && self.reserved.iter().all(|x| *x == 0.),
            "S3 clarity invalid parameters"
        );
        Ok(())
    }
    pub fn is_identity(&self) -> bool {
        self.amount.abs() <= 0.1
    }
}
#[derive(Clone, Debug)]
pub struct ClarityPlan {
    pub keys: Vec<TextureKey>,
    pub halo: u32,
}
impl ClarityPlan {
    pub fn new(
        width: u32,
        height: u32,
        params: &ClarityParams,
        coverage: MaskCoverage,
    ) -> Result<Self> {
        params.validate()?;
        ensure!(width > 0 && height > 0, "S3 clarity empty canvas");
        if params.is_identity() || coverage == MaskCoverage::Empty {
            return Ok(Self {
                keys: vec![],
                halo: 0,
            });
        }
        ensure!(
            width.max(height) <= 16384 && u64::from(width) * u64::from(height) <= 100_000_000,
            "S3 clarity source envelope exceeded"
        );
        let area = width as f32 * height as f32;
        let scale = if area > 4_000_000. {
            (area / 4_000_000.).sqrt()
        } else {
            1.
        };
        Ok(Self {
            keys: vec![
                TextureKey {
                    width,
                    height,
                    format: wgpu::TextureFormat::Rgba8Uint
                };
                2
            ],
            halo: (0.730000019 * scale).ceil() as u32 + 1,
        })
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.keys
            .iter()
            .map(|k| u64::from(k.width) * u64::from(k.height) * 4)
            .sum()
    }
}
pub struct ClarityResources<'a> {
    pub source: &'a wgpu::Texture,
    pub masks: &'a wgpu::Texture,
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
pub struct ClarityPass {
    prepare: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
}
impl ClarityPass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::new_cached(device, None)
    }
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let prep = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S3 shared byte preparation"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/s3_surface.wgsl").into()),
        });
        let source = crate::passes::precision::nearest_even_fp16(
            include_str!("../../shaders/s3_clarity.wgsl"),
            "linear_out",
        );
        let finish = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S3 late skin clarity"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |module: &wgpu::ShaderModule, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        };
        let this = Self {
            prepare: pipeline(&prep, "prepare"),
            finish: pipeline(&finish, "finish"),
        };
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("S3 clarity pipeline validation failed: {error}");
        }
        Ok(this)
    }
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &ClarityParams,
        inputs: &BeautyInputs<'_>,
        resources: Option<&ClarityResources<'_>>,
    ) -> Result<()> {
        let plan = ClarityPlan::new(input.width(), input.height(), params, inputs.coverage)?;
        if plan.keys.is_empty() {
            return Ok(());
        }
        inputs.validate(input.width(), input.height())?;
        ensure!(
            input != output
                && (input.width(), input.height(), input.format())
                    == (output.width(), output.height(), output.format())
                && input.format() == wgpu::TextureFormat::Rgba16Float,
            "S3 clarity boundary extent/format/alias mismatch"
        );
        ensure!(
            input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && output
                    .usage()
                    .contains(wgpu::TextureUsages::STORAGE_BINDING),
            "S3 clarity boundary usage mismatch"
        );
        let r = resources.ok_or_else(|| anyhow::anyhow!("S3 clarity missing planned resources"))?;
        ensure!(
            r.source != r.masks,
            "S3 clarity simultaneous byte outputs cannot alias"
        );
        for (texture, key) in [r.source, r.masks].into_iter().zip(&plan.keys) {
            ensure!(
                texture.usage().contains(
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
                ),
                "S3 clarity scratch usage mismatch"
            );
            ensure!(
                (texture.width(), texture.height(), texture.format())
                    == (key.width, key.height, key.format)
                    && texture != input
                    && texture != output,
                "S3 clarity scratch mismatch"
            );
        }
        let area = input.width() as f32 * input.height() as f32;
        let scale = if area > 4_000_000. {
            (area / 4_000_000.).sqrt()
        } else {
            1.
        };
        let u = Uniform {
            size: [input.width(), input.height(), 0, 0],
            controls: [params.amount / 100., 0.730000019 * scale, 0., 0.],
            reserved: [[0; 4]; 2],
        };
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S3 clarity controls"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        for stage in 0..2 {
            let (pipeline, textures) = if stage == 0 {
                (
                    &self.prepare,
                    vec![
                        (0, input),
                        (1, inputs.face_mask.unwrap()),
                        (2, inputs.source_fields.unwrap()),
                        (10, r.source),
                        (11, r.masks),
                    ],
                )
            } else {
                (
                    &self.finish,
                    vec![(0, input), (4, r.source), (5, r.masks), (12, output)],
                )
            };
            let views: Vec<_> = textures
                .iter()
                .map(|(i, t)| (*i, t.create_view(&Default::default())))
                .collect();
            let mut entries: Vec<_> = views
                .iter()
                .map(|(i, v)| wgpu::BindGroupEntry {
                    binding: *i,
                    resource: wgpu::BindingResource::TextureView(v),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 13,
                resource: buffer.as_entire_binding(),
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("S3 clarity"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("S3 clarity"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(input.width().div_ceil(8), input.height().div_ceil(8), 1);
        }
        Ok(())
    }
}
