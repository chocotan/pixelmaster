use super::{
    resource_plan::{BeautyResourcePlan, BeautyResources, ImageId},
    BeautyDispatch, BeautyInputs,
};
use crate::uniforms::beauty::BeautyParams;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
const ENTRIES: [&str; 7] = [
    "prepare",
    "decompose_h",
    "decompose_v",
    "surface_h",
    "surface_v",
    "reconstruct",
    "finish",
];
pub struct FrequencyPass {
    pipelines: [wgpu::ComputePipeline; 7],
}
impl FrequencyPass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S3 production HLFreq"),
            source: wgpu::ShaderSource::Wgsl(
                crate::passes::precision::nearest_even_fp16(
                    include_str!("../../shaders/s3_hlfreq.wgsl"),
                    "linear_out",
                )
                .into(),
            ),
        });
        let pipelines = ENTRIES.map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("S3 frequency pipeline validation failed: {error}");
        }
        Ok(Self { pipelines })
    }
    /// Bypassed means caller must alias the input. No copy/dispatch is recorded.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &BeautyParams,
        inputs: &BeautyInputs<'_>,
        resources: Option<&BeautyResources<'_>>,
    ) -> Result<BeautyDispatch> {
        let plan = BeautyResourcePlan::new(input.width(), input.height(), params, inputs.coverage)?;
        if plan.is_identity() {
            return Ok(BeautyDispatch::Bypassed);
        }
        inputs.validate(plan.width, plan.height)?;
        ensure!(input != output, "S3 active output cannot alias its input");
        for image in [input, output] {
            ensure!(
                (image.width(), image.height(), image.format())
                    == (plan.width, plan.height, wgpu::TextureFormat::Rgba16Float),
                "S3 graph boundary must be linear RGBA16Float"
            );
        }
        ensure!(
            input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && output
                    .usage()
                    .contains(wgpu::TextureUsages::STORAGE_BINDING),
            "S3 graph boundary usage mismatch"
        );
        let images = resources
            .ok_or_else(|| anyhow::anyhow!("S3 missing caller-allocated temporary images"))?;
        images.validate(&plan)?;
        for image in images.images {
            ensure!(
                image != input
                    && image != output
                    && Some(image) != inputs.face_mask
                    && Some(image) != inputs.source_fields,
                "S3 scratch cannot alias external input/output"
            );
        }
        let values = super::blur::FrequencyUniform::new(plan.width, plan.height, params);
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S3 HLFreq parameters"),
            contents: bytemuck::bytes_of(&values),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        use ImageId::*;
        for stage in 0..7 {
            let mut sampled: Vec<(u32, &wgpu::Texture)> = match stage {
                0 => vec![
                    (0, input),
                    (1, inputs.face_mask.unwrap()),
                    (2, inputs.source_fields.unwrap()),
                ],
                1 => vec![
                    (3, images.get(SourceBytes)),
                    (4, images.get(SourceBytes)),
                    (5, images.get(Masks)),
                ],
                2 => vec![
                    (3, images.get(DecomposeH)),
                    (4, images.get(SourceBytes)),
                    (5, images.get(Masks)),
                ],
                3 => vec![(3, images.get(DecomposeV)), (5, images.get(Masks))],
                4 => vec![(3, images.get(SurfaceH)), (5, images.get(Masks))],
                5 => vec![
                    (4, images.get(SourceBytes)),
                    (5, images.get(Masks)),
                    (6, images.get(DecomposeV)),
                    (7, images.get(SurfaceV)),
                ],
                _ => vec![
                    (0, input),
                    (3, images.get(Reconstructed)),
                    (5, images.get(Masks)),
                ],
            };
            let destination = [
                SourceBytes,
                DecomposeH,
                DecomposeV,
                SurfaceH,
                SurfaceV,
                Reconstructed,
                Reconstructed,
            ][stage];
            if stage < 6 {
                sampled.push((8, images.get(destination)));
            } else {
                sampled.push((10, output));
            }
            if stage == 0 {
                sampled.push((9, images.get(Masks)));
            }
            let views: Vec<_> = sampled
                .iter()
                .map(|(binding, texture)| (*binding, texture.create_view(&Default::default())))
                .collect();
            let mut entries: Vec<_> = views
                .iter()
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 11,
                resource: uniform.as_entire_binding(),
            });
            let layout = self.pipelines[stage].get_bind_group_layout(0);
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(ENTRIES[stage]),
                layout: &layout,
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(ENTRIES[stage]),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines[stage]);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(plan.width.div_ceil(8), plan.height.div_ceil(8), 1);
        }
        Ok(BeautyDispatch::Encoded { dispatches: 7 })
    }
}
