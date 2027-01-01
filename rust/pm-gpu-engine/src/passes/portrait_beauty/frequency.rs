use crate::passes::compute;
use super::{composition::{self, Operation, TextureRef}, resource_plan::{BeautyResourcePlan, BeautyResources}, BeautyDispatch, BeautyInputs};
use crate::uniforms::beauty::BeautyParams;
use anyhow::{ensure, Result};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

/// Standalone adapter for the production prepared byte DAG; no second HLF algorithm.
pub struct FrequencyPass {
    pipelines: HashMap<(&'static str, &'static str), wgpu::ComputePipeline>,
    finish_f16: wgpu::ComputePipeline,
    lut: std::sync::OnceLock<wgpu::Buffer>,
}
impl FrequencyPass {
    pub fn new(device: &wgpu::Device) -> Result<Self> { Self::new_cached(device, None) }
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Result<Self> {
        let sources = composition::shader_sources(wgpu::TextureFormat::Rgba32Float)?;
        let (_, exit) = composition::shader_sources(wgpu::TextureFormat::Rgba16Float)?
            .into_iter()
            .find(|(name, _)| *name == "exit")
            .ok_or_else(|| anyhow::anyhow!("HLF F16 exit shader missing"))?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut pipelines = HashMap::new();
        for (name, source) in sources {
            let entries: &[&'static str] = match name {
                "prepare" => &["prepare"],
                "frequency" => composition::hlf::ENTRIES,
                "exit" => &["finish"],
                _ => continue,
            };
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            for &entry in entries {
                let pipeline = compute::entry_pipeline(device, &module, entry, cache);
                pipelines.insert((name, entry), pipeline);
            }
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HLF explicit F16 exit"),
            source: wgpu::ShaderSource::Wgsl(exit.into()),
        });
        let finish_f16 = compute::entry_pipeline(device, &module, "finish", cache);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) { anyhow::bail!("prepared HLF pipeline validation: {error}"); }
        Ok(Self { pipelines, finish_f16, lut: std::sync::OnceLock::new() })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, input: &wgpu::Texture, output: &wgpu::Texture, params: &BeautyParams, inputs: &BeautyInputs<'_>, resources: Option<&BeautyResources<'_>>) -> Result<BeautyDispatch> {
        self.encode_for_canvas(device, encoder, input, output, params, inputs, resources, [input.width(), input.height()])
    }
    #[allow(clippy::too_many_arguments)]
    pub fn encode_for_canvas(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, input: &wgpu::Texture, output: &wgpu::Texture, params: &BeautyParams, inputs: &BeautyInputs<'_>, resources: Option<&BeautyResources<'_>>, canvas: [u32; 2]) -> Result<BeautyDispatch> {
        let plan = BeautyResourcePlan::new_for_canvas(input.width(), input.height(), canvas[0], canvas[1], params, inputs.coverage)?;
        if plan.is_identity() { return Ok(BeautyDispatch::Bypassed); }
        inputs.validate(plan.width, plan.height)?;
        ensure!(input != output && [output.width(), output.height()] == [plan.width, plan.height], "HLF output extent/alias mismatch");
        ensure!(matches!(input.format(), wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::Rgba16Float) && output.format() == input.format(), "HLF boundary must preserve F32 or explicit F16 source precision");
        ensure!(input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING), "HLF boundary usage mismatch");
        let images = resources.ok_or_else(|| anyhow::anyhow!("HLF missing caller scratch reservation"))?;
        images.validate(&plan)?;
        for image in &images.images {
            ensure!(*image != input && *image != output && Some(*image) != inputs.face_mask && Some(*image) != inputs.source_fields, "HLF scratch aliases an external image");
        }
        for operation in plan.dag.operations() {
            let Operation::Compute(op) = operation else { anyhow::bail!("non-HLF operation in standalone plan"); };
            let pipeline = if op.module == "exit" && output.format() == wgpu::TextureFormat::Rgba16Float { &self.finish_f16 } else { &self.pipelines[&(op.module, op.entry)] };
            let textures: Vec<_> = op.textures.iter().map(|(binding, r)| (*binding, match r {
                TextureRef::Original => input, TextureRef::Output => output,
                TextureRef::Mask => inputs.face_mask.unwrap(), TextureRef::Fields => inputs.source_fields.unwrap(),
                TextureRef::HlfMask | TextureRef::Skin(_) => unreachable!("standalone HLF leaf uses LegacyFullFrame"),
                TextureRef::Occupancy => images.get(&plan, plan.dag.images.len()),
                TextureRef::Image(id) | TextureRef::Write(id) => images.get(&plan, *id),
            })).collect();
            let views = compute::texture_views(&textures);
            let mut entries: Vec<_> = compute::texture_entries(&views).collect();
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label: Some(op.entry), contents: &op.uniform, usage: wgpu::BufferUsages::UNIFORM});
            entries.push(wgpu::BindGroupEntry {binding: op.uniform_binding, resource: uniform.as_entire_binding()});
            let data = (!op.data.is_empty()).then(|| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label: Some("HLF exact resize axes"), contents: &op.data, usage: wgpu::BufferUsages::STORAGE}));
            if let Some(data) = &data { entries.push(wgpu::BindGroupEntry {binding: 13, resource: data.as_entire_binding()}); }
            if op.table {
                let lut = self.lut.get_or_init(|| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label: Some("HLF natural cubic LOW8 LUT"), contents: bytemuck::cast_slice(super::hlf_math::packed_brightness_lut()), usage: wgpu::BufferUsages::STORAGE}));
                entries.push(wgpu::BindGroupEntry {binding: 14, resource: lut.as_entire_binding()});
            }
            let bind = compute::bind_group(device, pipeline, Some(op.entry), &entries);
            compute::dispatch(
                encoder, pipeline, &bind, Some(op.entry),
                [op.workgroups[0], op.workgroups[1], 1],
            );
        }
        Ok(BeautyDispatch::Encoded {dispatches: plan.dispatches})
    }
}
