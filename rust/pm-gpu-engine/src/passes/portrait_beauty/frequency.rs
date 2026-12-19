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
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sources = composition::shader_sources(wgpu::TextureFormat::Rgba32Float)?;
        let mut pipelines = HashMap::new();
        let pipeline = |name: &str, source: &str, entry: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(source.into()) });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label: Some(entry), layout: None, module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache})
        };
        for (name, source) in &sources {
            let entries: &[&'static str] = match *name { "prepare" => &["prepare"], "frequency" => composition::hlf::ENTRIES, "exit" => &["finish"], _ => continue };
            for &entry in entries { pipelines.insert((*name, entry), pipeline(name, source, entry)); }
        }
        let f16 = composition::shader_sources(wgpu::TextureFormat::Rgba16Float)?;
        let finish_f16 = pipeline("HLF explicit F16 exit", &f16.iter().find(|(name, _)| *name == "exit").unwrap().1, "finish");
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
            let views: Vec<_> = textures.iter().map(|(binding, t)| (*binding, t.create_view(&Default::default()))).collect();
            let mut entries: Vec<_> = views.iter().map(|(binding, view)| wgpu::BindGroupEntry {binding: *binding, resource: wgpu::BindingResource::TextureView(view)}).collect();
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label: Some(op.entry), contents: &op.uniform, usage: wgpu::BufferUsages::UNIFORM});
            entries.push(wgpu::BindGroupEntry {binding: op.uniform_binding, resource: uniform.as_entire_binding()});
            let data = (!op.data.is_empty()).then(|| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label: Some("HLF exact resize axes"), contents: &op.data, usage: wgpu::BufferUsages::STORAGE}));
            if let Some(data) = &data { entries.push(wgpu::BindGroupEntry {binding: 13, resource: data.as_entire_binding()}); }
            if op.table {
                let lut = self.lut.get_or_init(|| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label: Some("HLF natural cubic LOW8 LUT"), contents: bytemuck::cast_slice(super::hlf_math::packed_brightness_lut()), usage: wgpu::BufferUsages::STORAGE}));
                entries.push(wgpu::BindGroupEntry {binding: 14, resource: lut.as_entire_binding()});
            }
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {label: Some(op.entry), layout: &pipeline.get_bind_group_layout(0), entries: &entries});
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label: Some(op.entry), timestamp_writes: None});
            pass.set_pipeline(pipeline); pass.set_bind_group(0, &bind, &[]); pass.dispatch_workgroups(op.workgroups[0], op.workgroups[1], 1);
        }
        Ok(BeautyDispatch::Encoded {dispatches: plan.dispatches})
    }
}
