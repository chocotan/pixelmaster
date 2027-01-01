use crate::passes::compute;
use super::{plan::Stage, MoistureInputs, MoistureParams, MoisturePlan, MoistureResources};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
const NAMES: [&[&str]; 4] = [
    &["build", "down"],
    &["init", "refine", "clean"],
    &["top", "direction", "majority", "directed"],
    &["up", "finish"],
];
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Uniform {
    size: [u32; 4],
    ab: [u32; 4],
    cd: [u32; 4],
    canvas: [u32; 4],
    controls: [f32; 4],
}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
impl MoisturePlan {
    pub(crate) fn uniform_bytes(&self) -> u64 {
        (self.dispatches() * std::mem::size_of::<Uniform>()) as u64
    }
}
pub struct MoisturePass {
    pipelines: Vec<Vec<wgpu::ComputePipeline>>,
    byte_pipelines: [wgpu::ComputePipeline;2],
}
impl MoisturePass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::new_cached(device, None)
    }
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let up = crate::passes::precision::nearest_even_fp16(
            include_str!("../../../shaders/s3_moisture_up.wgsl"),
            "linear_out",
        );
        let sources = [
            include_str!("../../../shaders/s3_moisture_pyramid.wgsl"),
            include_str!("../../../shaders/s3_moisture_masks.wgsl"),
            include_str!("../../../shaders/s3_moisture_filter.wgsl"),
            up.as_str(),
        ];
        let pipelines = sources
            .into_iter()
            .enumerate()
            .map(|(i, source)| {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("S3 fixed-point Portraiture"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                NAMES[i]
                    .iter()
                    .map(|name| compute::entry_pipeline(device, &module, name, cache))
                    .collect()
            })
            .collect();
        let byte_sources=super::byte_shader_sources();
        let byte_pipelines=std::array::from_fn(|i| {
            let module=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("S3 moisture byte boundary"),source:wgpu::ShaderSource::Wgsl(byte_sources[i].as_str().into())});
            compute::pipeline(
                device, &module, None, "S3 moisture byte boundary",
                if i == 0 { "build" } else { "finish" }, cache,
            )
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("S3 moisture pipeline validation failed: {error}");
        }
        Ok(Self { pipelines, byte_pipelines })
    }
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        p: &MoistureParams,
        inputs: &MoistureInputs<'_>,
        resources: Option<&MoistureResources<'_>>,
    ) -> Result<()> {
        let plan = MoisturePlan::new(input.width(), input.height(), p, inputs.beauty.coverage)?;
        if plan.is_identity() {
            return Ok(());
        }
        inputs.beauty.validate(input.width(), input.height())?;
        ensure!(
            input != output
                && input.format() == inputs.source_precision.format()
                && (
                    input.width(),
                    input.height(),
                    wgpu::TextureFormat::Rgba16Float
                ) == (output.width(), output.height(), output.format()),
            "S3 moisture typed graph boundary mismatch"
        );
        ensure!(
            input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && output
                    .usage()
                    .contains(wgpu::TextureUsages::STORAGE_BINDING),
            "S3 moisture boundary usage mismatch"
        );
        let buffers = resources
            .ok_or_else(|| anyhow::anyhow!("S3 moisture missing caller-budgeted packed buffers"))?;
        buffers.validate(&plan)?;
        ensure!(
            plan.slots.iter().all(
                |slot| slot.bytes <= u64::from(device.limits().max_storage_buffer_binding_size)
            ),
            "S3 moisture storage binding limit; full-canvas packed buffers exceed device binding bound (use bounded moisture_consumer for large exports)"
        );
        for stage in &plan.stages {
            self.stage(
                device, encoder, input, output, p, inputs, &plan, buffers, stage, false, None,
            )?;
        }
        Ok(())
    }
    /// Native byte input/output with source_fields mask projection (aligned with zoomed ROI tiles,
    /// crop/rotate, liquify, and other S3 passes); HDR/alpha restore belongs to the factory.
    pub fn encode_byte(&self, device:&wgpu::Device, encoder:&mut wgpu::CommandEncoder, input:&wgpu::Texture, output:&wgpu::Texture, p:&MoistureParams, inputs:&MoistureInputs<'_>, resources:&MoistureResources<'_>)->Result<()> {
        self.encode_byte_for_canvas(device, encoder, input, output, p, inputs, resources, [input.width(), input.height()])
    }
    /// A window uses the same five pyramid levels as a full-canvas render.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_byte_for_canvas(&self, device:&wgpu::Device, encoder:&mut wgpu::CommandEncoder, input:&wgpu::Texture, output:&wgpu::Texture, p:&MoistureParams, inputs:&MoistureInputs<'_>, resources:&MoistureResources<'_>, full_canvas:[u32;2])->Result<()> {
        let plan = MoisturePlan::for_canvas(
            [input.width(), input.height()], full_canvas, inputs.beauty.tile_origin,
            None, p, inputs.beauty.coverage,
        )?;
        self.encode_byte_with_guard(device,encoder,input,output,p,inputs,resources,None,&plan)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_byte_with_guard(&self, device:&wgpu::Device, encoder:&mut wgpu::CommandEncoder, input:&wgpu::Texture, output:&wgpu::Texture, p:&MoistureParams, inputs:&MoistureInputs<'_>, resources:&MoistureResources<'_>, guard:Option<&wgpu::Texture>,plan:&MoisturePlan)->Result<()> {
        ensure!([plan.width,plan.height]==[input.width(),input.height()],"S3 moisture plan/texture extent mismatch");
        if plan.is_identity() {return Ok(());}
        inputs.beauty.validate(input.width(),input.height())?;
        ensure!(input!=output && [input.width(),input.height()]==[output.width(),output.height()],"S3 moisture byte alias/extent mismatch");
        for (t,usage) in [(input,wgpu::TextureUsages::TEXTURE_BINDING),(output,wgpu::TextureUsages::STORAGE_BINDING)] {
            ensure!(t.format()==wgpu::TextureFormat::Rgba8Uint && t.usage().contains(usage) && t.dimension()==wgpu::TextureDimension::D2 && t.depth_or_array_layers()==1 && t.mip_level_count()==1 && t.sample_count()==1 && t.width().max(t.height())<=device.limits().max_texture_dimension_2d,"S3 moisture byte texture contract");
        }
        resources.validate(plan)?;
        ensure!(plan.slots.iter().all(|s|s.bytes<=u64::from(device.limits().max_storage_buffer_binding_size)),"S3 moisture full-canvas packed buffer exceeds device binding bound");
        if let Some(atlas)=guard {
            let face=inputs.beauty.face_mask.unwrap();
            ensure!(atlas.width()==face.width() && (atlas.height()==face.height() || atlas.height()==2*face.height()),"S3 moisture guard extent mismatch");
        }
        for stage in &plan.stages {self.stage(device,encoder,input,output,p,inputs,plan,resources,stage,true,guard)?;}
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        p: &MoistureParams,
        inputs: &MoistureInputs<'_>,
        plan: &MoisturePlan,
        r: &MoistureResources<'_>,
        stage: &Stage,
        byte: bool,
        guard: Option<&wgpu::Texture>,
    ) -> Result<()> {
        let mut dimensions = [[1u32; 2]; 4];
        for (i, dim) in dimensions.iter_mut().enumerate() {
            if let Some(id) = stage.inputs[i] {
                let image = &plan.images[id];
                *dim = [image.width, image.height];
            }
        }
        let mut extent = [stage.width, stage.height];
        if plan.orientation & 4 != 0 {
            extent.swap(0, 1);
            for dim in &mut dimensions {
                dim.swap(0, 1);
            }
        }
        let flags = match stage.entry {
            "build" | "finish" => plan.orientation,
            _ => stage.flags,
        };
        let u = Uniform {
            size: [extent[0], extent[1], stage.level, flags],
            ab: [
                dimensions[0][0],
                dimensions[0][1],
                dimensions[1][0],
                dimensions[1][1],
            ],
            cd: [
                dimensions[2][0],
                dimensions[2][1],
                dimensions[3][0],
                dimensions[3][1],
            ],
            canvas: [plan.width, plan.height, plan.phase[0], plan.phase[1]],
            controls: [p.face_amount / 100., p.body_amount / 100., 0., 0.],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S3 fixed-point stage parameters"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut bindings = Vec::new();
        for (binding, id) in stage.inputs.iter().enumerate() {
            if let Some(id) = id {
                bindings.push(wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: r.buffers[plan.images[*id].slot].as_entire_binding(),
                });
            }
        }
        if let Some(id) = stage.output {
            bindings.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: r.buffers[plan.images[id].slot].as_entire_binding(),
            });
        }
        bindings.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: uniform.as_entire_binding(),
        });
        if matches!(stage.entry,"init"|"top"|"direction"|"directed"|"up"|"finish") {bindings.push(wgpu::BindGroupEntry {binding:12,resource:r.tables.as_entire_binding()});}
        let textures: Vec<(u32, &wgpu::Texture)> = match stage.entry {
            "build" => vec![(8, input)],
            "finish" => vec![
                (8, input),
                (9, inputs.beauty.face_mask.unwrap()),
                (10, inputs.beauty.source_fields.unwrap()),
                (11, output),
                // Aliasing both inputs makes the extra organ exclusion exactly zero.
                (13, guard.unwrap_or_else(|| inputs.beauty.face_mask.unwrap())),
            ],
            _ => vec![],
        };
        let views = compute::texture_views(&textures);
        bindings.extend(compute::texture_entries(&views));
        let index = NAMES[stage.module]
            .iter()
            .position(|name| *name == stage.entry)
            .unwrap();
        let pipeline = if byte && stage.entry=="build" {&self.byte_pipelines[0]} else if byte && stage.entry=="finish" {&self.byte_pipelines[1]} else {&self.pipelines[stage.module][index]};
        let bind = compute::bind_group(device, pipeline, Some(stage.entry), &bindings);
        compute::dispatch(
            encoder, pipeline, &bind, Some(stage.entry),
            compute::groups_8x8(extent),
        );
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn uniform_layout_matches() {
        assert_eq!(std::mem::size_of::<super::Uniform>(), 80);
    }
}
