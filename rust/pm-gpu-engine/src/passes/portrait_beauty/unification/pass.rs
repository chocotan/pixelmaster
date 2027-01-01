use super::super::{arithmetic, BeautyDispatch, NativeArithmetic, SurfacePass};
use super::{
    UnificationByteState, UnificationInputs, UnificationParams, UnificationPlan,
    UnificationResources,
};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Uniform {
    size: [u32; 4],
    controls: [f32; 4],
    deltas: [[f32; 4]; pm_render_contract::semantics::PERSON_SLOTS + 1],
    bank: [u32; 4],
}
pub(crate) const UNIFORM_BYTES: usize = std::mem::size_of::<Uniform>();
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
/// Full WGSL composition for Naga and driver validation; no excluded fragments.
pub fn shader_source(format: wgpu::TextureFormat) -> Result<String> {
    shader_source_with_arithmetic(format, NativeArithmetic::HostFma)
}
pub fn shader_source_with_arithmetic(format: wgpu::TextureFormat, arithmetic: NativeArithmetic) -> Result<String> {
    shader_source_from_components_with_arithmetic(format, include_str!("../../../shaders/s3_unification.wgsl"), arithmetic)
}
pub fn shader_source_from_components(format: wgpu::TextureFormat, source: &str) -> Result<String> {
    shader_source_from_components_with_arithmetic(format, source, NativeArithmetic::HostFma)
}
pub fn shader_source_from_components_with_arithmetic(format: wgpu::TextureFormat, source: &str, arithmetic: NativeArithmetic) -> Result<String> {
    let source = arithmetic::unification_shader_from_components(source, arithmetic)?;
    match format {
        wgpu::TextureFormat::Rgba32Float => Ok(source),
        wgpu::TextureFormat::Rgba16Float => Ok(crate::passes::precision::nearest_even_fp16(
            &source.replace(
                "var linear_out:texture_storage_2d<rgba32float,write>",
                "var linear_out:texture_storage_2d<rgba16float,write>",
            ),
            "linear_out",
        )),
        _ => anyhow::bail!(
            "S3 unification output must be linear RGBA32Float or diagnostic RGBA16Float"
        ),
    }
}
/// Only the composition kernels have an atlas. Keep the standalone byte
/// interface and unguarded export path free of additional texture bindings.
pub(crate) fn with_face_guard_entries(source: &str) -> String {
    const ENTRIES: &str = r#"
@compute @workgroup_size(8,8)
fn unify_guarded(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);
    write_guarded(xy,body_delta(xy));
}
@compute @workgroup_size(8,8)
fn unify_face_guarded(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);
    write_guarded(xy,vec3f(0.));
}
"#;
    [source, ENTRIES].concat()
}
/// Preferred factory emits F32, keeping HDR and alpha in their original precision.
pub struct UnificationPass {
    surface: SurfacePass,
    pipelines: [wgpu::ComputePipeline; 7],
    output_format: wgpu::TextureFormat,
}
impl UnificationPass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_output_format(device, wgpu::TextureFormat::Rgba32Float)
    }
    pub fn with_output_format(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
    ) -> Result<Self> {
        Self::with_output_format_and_arithmetic(device, output_format, NativeArithmetic::HostFma)
    }
    pub fn with_output_format_and_arithmetic(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        arithmetic: NativeArithmetic,
    ) -> Result<Self> {
        Self::with_output_format_and_arithmetic_cached(device, output_format, arithmetic, None)
    }
    pub fn with_output_format_and_arithmetic_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        arithmetic: NativeArithmetic,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let source = shader_source_with_arithmetic(output_format, arithmetic)?;
        let surface = SurfacePass::with_arithmetic_cached(device, arithmetic, cache)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native S3 unification"),
            source: wgpu::ShaderSource::Wgsl(with_face_guard_entries(&source).into()),
        });
        let pipelines = [
            "dominant_rows",
            "dominant_finish",
            "unify",
            "unify_face",
            "finish",
            "unify_guarded",
            "unify_face_guarded",
        ]
        .map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("S3 unification pipeline validation failed: {error}");
        }
        Ok(Self {
            surface,
            pipelines,
            output_format,
        })
    }
    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }
    /// Standalone diagnostic wrapper: original linear -> references -> byte stage
    /// -> one linear/HDR/alpha exit. Compose production S3 with `encode_byte`.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        p: &UnificationParams,
        inputs: &UnificationInputs<'_>,
        resources: Option<&UnificationResources<'_>>,
    ) -> Result<BeautyDispatch> {
        let size = [input.width(), input.height()];
        let plan = UnificationPlan::new(size[0], size[1], p, inputs.beauty.coverage)?;
        if plan.is_identity() {
            return Ok(BeautyDispatch::Bypassed);
        }
        inputs.validate(device, size, p)?;
        for t in [input, output] {
            super::inputs::validate_texture(device, t)?;
        }
        ensure!(
            input != output
                && input.format() == inputs.source_precision.format()
                && [output.width(), output.height()] == size
                && output.format() == self.output_format
                && input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && output
                    .usage()
                    .contains(wgpu::TextureUsages::STORAGE_BINDING),
            "S3 unification linear input/output format/extent/usage/alias mismatch"
        );
        let r = resources
            .ok_or_else(|| anyhow::anyhow!("S3 unification missing caller-budgeted resources"))?;
        r.validate(device, &plan)?;
        ensure!(
            r.images.iter().all(|t| *t != input
                && *t != output
                && Some(*t) != inputs.beauty.face_mask
                && Some(*t) != inputs.beauty.source_fields),
            "S3 unification scratch aliases external image"
        );
        let state = r.byte_state(&plan, inputs);
        state.validate(device, size, inputs, r.images[8])?;
        self.surface.encode_references(
            device,
            encoder,
            input,
            &inputs.beauty,
            Some(&r.references(&plan)),
        )?;
        self.encode_dominant(device, encoder, &state, r.images[6], p, inputs)?;
        self.encode_byte(device, encoder, &state, r.images[8], p, inputs)?;
        self.encode_exit(
            device,
            encoder,
            input,
            output,
            r.images[8],
            state.masks,
            p,
            inputs,
        )?;
        Ok(BeautyDispatch::Encoded {
            dispatches: plan.references.stages.len() as u8 + 4,
        })
    }
    /// One final byte -> linear exit. Retain the original upstream image and call
    /// this once after the ordered S3 byte operators; never after each leaf.
    pub fn encode_exit(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        original: &wgpu::Texture,
        output: &wgpu::Texture,
        bytes: &wgpu::Texture,
        masks: &wgpu::Texture,
        p: &UnificationParams,
        inputs: &UnificationInputs<'_>,
    ) -> Result<()> {
        p.validate()?;
        let size = [original.width(), original.height()];
        inputs.validate(device, size, p)?;
        for (t, format, usage) in [
            (
                original,
                inputs.source_precision.format(),
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            (
                output,
                self.output_format,
                wgpu::TextureUsages::STORAGE_BINDING,
            ),
            (
                bytes,
                wgpu::TextureFormat::Rgba8Uint,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            (
                masks,
                wgpu::TextureFormat::Rgba8Uint,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
        ] {
            super::inputs::validate_texture(device, t)?;
            ensure!(
                [t.width(), t.height()] == size
                    && t.format() == format
                    && t.usage().contains(usage),
                "S3 unification final exit extent/format/usage mismatch"
            );
        }
        ensure!(
            [
                original,
                bytes,
                masks,
                inputs.beauty.face_mask.unwrap(),
                inputs.beauty.source_fields.unwrap()
            ]
            .iter()
            .all(|t| *t != output)
                && bytes != masks,
            "S3 unification final exit output aliases live input"
        );
        let u = uniform(device, size, p, inputs, 0);
        self.dispatch(
            device,
            encoder,
            4,
            &[(0, bytes), (1, masks), (11, original), (12, output)],
            Some(&u),
            None,
            size.map(|v| v.div_ceil(8)),
        );
        Ok(())
    }
    /// Native 12x12 face/body target. Call once after original-byte references;
    /// results remain live through unification. No source/HDR conversion occurs.
    pub fn encode_dominant(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        state: &UnificationByteState<'_>,
        rows: &wgpu::Texture,
        p: &UnificationParams,
        inputs: &UnificationInputs<'_>,
    ) -> Result<()> {
        p.validate()?;
        if p.is_identity()
            || inputs.beauty.coverage == super::super::resource_plan::MaskCoverage::Empty
        {
            return Ok(());
        }
        let size = [state.water_rgb.width(), state.water_rgb.height()];
        inputs.validate(device, size, p)?;
        ensure!(
            state.key == inputs.expected_key
                && state.geometry_revision == inputs.beauty.geometry_revision,
            "S3 dominant stale byte-state epoch"
        );
        for (t, extent, format, usage) in [
            (
                state.masks,
                size,
                wgpu::TextureFormat::Rgba8Uint,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            (
                state.regional,
                size,
                wgpu::TextureFormat::Rgba8Uint,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            (
                rows,
                [2, 12],
                wgpu::TextureFormat::Rgba32Float,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            ),
            (
                state.dominant,
                [2, 1],
                wgpu::TextureFormat::Rgba32Float,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            ),
        ] {
            super::inputs::validate_texture(device, t)?;
            ensure!(
                [t.width(), t.height()] == extent
                    && t.format() == format
                    && t.usage().contains(usage),
                "S3 dominant image extent/format/usage mismatch"
            );
        }
        ensure!(
            [
                state.water_rgb,
                state.masks,
                state.fine,
                state.coarse,
                state.regional,
                state.wide,
                state.dominant,
                inputs.beauty.face_mask.unwrap(),
                inputs.beauty.source_fields.unwrap()
            ]
            .iter()
            .all(|t| *t != rows)
                && [
                    state.water_rgb,
                    state.masks,
                    state.fine,
                    state.coarse,
                    state.regional,
                    state.wide,
                    inputs.beauty.face_mask.unwrap(),
                    inputs.beauty.source_fields.unwrap()
                ]
                .iter()
                .all(|t| *t != state.dominant),
            "S3 dominant scratch aliases a live external image"
        );
        let u = uniform(device, size, p, inputs, 0);
        self.dispatch(
            device,
            encoder,
            0,
            &[(1, state.masks), (4, state.regional), (14, rows)],
            Some(&u),
            None,
            [2, 12],
        );
        self.dispatch(
            device,
            encoder,
            1,
            &[(13, rows), (15, state.dominant)],
            None,
            None,
            [2, 1],
        );
        Ok(())
    }
    /// Exactly one native deoil/unify byte store; no linear or HDR round-trip.
    pub fn encode_byte(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        state: &UnificationByteState<'_>,
        output: &wgpu::Texture,
        p: &UnificationParams,
        inputs: &UnificationInputs<'_>,
    ) -> Result<BeautyDispatch> {
        self.encode_byte_with_guard(device, encoder, state, output, p, inputs, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_byte_with_guard(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        state: &UnificationByteState<'_>,
        output: &wgpu::Texture,
        p: &UnificationParams,
        inputs: &UnificationInputs<'_>,
        guard: Option<(&wgpu::Texture, u32)>,
    ) -> Result<BeautyDispatch> {
        p.validate()?;
        if p.is_identity()
            || inputs.beauty.coverage == super::super::resource_plan::MaskCoverage::Empty
        {
            return Ok(BeautyDispatch::Bypassed);
        }
        let size = [state.water_rgb.width(), state.water_rgb.height()];
        inputs.validate(device, size, p)?;
        state.validate(device, size, inputs, output)?;
        let face = inputs.beauty.face_mask.unwrap();
        let mut textures = vec![
            (0, state.water_rgb),
            (1, state.masks),
            (2, state.fine),
            (3, state.coarse),
            (4, state.regional),
            (5, state.wide),
            (6, state.dominant),
            (10, output),
        ];
        let body = p.body > 0.;
        if body || guard.is_some() {
            textures.push((7, inputs.beauty.source_fields.unwrap()));
        }
        if let Some((g, planes)) = guard {
            ensure!(
                g.width() == face.width() && g.height() == face.height() * planes,
                "S3 face unification guard extent mismatch"
            );
            textures.push((11, g));
        }
        let bank = if body {
            Some(inputs.semantic_packed_mask.unwrap().buffer)
        } else {
            None
        };
        let u = uniform(device, size, p, inputs, guard.map_or(0, |(_, planes)| planes));
        self.dispatch(
            device,
            encoder,
            match (body, guard.is_some()) {
                (true, false) => 2,
                (false, false) => 3,
                (true, true) => 5,
                (false, true) => 6,
            },
            &textures,
            Some(&u),
            bank,
            size.map(|v| v.div_ceil(8)),
        );
        Ok(BeautyDispatch::Encoded { dispatches: 1 })
    }
    fn dispatch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        index: usize,
        textures: &[(u32, &wgpu::Texture)],
        u: Option<&wgpu::Buffer>,
        bank: Option<&wgpu::Buffer>,
        groups: [u32; 2],
    ) {
        let views: Vec<_> = textures
            .iter()
            .map(|(binding, t)| (*binding, t.create_view(&Default::default())))
            .collect();
        let mut entries: Vec<_> = views
            .iter()
            .map(|(binding, v)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: wgpu::BindingResource::TextureView(v),
            })
            .collect();
        if let Some(u) = u {
            entries.push(wgpu::BindGroupEntry {
                binding: 9,
                resource: u.as_entire_binding(),
            });
        }
        if let Some(bank) = bank {
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: bank.as_entire_binding(),
            });
        }
        let pipeline = &self.pipelines[index];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S3 unification bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("S3 unification"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], 1);
    }
}
fn uniform(
    device: &wgpu::Device,
    size: [u32; 2],
    p: &UnificationParams,
    inputs: &UnificationInputs<'_>,
    guard_planes: u32,
) -> wgpu::Buffer {
    let extent = inputs.semantic_packed_mask.map_or([0, 0], |m| m.extent);
    let mut controls = p.controls();
    controls[2] = guard_planes as f32;
    let u = Uniform {
        size: [size[0], size[1], 0, 0],
        controls,
        deltas: *inputs.statistics.unwrap().body_deltas(),
        bank: [extent[0], extent[1], 0, inputs.statistics.unwrap().semantic_slots()],
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("native S3 unification controls and measured statistics"),
        contents: bytemuck::bytes_of(&u),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}
#[cfg(test)]
mod tests {
    #[test]
    fn uniform_within_contract() {
        assert_eq!(std::mem::size_of::<super::Uniform>(), 864);
    }
}
