use super::{validation, MakeupBoundary, MakeupDomain, MakeupNode};
use crate::GpuContext;
use anyhow::{ensure, Result};
use std::borrow::Cow;
use wgpu::util::DeviceExt;
/// Build-time WGSL ABI header emitted from `pm_render_contract::gpu_abi`.
pub const SHARED_ABI_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/shared_abi.wgsl"));
pub const SHADER_COMPONENTS: [&str; 3] = ["s6_common.wgsl", "s6_eyes.wgsl", "s6_cosmetics.wgsl"];
pub fn shader_source() -> &'static str {
    concat!(
        include_str!(concat!(env!("OUT_DIR"), "/shared_abi.wgsl")),
        "\n",
        include_str!("../../shaders/s6_common.wgsl"),
        "\n",
        include_str!("../../shaders/s6_eyes.wgsl"),
        "\n",
        include_str!("../../shaders/s6_cosmetics.wgsl")
    )
}
/// Exact source submitted to wgpu, including RNE only for the real F16 output.
/// `shader_source()` remains the complete raw legacy variant for independent validation.
pub fn production_shader_source(boundary: MakeupBoundary) -> String {
    production_shader_from_components(boundary, shader_source())
}
/// Pure composition hook: callers can validate the exact components loaded from disk.
pub fn production_shader_from_components(boundary: MakeupBoundary, components: &str) -> String {
    let with_abi: Cow<'_, str> = if components.starts_with(SHARED_ABI_WGSL) {
        Cow::Borrowed(components)
    } else {
        Cow::Owned(format!("{SHARED_ABI_WGSL}\n{components}"))
    };
    if boundary.domain() == MakeupDomain::LegacyLinear {
        return crate::passes::precision::nearest_even_fp16(&with_abi, "output");
    }
    with_abi
        .replace("texture_storage_2d<rgba16float,write>", "texture_storage_2d<rgba32float,write>")
        .replace("fn input_display(v:vec3f)->vec3f {return gamma(v);}",
                 "fn input_display(v:vec3f)->vec3f {return clamp(clean(v),vec3f(0.),vec3f(1.));}")
        .replace("    let value=linear(clamp(clean(rgb),vec3f(0.),vec3f(1.)))+max(original-1.,vec3f(0.));\n    return max(clean(value),vec3f(0.));",
                 "    return clamp(clean(rgb),vec3f(0.),vec3f(1.));")
}
pub struct Pipelines {
    stages: [wgpu::ComputePipeline; 5],
    domain: MakeupDomain,
}
impl Pipelines {
    pub fn new(context: &GpuContext, boundary: MakeupBoundary) -> Result<Self> {
        let source = production_shader_source(boundary);
        let stages = context.with_validation_scope("S6", |device, _| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("S6 native display portrait plugin"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let cache = context.pipeline_cache();
            Ok([
                "detect",
                "feather_h",
                "main",
                "probe_before_red",
                "probe_after_red",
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
            }))
        })?;
        context.mark_pipeline_cache_dirty();
        Ok(Self {
            stages,
            domain: boundary.domain(),
        })
    }
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        node: &MakeupNode<'_>,
    ) -> Result<()> {
        self.encode_stage(device, encoder, input, output, node, 2)
    }
    pub fn encode_checkpoint(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        node: &MakeupNode<'_>,
        checkpoint: super::MakeupCheckpoint,
    ) -> Result<()> {
        self.encode_stage(
            device,
            encoder,
            input,
            output,
            node,
            match checkpoint {
                super::MakeupCheckpoint::BeforeEyeRed => 3,
                super::MakeupCheckpoint::AfterEyeRed => 4,
            },
        )
    }
    fn encode_stage(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        node: &MakeupNode<'_>,
        finish: usize,
    ) -> Result<()> {
        ensure!(
            node.pass.accepts_device(device),
            "S6 encoder device differs from factory device"
        );
        let extent = [output.width(), output.height()];
        ensure!(
            if self.domain == MakeupDomain::NativeDisplaySrgb {
                input.format() == wgpu::TextureFormat::Rgba32Float
            } else {
                matches!(
                    input.format(),
                    wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float
                )
            },
            "S6 input format differs from explicit factory domain {:?}",
            self.domain
        );
        validation::image(input, extent, input.format(), false)?;
        validation::image(
            output,
            extent,
            if finish == 2 && self.domain == MakeupDomain::LegacyLinear {
                wgpu::TextureFormat::Rgba16Float
            } else {
                wgpu::TextureFormat::Rgba32Float
            },
            true,
        )?;
        ensure!(input != output, "S6 output aliases input");
        let geometry = node.inputs.geometry.unwrap();
        ensure!(
            input != geometry && output != geometry,
            "S6 graph images/checkpoints must not alias source coordinates"
        );
        validation::image(geometry, extent, wgpu::TextureFormat::Rgba32Float, false)?;
        let r = node.resources.as_ref().unwrap();
        let bright = node.packed.eyes[0] > 0.;
        if bright {
            for t in [r.catchlight_raw, r.catchlight_horizontal] {
                validation::image(t, extent, wgpu::TextureFormat::Rgba8Uint, true)?;
            }
        }
        for t in [
            r.catchlight_raw,
            r.catchlight_horizontal,
            r.curves,
            r.contour,
        ] {
            ensure!(
                t != input && t != output && t != geometry,
                "S6 scratch/assets alias graph image"
            );
        }
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S6 typed controls and poses"),
            contents: bytemuck::bytes_of(&node.packed),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let masks = node.inputs.masks.unwrap();
        let luts = node.luts.as_ref().unwrap();
        for stage in (if bright { 0..2 } else { 0..0 }).chain(std::iter::once(finish)) {
            let sampled = match stage {
                0 => vec![(0, input), (2, geometry), (20, r.catchlight_raw)],
                1 => vec![
                    (6, r.curves),
                    (8, r.catchlight_raw),
                    (20, r.catchlight_horizontal),
                ],
                3 | 4 => vec![
                    (0, input),
                    (2, geometry),
                    (6, r.curves),
                    (8, r.catchlight_horizontal),
                    (21, output),
                ],
                _ => vec![
                    (0, input),
                    (1, output),
                    (2, geometry),
                    (6, r.curves),
                    (7, r.contour),
                    (8, r.catchlight_horizontal),
                ],
            };
            let views: Vec<_> = sampled
                .iter()
                .map(|(slot, t)| (*slot, t.create_view(&Default::default())))
                .collect();
            let mut entries: Vec<_> = views
                .iter()
                .map(|(slot, view)| wgpu::BindGroupEntry {
                    binding: *slot,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            if stage != 1 {
                entries.push(wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 4,
                    resource: binding(masks.face),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 5,
                    resource: binding(masks.semantics.unwrap_or(masks.face)),
                });
            }
            if stage >= 2 {
                entries.push(wgpu::BindGroupEntry {
                    binding: 10,
                    resource: luts.buffer.as_entire_binding(),
                });
            }
            let layout = self.stages[stage].get_bind_group_layout(0);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("S6 stage resources"),
                layout: &layout,
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(
                    [
                        "S6 catchlight detect",
                        "S6 catchlight feather",
                        "S6 ordered display beauty",
                        "S6 pre-quantization checkpoint",
                        "S6 post-quantization checkpoint",
                    ][stage],
                ),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.stages[stage]);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(extent[0].div_ceil(8), extent[1].div_ceil(8), 1);
        }
        Ok(())
    }
}
fn binding(value: crate::aux::local_controls::PackedMask<'_>) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: value.buffer,
        offset: 0,
        size: wgpu::BufferSize::new(value.metadata.packed_byte_len().unwrap()),
    })
}
