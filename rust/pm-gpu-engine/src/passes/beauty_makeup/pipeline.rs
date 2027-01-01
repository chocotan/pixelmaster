use crate::passes::compute;
use super::{validation, MakeupBoundary, MakeupDomain, MakeupMasks, MakeupNode, MakeupResources};
use crate::GpuContext;
use anyhow::{ensure, Result};
use std::borrow::Cow;
use wgpu::util::DeviceExt;
/// Build-time WGSL ABI header emitted from `pm_render_contract::gpu_abi`.
pub const SHARED_ABI_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/shared_abi.wgsl"));
pub const SHADER_COMPONENTS: [&str; 4] = ["s6_common.wgsl", "s6_eyes.wgsl", "s6_eyelight.wgsl", "s6_cosmetics.wgsl"];
pub fn shader_source() -> &'static str {
    concat!(
        include_str!(concat!(env!("OUT_DIR"), "/shared_abi.wgsl")),
        "\n",
        include_str!("../../shaders/s6_common.wgsl"),
        "\n",
        include_str!("../../shaders/s6_eyes.wgsl"),
        "\n",
        include_str!("../../shaders/s6_eyelight.wgsl"),
        "\n",
        include_str!("../../shaders/s6_cosmetics.wgsl")
    )
}
/// Exact source submitted to wgpu, including RNE only for the real F16 output.
/// `shader_source()` remains the complete raw legacy variant for independent validation.
pub fn production_shader_source(boundary: MakeupBoundary) -> String {
    production_shader_from_components(boundary, shader_source())
}

const DISPLAY_DOMAIN: &str = r#"@group(0) @binding(1) var output:texture_storage_2d<rgba32float,write>;
fn input_display(v:vec3f)->vec3f {return clamp(clean(v),vec3f(0.),vec3f(1.));}
fn output_rgb(rgb:vec3f,original:vec3f)->vec3f {return clamp(clean(rgb),vec3f(0.),vec3f(1.));}"#;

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
    crate::passes::shader_source::slot(&with_abi, "s6-domain")
        .expect("S6 display domain")
        .bind(DISPLAY_DOMAIN)
}
/// Entry-point order of `Pipelines::stages`.
pub(super) const STAGE_ENTRIES: [&str; 3] = ["main", "probe_before_red", "probe_after_red"];
pub(super) const STAGE_MAIN: usize = 0;
pub(super) const STAGE_BEFORE_RED: usize = 1;
pub(super) const STAGE_AFTER_RED: usize = 2;

/// Both output domains use the same slots. The two diagnostic stages write
/// their checkpoint at 21 and omit the contour asset.
pub(super) fn stage_views(
    stage: usize,
    input: &wgpu::Texture,
    output: &wgpu::Texture,
    geometry: &wgpu::Texture,
    resources: &MakeupResources<'_>,
) -> Vec<(u32, wgpu::TextureView)> {
    match stage {
        STAGE_BEFORE_RED | STAGE_AFTER_RED => compute::texture_views(&[
            (0, input), (2, geometry), (6, resources.curves), (21, output),
        ]),
        _ => compute::texture_views(&[
            (0, input), (1, output), (2, geometry), (6, resources.curves), (7, resources.contour),
        ]),
    }
}

pub(super) fn stage_buffers<'a>(
    uniform: &'a wgpu::Buffer,
    masks: MakeupMasks<'a>,
    highlights: &'a wgpu::Buffer,
    luts: &'a wgpu::Buffer,
) -> [wgpu::BindGroupEntry<'a>; 5] {
    [
        wgpu::BindGroupEntry { binding: 3, resource: uniform.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 4, resource: masks.face.binding() },
        wgpu::BindGroupEntry { binding: 5, resource: masks.semantics.unwrap_or(masks.face).binding() },
        wgpu::BindGroupEntry { binding: 9, resource: highlights.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 10, resource: luts.as_entire_binding() },
    ]
}

pub struct Pipelines {
    stages: [wgpu::ComputePipeline; STAGE_ENTRIES.len()],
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
            Ok(STAGE_ENTRIES.map(|entry| compute::entry_pipeline(device, &module, entry, cache)))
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
        self.encode_stage(device, encoder, input, output, node, STAGE_MAIN)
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
                super::MakeupCheckpoint::BeforeEyeRed => STAGE_BEFORE_RED,
                super::MakeupCheckpoint::AfterEyeRed => STAGE_AFTER_RED,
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
            if finish == STAGE_MAIN && self.domain == MakeupDomain::LegacyLinear {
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
        for t in [r.catchlight_raw, r.catchlight_horizontal, r.curves, r.contour] {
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
        let highlights = super::eyes::highlight_buffer(
            device,
            node.inputs.eye_highlight,
            node.packed.eyes[0] > 0.,
            node.packed.face[1] > 0.001,
        );
        let views = stage_views(finish, input, output, geometry, r);
        let mut entries: Vec<_> = compute::texture_entries(&views).collect();
        entries.extend(stage_buffers(&uniform, masks, &highlights, luts.buffer));
        if finish == STAGE_MAIN {
            entries.extend(node.eyelight.as_ref().unwrap().entries());
        }
        let group = compute::bind_group(
            device, &self.stages[finish], Some("S6 stage resources"), &entries,
        );
        let label = [
            "S6 ordered display beauty",
            "S6 pre-quantization checkpoint",
            "S6 post-quantization checkpoint",
        ][finish];
        compute::dispatch(
            encoder, &self.stages[finish], &group, Some(label),
            compute::groups_8x8(extent),
        );
        Ok(())
    }
}
