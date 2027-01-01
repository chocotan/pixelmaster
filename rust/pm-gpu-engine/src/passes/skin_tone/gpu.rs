use crate::passes::compute;
use super::{
    bindings, curve_asset, pipeline::Pipelines, validation, SkinToneInputs, SkinToneNode,
    SkinToneParams,
};
use crate::{lut_registry::LutRegistry, texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};
use pm_render_contract::semantics::{ActiveFace, PERSON_SLOTS};
use wgpu::util::DeviceExt;

type Palette = [[f32; 4]; 74];
type OwnerLightness = [[f32; 4]; PERSON_SLOTS.div_ceil(4)];
const USE_OWNER_LIGHTNESS: u32 = 1 << 5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShaderParams {
    amounts: [f32; 4],
    finishing: [f32; 4],
    face_mask: [u32; 4],
    local_mask: [u32; 4],
    curve_rows: [u32; 4],
    translucency: Palette,
    preset: Palette,
    owner_lightness: OwnerLightness,
}

/// B/C/H/S depend only on the slider. Evaluate the same integer L table
/// for each owner in f64 and normalize exactly as the global palette does.
fn owner_lightness(node: &SkinToneNode<'_>) -> Option<OwnerLightness> {
    let degree = node.packed.finishing[1];
    let masks = node.inputs.masks?;
    if degree <= 0.05 || masks.active_face != ActiveFace::All || masks.semantics.is_none() {
        return None;
    }
    let means = node.inputs.statistics?.owner_means?;
    let global = node.packed.translucency_hsl[2];
    let mut changed = false;
    let mut table = OwnerLightness::default();
    for (slot, mean) in means.into_iter().enumerate() {
        let (_, _, [_, _, lightness]) = crate::uniforms::skin::translucency(degree, mean);
        changed |= lightness != global;
        table[slot / 4][slot % 4] = (f64::from(lightness) / 100.) as f32;
    }
    changed.then_some(table)
}

// Five-degree intervals, plus the first two samples for interpolation across red.
// Evaluate the sector knots in f64 once per dispatch instead of per skin pixel.
fn palette(controls: [[f32; 4]; 8]) -> Palette {
    const CENTERS: [usize; 9] = [0, 6, 11, 19, 32, 46, 55, 66, 72];
    const POS: [f64; 8] = [30., 30., 36., 58.5, 63., 40.5, 49.5, 30.];
    const NEG: [f64; 8] = [30., 30., 30., 36., 58.5, 63., 40.5, 49.5];
    let knots: [[f64; 3]; 8] = std::array::from_fn(|i| {
        let [h, s, l, _] = controls[i].map(|v| f64::from(v) / 100.);
        let range = if h < 0. { NEG[i] } else { POS[i] };
        [h * range / 60., s, l]
    });
    let offset = if knots[0][0] < 0. { 6. } else { 0. };
    let mut samples = [[0.; 4]; 74];
    for i in 0..8 {
        let (a, b) = (CENTERS[i], CENTERS[i + 1]);
        for (j, sample) in samples[a..b].iter_mut().enumerate() {
            let t = j as f64 / (b - a) as f64;
            for (c, value) in sample[..3].iter_mut().enumerate() {
                *value = (knots[i][c] + t * (knots[(i + 1) % 8][c] - knots[i][c])) as f32;
            }
        }
    }
    samples.copy_within(..2, 72);
    // The base hue ramp uses the lower f32 neighbor of 1/12.
    for (j, sample) in samples.iter_mut().enumerate() {
        sample[0] += j as f32 * f32::from_bits(0x3daa_aaaa) + offset;
    }
    samples
}

pub struct SkinTonePass {
    pipelines: Pipelines,
}
impl SkinTonePass {
    /// The public graph controls are smaller than the expanded GPU palettes.
    pub(crate) const SHADER_UNIFORM_BYTES: u64 = std::mem::size_of::<ShaderParams>() as u64;

    pub fn new(context: &GpuContext) -> Result<Self> {
        Ok(Self {
            pipelines: Pipelines::new(context)?,
        })
    }

    /// Keep the returned node alive through queue submission: the registry must
    /// not evict resources referenced by still-unsubmitted command encoders.
    pub fn prepare<'a>(
        &'a self,
        context: &GpuContext,
        pool: &mut TexturePool,
        registry: &'a mut LutRegistry,
        params: &SkinToneParams,
        inputs: SkinToneInputs<'a>,
    ) -> Result<SkinToneNode<'a>> {
        self.prepare_for_format(
            context,
            pool,
            registry,
            params,
            inputs,
            wgpu::TextureFormat::Rgba16Float,
        )
    }

    /// The same color algorithm/assets support F16-RNE preview and unquantized F32
    /// linear HDR output. Input may independently be RGBA16Float or RGBA32Float.
    pub fn prepare_for_format<'a>(
        &'a self,
        context: &GpuContext,
        pool: &mut TexturePool,
        registry: &'a mut LutRegistry,
        params: &SkinToneParams,
        inputs: SkinToneInputs<'a>,
        output_format: wgpu::TextureFormat,
    ) -> Result<SkinToneNode<'a>> {
        context.check()?;
        self.pipelines.get(output_format, false)?;
        params.validate()?;
        if let Some(masks) = inputs.masks {
            ensure!(
                masks.active_face == params.active_face,
                "S4 activeFace does not match prepared portrait-mask selection"
            );
        }
        let identity = params.is_identity() || inputs.masks.is_none_or(|m| !m.has_skin);
        let mut packed = if identity {
            SkinToneParams::default().pack(None)?
        } else {
            validation::inputs(&context.device, inputs)?;
            params.pack(inputs.statistics)?
        };
        if !identity {
            curve_asset::prepare(context, pool, registry)?;
            bindings::prepare(context, pool, registry, params)?;
        }
        let curves = if identity {
            None
        } else {
            Some(registry.skin_curve_atlas().ok_or_else(|| {
                anyhow::anyhow!("complete S4 asset set does not fit budget: curve atlas evicted")
            })?)
        };
        let luts = if identity {
            None
        } else {
            bindings::borrow(registry, params)?
        };
        if let Some(masks) = inputs.masks.filter(|_| !identity) {
            let face = masks.face.metadata;
            packed.face_mask = [face.width, face.height, face.channels, 1];
            if let Some(semantics) = masks.semantics {
                let local = semantics.metadata;
                packed.local_mask = [local.width, local.height, local.channels, 1];
            }
        }
        packed.curve_rows[2] = u32::from(output_format == wgpu::TextureFormat::Rgba32Float);
        Ok(SkinToneNode {
            pass: self,
            packed,
            inputs,
            luts,
            curves,
            identity,
            output_format,
        })
    }

    pub(super) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        node: &SkinToneNode<'_>,
    ) -> Result<()> {
        let extent = [output.width(), output.height()];
        ensure!(
            matches!(
                input.format(),
                wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float
            ),
            "S4 input must be linear RGBA16Float or RGBA32Float"
        );
        validation::image(input, extent, false, input.format())?;
        validation::image(output, extent, true, node.output_format)?;
        ensure!(input != output, "S4 output must not alias its input");
        let geometry = node
            .inputs
            .geometry
            .ok_or_else(|| anyhow::anyhow!("S4 geometry missing"))?;
        validation::image(geometry, extent, false, wgpu::TextureFormat::Rgba32Float)?;
        ensure!(geometry != output, "S4 output must not alias geometry");
        let masks = node
            .inputs
            .masks
            .ok_or_else(|| anyhow::anyhow!("S4 portrait mask missing"))?;
        let p = &node.packed;
        let mut params = ShaderParams {
            amounts: p.amounts,
            finishing: p.finishing,
            face_mask: p.face_mask,
            local_mask: p.local_mask,
            curve_rows: p.curve_rows,
            translucency: palette([p.translucency_hsl; 8]),
            preset: palette(p.preset_hsl),
            owner_lightness: OwnerLightness::default(),
        };
        if let Some(table) = owner_lightness(node) {
            params.owner_lightness = table;
            params.curve_rows[3] |= USE_OWNER_LIGHTNESS;
        }
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S4 controls and active curve rows"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let source_view = input.create_view(&Default::default());
        let output_view = output.create_view(&Default::default());
        let geometry_view = geometry.create_view(&Default::default());
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&source_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&output_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&geometry_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: masks.face.binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: masks.semantics.unwrap_or(masks.face).binding(),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: node
                    .curves
                    .ok_or_else(|| anyhow::anyhow!("S4 curve atlas missing"))?
                    .as_entire_binding(),
            },
        ];
        if let Some(luts) = &node.luts {
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(luts.sampler),
            });
            entries.extend(luts.views.iter().enumerate().map(|(slot, view)| {
                wgpu::BindGroupEntry {
                    binding: 7 + slot as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                }
            }));
        }
        let variant = self
            .pipelines
            .get(node.output_format, node.luts.is_some())?;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S4 active resources"),
            layout: &variant.layout,
            entries: &entries,
        });
        compute::dispatch(
            encoder, &variant.pipeline, &group, Some("S4 skin color"),
            compute::groups_8x8(extent),
        );
        Ok(())
    }
}
