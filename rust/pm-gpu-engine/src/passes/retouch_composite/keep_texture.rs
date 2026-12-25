use super::atlas::create_sampled_2d;
use super::{format_shader, RetouchColorSpace};
use anyhow::{ensure, Result};
use pm_render_contract::gpu_abi::{retouch_constants, RetouchKeepTextureFlags};
use wgpu::util::DeviceExt;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct KeepTextureParams {
    extent: [u32; 4],
    roi_rect: [i32; 4],
    mask_dims: [u32; 4],
    weights: [f32; 4],
}
unsafe impl bytemuck::Zeroable for KeepTextureParams {}
unsafe impl bytemuck::Pod for KeepTextureParams {}

/// Compute `(gain, is_soften)` for `NeutralGray` `keep_texture` (`l3_transfer.rs:254-328`),
/// returning `None` when inactive (`ng_degree <= 1e-4` or `|keep_texture - 0.5| <= 1e-3`).
#[inline]
pub fn keep_texture_gain_and_soften(ng_degree: f32, keep_texture: f32) -> Option<(f32, bool)> {
    let ng_deg = ng_degree.clamp(0.0, 1.0);
    let delta_kt = keep_texture.clamp(0.0, 1.0) - retouch_constants::KEEP_TEX_NEUTRAL;
    if ng_deg <= retouch_constants::KEEP_TEX_NG_DEGREE_EPS
        || delta_kt.abs() <= retouch_constants::KEEP_TEX_DELTA_EPS
    {
        return None;
    }
    if delta_kt > 0.0 {
        Some((
            (delta_kt * 2.0) * retouch_constants::KEEP_TEX_RESTORE_GAIN * ng_deg,
            false,
        ))
    } else {
        Some((
            (-delta_kt * 2.0) * retouch_constants::KEEP_TEX_SOFTEN_GAIN * ng_deg,
            true,
        ))
    }
}

#[derive(Clone, Copy)]
pub struct RetouchKeepTextureInputs<'a> {
    pub post_ng: &'a wgpu::Texture,
    pub pre_ng: Option<&'a wgpu::Texture>,
    pub face_mask: Option<&'a wgpu::Texture>,
    pub mask_roi_rect: Option<[i32; 4]>,
    pub ng_degree: f32,
    pub keep_texture: f32,
    pub color_space: RetouchColorSpace,
}

#[derive(Clone, Copy)]
pub struct RetouchKeepTextureStage<'a> {
    /// Index in `ops` of the `NeutralGray` op immediately after which `keep_texture` executes.
    pub after_op_index: usize,
    /// Normalized `NeutralGray` strength in `[0.0, 1.0]` (`ng_strength / 100.0`).
    pub ng_degree: f32,
    /// Texture preservation amount in `[0.0, 1.0]` (neutral at `0.5`; `>0.5` restores, `<0.5` softens).
    pub keep_texture: f32,
    /// Optional explicit face skin mask texture; `None` reuses `ops[after_op_index].atlas.mask`.
    pub face_mask: Option<&'a wgpu::Texture>,
}

impl RetouchKeepTextureStage<'_> {
    #[inline]
    pub fn is_active(&self) -> bool {
        keep_texture_gain_and_soften(self.ng_degree, self.keep_texture).is_some()
    }

    #[inline]
    pub fn is_soften(&self) -> bool {
        self.keep_texture.clamp(0.0, 1.0) < retouch_constants::KEEP_TEX_NEUTRAL
    }
}

#[derive(Clone, Copy)]
pub struct GpuRetouchKeepTexture<'a> {
    /// Index in `ops` of the `NeutralGray` op immediately after which `keep_texture` executes.
    pub after_op_index: usize,
    /// Normalized `NeutralGray` strength in `[0.0, 1.0]` (`ng_strength / 100.0`).
    pub ng_degree: f32,
    /// Texture preservation amount in `[0.0, 1.0]` (neutral at `0.5`; `>0.5` restores, `<0.5` softens).
    pub keep_texture: f32,
    /// Optional host face skin mask `[base_w, base_h]`; `None` reuses `ops[after_op_index]`'s GPU mask.
    pub face_mask_f32: Option<&'a [f32]>,
}

impl GpuRetouchKeepTexture<'_> {
    #[inline]
    pub fn is_active(&self) -> bool {
        keep_texture_gain_and_soften(self.ng_degree, self.keep_texture).is_some()
    }

    #[inline]
    pub fn is_soften(&self) -> bool {
        self.keep_texture.clamp(0.0, 1.0) < retouch_constants::KEEP_TEX_NEUTRAL
    }
}

/// GPU compute pass performing `NeutralGray` high-frequency `keep_texture` restoration/softening
/// with a 5x5 (`radius = 2`) box-blur low-pass filter, gated by optional `face_mask`.
pub struct RetouchKeepTexturePass {
    pipeline: wgpu::ComputePipeline,
    format: wgpu::TextureFormat,
    dummy_scalar: wgpu::Texture,
}

impl RetouchKeepTexturePass {
    pub const IMMUTABLE_ASSET_BYTES: u64 = 4;

    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_format_cached(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn with_format_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let src = format_shader(output_format)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RetouchKeepTexturePass"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("keep_texture"),
            layout: None,
            module: &module,
            entry_point: Some("keep_texture"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("RetouchKeepTexturePass validation failed: {err}");
        }
        let dummy_scalar = create_sampled_2d(
            device,
            "RetouchKeepTexturePass dummy R32Float",
            [1, 1],
            wgpu::TextureFormat::R32Float,
        );
        Ok(Self {
            pipeline,
            format: output_format,
            dummy_scalar,
        })
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &RetouchKeepTextureInputs<'_>,
        output: &wgpu::Texture,
    ) -> Result<()> {
        let [w, h] = [inputs.post_ng.width(), inputs.post_ng.height()];
        ensure!(w > 0 && h > 0, "RetouchKeepTexturePass empty extent");
        ensure!(
            output != inputs.post_ng && inputs.pre_ng != Some(output),
            "RetouchKeepTexturePass output cannot alias inputs"
        );
        ensure!(
            (output.width(), output.height(), output.format()) == (w, h, self.format),
            "RetouchKeepTexturePass output extent/format mismatch"
        );
        ensure!(
            inputs.post_ng.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RetouchKeepTexturePass texture usage mismatch"
        );

        let (gain, is_soften) =
            keep_texture_gain_and_soften(inputs.ng_degree, inputs.keep_texture).unwrap_or((0.0, false));
        let src_tex = if is_soften {
            inputs.post_ng
        } else {
            inputs.pre_ng.unwrap_or(inputs.post_ng)
        };
        ensure!(
            (src_tex.width(), src_tex.height()) == (w, h)
                && src_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "RetouchKeepTexturePass pre_ng extent/usage mismatch"
        );
        let mask_tex = inputs.face_mask.unwrap_or(&self.dummy_scalar);
        ensure!(
            mask_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "RetouchKeepTexturePass mask texture missing TEXTURE_BINDING"
        );

        let mut flags = RetouchKeepTextureFlags::EMPTY;
        flags.set(RetouchKeepTextureFlags::HAS_MASK, inputs.face_mask.is_some());
        flags.set(RetouchKeepTextureFlags::SOFTEN, is_soften);
        flags.set(
            RetouchKeepTextureFlags::LINEAR_WORKING,
            inputs.color_space == RetouchColorSpace::LinearSrgb,
        );
        flags.set(
            RetouchKeepTextureFlags::QUANTIZE_F16,
            self.format == wgpu::TextureFormat::Rgba16Float,
        );
        let roi_rect = inputs.mask_roi_rect.unwrap_or([0, 0, w as i32, h as i32]);
        let params = KeepTextureParams {
            extent: [w, h, flags.bits(), 0],
            roi_rect,
            mask_dims: [mask_tex.width(), mask_tex.height(), 0, 0],
            weights: [gain, 0.0, 0.0, 0.0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RetouchKeepTextureParams"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views = [
            inputs.post_ng.create_view(&Default::default()),
            src_tex.create_view(&Default::default()),
            mask_tex.create_view(&Default::default()),
            output.create_view(&Default::default()),
        ];
        let entries = [
            wgpu::BindGroupEntry {
                binding: 19,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 20,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 21,
                resource: wgpu::BindingResource::TextureView(&views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 22,
                resource: wgpu::BindingResource::TextureView(&views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 23,
                resource: uniform.as_entire_binding(),
            },
        ];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchKeepTexturePass::bind"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchKeepTexturePass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        Ok(())
    }
}
